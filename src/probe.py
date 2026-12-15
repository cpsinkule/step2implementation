"""Post-hoc signed-area eval on saved ``*.final.pt`` checkpoints.

Scores each finished cell under Brownian (L^-1/2) and same-σ (train_L^-1/2)
laws at train_L and the transfer lengths. Writes ``probe.csv`` (long format)
for ``write_report`` to merge. Missing checkpoints are skipped so a
log-only report still works.
"""
import csv
from pathlib import Path

import torch

from .block import Backbone
from .config import Step2Config
from .train import cell_run_name_from_row, eval_r2, make_eval_sets, set_protocol

PROBE_HEADER = ("arm,seed,lr,steps,train_L,supervision,law,L,r2\n")
TRANSFER_LS = (256, 512, 1024)


def infer_cfg_from_state_dict(sd, family, use_degree2):
    """Rebuild a Step2Config for grid checkpoints that predate cfg-in-ckpt.

    Signed-area pp/pp2 cells use the dataclass defaults; split_norms is the
    one flag that changes the module graph and is visible in the keys.
    """
    split_norms = any(".y2_norm." in k for k in sd)
    has_qa = any("qa_proj" in k for k in sd)
    d_model = sd["embed.weight"].shape[0]
    input_dim = sd["embed.weight"].shape[1]
    block_idx = [int(k.split(".")[1]) for k in sd
                 if k.startswith("blocks.") and k.split(".")[1].isdigit()]
    n_blocks = max(block_idx) + 1 if block_idx else 2
    kw = dict(family=family, use_degree2=bool(use_degree2) or has_qa,
              split_norms=split_norms and (bool(use_degree2) or has_qa),
              d_model=d_model, input_dim=input_dim, out_dim=1, n_blocks=n_blocks,
              vocab=None)
    if family == "attention":
        kw["use_degree2"] = False
        kw["split_norms"] = False
        q_out = sd["blocks.0.mixer.q_proj.weight"].shape[0]
        # default H=4, Dh=32 matches q_out == d_model; otherwise keep Dh even
        n_heads = 4 if q_out % 4 == 0 else 2
        kw["n_heads"] = n_heads
        kw["head_dim"] = q_out // n_heads
    else:
        h = sd["blocks.0.mixer.delta_proj.weight"].shape[0]
        q_out = sd["blocks.0.mixer.q_proj.weight"].shape[0]
        v_out = sd["blocks.0.mixer.v_proj.weight"].shape[0]
        kw["n_heads"] = h
        kw["key_dim"] = q_out // h
        kw["head_dim"] = v_out // h
        trunk = sd["blocks.0.mixer.trunk.weight"].shape[0]
        kw["gen_width"] = trunk
    return Step2Config(**kw)


def load_signed_area_model(ckpt_path, family, use_degree2, device):
    payload = torch.load(ckpt_path, map_location="cpu")
    sd = payload["model"]
    if "cfg" in payload:
        cfg_kw = dict(payload["cfg"])
        cfg_kw["family"] = family
        cfg_kw["use_degree2"] = bool(use_degree2)
        if family == "attention":
            cfg_kw["use_degree2"] = False
            cfg_kw["split_norms"] = False
        cfg = Step2Config(**cfg_kw)
    else:
        cfg = infer_cfg_from_state_dict(sd, family, use_degree2)
    if device.type == "cuda" and cfg.use_degree2 and cfg.key_dim == 16:
        if cfg.scan_impl == "auto":
            cfg.scan_fallback = "fused"
        elif cfg.scan_impl == "chunked":
            cfg.scan_impl = "fused"
    model = Backbone(cfg)
    model.load_state_dict(sd)
    return model.to(device), cfg


def _eval_lengths(train_L, chunk):
    lengths = [int(train_L)]
    for L in TRANSFER_LS:
        if L not in lengths and L % chunk == 0:
            lengths.append(L)
    return lengths


def probe_cell(ckpt_path, row, device, lengths=None):
    family = row["family"]
    use_degree2 = str(row["use_degree2"]).lower() in ("1", "true")
    model, cfg = load_signed_area_model(ckpt_path, family, use_degree2, device)
    train_L = int(row["train_L"])
    if lengths is None:
        lengths = _eval_lengths(train_L, cfg.chunk)
    brownian = make_eval_sets(lengths)
    same_sigma = make_eval_sets(lengths, step_std=float(train_L) ** -0.5)
    out = []
    eval_batch = 8 if device.type == "cuda" else 16
    try:
        for law, sets in (("brownian", brownian), ("same_sigma", same_sigma)):
            r2 = eval_r2(model, sets, device, batch=eval_batch)
            for L, v in r2.items():
                out.append(dict(arm=row["arm"], seed=row["seed"], lr=row["lr"],
                                steps=row["steps"], train_L=train_L,
                                supervision=row.get("supervision", "final"),
                                law=law, L=int(L), r2=v))
    except torch.cuda.OutOfMemoryError:
        del model
        torch.cuda.empty_cache()
        print(f"  CUDA OOM on {ckpt_path.name}; retrying on CPU", flush=True)
        return probe_cell(ckpt_path, row, torch.device("cpu"), lengths=lengths)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def probe_dir(out_dir, device=None, lengths=None):
    """Eval every results.csv row that has a final checkpoint. Returns rows."""
    out_dir = Path(out_dir)
    csv_path = out_dir / "results.csv"
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_protocol(device.type)
    rows = list(csv.DictReader(open(csv_path)))
    ckpt_dir = out_dir / "ckpt"
    found, missing = 0, []
    records = []
    for row in rows:
        ckpt = ckpt_dir / f"{cell_run_name_from_row(row)}.final.pt"
        if not ckpt.exists():
            missing.append(ckpt.name)
            continue
        found += 1
        print(f"probe {ckpt.name}", flush=True)
        records.extend(probe_cell(ckpt, row, device, lengths=lengths))
    if not found:
        print(f"no *.final.pt under {ckpt_dir} — skipping probe.csv "
              "(log-based report still works)", flush=True)
        return []
    if missing:
        print(f"skipped {len(missing)} cells with no checkpoint", flush=True)
    probe_path = out_dir / "probe.csv"
    with open(probe_path, "w") as f:
        f.write(PROBE_HEADER)
        for rec in records:
            f.write(f"{rec['arm']},{rec['seed']},{rec['lr']},{rec['steps']},"
                    f"{rec['train_L']},{rec['supervision']},{rec['law']},"
                    f"{rec['L']},{rec['r2']:.6f}\n")
    print(f"wrote {probe_path} ({len(records)} rows, {found} cells)", flush=True)
    return records
