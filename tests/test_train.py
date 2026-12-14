"""Cloud-hardening tests: locked CSV appends, idempotency keys, exact resume."""
import csv
import json
import threading

import pytest
import torch

from src.train import append_row, completed_runs, make_eval_sets, run_cell

TINY = dict(d_model=32, n_heads=2, key_dim=8, head_dim=8, gen_width=16,
            chunk=32, n_blocks=1, use_checkpoint=False)


@pytest.fixture(autouse=True)
def _tiny_eval(monkeypatch):
    """Keep CPU scan evals cheap; production still uses 512 examples."""
    import src.train as train
    monkeypatch.setattr(train, "EVAL_EXAMPLES", 16)


def test_append_row_locked_and_single_header(tmp_path):
    path = tmp_path / "results.csv"
    rows = [f"arm,{i}\n" for i in range(48)]

    def write(chunk):
        for line in chunk:
            append_row(path, line)

    threads = [threading.Thread(target=write, args=(rows[i::4],)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = path.read_text().splitlines()
    assert lines[0].startswith("arm,family")            # header exactly once, first
    assert sum(1 for ln in lines if ln.startswith("arm,family")) == 1
    assert len(lines) == 1 + len(rows)


def test_completed_runs_roundtrip(tmp_path):
    path = tmp_path / "results.csv"
    append_row(path,
               "a1,gdn2,True,0,0.001,4000,123,256,final,0.9,0.8,0.7,0.01,60.0\n")
    append_row(path,
               "a2,mamba2,False,1,0.0003,4000,120,256,per_position,"
               "0.5,0.4,0.3,0.05,30.0\n")
    done = completed_runs(path)
    assert ("a1", 0, 1e-3, 4000, 256, "final") in done
    assert ("a2", 1, 3e-4, 4000, 256, "per_position") in done
    assert ("a1", 1, 1e-3, 4000, 256, "final") not in done
    assert completed_runs(tmp_path / "missing.csv") == set()


def test_resume_matches_uninterrupted(tmp_path):
    """Interrupt at the step-10 checkpoint, resume, and reproduce the straight
    30-step run exactly (same batches, same optimizer trajectory)."""
    common = dict(arm="t", family="gdn2", use_degree2=True, seed=0, lr=1e-3,
                  steps=30, device=torch.device("cpu"), train_L=32,
                  eval_Ls=(32,), batch=4, log_every=30, ckpt_every=10,
                  cfg_overrides=TINY)
    eval_sets = make_eval_sets((32,))

    r2_straight = run_cell(out_dir=tmp_path / "straight", eval_sets=eval_sets,
                           resume=False, **common)

    ckpt = tmp_path / "resumed" / "ckpt" / "t_s0_lr0.001_L32_final.pt"
    with pytest.raises(RuntimeError, match="test interrupt"):
        run_cell(out_dir=tmp_path / "resumed", eval_sets=eval_sets,
                 resume=True, _test_interrupt_at=10, **common)
    assert ckpt.exists()
    r2_resumed = run_cell(out_dir=tmp_path / "resumed", eval_sets=eval_sets,
                          resume=True, **common)

    assert abs(r2_straight[32] - r2_resumed[32]) < 1e-5
    rows = {d: list(csv.DictReader(open(tmp_path / d / "results.csv")))
            for d in ("straight", "resumed")}
    loss_s = float(rows["straight"][0]["final_train_loss"])
    loss_r = float(rows["resumed"][0]["final_train_loss"])
    assert abs(loss_s - loss_r) < 1e-6
    # Mid-run resume checkpoint is removed after successful completion.
    assert not ckpt.exists()
    final = tmp_path / "resumed" / "ckpt" / "t_s0_lr0.001_L32_final.final.pt"
    payload = torch.load(final, map_location="cpu")
    assert "cfg" in payload and payload["train_L"] == 32


def test_eval_always_includes_train_L_and_same_sigma(tmp_path):
    """Caller eval_sets missing train_L still logs r2_{train_L} and r2ss_*."""
    common = dict(arm="t", family="mamba2", use_degree2=False, seed=0, lr=1e-3,
                  steps=1, device=torch.device("cpu"), train_L=32,
                  eval_Ls=(64,), batch=4, log_every=1, ckpt_every=0,
                  cfg_overrides=TINY, supervision="final")
    eval_sets = make_eval_sets((64,))
    assert 32 not in eval_sets
    run_cell(out_dir=tmp_path, eval_sets=eval_sets, resume=False, **common)
    log = json.loads((tmp_path / "logs" / "t_s0_lr0.001_L32_final.jsonl")
                     .read_text().splitlines()[-1])
    assert "r2_32" in log and "r2_64" in log
    assert "r2ss_32" in log and "r2ss_64" in log
    # at train_L the two laws coincide
    assert abs(log["r2_32"] - log["r2ss_32"]) < 1e-6


def test_probe_roundtrip_same_sigma_differs(tmp_path):
    """Saved final ckpt probes both laws; longer-L inputs (hence outputs) differ."""
    from src.probe import load_signed_area_model, probe_dir
    from src.train import cell_run_name_from_row

    common = dict(arm="t", family="mamba2", use_degree2=False, seed=0, lr=1e-3,
                  steps=1, device=torch.device("cpu"), train_L=32,
                  eval_Ls=(64,), batch=4, log_every=1, ckpt_every=0,
                  cfg_overrides=TINY)
    run_cell(out_dir=tmp_path, resume=False, **common)
    recs = probe_dir(tmp_path, device=torch.device("cpu"), lengths=(32, 64))
    assert recs
    assert {r["law"] for r in recs} == {"brownian", "same_sigma"}
    by = {(r["law"], int(r["L"])): r["r2"] for r in recs}
    assert abs(by[("brownian", 32)] - by[("same_sigma", 32)]) < 1e-5

    row = next(csv.DictReader(open(tmp_path / "results.csv")))
    ckpt = tmp_path / "ckpt" / f"{cell_run_name_from_row(row)}.final.pt"
    model, _ = load_signed_area_model(ckpt, "mamba2", False, torch.device("cpu"))
    xb = make_eval_sets((64,))[64][0][:2]
    xs = make_eval_sets((64,), step_std=32 ** -0.5)[64][0][:2]
    assert not torch.allclose(xb, xs)
    with torch.no_grad():
        assert not torch.allclose(model(xb), model(xs), atol=1e-5)
