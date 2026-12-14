"""Synthetic multi-query associative recall (MQAR) and byte-level enwik8 tasks.

An MQAR sequence starts with distinct keys paired with values. A subset
of the keys reappears among distractors. Only query positions contribute
to the loss. enwik8 uses next-byte prediction on contiguous data splits.
"""

import math

import torch
import torch.nn.functional as F

from .data import DATA_DIR

IGNORE = -100
ENWIK8_PATH = DATA_DIR / "enwik8"

# MQAR vocab layout: [0, n_keys) keys, [n_keys, n_keys+n_vals) values,
# [n_keys+n_vals, ...) noise tokens.
MQAR_KEYS, MQAR_VALS, MQAR_NOISE = 64, 64, 64
MQAR_VOCAB = MQAR_KEYS + MQAR_VALS + MQAR_NOISE
MQAR_PAIRS = 8


def make_mqar_batch(gen, B, L, device="cpu", num_pairs=MQAR_PAIRS,
                    n_keys=MQAR_KEYS, n_vals=MQAR_VALS, n_noise=MQAR_NOISE,
                    num_queries=None):
    nq = num_pairs if num_queries is None else min(num_queries, num_pairs)
    assert num_pairs <= n_keys, "keys must be distinct per sequence"
    assert L >= 2 * num_pairs + nq, "sequence too short for pairs+queries"
    keys = torch.argsort(torch.rand(B, n_keys, generator=gen),
                         dim=1)[:, :num_pairs]                       # distinct
    vals = torch.randint(0, n_vals, (B, num_pairs), generator=gen) + n_keys

    x = torch.randint(0, n_noise, (B, L), generator=gen) + n_keys + n_vals
    x[:, 0:2 * num_pairs:2] = keys
    x[:, 1:2 * num_pairs + 1:2] = vals

    # queries at distinct positions in the distractor region, covering a
    # random per-sequence subset of nq pairs (all pairs when num_queries is
    # None). The model cannot predict which pairs get queried, so storage
    # demand scales with num_pairs while supervision density stays fixed —
    # decoupling capacity stress from gradient signal across ladder rungs.
    which = torch.argsort(torch.rand(B, num_pairs, generator=gen),
                          dim=1)[:, :nq]
    qpos = (torch.argsort(torch.rand(B, L - 2 * num_pairs, generator=gen),
                          dim=1)[:, :nq] + 2 * num_pairs)
    target = torch.full((B, L), IGNORE, dtype=torch.long)
    x.scatter_(1, qpos, keys.gather(1, which))
    target.scatter_(1, qpos, vals.gather(1, which))
    return x.to(device), target.to(device)


def infer_mqar_pairs(x, n_keys, n_vals):
    """Stored pairs per sequence: values occupy odd positions 1..2P-1 and
    the first odd slot that is not a value token (noise or a query key)
    ends the pair region. Constant across a batch."""
    odd = x[:, 1::2]
    isval = (odd >= n_keys) & (odd < n_keys + n_vals)
    notval = (~isval).int()
    P = torch.where(notval.any(1), notval.argmax(1),
                    torch.full_like(notval[:, 0], odd.shape[1]))
    if not bool((P == P[0]).all()):
        raise ValueError("mixed pair counts in one batch")
    return int(P[0])


def mqar_read_targets(x, target, n_keys=None, n_vals=None):
    """Read-side supervision for every query t: qpos [B, nq]; jstar [B, nq]
    = the value position of the queried pair (the write that carries the
    answer); harm / safe [B, nq, L] = other pairs' value positions whose
    value differs from / equals the answer."""
    n_keys = LADDER_KEYS if n_keys is None else n_keys
    n_vals = LADDER_VALS if n_vals is None else n_vals
    B, L = x.shape
    P = infer_mqar_pairs(x, n_keys, n_vals)
    keys, vals = x[:, 0:2 * P:2], x[:, 1:2 * P + 1:2]          # [B, P]
    is_q = target != IGNORE
    nq = int(is_q[0].sum())
    if not bool((is_q.sum(1) == nq).all()):
        raise ValueError("queries per sequence must be constant")
    qpos = is_q.nonzero()[:, 1].view(B, nq)
    qkey = x.gather(1, qpos)
    match = keys[:, None, :] == qkey[:, :, None]                # [B, nq, P]
    mstar = match.int().argmax(-1)
    jstar = 2 * mstar + 1
    ans = target.gather(1, qpos)
    diff = vals[:, None, :] != ans[:, :, None]
    harm = torch.zeros(B, nq, L, dtype=torch.bool, device=x.device)
    safe = torch.zeros_like(harm)
    harm[:, :, 1:2 * P + 1:2] = ~match & diff
    safe[:, :, 1:2 * P + 1:2] = ~match & ~diff
    return {"qpos": qpos, "jstar": jstar, "harm": harm, "safe": safe}


def mqar_loss(pred, target):
    return F.cross_entropy(pred.reshape(-1, pred.shape[-1]),
                           target.reshape(-1), ignore_index=IGNORE)


def mqar_metric(pred, target):
    """Exact-match accuracy over query positions (higher is better)."""
    mask = target != IGNORE
    return (pred.argmax(-1)[mask] == target[mask]).float().mean().item()


_ENWIK8 = None


def _enwik8():
    global _ENWIK8
    if _ENWIK8 is None:
        if not ENWIK8_PATH.is_file():
            raise FileNotFoundError(
                f"Expected the uncompressed enwik8 file at {ENWIK8_PATH}. "
                "Set STEP2_DATA_DIR to its parent directory.")
        if ENWIK8_PATH.stat().st_size != 100_000_000:
            raise ValueError("enwik8 must contain exactly 100,000,000 bytes")
        data = torch.from_file(str(ENWIK8_PATH), size=100_000_000, dtype=torch.uint8)
        _ENWIK8 = {"train": data[:90_000_000],
                   "val": data[90_000_000:95_000_000],
                   "test": data[95_000_000:100_000_000]}
    return _ENWIK8


def make_enwik8_batch(gen, B, L, device="cpu", split="train"):
    data = _enwik8()[split]
    offs = torch.randint(0, len(data) - L - 1, (B,), generator=gen)
    idx = offs[:, None] + torch.arange(L + 1)
    chunk = data[idx].long()
    return chunk[:, :-1].to(device), chunk[:, 1:].to(device)


@torch.no_grad()
def enwik8_full_split_bpb(model, split, L, device, tokens_per_batch=32768):
    """Bits per byte over each complete, non-overlapping length-L window of a split,
    each window scored from an empty state (the fixed 128-sequence eval sets
    cover ~1% of a split; verdict metrics use the whole thing)."""
    data = _enwik8()[split]
    n_win = (len(data) - 1) // L
    batch = max(1, tokens_per_batch // L)
    was_training = model.training
    model.eval()
    nats, count = 0.0, 0
    for i in range(0, n_win, batch):
        j = min(i + batch, n_win)
        chunk = data[i * L:j * L + 1].long()
        x = chunk[:-1].view(j - i, L).to(device)
        t = chunk[1:].view(j - i, L).to(device)
        pred = model(x)
        nats += F.cross_entropy(pred.reshape(-1, pred.shape[-1]).float(),
                                t.reshape(-1), reduction="sum").item()
        count += t.numel()
    model.train(was_training)
    return nats / count / math.log(2.0)


def enwik8_loss(pred, target):
    return F.cross_entropy(pred.reshape(-1, pred.shape[-1]), target.reshape(-1))


def enwik8_metric(pred, target):
    """Bits per byte (lower is better)."""
    return (enwik8_loss(pred, target) / torch.log(torch.tensor(2.0))).item()


class LMTask:
    def __init__(self, name, vocab, make_batch, loss, metric, metric_name,
                 higher_better, eval_split_kw=None, read_targets=None):
        self.name, self.vocab = name, vocab
        self.make_batch, self.loss, self.metric = make_batch, loss, metric
        self.metric_name, self.higher_better = metric_name, higher_better
        self.eval_split_kw = eval_split_kw or {}
        # (x, target) -> read-side supervision for effective.effective_read_loss
        self.read_targets = read_targets


LM_TASKS = {
    "mqar": LMTask("mqar", MQAR_VOCAB, make_mqar_batch, mqar_loss,
                   mqar_metric, "acc", True,
                   read_targets=lambda x, t: mqar_read_targets(
                       x, t, MQAR_KEYS, MQAR_VALS)),
    "enwik8": LMTask("enwik8", 256, make_enwik8_batch, enwik8_loss,
                     enwik8_metric, "bpb", False,
                     eval_split_kw={"split": "val"}),
}

# The pilot, standard and large vocabularies use disjoint key, value and
# noise ranges. Each curriculum samples a new storage load per training
# batch, then evaluates at its maximum load.
LADDER_KEYS, LADDER_VALS, LADDER_NOISE = 128, 128, 64
LADDER_V2_QUERIES = 16
BIG_KEYS = 512


def _recall_task(pairs, suffix="", *, keys=LADDER_KEYS, values=LADDER_VALS,
                 queries=None, curriculum=False):
    def make_batch(gen, B, L, device="cpu", eval_pairs=None):
        count = pairs
        if curriculum:
            count = (int(eval_pairs) if eval_pairs is not None else
                     int(torch.randint(8, pairs + 1, (1,), generator=gen)))
        return make_mqar_batch(gen, B, L, device, num_pairs=count,
                               n_keys=keys, n_vals=values, n_noise=LADDER_NOISE,
                               num_queries=queries)

    name = f"mqar{pairs}{suffix}"
    return LMTask(name, keys + values + LADDER_NOISE, make_batch, mqar_loss,
                  mqar_metric, "acc", True,
                  eval_split_kw={"eval_pairs": pairs} if curriculum else None,
                  read_targets=lambda x, t: mqar_read_targets(x, t, keys, values))


for _task in (
    *(_recall_task(n) for n in (16, 32, 64, 96)),
    *(_recall_task(n, "p", keys=MQAR_KEYS, values=MQAR_VALS) for n in (12, 14, 16)),
    *(_recall_task(n, "v2", queries=LADDER_V2_QUERIES) for n in (16, 24, 32, 48, 64, 96)),
    *(_recall_task(n, "b", keys=BIG_KEYS) for n in (192, 256, 320)),
    _recall_task(96, "c", curriculum=True),
    _recall_task(256, "bc", keys=BIG_KEYS, curriculum=True),
):
    LM_TASKS[_task.name] = _task
