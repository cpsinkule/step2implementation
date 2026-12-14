"""GPU execution profiles for degree-one and overwrite scans.

Overwrite kernels trade replay for memory by saving more frequent snapshots
on large GPUs. STEP2_OW_SNAP, STEP2_OW_PB and STEP2_OW_WARPS override the
snapshot interval, tile size and warp count. STEP2_CLOUD_TF32 affects all
matmuls in the process. STEP2_CLOUD_COMPILE enables compilation of the
overwrite chunk boundaries or the degree-one model around its Triton call.
"""

import os
import sys

import torch


def _default_snap():
    """Per-token snapshots (SNAP=1) need ~C/(C/8+8) x the replay scratch
    of SNAP=8 — an 80 GB profile. On smaller cards (measured: 40 GB A100
    OOMs at P=16 x SNAP=1) keep the grouped default."""
    try:
        total = torch.cuda.get_device_properties(0).total_memory
    except Exception:
        return "8"
    return "1" if total >= 60e9 else "8"


def cloud_env():
    """Apply the cloud kernel profile (explicit env wins) and honor the
    opt-in TF32 switch. Called at every cloud-scan entry — cheap."""
    defaults = {
        "STEP2_OW_SNAP": _default_snap(),
        "STEP2_OW_PB": "4",
        "STEP2_OW_WARPS": "4",
    }
    for key, val in defaults.items():
        os.environ.setdefault(key, val)
    if os.environ.get("STEP2_CLOUD_TF32") == "1":
        # Process-wide on purpose: a scoped flag would cover the forward
        # but not the autograd-executed backward, silently mixing
        # precisions between the two.
        torch.backends.cuda.matmul.allow_tf32 = True


def _compile_on():
    return os.environ.get("STEP2_CLOUD_COMPILE") == "1"


_COMPILED = {}
_BROKEN = set()


def call_maybe_compiled(fn, *args):
    """Run fn through torch.compile when STEP2_CLOUD_COMPILE=1, falling
    back to eager permanently (per fn) on any failure."""
    if not _compile_on() or fn.__name__ in _BROKEN:
        return fn(*args)
    cfn = _COMPILED.get(fn.__name__)
    if cfn is None:
        try:
            cfn = torch.compile(fn, dynamic=False)
        except Exception as e:          # pragma: no cover - env-dependent
            _BROKEN.add(fn.__name__)
            print(f"[cloud] torch.compile({fn.__name__}) failed ({e}) — "
                  "eager fallback", file=sys.stderr)
            return fn(*args)
        _COMPILED[fn.__name__] = cfn
    try:
        return cfn(*args)
    except Exception as e:              # pragma: no cover - env-dependent
        _BROKEN.add(fn.__name__)
        print(f"[cloud] compiled {fn.__name__} raised ({e}) — eager "
              "fallback", file=sys.stderr)
        return fn(*args)


COMPILE_MODES = ("default", "reduce-overhead", "max-autotune",
                 "max-autotune-no-cudagraphs")


def compile_mode():
    mode = os.environ.get("STEP2_CLOUD_COMPILE_MODE", "default")
    if mode not in COMPILE_MODES:
        raise ValueError(f"STEP2_CLOUD_COMPILE_MODE={mode!r}; expected one of "
                         f"{COMPILE_MODES}")
    return mode


def compile_model(model, dynamic=False):
    """Whole-model torch.compile for the launch-bound degree-1 arms.

    Returns a callable module for the forward pass when STEP2_CLOUD_COMPILE=1,
    else `model` itself. The returned OptimizedModule shares parameters and
    `.train()/.eval()` state with `model`; keep using `model` for
    state_dict / optimizer / auxiliary_loss (dynamo replays the mixer's
    `_alloc_loss` side effects onto the original modules). Falls back to
    eager on a compile failure with a warning, like call_maybe_compiled.
    """
    if not _compile_on():
        return model
    mode = compile_mode()
    try:
        return torch.compile(model, dynamic=dynamic,
                             mode=None if mode == "default" else mode)
    except Exception as e:              # pragma: no cover - env-dependent
        print(f"[cloud] torch.compile(model) failed ({e}) — eager fallback",
              file=sys.stderr)
        return model
