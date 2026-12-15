"""Model dimensions, scan backends and experimental readouts."""

from dataclasses import asdict, dataclass


@dataclass
class Step2Config:
    """One configuration shared by all blocks of a backbone."""

    d_model: int = 128
    n_heads: int = 4
    key_dim: int = 16
    head_dim: int = 32  # value channels per head
    gen_width: int = 64
    family: str = "gdn2"
    chunk: int = 64
    scan_impl: str = "auto"
    use_checkpoint: bool = True
    use_degree2: bool = True

    # lambda2k stores one antisymmetric key matrix per value. The other
    # modes use symmetric key matrices indexed by pairs of values.
    deg2_mode: str = "lambda2k"
    overwrite_q: str = "tied"
    overwrite_b: str = "y1"
    overwrite_weight: str = "beta_r"  # attenuation along the write key
    frame_r: str = "learned"
    frame_b: str = "y1"

    beta_init_bias: float | None = None  # family-specific bias for initial erase ≈ 0.5
    write_gate_init_bias: float = 0.0
    out_gate: bool = True
    norm_q: bool = True
    short_conv: int = 4  # depthwise causal kernel size, 0 disables it
    freeze_transition_steps: int = 0
    decay_timescales: tuple | None = (1.0, 1000.0)  # log-spaced, None for uniform decay
    freeze_gate2: bool = False
    gate2_init: float = 0.0
    split_norms: bool = False  # normalize each degree before applying gate2
    compile_scan: bool = False

    # Training-only losses on key overlap, raw reads or transported reads.
    alloc_mode: str = "none"
    alloc_tau: float = 0.1  # minimum correct read mass for the effective loss
    alloc_eff_form: str = "relative"
    alloc_relative: bool = False
    alloc_query_offset: int = 0  # 1 uses the preceding key token in MQAR
    alloc_weight: float = 0.0
    alloc_chunk: int | None = None
    alloc_form: str = "collision"
    alloc_target: str = "confusability"

    # The centered write and state decay share one gate per value channel.
    centred_write: bool = False
    value_decay: bool = False
    rho_timescales: tuple = (10.0, 1e4)

    n_blocks: int = 2
    ffn_mult: int = 2
    ffn_hidden: int | None = None  # overrides ffn_mult for parameter matching
    vocab: int | None = None
    input_dim: int | None = 2
    out_dim: int = 1
    # Keep each training entry point's previous backend when auto cannot accelerate.
    scan_fallback: str = "chunked"

    def __post_init__(self):
        if self.chunk < 1:
            raise ValueError("chunk must be positive")
        if self.family not in ("mamba2", "gdn", "gdn2", "attention"):
            raise ValueError(f"unknown family {self.family!r}")
        if self.family == "attention":
            if self.use_degree2:
                raise ValueError("attention control has no Λ² state; "
                                 "set use_degree2=False")
            if self.head_dim % 2:
                raise ValueError("attention needs an even head_dim for RoPE")
            if self.alloc_mode != "none":
                raise ValueError("attention control has no allocation state; "
                                 "set alloc_mode='none'")
        if self.centred_write or self.value_decay:
            if self.family == "attention":
                raise ValueError("value-side arms need a recurrent family")
            if self.value_decay and self.use_degree2:
                raise ValueError("value_decay is defined for the degree-1 "
                                 "state only; set use_degree2=False")
            if self.value_decay and self.scan_impl == "matmul":
                raise ValueError("value_decay is not wired for scan_impl="
                                 "'matmul'")
        if self.ffn_hidden is not None and self.ffn_hidden < 1:
            raise ValueError("ffn_hidden must be positive")
        if self.alloc_query_offset < 0:
            raise ValueError("alloc_query_offset must be >= 0")
        if self.alloc_mode not in ("none", "pairwise", "readside", "effective"):
            raise ValueError(f"unknown alloc_mode {self.alloc_mode!r}")
        if self.alloc_eff_form not in ("relative", "fraction", "signed", "sfrac"):
            raise ValueError(f"unknown alloc_eff_form {self.alloc_eff_form!r}")
        if self.alloc_tau < 0:
            raise ValueError("alloc_tau must be >= 0")
        if self.alloc_weight < 0:
            raise ValueError(f"alloc_weight must be >= 0, got {self.alloc_weight}")
        if self.alloc_chunk is not None and self.alloc_chunk < 2:
            raise ValueError("alloc_chunk must be None or >= 2")
        if self.short_conv < 0 or self.short_conv == 1:
            raise ValueError("short_conv must be 0 (off) or a kernel size >= 2")
        if self.freeze_transition_steps < 0:
            raise ValueError("freeze_transition_steps must be >= 0")
        if self.alloc_form not in ("collision", "mse"):
            raise ValueError(f"unknown alloc_form {self.alloc_form!r}")
        if self.alloc_target not in ("confusability", "zero"):
            raise ValueError(f"unknown alloc_target {self.alloc_target!r}")
        if self.scan_fallback not in ("chunked", "fused"):
            raise ValueError(f"unknown scan_fallback {self.scan_fallback!r}")
        if self.scan_impl not in ("auto", "chunked", "reference", "fused", "no_replay", "matmul",
                                  "cloud"):
            raise ValueError(f"unknown scan_impl {self.scan_impl!r}")
        if self.scan_impl == "no_replay" and (
                not self.use_degree2 or self.deg2_mode != "lambda2k"):
            raise ValueError("no_replay requires the lambda2k degree-2 readout")
        if self.scan_impl == "cloud" and self.use_degree2 and (
                self.deg2_mode not in ("overwrite", "overwrite_frame")):
            raise ValueError("scan_impl='cloud' is wired for degree-1 arms "
                             "and the overwrite family; not for "
                             f"deg2_mode={self.deg2_mode!r}")
        if self.deg2_mode not in ("lambda2k", "sym2k", "overwrite",
                                  "overwrite_frame"):
            raise ValueError(f"unknown deg2_mode {self.deg2_mode!r}")
        if self.overwrite_q not in ("tied", "learned"):
            raise ValueError(f"unknown overwrite_q {self.overwrite_q!r}")
        if self.overwrite_b not in ("y1", "learned"):
            raise ValueError(f"unknown overwrite_b {self.overwrite_b!r}")
        if self.overwrite_weight not in ("ones", "beta_r"):
            raise ValueError(f"unknown overwrite_weight {self.overwrite_weight!r}")
        if self.frame_r not in ("tied", "learned"):
            raise ValueError(f"unknown frame_r {self.frame_r!r}")
        if self.frame_b not in ("y1", "learned"):
            raise ValueError(f"unknown frame_b {self.frame_b!r}")
        if (self.use_degree2 and self.deg2_mode in ("overwrite", "overwrite_frame")
                and self.family == "mamba2" and self.overwrite_weight == "beta_r"):
            raise ValueError(f"{self.deg2_mode} + mamba2 + beta_r is a dead "
                             "grade-2 path (no rank-one factor, so λ=0); use "
                             "overwrite_weight='ones' or a gdn/gdn2 family")
        if (self.vocab is None) == (self.input_dim is None):
            raise ValueError("exactly one of vocab / input_dim must be set")

    def to_dict(self):
        return asdict(self)
