from dataclasses import dataclass, field

from t2i.vendor.looped_dit.config import TrainConfig

from .schedule import DepthSchedule


@dataclass
class RecursiveConfig(TrainConfig):
    loop_split: list[int] = field(default_factory=lambda: [0, 1, 0])
    depth_mode: str = "adaptive"
    depth_span: int | None = None
    index_manifest: str = ""
    average_depth: int = 8
    canonical_steps: int = 100
    max_recursion_steps: int = 36
    compile_blocks: bool = False
    deep_supervision: bool = False
    use_xsa: bool = False
    num_steps: int = 500000

    @property
    def num_blocks(self):
        return self.loop_split[1]

    def configure(self, num_blocks=None, recursion_steps=None, depth_mode=None, depth_span=None):
        """Apply training overrides while preserving the preset when omitted."""
        if num_blocks is not None:
            self.loop_split = [0, num_blocks, 0]
        if recursion_steps is not None:
            self.average_depth = self.num_loops = recursion_steps
            self.depth_mode = depth_mode or "fixed"
            self.depth_span = None
        elif depth_mode is not None and depth_mode != self.depth_mode:
            self.depth_mode = depth_mode
            self.depth_span = None
        if depth_span is not None:
            self.depth_span = depth_span
        peak = int(self.schedule().depths.max())
        self.max_recursion_steps = max(self.max_recursion_steps, peak)
        self.validate()

    def schedule(self, calls=None):
        return DepthSchedule(
            self.average_depth,
            self.canonical_steps if calls is None else calls,
            self.t_logit_mean,
            self.t_logit_std,
            0 if self.depth_mode == "fixed" else self.depth_span,
        )

    def validate(self):
        super().validate()
        if self.depth_mode not in ("adaptive", "fixed"):
            raise ValueError("Depth mode must be adaptive or fixed")
        if self.deep_supervision or self.use_xsa or self.use_attn_gate:
            raise ValueError("This experiment uses final-exit loss and no LDT attention gates/XSA")
        if (
            self.loop_split[0]
            or self.loop_split[2]
            or type(self.num_blocks) is not int
            or self.num_blocks < 1
        ):
            raise ValueError("Use loop_split [0, L, 0] with a positive integer L")
        if not self.share_loop_weights or self.amp_dtype != "bf16":
            raise ValueError("This recipe requires shared weights and BF16 on CUDA")
        if self.dataset == "indexed" and not self.index_manifest:
            raise ValueError("An indexed dataset requires index_manifest")
        if self.dataset == "webdataset" and not self.webdataset_sources:
            raise ValueError("Specify webdataset_sources")
        if (
            min(
                self.batch_size,
                self.micro_batch_size,
                self.log_every,
                self.ckpt_every,
                self.shuffle_buffer,
            )
            < 1
        ):
            raise ValueError(
                "Batch sizes, logging/checkpoint intervals and shuffle buffer must be positive"
            )
        if self.depth_mode == "fixed" and self.depth_span not in (None, 0):
            raise ValueError("Fixed depth cannot specify a nonzero depth_span")
        if self.max_recursion_steps < max(self.schedule().depths):
            raise ValueError("Insufficient recurrence embedding capacity")
        if self.num_steps < 1:
            raise ValueError("Positive update budget required")

    def model_kwargs(self):
        return {
            k: getattr(self, k)
            for k in (
                "num_blocks",
                "image_size",
                "patch_size",
                "hidden_size",
                "num_heads",
                "head_dim",
                "mlp_ratio",
                "pca_channels",
                "text_dim",
                "text_preamble_depth",
                "max_recursion_steps",
            )
        }
