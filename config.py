"""Central configuration. Override on the CLI in train.py / precompute.py."""
from dataclasses import dataclass, field
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent

PROTEIN_FILE = "/Users/bryan/Documents/datasets/SwissProtCLAP/protein_sequence.txt"
TEXT_FILE = "/Users/bryan/Documents/datasets/SwissProtCLAP/text_sequence.txt"
TEXT_ENCODER_PATH = "/Users/bryan/Documents/models/BioLinkBERT-base"
PROTEIN_ENCODER_PATH = "/Users/bryan/Documents/models/SaAMPLIFY_120M"


@dataclass
class DataCfg:
    protein_file: str = PROTEIN_FILE
    text_file: str = TEXT_FILE
    subset_size: int = 0          # 0 = use all pairs; >0 = first N pairs (for local smoke tests)
    seed: int = 0
    splits: tuple = (0.90, 0.05, 0.05)
    max_text_tokens: int = 512
    max_protein_tokens: int = 512  # includes BOS/EOS


@dataclass
class ModelCfg:
    text_encoder_path: str = TEXT_ENCODER_PATH
    protein_encoder_path: str = PROTEIN_ENCODER_PATH
    text_hidden: int = 768          # BioLinkBERT-base
    protein_hidden: int = 640       # SaAMPLIFY_120M
    proj_hidden: int = 256
    embed_dim: int = 32
    dropout: float = 0.1


@dataclass
class TrainCfg:
    use_cache: bool = True
    cache_dir: str = str(REPO_ROOT / "cache")
    ckpt_dir: str = str(REPO_ROOT / "checkpoints")

    device: str = "auto"           # auto | cpu | mps | cuda | xpu
    dtype: str = "float32"         # autocast inside training will use bf16 when device supports it

    batch_size: int = 512          # cached path can handle big batches easily
    live_batch_size: int = 16      # used when use_cache=False
    num_workers: int = 0

    phase1_epochs: int = 1
    phase2_epochs: int = 3
    align_aux_weight: float = 0.1  # weight on alignment loss during Phase 2

    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    grad_clip: float = 1.0

    init_temperature: float = 0.07  # CLIP-style learnable temperature
    max_temperature: float = 100.0  # logit-scale clamp

    log_every: int = 50
    eval_every_epoch: bool = True


@dataclass
class Cfg:
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)


def default_cfg() -> Cfg:
    return Cfg()
