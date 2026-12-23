import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

GROUP_SIZE = 44
VOCAB_SIZE = 260
PAD_TOKEN = 256
EOS_TOKEN = 257
SEPARATOR_TOKEN = 258
SKETCH_FACTOR = 8
MAX_THUMB_LENGTH = 128
TIME_SIGNATURE_CLASSES = 5
MAX_POSITIONS = 2048


def environment_path(name: str) -> Optional[Path]:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser() if value else None


def model_configs():
    from transformers import GPT2Config

    shared = {"n_embd": 1024, "n_head": 16}
    sketch = GPT2Config(
        n_layer=12,
        n_positions=MAX_POSITIONS,
        vocab_size=1,
        bos_token_id=None,
        eos_token_id=None,
        **shared,
    )
    refinement = GPT2Config(
        n_layer=6,
        n_positions=GROUP_SIZE + 1,
        vocab_size=VOCAB_SIZE,
        eos_token_id=EOS_TOKEN,
        pad_token_id=PAD_TOKEN,
        bos_token_id=None,
        **shared,
    )
    return sketch, refinement


@dataclass
class TrainingConfig:
    stage: int
    data_dir: Path
    output_dir: Path
    log_dir: Path
    initial_checkpoint: Optional[Path]
    num_epochs: int
    learning_rate: float
    gradient_accumulation_steps: int
    lr_warmup_steps: int
    checkpoint_save_steps: int
    num_workers: int
    mixed_precision: str

    @property
    def training_name(self) -> str:
        return "stage_one" if self.stage == 1 else "stage_two"


def parse_training_config(stage: int) -> TrainingConfig:
    accumulation, warmup, checkpoint_every = (256, 5, 2000) if stage == 1 else (1, 10, 60000)
    parser = argparse.ArgumentParser(description=f"Train piano generation stage {stage}.")
    parser.add_argument("--data-dir", type=Path, default=environment_path("PIANO_DATA_DIR"))
    parser.add_argument(
        "--output-dir", type=Path, default=environment_path("PIANO_CHECKPOINT_OUTPUT")
    )
    parser.add_argument("--log-dir", type=Path, default=environment_path("PIANO_LOG_DIR"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--gradient-accumulation", type=int, default=accumulation)
    parser.add_argument("--warmup-steps", type=int, default=warmup)
    parser.add_argument("--checkpoint-every", type=int, default=checkpoint_every)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--mixed-precision", choices=["no", "fp16", "bf16"], default="fp16")
    if stage == 2:
        parser.add_argument(
            "--initial-checkpoint",
            type=Path,
            default=environment_path("PIANO_INITIAL_CHECKPOINT")
            or environment_path("PIANO_GLOBAL_CHECKPOINT"),
        )
    args = parser.parse_args()
    if args.data_dir is None or args.output_dir is None:
        parser.error("Set --data-dir and --output-dir, or their PIANO_* environment variables.")
    initial = getattr(args, "initial_checkpoint", None)
    if stage == 2 and initial is None:
        parser.error("Stage two requires --initial-checkpoint or PIANO_INITIAL_CHECKPOINT.")
    if min(args.epochs, args.gradient_accumulation, args.checkpoint_every) <= 0:
        parser.error("Epoch, accumulation, and checkpoint counts must be positive.")
    if args.learning_rate <= 0 or args.warmup_steps < 0 or args.num_workers < 0:
        parser.error("Invalid learning rate, warmup count, or worker count.")
    output = args.output_dir.expanduser()
    return TrainingConfig(
        stage=stage,
        data_dir=args.data_dir.expanduser(),
        output_dir=output,
        log_dir=args.log_dir.expanduser() if args.log_dir else output / "logs",
        initial_checkpoint=initial.expanduser() if initial else None,
        num_epochs=args.epochs,
        learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation,
        lr_warmup_steps=args.warmup_steps,
        checkpoint_save_steps=args.checkpoint_every,
        num_workers=args.num_workers,
        mixed_precision=args.mixed_precision,
    )
