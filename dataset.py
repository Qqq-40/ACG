from pathlib import Path

import torch
from torch.utils.data import Dataset

from config import (
    EOS_TOKEN,
    GROUP_SIZE,
    MAX_POSITIONS,
    MAX_THUMB_LENGTH,
    SEPARATOR_TOKEN,
    TIME_SIGNATURE_CLASSES,
)
from utils import load_npz, token_tensor


class PianoDataset(Dataset):
    def __init__(self, data_dir: Path, stage: int) -> None:
        self.files = sorted(path for path in Path(data_dir).glob("*.npz") if path.is_file())
        self.stage = stage
        if stage not in (1, 2) or not self.files:
            raise ValueError("Choose stage 1 or 2 and a directory containing NPZ training files.")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        data = load_npz(self.files[index])
        sketch = token_tensor(data["div8_tokens"])
        eos = torch.full((1, GROUP_SIZE), EOS_TOKEN, dtype=torch.long)
        if self.stage == 1:
            tokens = targets = torch.cat((sketch, eos))
            condition_length = len(targets)
        else:
            targets = torch.cat((token_tensor(data["ground_tokens"]), eos))
            separator = torch.full((1, GROUP_SIZE), SEPARATOR_TOKEN, dtype=torch.long)
            tokens = torch.cat((sketch, separator, targets))
            condition_length = len(sketch)
        signature = int(data["idx"].item())
        if not 0 <= signature < TIME_SIGNATURE_CLASSES:
            raise ValueError("Training sample has an invalid time signature index.")
        if condition_length >= MAX_THUMB_LENGTH or len(tokens) + 1 > MAX_POSITIONS:
            raise ValueError("Training sample exceeds the model's supported sequence length.")
        return {
            "tokens": tokens,
            "targets": targets,
            "time_signature": torch.tensor([signature]),
            "thumb_len": torch.tensor([condition_length]),
        }
