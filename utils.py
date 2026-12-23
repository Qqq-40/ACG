from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_model

from config import GROUP_SIZE, PAD_TOKEN, VOCAB_SIZE


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(Path(path).expanduser(), allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def token_tensor(values) -> torch.Tensor:
    tokens = torch.as_tensor(values, dtype=torch.long)
    if tokens.ndim != 2 or tokens.shape[1] != GROUP_SIZE:
        raise ValueError("Expected token rows with 44 columns.")
    if tokens.numel() and (tokens.min() < 0 or tokens.max() >= VOCAB_SIZE):
        raise ValueError("Token values are outside the model vocabulary.")
    return tokens


def load_checkpoint(model, path: Path) -> None:
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / "model.safetensors"
    if not path.is_file():
        raise ValueError("The configured safetensors checkpoint does not exist.")
    try:
        load_model(model, str(path), strict=True, device="cpu")
    except RuntimeError:
        raise ValueError(
            "Checkpoint parameters do not match this model's configuration and parameter names."
        ) from None


def save_midi(tokens: torch.Tensor, path: Path, tempo: float, time_scale: int = 1) -> None:
    import pypianoroll

    values = token_tensor(tokens).detach().cpu().numpy()
    if len(values) == 0:
        raise ValueError("No token groups were generated.")
    if tempo <= 0 or time_scale < 1:
        raise ValueError("Tempo and time scale must be positive.")
    clean = np.where(values < PAD_TOKEN, values, 0).astype(np.uint8)
    bits = np.unpackbits(clean[..., None], axis=-1)
    roll = bits.reshape(-1, GROUP_SIZE, 2, 4).transpose(1, 2, 0, 3).reshape(88, -1)
    roll = np.repeat(roll, time_scale, axis=1)
    full = np.zeros((roll.shape[1], 128), dtype=np.uint8)
    full[:, 20:108] = roll.T * 64
    track = pypianoroll.StandardTrack(pianoroll=full, program=0, is_drum=False, name="Piano")
    midi = pypianoroll.Multitrack(
        tracks=[track], tempo=np.full(roll.shape[1], tempo), resolution=24
    )
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(path))
