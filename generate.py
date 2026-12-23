import argparse
from pathlib import Path

from config import MAX_THUMB_LENGTH, SKETCH_FACTOR, TIME_SIGNATURE_CLASSES, environment_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate piano sketches or refined MIDI music.")
    parser.add_argument("--mode", choices=["full", "sketch", "refinement"], default="full")
    parser.add_argument(
        "--stage-one-checkpoint", type=Path, default=environment_path("PIANO_GLOBAL_CHECKPOINT")
    )
    parser.add_argument(
        "--stage-two-checkpoint", type=Path, default=environment_path("PIANO_REFINEMENT_CHECKPOINT")
    )
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output-dir", type=Path, default=environment_path("PIANO_OUTPUT_DIR"))
    parser.add_argument("--sketch-groups", type=int)
    parser.add_argument("--prompt-groups", type=int, default=0)
    parser.add_argument("--max-music-groups", type=int)
    parser.add_argument("--time-signature", type=int, choices=range(TIME_SIGNATURE_CLASSES))
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--tempo", type=float, default=18.0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.output_dir is None:
        parser.error("Set --output-dir or PIANO_OUTPUT_DIR.")
    if args.mode != "refinement" and args.stage_one_checkpoint is None:
        parser.error("This mode requires --stage-one-checkpoint or PIANO_GLOBAL_CHECKPOINT.")
    if args.mode != "sketch" and args.stage_two_checkpoint is None:
        parser.error("This mode requires --stage-two-checkpoint or PIANO_REFINEMENT_CHECKPOINT.")
    if args.mode == "refinement" and args.input is None:
        parser.error("Refinement requires --input containing div8_tokens.")
    if args.prompt_groups < 0 or (args.prompt_groups and args.input is None):
        parser.error("A nonnegative --prompt-groups requires --input when nonzero.")
    if args.mode == "refinement" and args.prompt_groups:
        parser.error("Refinement uses the entire input sketch; omit --prompt-groups.")
    if args.mode == "refinement" and args.sketch_groups is not None:
        parser.error("Refinement uses the input sketch length; omit --sketch-groups.")
    if args.count < 1 or args.tempo <= 0 or args.temperature <= 0 or args.top_k < 0:
        parser.error("Invalid count, tempo, temperature, or top-k.")
    if args.max_music_groups is not None and args.max_music_groups < 1:
        parser.error("--max-music-groups must be positive.")
    return args


def main() -> None:
    args = parse_args()
    import numpy as np
    import torch

    from model import PianoModel
    from utils import load_checkpoint, load_npz, save_midi, token_tensor

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    data = load_npz(args.input) if args.input else None
    provided = token_tensor(data["div8_tokens"]) if data is not None else None
    sketch_groups = args.sketch_groups
    if sketch_groups is None:
        sketch_groups = len(provided) if provided is not None else 16
    if args.mode != "refinement" and not 1 <= sketch_groups < MAX_THUMB_LENGTH - 1:
        raise ValueError("Sketch length must be between 1 and 126 groups.")
    signature = args.time_signature
    if signature is None:
        signature = int(data["idx"].item()) if data is not None and "idx" in data else 4
    if args.prompt_groups and args.prompt_groups > len(provided):
        raise ValueError("The requested prompt exceeds the input sketch.")
    models = {}
    for stage, checkpoint in [(1, args.stage_one_checkpoint), (2, args.stage_two_checkpoint)]:
        if (stage == 1 and args.mode == "refinement") or (stage == 2 and args.mode == "sketch"):
            continue
        model = PianoModel(stage=stage)
        load_checkpoint(model, checkpoint)
        models[stage] = model.to(device).eval().requires_grad_(False)
    output = args.output_dir.expanduser()
    output.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        if args.mode == "refinement":
            sketch = provided
        else:
            prompt = provided[:args.prompt_groups] if args.prompt_groups else None
            sketch = models[1].generate(
                prompt=prompt,
                sketch_groups=sketch_groups,
                time_signature=signature,
                temperature=args.temperature,
                top_k=args.top_k,
            )[0]
        arrays = {"div8_tokens": sketch.cpu().numpy(), "idx": np.array(signature)}
        if args.mode == "sketch":
            tokens, time_scale = sketch, SKETCH_FACTOR
        else:
            tokens = models[2].generate(
                prompt=sketch,
                time_signature=signature,
                max_new_groups=args.max_music_groups,
                temperature=args.temperature,
                top_k=args.top_k,
            )[0]
            arrays["refinement_tokens"] = tokens.cpu().numpy()
            time_scale = 1
        stem = f"{args.mode}_{index:04d}"
        save_midi(tokens, output / f"{stem}.mid", args.tempo, time_scale)
        np.savez_compressed(output / f"{stem}.npz", **arrays)
        print(f"Saved {stem}.mid and {stem}.npz")


if __name__ == "__main__":
    main()
