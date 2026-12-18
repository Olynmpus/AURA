
import argparse
from pathlib import Path

from src.audio.scene_generator import generate_scenes, OUTPUT_DIR


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate AURA binaural auditory scenes."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Dataset output directory.",
    )
    args = parser.parse_args()

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {args.output_dir}"
        )

    generate_scenes(
        seed=42,
        output_dir=args.output_dir,
    )
