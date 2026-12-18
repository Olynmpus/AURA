"""Calculate objective spatial baselines for the Day 1 dataset."""

import csv
import argparse
from pathlib import Path

import soundfile as sf

from src.evaluation.spatial_metrics import calculate_spatial_metrics


DEFAULT_ROOT = Path("outputs/day01/datasets")


def main(root=DEFAULT_ROOT):
    root = Path(root)
    audio_dir = root / "audio"
    metadata_path = root / "scene_metadata.csv"
    output_path = root / "baseline_spatial_metrics.csv"
    
    with metadata_path.open(encoding="utf-8") as file:
        scenes = list(csv.DictReader(file))

    results = []

    for scene in scenes:
        scene_id = scene["scene_id"]

        for source_type in ("speech", "noise", "mixture"):
            path = audio_dir / f"{scene_id}_{source_type}.wav"

            audio, sample_rate = sf.read(
                path,
                dtype="float32",
                always_2d=True,
            )

            metrics = calculate_spatial_metrics(
                audio.T,
                sample_rate,
            )

            results.append({
                "scene_id": scene_id,
                "source_type": source_type,
                "speech_azimuth_deg": scene["speech_azimuth_deg"],
                "noise_azimuth_deg": scene["noise_azimuth_deg"],
                "target_snr_db": scene["target_snr_db"],
                **{
                    key: round(value, 6)
                    for key, value in metrics.items()
                },
            })

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )
        writer.writeheader()
        writer.writerows(results)

    print("Spatial baseline analysis complete")
    print("----------------------------------")
    print(f"Scenes:          {len(scenes)}")
    print(f"Measurements:    {len(results)}")
    print(f"Output:          {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Calculate AURA spatial baselines."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_ROOT,
    )
    args = parser.parse_args()
    main(args.dataset_dir)
