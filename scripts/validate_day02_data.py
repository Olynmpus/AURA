"""Validate the Day 2 feature datasets."""

import numpy as np

from src.training.dataset import prepare_day02_datasets


def main():
    train, validation, normalizer = prepare_day02_datasets()

    print("AURA DAY 2 DATA VALIDATION")
    print("=========================")

    print(f"Training scenes:   {len(train)}")
    print(f"Validation scenes: {len(validation)}")

    sample = train[0]
    features = sample["features"]

    print(f"Sample scene:      {sample['scene_id']}")
    print(f"Sample utterance:  {sample['utterance_id']}")
    print(f"Feature shape:     {tuple(features.shape)}")
    print(f"Feature dtype:     {features.dtype}")

    train_array = np.stack([
        item["features"].numpy() for item in train
    ])

    validation_array = np.stack([
        item["features"].numpy() for item in validation
    ])

    print(
        f"Training mean:     {train_array.mean():.6f}"
    )
    print(
        f"Training std:      {train_array.std():.6f}"
    )
    print(
        f"Validation mean:   {validation_array.mean():.6f}"
    )
    print(
        f"Validation std:    {validation_array.std():.6f}"
    )

    feature_means = train_array.mean(axis=(0, 1))
    feature_stds = train_array.std(axis=(0, 1))

    constant_features = np.where(feature_stds < 1e-8)[0]

    print(f"Constant features:     {len(constant_features)}")
    print(f"Constant feature indices: {constant_features.tolist()}")


    print(f"Maximum feature mean: {np.max(np.abs(feature_means)):.6f}")
    print(f"Feature std range:    {feature_stds.min():.6f} to {feature_stds.max():.6f}")

    assert train_array.shape == (45, 251, 1028)
    assert validation_array.shape == (10, 251, 1028)

    assert np.all(np.isfinite(train_array))
    assert np.all(np.isfinite(validation_array))

    assert abs(train_array.mean()) < 1e-5
    assert abs(train_array.std() - 1.0) < 0.01

    print("\nDAY 2 DATA VALIDATION PASSED")


if __name__ == "__main__":
    main()
