"""Load and query SADIE II SimpleFreeFieldHRIR SOFA files.

AURA convention: positive azimuth is to the listener's right.
SOFA/SADIE convention in these files: positive spherical azimuth is left.
The conversion is therefore ``sadie_azimuth = (-aura_azimuth) % 360``.

Receiver order is derived from ReceiverPosition rather than assumed:
positive listener-local Y is left; negative Y is right.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy.signal import resample_poly


@dataclass(frozen=True)
class HRIRMeasurement:
    """One measured direction, with impulse responses ordered left then right."""

    index: int
    aura_azimuth_deg: float
    sofa_azimuth_deg: float
    elevation_deg: float
    radius_m: float
    hrir: np.ndarray  # shape: (2, taps), order: left, right


@dataclass(frozen=True)
class HRIRDatabase:
    """In-memory SOFA HRIR data converted to AURA's left/right ordering."""

    path: Path
    profile: str
    sample_rate: int
    source_positions: np.ndarray  # SOFA spherical: azimuth, elevation, radius
    ir: np.ndarray  # shape: (measurements, 2, taps), left then right
    sofa_delay: np.ndarray
    original_sample_rate: float
    original_tap_count: int
    listener_short_name: str

    @property
    def measurement_count(self) -> int:
        return int(self.source_positions.shape[0])

    @property
    def tap_count(self) -> int:
        return int(self.ir.shape[-1])

    def lookup(
        self,
        aura_azimuth_deg: float,
        *,
        elevation_deg: float = 0.0,
        radius_m: float | None = None,
        tolerance_deg: float = 0.01,
    ) -> HRIRMeasurement:
        """Return an exact (within tolerance) measurement for an AURA direction.

        The initial Day 06 design deliberately uses exact horizontal-plane
        measurements. No angular interpolation is performed.
        """
        if not np.isfinite(aura_azimuth_deg):
            raise ValueError("AURA azimuth must be finite.")
        if not np.isfinite(elevation_deg):
            raise ValueError("Elevation must be finite.")
        if tolerance_deg < 0:
            raise ValueError("tolerance_deg must be non-negative.")

        sofa_azimuth = (-float(aura_azimuth_deg)) % 360.0
        az = self.source_positions[:, 0] % 360.0
        el = self.source_positions[:, 1]
        radial = self.source_positions[:, 2]

        # Circular angular distance handles the 0/360-degree boundary.
        az_diff = np.abs((az - sofa_azimuth + 180.0) % 360.0 - 180.0)
        matches = np.flatnonzero(
            (az_diff <= tolerance_deg)
            & (np.abs(el - elevation_deg) <= tolerance_deg)
        )

        if radius_m is not None and matches.size:
            matches = matches[
                np.abs(radial[matches] - radius_m) <= max(tolerance_deg, 1e-6)
            ]

        if matches.size == 0:
            nearest = int(np.argmin(az_diff + np.abs(el - elevation_deg)))
            nearest_position = self.source_positions[nearest]
            raise ValueError(
                "No exact SOFA measurement found for AURA azimuth "
                f"{aura_azimuth_deg:+.2f} deg (SOFA {sofa_azimuth:.2f} deg), "
                f"elevation {elevation_deg:.2f} deg. Nearest measurement is "
                f"az={nearest_position[0]:.2f}, el={nearest_position[1]:.2f}. "
                "The initial renderer does not interpolate between directions."
            )

        # If a file contains repeated coordinate samples, choose the one with
        # the closest requested radius; otherwise require an unambiguous match.
        if matches.size > 1:
            if radius_m is None:
                raise ValueError(
                    f"Multiple SOFA measurements match AURA azimuth "
                    f"{aura_azimuth_deg:+.2f} deg and elevation {elevation_deg:.2f} deg."
                )
            radial_error = np.abs(radial[matches] - radius_m)
            matches = matches[np.argsort(radial_error)]
            if radial_error.size > 1 and np.isclose(
                radial_error[0], radial_error[1], atol=1e-9
            ):
                raise ValueError("SOFA measurement lookup is ambiguous.")

        index = int(matches[0])
        position = self.source_positions[index]
        return HRIRMeasurement(
            index=index,
            aura_azimuth_deg=float(aura_azimuth_deg),
            sofa_azimuth_deg=float(position[0]),
            elevation_deg=float(position[1]),
            radius_m=float(position[2]),
            hrir=self.ir[index].copy(),
        )


def _decode_attr(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray) and value.size == 1:
        return _decode_attr(value.item())
    return str(value)


def _receiver_indices(receiver_position: np.ndarray) -> tuple[int, int]:
    """Identify left/right receivers using listener-local Cartesian Y."""
    positions = np.asarray(receiver_position, dtype=np.float64)
    if positions.ndim == 3 and positions.shape[1] == 3:
        positions = positions[:, :, 0]
    if positions.shape != (2, 3):
        raise ValueError(
            "Expected ReceiverPosition with exactly two receivers and "
            f"three Cartesian coordinates; got {positions.shape}."
        )

    y = positions[:, 1]
    left_candidates = np.flatnonzero(y > 0)
    right_candidates = np.flatnonzero(y < 0)
    if left_candidates.size != 1 or right_candidates.size != 1:
        raise ValueError(
            "Cannot identify exactly one left (+Y) and one right (-Y) receiver "
            f"from ReceiverPosition Y coordinates {y.tolist()}."
        )
    return int(left_candidates[0]), int(right_candidates[0])


def load_sofa_hrir(
    path: str | Path,
    *,
    target_sample_rate: int = 16000,
    profile: str | None = None,
) -> HRIRDatabase:
    """Load SADIE II SimpleFreeFieldHRIR data and resample HRIRs if requested.

    Only the validated SOFA layout used by the supplied SADIE II files is
    accepted: Data.IR=(M,R,N), two receivers, spherical SourcePosition and
    zero Data.Delay. Non-zero Data.Delay is rejected until its units and
    semantics are explicitly handled.
    """
    sofa_path = Path(path)
    if not sofa_path.is_file():
        raise FileNotFoundError(f"SOFA file not found: {sofa_path}")
    if target_sample_rate <= 0:
        raise ValueError("target_sample_rate must be positive.")

    with h5py.File(sofa_path, "r") as sofa:
        required = (
            "Data.IR",
            "Data.SamplingRate",
            "Data.Delay",
            "SourcePosition",
            "ReceiverPosition",
        )
        missing = [name for name in required if name not in sofa]
        if missing:
            raise ValueError(f"SOFA file is missing required variables: {missing}")

        convention = _decode_attr(sofa.attrs.get("SOFAConventions", ""))
        if convention != "SimpleFreeFieldHRIR":
            raise ValueError(
                f"Expected SimpleFreeFieldHRIR, found {convention!r}."
            )

        source_position = np.asarray(sofa["SourcePosition"][:], dtype=np.float64)
        source_type = _decode_attr(sofa["SourcePosition"].attrs.get("Type", ""))
        source_units = _decode_attr(sofa["SourcePosition"].attrs.get("Units", ""))
        if source_type.lower() != "spherical":
            raise ValueError(f"Expected spherical SourcePosition, found {source_type!r}.")
        if source_position.ndim != 2 or source_position.shape[1] != 3:
            raise ValueError(
                f"Expected SourcePosition shape (M, 3), got {source_position.shape}."
            )
        if "degree" not in source_units.lower() or "metre" not in source_units.lower():
            raise ValueError(
                f"Unexpected SourcePosition units {source_units!r}; expected degrees and metres."
            )

        data_ir = np.asarray(sofa["Data.IR"][:], dtype=np.float64)
        if data_ir.ndim != 3 or data_ir.shape[1] != 2:
            raise ValueError(
                f"Expected Data.IR shape (M, 2, N), got {data_ir.shape}."
            )
        if data_ir.shape[0] != source_position.shape[0]:
            raise ValueError("Data.IR and SourcePosition measurement counts differ.")
        if not np.all(np.isfinite(data_ir)):
            raise ValueError("Data.IR contains non-finite values.")

        receiver_position = np.asarray(sofa["ReceiverPosition"][:], dtype=np.float64)
        left_index, right_index = _receiver_indices(receiver_position)
        # Convert to AURA's canonical [left, right] ordering.
        data_ir = data_ir[:, [left_index, right_index], :]

        sample_rate_values = np.asarray(sofa["Data.SamplingRate"][:], dtype=np.float64).reshape(-1)
        if sample_rate_values.size != 1:
            raise ValueError(
                "Expected one common Data.SamplingRate value for this SOFA file."
            )
        original_sample_rate = float(sample_rate_values[0])
        if original_sample_rate <= 0:
            raise ValueError("SOFA sample rate must be positive.")

        data_delay = np.asarray(sofa["Data.Delay"][:], dtype=np.float64)
        if not np.all(np.isfinite(data_delay)):
            raise ValueError("Data.Delay contains non-finite values.")
        if np.any(np.abs(data_delay) > 1e-12):
            units = _decode_attr(sofa["Data.Delay"].attrs.get("Units", "unspecified"))
            raise NotImplementedError(
                "Non-zero Data.Delay is present but is not implemented by this "
                f"renderer (units={units!r}). Refusing to silently ignore it."
            )

        listener_short_name = _decode_attr(
            sofa.attrs.get("ListenerShortName", profile or sofa_path.stem)
        )

    original_tap_count = int(data_ir.shape[-1])
    if not np.isclose(original_sample_rate, target_sample_rate):
        ratio_gcd = gcd(int(round(original_sample_rate)), int(target_sample_rate))
        up = target_sample_rate // ratio_gcd
        down = int(round(original_sample_rate)) // ratio_gcd
        data_ir = resample_poly(
            data_ir,
            up=up,
            down=down,
            axis=-1,
            window=("kaiser", 8.6),
            padtype="constant",
        )

    data_ir = np.asarray(data_ir, dtype=np.float32)
    source_position = np.asarray(source_position, dtype=np.float64)

    resolved_profile = profile or listener_short_name
    return HRIRDatabase(
        path=sofa_path.resolve(),
        profile=resolved_profile,
        sample_rate=int(target_sample_rate),
        source_positions=source_position,
        ir=data_ir,
        sofa_delay=data_delay,
        original_sample_rate=original_sample_rate,
        original_tap_count=original_tap_count,
        listener_short_name=listener_short_name,
    )
