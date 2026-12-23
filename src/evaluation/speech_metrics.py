"""Reference-based speech intelligibility and quality metrics for AURA.

Metrics:
    STOI:                       Short-Time Objective Intelligibility
    ESTOI:                      Extended STOI
    ViSQOL lattice MOS-LQO:     Speech-mode quality score
    ViSQOL VNSIM:               Raw similarity score
    ViSQOL exponential MOS-LQO: Experimental alternative quality mapping
    PESQ:                       Wideband PESQ MOS-LQO

Input contract:
    - Mono, one-dimensional NumPy arrays
    - Floating-point samples in [-1.0, 1.0]
    - 16 kHz sample rate
    - Equal-length reference and processed signals
    - No automatic alignment, resampling or gain normalisation
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

SAMPLE_RATE = 16_000
MIN_DURATION_SECONDS = 1.0


@dataclass(frozen=True)
class SpeechMetricScores:
    """Scores returned for one reference/processed speech pair."""

    stoi: float
    estoi: float
    visqol_moslqo: float
    visqol_vnsim: float
    visqol_exponential_moslqo: float
    pesq_moslqo: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _validate_signal(
    signal: ArrayLike,
    name: str,
) -> NDArray[np.float64]:
    """Validate and convert one mono waveform without changing its level."""

    array = np.asarray(signal, dtype=np.float64)

    if array.ndim != 1:
        raise ValueError(
            f"{name} must be mono with shape (samples,); "
            f"received shape {array.shape}."
        )

    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values.")

    peak = float(np.max(np.abs(array)))

    if peak > 1.0 + 1e-7:
        raise ValueError(
            f"{name} must be normalised to [-1, 1]; peak amplitude is {peak:.4f}. "
            "Convert PCM audio to floating point before evaluation. "
            "Do not independently normalise reference and processed signals."
        )

    if peak == 0.0:
        raise ValueError(f"{name} is silent; metrics cannot be evaluated.")

    return array


def evaluate_speech_pair(
    reference: ArrayLike,
    processed: ArrayLike,
    sample_rate: int = SAMPLE_RATE,
) -> SpeechMetricScores:
    """Calculate speech intelligibility and quality metrics for a speech pair.

    The reference must be the original clean speech. The processed signal
    must be the corresponding output from the system being evaluated.
    """

    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"These metric settings require {SAMPLE_RATE} Hz audio; "
            f"received {sample_rate} Hz."
        )

    ref = _validate_signal(reference, "reference")
    deg = _validate_signal(processed, "processed")

    if ref.shape != deg.shape:
        raise ValueError(
            "Reference and processed signals must have identical lengths; "
            f"received {ref.size} and {deg.size} samples. "
            "Align the recordings before evaluation."
        )

    minimum_samples = int(MIN_DURATION_SECONDS * sample_rate)

    if ref.size < minimum_samples:
        raise ValueError(
            f"Speech signals must be at least {MIN_DURATION_SECONDS:.1f} "
            f"seconds long ({minimum_samples} samples at {sample_rate} Hz)."
        )

    # Import metric packages here so other AURA evaluation modules remain
    # usable when optional speech metric dependencies are not installed.
    try:
        from pystoi import stoi
        from pesq import pesq
        from visqol import VisqolApi
        from visqol.quality_mapper import SpeechSimilarityToQualityMapper
    except ImportError as exc:
        raise ImportError(
            "Speech metric dependencies are missing. Install pystoi, "
            "visqol-python[lattice] and pesq in the active environment."
        ) from exc

    # STOI and ESTOI intelligibility scores.
    stoi_score = float(
        stoi(ref, deg, sample_rate, extended=False)
    )
    estoi_score = float(
        stoi(ref, deg, sample_rate, extended=True)
    )

    # ViSQOL speech mode using the lattice model.
    visqol_api = VisqolApi()
    visqol_api.create(
        mode="speech",
        use_lattice_model=True,
    )

    visqol_result = visqol_api.measure_from_arrays(
        ref,
        deg,
        sample_rate=sample_rate,
    )

    visqol_moslqo = float(visqol_result.moslqo)
    visqol_vnsim = float(visqol_result.vnsim)

    # Experimental exponential mapping using the same ViSQOL feature vector.
    exponential_mapper = SpeechSimilarityToQualityMapper()
    visqol_exponential_moslqo = float(
        exponential_mapper.predict_quality(visqol_result.fvnsim)
    )

    # PESQ wideband mode at 16 kHz.
    pesq_score = float(
        pesq(
            sample_rate,
            ref.astype(np.float32),
            deg.astype(np.float32),
            mode="wb",
        )
    )

    scores = SpeechMetricScores(
        stoi=stoi_score,
        estoi=estoi_score,
        visqol_moslqo=visqol_moslqo,
        visqol_vnsim=visqol_vnsim,
        visqol_exponential_moslqo=visqol_exponential_moslqo,
        pesq_moslqo=pesq_score,
    )

    # Reject unexpected or invalid package output.
    for name, value in scores.to_dict().items():
        if not np.isfinite(value):
            raise RuntimeError(
                f"{name} returned a non-finite score: {value}"
            )

    return scores
