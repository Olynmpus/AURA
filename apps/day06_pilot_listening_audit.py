#!/usr/bin/env python3
"""Streamlit listening QA for AURA Day 06 pilot_mixtures_v2.

Run from AURA repository root:
    python -m streamlit run apps/day06_pilot_listening_audit.py --server.port 8504

Ratings are saved to outputs/day06/pilot_mixtures_v2/qa_listening/listening_ratings.csv.
Source WAVs are read-only. Playback-only peak normalisation is applied equally
across both channels when creating browser playback bytes; source files are
never changed.
"""
from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PILOT_ROOT = ROOT / "outputs/day06/pilot_mixtures_v2"
MANIFEST_PATH = PILOT_ROOT / "pilot_manifest.csv"
RATINGS_DIR = PILOT_ROOT / "qa_listening"
RATINGS_PATH = RATINGS_DIR / "listening_ratings.csv"
SR = 16_000

st.set_page_config(page_title="AURA Day 06 Pilot Listening QA", layout="wide")


@st.cache_data(show_spinner=False)
def load_manifest(path_text: str, modified_ns: int) -> pd.DataFrame:
    del modified_ns
    frame = pd.read_csv(path_text)
    required = {
        "condition_id", "dataset", "sample_id", "noise_environment",
        "speech_azimuth_deg", "noise_azimuth_deg", "target_active_speech_snr_db",
        "measured_active_speech_binaural_snr_db", "measured_active_speech_left_snr_db",
        "measured_active_speech_right_snr_db", "noise_common_gain", "speech_reference_file",
        "noise_reference_file", "mixture_file", "mixture_peak_abs",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Pilot manifest missing required columns: {missing}")
    if frame["condition_id"].duplicated().any():
        raise ValueError("Pilot manifest contains duplicate condition IDs.")
    return frame


def resolve_audio(relative: str) -> Path:
    path = (PILOT_ROOT / str(relative)).resolve()
    if PILOT_ROOT.resolve() not in path.parents:
        raise ValueError(f"Audio path escapes pilot directory: {relative}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def read_audio(relative: str) -> np.ndarray:
    path = resolve_audio(relative)
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR or audio.shape[1] != 2 or not np.isfinite(audio).all():
        raise ValueError(f"Invalid stereo audio file: {path}; sr={sr}, shape={audio.shape}")
    return audio


def wav_bytes_for_playback(audio: np.ndarray, gain: float, sample_rate: int = SR) -> bytes:
    """Create browser WAV bytes using one shared playback-only gain.

    The caller computes gain jointly from speech, scaled noise and mixture so
    relative speech/noise levels are preserved during listening.
    """
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Playback audio must be finite mono or multichannel audio.")
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("Playback gain must be finite and positive.")
    y = np.clip(x * float(gain), -1.0, 1.0)
    buffer = io.BytesIO()
    sf.write(buffer, y, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def load_ratings() -> pd.DataFrame:
    if not RATINGS_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(RATINGS_PATH)


def upsert_rating(record: dict[str, Any]) -> None:
    RATINGS_DIR.mkdir(parents=True, exist_ok=True)
    existing = load_ratings()
    updated = pd.DataFrame([record])
    if not existing.empty and "condition_id" in existing.columns:
        existing = existing[existing["condition_id"].astype(str) != str(record["condition_id"])]
        updated = pd.concat([existing, updated], ignore_index=True)
    updated.to_csv(RATINGS_PATH, index=False)


st.title("AURA Day 06 — Pilot Listening Quality Assurance")
st.caption("Pilot v2 · 450 mixtures · 16 kHz · 4 seconds · active-speech SNR calibration")
st.info(
    "This is a listening audit, not a model-performance test. DEMAND is mono noise rendered with SADIE D1; "
    "WHAM is native binaural stereo. Do not judge WHAM by assigning it a single noise azimuth."
)

if not MANIFEST_PATH.is_file():
    st.error(f"Pilot manifest not found: {MANIFEST_PATH}")
    st.stop()

try:
    manifest = load_manifest(str(MANIFEST_PATH), MANIFEST_PATH.stat().st_mtime_ns)
except Exception as exc:
    st.exception(exc)
    st.stop()

ratings = load_ratings()
rated_ids = set(ratings["condition_id"].astype(str)) if not ratings.empty and "condition_id" in ratings else set()

c1, c2, c3 = st.columns(3)
c1.metric("Pilot mixtures", len(manifest))
c2.metric("Reviewed", len(rated_ids.intersection(set(manifest["condition_id"].astype(str)))))
c3.metric("Remaining", len(set(manifest["condition_id"].astype(str)) - rated_ids))

st.subheader("Select a listening condition")
f1, f2, f3, f4 = st.columns(4)
with f1:
    datasets = st.multiselect("Dataset", sorted(manifest["dataset"].dropna().unique()), default=sorted(manifest["dataset"].dropna().unique()))
with f2:
    snrs = sorted(pd.to_numeric(manifest["target_active_speech_snr_db"]).unique().tolist())
    snr_choice = st.selectbox("Active-speech target SNR", ["All"] + snrs)
with f3:
    speech_angles = sorted(pd.to_numeric(manifest["speech_azimuth_deg"]).unique().tolist())
    speech_choice = st.selectbox("Speech azimuth", ["All"] + speech_angles)
with f4:
    noise_angles = sorted(pd.to_numeric(manifest["noise_azimuth_deg"], errors="coerce").dropna().unique().tolist())
    noise_choice = st.selectbox("DEMAND noise azimuth (selecting an angle shows DEMAND only)", ["All / native WHAM"] + noise_angles)

filtered = manifest[manifest["dataset"].isin(datasets)].copy()
if snr_choice != "All":
    filtered = filtered[np.isclose(pd.to_numeric(filtered["target_active_speech_snr_db"]), float(snr_choice))]
if speech_choice != "All":
    filtered = filtered[np.isclose(pd.to_numeric(filtered["speech_azimuth_deg"]), float(speech_choice))]
if noise_choice != "All / native WHAM":
    noise_numeric = pd.to_numeric(filtered["noise_azimuth_deg"], errors="coerce")
    filtered = filtered[(filtered["dataset"] == "DEMAND") & np.isclose(noise_numeric, float(noise_choice))]

if filtered.empty:
    st.warning("No conditions match the current filters. Change one or more filters.")
    st.stop()

all_options = filtered["condition_id"].astype(str).tolist()
show_unrated = st.checkbox("Show unreviewed conditions only", value=False)
options = [x for x in all_options if x not in rated_ids] if show_unrated else all_options
if not options:
    st.success("All conditions in this filtered view have been reviewed.")
    st.stop()
if st.session_state.get("condition_pick") not in options:
    st.session_state["condition_pick"] = options[0]

pick_col, random_col = st.columns([5, 1])
with random_col:
    if st.button("Random", use_container_width=True):
        st.session_state["condition_pick"] = str(np.random.default_rng().choice(options))
        st.rerun()
with pick_col:
    condition_id = st.selectbox("Condition ID", options, key="condition_pick")

row = manifest.loc[manifest["condition_id"].astype(str) == str(condition_id)].iloc[0]

dataset = str(row["dataset"])
noise_az = row["noise_azimuth_deg"]
noise_az_label = "Native stereo (no assigned azimuth)" if pd.isna(noise_az) else f"{float(noise_az):g}°"

st.subheader("Condition details")
meta_cols = st.columns(4)
meta_cols[0].metric("Dataset", dataset)
meta_cols[1].metric("Target active SNR", f"{float(row['target_active_speech_snr_db']):.1f} dB")
meta_cols[2].metric("Speech azimuth", f"{float(row['speech_azimuth_deg']):g}°")
meta_cols[3].metric("Noise azimuth", noise_az_label)
st.write({
    "condition_id": condition_id,
    "sample_id": row["sample_id"],
    "environment": row["noise_environment"],
    "active SNR measured (binaural)": round(float(row["measured_active_speech_binaural_snr_db"]), 3),
    "active SNR measured (left / right)": (
        round(float(row["measured_active_speech_left_snr_db"]), 3),
        round(float(row["measured_active_speech_right_snr_db"]), 3),
    ),
    "mixture peak": round(float(row["mixture_peak_abs"]), 4),
    "HRIR profile": row.get("hrir_profile", ""),
})

try:
    mixture = read_audio(row["mixture_file"])
    speech = read_audio(row["speech_reference_file"])
    noise = read_audio(row["noise_reference_file"]) * float(row["noise_common_gain"])
except Exception as exc:
    st.exception(exc)
    st.stop()

joint_peak = max(
    float(np.max(np.abs(mixture))),
    float(np.max(np.abs(speech))),
    float(np.max(np.abs(noise))),
)
playback_gain = min(1.0, 0.95 / joint_peak) if joint_peak > 0 else 1.0
mix_bytes = wav_bytes_for_playback(mixture, playback_gain)
speech_bytes = wav_bytes_for_playback(speech, playback_gain)
noise_bytes = wav_bytes_for_playback(noise, playback_gain)
st.caption(
    "One common playback-only gain is applied to mixture, speech and scaled noise, "
    f"equally across both ears ({playback_gain:.4f}). This preserves their relative levels. "
    "Saved source WAVs are not altered."
)

st.subheader("Listen — stereo")
a1, a2, a3 = st.columns(3)
with a1:
    st.markdown("**Mixture**")
    st.audio(mix_bytes, format="audio/wav")
with a2:
    st.markdown("**Clean spatialised speech**")
    st.audio(speech_bytes, format="audio/wav")
with a3:
    st.markdown("**Scaled noise reference**")
    st.audio(noise_bytes, format="audio/wav")

with st.expander("Listen to left and right ears separately"):
    ear_cols = st.columns(2)
    for idx, ear in enumerate(("Left", "Right")):
        with ear_cols[idx]:
            st.markdown(f"**{ear} ear — mixture**")
            ear_bytes = wav_bytes_for_playback(mixture[:, idx], playback_gain)
            st.audio(ear_bytes, format="audio/wav")

st.subheader("Listening judgement")
existing_row = ratings[ratings["condition_id"].astype(str) == str(condition_id)] if not ratings.empty and "condition_id" in ratings else pd.DataFrame()
default_rating = existing_row.iloc[-1] if not existing_row.empty else None

with st.form("listening_rating_form"):
    reviewer = st.text_input("Reviewer", value=str(default_rating.get("reviewer", "reviewer_1")) if default_rating is not None else "reviewer_1")
    r1, r2 = st.columns(2)
    with r1:
        clarity = st.slider("Speech clarity (1 poor – 5 excellent)", 1, 5, int(default_rating.get("speech_clarity_1_5", 3)) if default_rating is not None else 3)
        distortion = st.slider("Speech distortion (1 none – 5 severe)", 1, 5, int(default_rating.get("speech_distortion_1_5", 1)) if default_rating is not None else 1)
        naturalness = st.slider("Noise naturalness (1 artificial – 5 natural)", 1, 5, int(default_rating.get("noise_naturalness_1_5", 3)) if default_rating is not None else 3)
    with r2:
        spatial = st.slider("Spatial plausibility (1 implausible – 5 plausible)", 1, 5, int(default_rating.get("spatial_plausibility_1_5", 3)) if default_rating is not None else 3)
        artifacts = st.radio("Audible artefacts?", ["No", "Yes", "Uncertain"], index=["No", "Yes", "Uncertain"].index(str(default_rating.get("audible_artifacts", "No"))) if default_rating is not None and str(default_rating.get("audible_artifacts", "No")) in ["No", "Yes", "Uncertain"] else 0)
        suitability_options = ["Suitable", "Questionable", "Unsuitable"]
        suitability = st.radio("Overall suitability", suitability_options, index=suitability_options.index(str(default_rating.get("overall_suitability", "Suitable"))) if default_rating is not None and str(default_rating.get("overall_suitability", "Suitable")) in suitability_options else 0)
    notes = st.text_area("Notes (clicks, pumping, coloration, scene changes, other observations)", value=str(default_rating.get("notes", "")) if default_rating is not None else "")
    submitted = st.form_submit_button("Save listening judgement", type="primary")

if submitted:
    record = {
        "condition_id": str(condition_id),
        "dataset": dataset,
        "sample_id": str(row["sample_id"]),
        "target_active_speech_snr_db": float(row["target_active_speech_snr_db"]),
        "speech_azimuth_deg": float(row["speech_azimuth_deg"]),
        "noise_azimuth_deg": None if pd.isna(noise_az) else float(noise_az),
        "reviewer": reviewer.strip() or "reviewer_1",
        "speech_clarity_1_5": int(clarity),
        "speech_distortion_1_5": int(distortion),
        "noise_naturalness_1_5": int(naturalness),
        "spatial_plausibility_1_5": int(spatial),
        "audible_artifacts": artifacts,
        "overall_suitability": suitability,
        "notes": notes.strip(),
        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    upsert_rating(record)
    st.success(f"Saved judgement for {condition_id}.")
    st.rerun()

if not ratings.empty:
    st.subheader("Saved review summary")
    current_ratings = load_ratings()
    st.dataframe(
        current_ratings.groupby(["dataset", "overall_suitability"]).size().rename("count").reset_index(),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(f"Ratings file: {RATINGS_PATH}")
