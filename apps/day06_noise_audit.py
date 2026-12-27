"""AURA Day 06 DEMAND noise-bank listening audit.

Read-only with respect to source WAV files. Listening judgements are appended to
outputs/day06/noise_audit/listening_audit.csv.
"""
from __future__ import annotations

import csv
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
from scipy.signal import spectrogram

st.set_page_config(page_title="AURA Day 06 — Noise audit", layout="wide")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BANK_AUDIO_ROOT = PROJECT_ROOT / "data/processed/day06/noise_bank/audio"
AUDIT_PATH = PROJECT_ROOT / "outputs/day06/noise_audit/listening_audit.csv"
AUDIT_FIELDS = [
    "reviewed_at_utc", "relative_path", "environment", "channel", "segment",
    "sample_rate", "duration_seconds", "rms_dbfs", "peak_dbfs",
    "clipped_fraction", "judgement", "notes", "random_seed", "sampling_mode",
]
JUDGEMENTS = [
    "Not reviewed",
    "Usable environmental noise",
    "Speech / competing talkers audible",
    "Music audible",
    "Unexpected artefact or handling noise",
    "Clipping or distortion",
    "Very quiet / unsuitable",
    "Other — see notes",
]


def inventory_audio() -> list[dict[str, Any]]:
    """Discover WAV files from the known environment/channel/segment layout."""
    if not BANK_AUDIO_ROOT.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(BANK_AUDIO_ROOT.rglob("*.wav")):
        try:
            relative = path.relative_to(BANK_AUDIO_ROOT)
        except ValueError:
            continue
        # Expected: environment/channel/filename.wav
        if len(relative.parts) != 3:
            continue
        environment, channel, filename = relative.parts
        if channel not in {"ch06", "ch11"}:
            continue
        records.append({
            "path": path,
            "relative_path": path.relative_to(PROJECT_ROOT).as_posix(),
            "environment": environment,
            "channel": channel,
            "segment": path.stem,
            "label": f"{environment} · {channel} · {path.stem}",
        })
    return records


@st.cache_data(show_spinner=False)
def load_audio(path_string: str, modified_ns: int) -> tuple[np.ndarray, int]:
    del modified_ns  # cache key invalidates when the source file changes
    audio, sample_rate = sf.read(path_string, dtype="float32")
    if audio.ndim != 1:
        raise ValueError(f"Expected mono DEMAND source, got shape {audio.shape}")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains non-finite samples")
    return audio, int(sample_rate)


def metrics(audio: np.ndarray) -> dict[str, float]:
    x = np.asarray(audio, dtype=np.float64)
    rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return {
        "rms_dbfs": 20.0 * np.log10(max(rms, 1e-12)),
        "peak_dbfs": 20.0 * np.log10(max(peak, 1e-12)),
        "clipped_fraction": float(np.mean(np.abs(x) >= 0.999)) if x.size else 0.0,
        "dc_offset": float(np.mean(x)) if x.size else 0.0,
    }


def draw_sample(records: list[dict[str, Any]], count: int, seed: int, balanced: bool) -> list[str]:
    """Return a deterministic sample, optionally spreading picks across environments."""
    rng = random.Random(seed)
    if not balanced:
        return [r["relative_path"] for r in rng.sample(records, min(count, len(records)))]

    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(record["environment"], []).append(record)
    for group in groups.values():
        rng.shuffle(group)

    environment_names = sorted(groups)
    rng.shuffle(environment_names)
    selected: list[str] = []
    while len(selected) < min(count, len(records)):
        made_progress = False
        for env in environment_names:
            if groups[env] and len(selected) < min(count, len(records)):
                selected.append(groups[env].pop()["relative_path"])
                made_progress = True
        if not made_progress:
            break
    return selected


def append_audit_row(row: dict[str, Any]) -> None:
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, str]] = []
    if AUDIT_PATH.exists():
        with AUDIT_PATH.open("r", newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
    # Keep the latest judgement per source segment; do not accumulate duplicates.
    keyed = {item.get("relative_path", ""): item for item in existing}
    keyed[row["relative_path"]] = {field: str(row.get(field, "")) for field in AUDIT_FIELDS}
    with AUDIT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_FIELDS)
        writer.writeheader()
        writer.writerows(keyed.values())


def plot_audio(audio: np.ndarray, sample_rate: int) -> plt.Figure:
    duration = len(audio) / sample_rate
    time = np.arange(len(audio)) / sample_rate
    nperseg = min(512, max(64, len(audio)))
    noverlap = min(nperseg - 1, int(nperseg * 0.75))
    frequencies, times, power = spectrogram(
        audio,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend=False,
        scaling="spectrum",
        mode="psd",
    )
    power_db = 10.0 * np.log10(np.maximum(power, 1e-12))

    fig, (ax_wave, ax_spec) = plt.subplots(2, 1, figsize=(10, 5.8), constrained_layout=True)
    ax_wave.plot(time, audio, linewidth=0.55)
    ax_wave.set_xlim(0, duration)
    ax_wave.set_ylabel("Amplitude")
    ax_wave.set_xlabel("Time (s)")
    ax_wave.set_title("Waveform")
    ax_wave.grid(True, alpha=0.2)

    mesh = ax_spec.pcolormesh(times, frequencies, power_db, shading="auto", cmap="magma")
    ax_spec.set_ylim(0, min(8000, sample_rate / 2))
    ax_spec.set_ylabel("Frequency (Hz)")
    ax_spec.set_xlabel("Time (s)")
    ax_spec.set_title("Power spectrogram (dB, display only)")
    fig.colorbar(mesh, ax=ax_spec, label="dB")
    return fig


st.title("AURA — Day 06 noise-bank listening audit")
st.write(
    "Randomly sample the extracted DEMAND noise segments, listen to the original mono "
    "microphone recordings, inspect their waveform/spectrogram, and record a listening judgement."
)
st.info(
    "These are individual DEMAND microphone-array channels, not binaural ear recordings. "
    "The app plays source files without normalising, resampling, mixing or spatialising them."
)

records = inventory_audio()
if not records:
    st.error(
        "No noise-bank WAV files were found. Expected files under "
        f"`{BANK_AUDIO_ROOT.relative_to(PROJECT_ROOT)}/<ENV>/ch06|ch11/*.wav`. "
        "Build the Day 06 noise bank first."
    )
    st.stop()

all_environments = sorted({r["environment"] for r in records})

with st.sidebar:
    st.header("Random sample")
    selected_environments = st.multiselect(
        "Environments", all_environments, default=all_environments,
        help="Choose one or more environments, or leave all selected.",
    )
    selected_channels = st.multiselect("Microphone channels", ["ch06", "ch11"], default=["ch06", "ch11"])
    balanced = st.checkbox("Spread sample across environments", value=True)
    sample_count = st.number_input("Number of segments", min_value=1, max_value=50, value=min(11, len(records)), step=1)
    seed = st.number_input("Random seed", min_value=0, max_value=2_147_483_647, value=20261227, step=1)
    draw_clicked = st.button("Draw random sample", type="primary", use_container_width=True)
    st.caption("The same seed and filters reproduce the same sample.")

filtered = [r for r in records if r["environment"] in selected_environments and r["channel"] in selected_channels]
if draw_clicked:
    if not filtered:
        st.session_state["day06_sample_paths"] = []
        st.error("No files match the selected filters.")
    else:
        st.session_state["day06_sample_paths"] = draw_sample(filtered, int(sample_count), int(seed), balanced)
        st.session_state["day06_sample_seed"] = int(seed)
        st.session_state["day06_sample_mode"] = "balanced-by-environment" if balanced else "simple-random"
        st.session_state["day06_sample_index"] = 0

sample_paths = st.session_state.get("day06_sample_paths", [])
if not sample_paths:
    st.subheader("Noise-bank inventory")
    col1, col2, col3 = st.columns(3)
    col1.metric("Audio segments", len(records))
    col2.metric("Environments", len(all_environments))
    col3.metric("Channels", len({r["channel"] for r in records}))
    st.write("Choose the environment/channel filters in the sidebar and draw a random sample to begin.")
else:
    lookup = {r["relative_path"]: r for r in records}
    sample_records = [lookup[p] for p in sample_paths if p in lookup]
    if not sample_records:
        st.error("The selected sample paths are no longer present in the noise-bank inventory. Draw a new sample.")
        st.stop()

    index = st.selectbox(
        "Selected random segment",
        options=list(range(len(sample_records))),
        index=min(int(st.session_state.get("day06_sample_index", 0)), len(sample_records) - 1),
        format_func=lambda i: f"{i + 1}/{len(sample_records)} — {sample_records[i]['label']}",
        key="day06_current_index",
    )
    st.session_state["day06_sample_index"] = index
    record = sample_records[index]
    path: Path = record["path"]

    try:
        audio, sample_rate = load_audio(str(path), path.stat().st_mtime_ns)
    except Exception as exc:
        st.error(f"Could not read {path.name}: {exc}")
        st.stop()

    stats = metrics(audio)
    duration = len(audio) / sample_rate
    st.subheader(record["label"])
    metric_cols = st.columns(5)
    metric_cols[0].metric("Sample rate", f"{sample_rate:,} Hz")
    metric_cols[1].metric("Duration", f"{duration:.2f} s")
    metric_cols[2].metric("RMS", f"{stats['rms_dbfs']:.1f} dBFS")
    metric_cols[3].metric("Peak", f"{stats['peak_dbfs']:.1f} dBFS")
    metric_cols[4].metric("Clipped samples", f"{100 * stats['clipped_fraction']:.4f}%")

    st.markdown("**Listen to the original source segment**")
    st.audio(path.read_bytes(), format="audio/wav")

    # Offer the same segment from the other central reference candidate for A/B audition.
    other_channel = "ch11" if record["channel"] == "ch06" else "ch06"
    paired_path = path.parent.parent / other_channel / path.name
    if paired_path.is_file():
        with st.expander(f"Compare the same segment from {other_channel}"):
            pair_audio, pair_rate = load_audio(str(paired_path), paired_path.stat().st_mtime_ns)
            st.write(f"{record['environment']} · {other_channel} · {path.stem}")
            st.audio(paired_path.read_bytes(), format="audio/wav")
            pair_stats = metrics(pair_audio)
            st.caption(
                f"{pair_rate} Hz · {len(pair_audio) / pair_rate:.2f} s · "
                f"RMS {pair_stats['rms_dbfs']:.1f} dBFS · "
                f"peak {pair_stats['peak_dbfs']:.1f} dBFS"
            )

    st.pyplot(plot_audio(audio, sample_rate), clear_figure=True, use_container_width=True)
    st.caption(f"Source file: `{record['relative_path']}`. DC offset: {stats['dc_offset']:.6f}.")

    st.markdown("### Record listening judgement")
    rating_key = f"rating_{record['relative_path']}"
    notes_key = f"notes_{record['relative_path']}"
    rating = st.selectbox("Listening assessment", JUDGEMENTS, key=rating_key)
    notes = st.text_area(
        "Notes (optional)",
        key=notes_key,
        placeholder="For example: steady low-frequency rumble; intermittent voices; click at the start...",
        height=90,
    )
    if st.button("Save judgement", type="primary"):
        row = {
            "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
            "relative_path": record["relative_path"],
            "environment": record["environment"],
            "channel": record["channel"],
            "segment": record["segment"],
            "sample_rate": sample_rate,
            "duration_seconds": f"{duration:.4f}",
            "rms_dbfs": f"{stats['rms_dbfs']:.4f}",
            "peak_dbfs": f"{stats['peak_dbfs']:.4f}",
            "clipped_fraction": f"{stats['clipped_fraction']:.8f}",
            "judgement": rating,
            "notes": notes,
            "random_seed": st.session_state.get("day06_sample_seed", ""),
            "sampling_mode": st.session_state.get("day06_sample_mode", ""),
        }
        append_audit_row(row)
        st.success(f"Saved listening judgement to {AUDIT_PATH.relative_to(PROJECT_ROOT)}")

st.divider()
st.subheader("Listening-audit record")
if AUDIT_PATH.exists():
    audit_bytes = AUDIT_PATH.read_bytes()
    with AUDIT_PATH.open("r", newline="", encoding="utf-8") as handle:
        audit_rows = list(csv.DictReader(handle))
    st.write(f"Saved judgements: **{len(audit_rows)}** (latest judgement retained per source segment).")
    st.download_button(
        "Download listening audit CSV",
        data=audit_bytes,
        file_name="day06_noise_listening_audit.csv",
        mime="text/csv",
    )
else:
    st.caption("No listening judgements have been saved yet.")

st.caption("AURA Day 06 · Source-audio review only · No mixtures generated or source recordings modified.")
