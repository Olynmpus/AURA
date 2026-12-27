"""AURA Day 06 — WHAM natural-binaural stereo listening audit.

The source WAVs are read-only. Only the audit CSV is written. Any playback gain
is applied in memory with one common scalar to both channels; source files are
never modified.
"""
from __future__ import annotations

import csv
import io
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
from scipy.signal import spectrogram

st.set_page_config(page_title="AURA Day 06 — WHAM stereo audit", layout="wide")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUDIO_ROOT = PROJECT_ROOT / "data/external/WHAM/raw/selected_dev"
METADATA_ROOT = PROJECT_ROOT / "data/external/WHAM/metadata"
SELECTION_MANIFEST = METADATA_ROOT / "dev_listening_manifest.csv"
EXTRACTION_MANIFEST = METADATA_ROOT / "dev_extraction_manifest.csv"
AUDIT_PATH = PROJECT_ROOT / "outputs/day06/wham_audit/wham_stereo_listening_audit.csv"

AUDIT_FIELDS = [
    "reviewed_at_utc", "reviewer", "relative_path", "wham_file_id", "source_file",
    "sample_rate_hz", "channels", "duration_seconds",
    "left_rms_dbfs", "right_rms_dbfs", "left_peak_dbfs", "right_peak_dbfs",
    "left_clipped_fraction", "right_clipped_fraction", "interchannel_correlation",
    "interchannel_level_difference_db", "location", "day", "noise_band_category_code",
    "reverberation", "left_to_right_mic_spacing_m", "overall_suitability",
    "foreground_speech", "audible_content", "binaural_impression", "channel_balance",
    "audio_quality_issues", "overall_quality_rating", "notes", "random_seed",
]

SUITABILITY_OPTIONS = [
    "Suitable candidate", "Potentially suitable — review further", "Not suitable", "Uncertain",
]
SPEECH_OPTIONS = [
    "None audible", "Faint / unintelligible speech", "Occasional intelligible speech",
    "Sustained intelligible speech", "Uncertain",
]
CONTENT_OPTIONS = [
    "Environmental ambience", "Competing talkers", "Music", "Impulsive events",
    "Mechanical / tonal sound", "Wind / handling noise", "Other / unclear",
]
BINAURAL_OPTIONS = [
    "Clear spatial impression", "Some interaural difference, but diffuse",
    "Mostly centred / little spatial impression", "Difficult to judge", "Not assessed",
]
BALANCE_OPTIONS = [
    "Balanced", "Noticeably left-heavy", "Noticeably right-heavy", "Unstable / changing", "Not sure",
]
QUALITY_OPTIONS = [
    "Clean", "Very quiet", "Clicks / pops", "Handling / wind noise", "Clipping / distortion",
    "Dropouts / interruptions", "Strong hum / tonal artefact", "Other issue",
]


def read_manifest(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def first_value(row: dict[str, str], *names: str) -> str:
    """Return first non-empty value from known manifest column variants."""
    for name in names:
        value = row.get(name, "")
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def load_metadata() -> dict[str, dict[str, str]]:
    """Join selection/extraction manifests by file-id, then source filename."""
    selected = read_manifest(SELECTION_MANIFEST)
    extracted = read_manifest(EXTRACTION_MANIFEST)
    by_id: dict[str, dict[str, str]] = {}
    by_name: dict[str, dict[str, str]] = {}
    for row in selected + extracted:
        file_id = first_value(row, "file-id", "file_id", "wham_file_id")
        source_file = first_value(row, "file", "source_file", "filename", "source_filename")
        if file_id:
            by_id.setdefault(file_id, {}).update({k: v for k, v in row.items() if v not in (None, "")})
        if source_file:
            by_name[Path(source_file).name] = row
    return {"by_id": by_id, "by_name": by_name}  # type: ignore[return-value]


def inventory_audio() -> list[dict[str, Any]]:
    if not AUDIO_ROOT.is_dir():
        return []
    metadata = load_metadata()
    records: list[dict[str, Any]] = []
    for path in sorted(AUDIO_ROOT.rglob("*.wav")):
        file_id = path.parent.name
        meta = dict(metadata["by_id"].get(file_id, {}))
        if not meta:
            meta = dict(metadata["by_name"].get(path.name, {}))
        source_file = first_value(meta, "file", "source_file", "filename", "source_filename")
        location = first_value(meta, "location") or "Unknown"
        reverberation = first_value(meta, "reverberation") or "Unknown"
        noise_band = first_value(meta, "noise-band", "noise_band") or "Unknown"
        spacing = first_value(meta, "l-to-r-width", "l_to_r_width") or "Unknown"
        day = first_value(meta, "day") or "Unknown"
        records.append({
            "path": path,
            "relative_path": path.relative_to(PROJECT_ROOT).as_posix(),
            "file_id": file_id,
            "source_file": source_file or path.name,
            "location": location,
            "reverberation": reverberation,
            "noise_band": noise_band,
            "spacing": spacing,
            "day": day,
            "label": f"{file_id} · {location} · {path.name}",
        })
    return records


@st.cache_data(show_spinner=False)
def load_stereo_audio(path_string: str, modified_ns: int) -> tuple[np.ndarray, int]:
    del modified_ns  # invalidate cache if the WAV changes
    audio, sample_rate = sf.read(path_string, dtype="float32", always_2d=True)
    if audio.ndim != 2 or audio.shape[1] != 2:
        raise ValueError(f"Expected stereo (samples, 2), received shape {audio.shape}")
    if audio.shape[0] == 0 or not np.all(np.isfinite(audio)):
        raise ValueError("Audio is empty or contains non-finite samples")
    return audio, int(sample_rate)


def channel_metrics(audio: np.ndarray) -> dict[str, float]:
    x = np.asarray(audio, dtype=np.float64)
    rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return {
        "rms_dbfs": 20.0 * np.log10(max(rms, 1e-12)),
        "peak_dbfs": 20.0 * np.log10(max(peak, 1e-12)),
        "clipped_fraction": float(np.mean(np.abs(x) >= 0.999)) if x.size else 0.0,
    }


def stereo_metrics(audio: np.ndarray) -> dict[str, float]:
    left, right = audio[:, 0], audio[:, 1]
    lm, rm = channel_metrics(left), channel_metrics(right)
    if np.std(left) > 0 and np.std(right) > 0:
        correlation = float(np.corrcoef(left, right)[0, 1])
    else:
        correlation = float("nan")
    return {
        "left_rms_dbfs": lm["rms_dbfs"],
        "right_rms_dbfs": rm["rms_dbfs"],
        "left_peak_dbfs": lm["peak_dbfs"],
        "right_peak_dbfs": rm["peak_dbfs"],
        "left_clipped_fraction": lm["clipped_fraction"],
        "right_clipped_fraction": rm["clipped_fraction"],
        "interchannel_correlation": correlation,
        "interchannel_level_difference_db": lm["rms_dbfs"] - rm["rms_dbfs"],
    }


def wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.asarray(audio, dtype=np.float32), sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def apply_shared_playback_gain(audio: np.ndarray, gain_db: float) -> tuple[np.ndarray, float]:
    """Apply one scalar to both ears, with a shared peak guard for audition only."""
    requested = float(10.0 ** (gain_db / 20.0))
    peak = float(np.max(np.abs(audio)))
    safe = requested
    if peak > 0 and peak * requested > 0.98:
        safe = 0.98 / peak
    return np.asarray(audio * safe, dtype=np.float32), 20.0 * np.log10(max(safe, 1e-12))


def draw_review_set(records: list[dict[str, Any]], count: int, seed: int, spread_locations: bool) -> list[str]:
    rng = random.Random(seed)
    if not spread_locations:
        chosen = rng.sample(records, min(count, len(records)))
        return [r["relative_path"] for r in chosen]
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(record["location"], []).append(record)
    for group in groups.values():
        rng.shuffle(group)
    locations = sorted(groups)
    rng.shuffle(locations)
    selected: list[str] = []
    target = min(count, len(records))
    while len(selected) < target:
        progress = False
        for location in locations:
            if groups[location] and len(selected) < target:
                selected.append(groups[location].pop()["relative_path"])
                progress = True
        if not progress:
            break
    return selected


def load_existing_audit() -> dict[str, dict[str, str]]:
    if not AUDIT_PATH.is_file():
        return {}
    try:
        with AUDIT_PATH.open("r", newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        return {row.get("relative_path", ""): row for row in rows if row.get("relative_path")}
    except (OSError, csv.Error):
        return {}


def save_audit_row(row: dict[str, Any]) -> None:
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing_audit()
    existing[row["relative_path"]] = {field: str(row.get(field, "")) for field in AUDIT_FIELDS}
    temp_path = AUDIT_PATH.with_suffix(".tmp")
    with temp_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_FIELDS)
        writer.writeheader()
        for item in existing.values():
            writer.writerow(item)
    temp_path.replace(AUDIT_PATH)


def plot_stereo(audio: np.ndarray, sample_rate: int) -> plt.Figure:
    duration = len(audio) / sample_rate
    times_wave = np.arange(len(audio)) / sample_rate
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)
    for channel_index, channel_name in enumerate(("Left channel", "Right channel")):
        signal = audio[:, channel_index]
        ax_wave = axes[0, channel_index]
        ax_wave.plot(times_wave, signal, linewidth=0.45)
        ax_wave.set_xlim(0, duration)
        ax_wave.set_ylim(-1.05, 1.05)
        ax_wave.set_title(f"{channel_name} — waveform")
        ax_wave.set_xlabel("Time (s)")
        ax_wave.set_ylabel("Amplitude")
        ax_wave.grid(True, alpha=0.2)

        nperseg = min(1024, max(128, len(signal)))
        noverlap = min(nperseg - 1, int(nperseg * 0.75))
        frequencies, times, power = spectrogram(
            signal, fs=sample_rate, window="hann", nperseg=nperseg,
            noverlap=noverlap, detrend=False, scaling="spectrum", mode="psd",
        )
        power_db = 10.0 * np.log10(np.maximum(power, 1e-12))
        ax_spec = axes[1, channel_index]
        mesh = ax_spec.pcolormesh(times, frequencies, power_db, shading="auto", cmap="magma")
        ax_spec.set_ylim(0, min(8000, sample_rate / 2))
        ax_spec.set_title(f"{channel_name} — power spectrogram (display only)")
        ax_spec.set_xlabel("Time (s)")
        ax_spec.set_ylabel("Frequency (Hz)")
        fig.colorbar(mesh, ax=ax_spec, label="dB")
    return fig


def saved_value(saved: dict[str, str], field: str, default: str) -> str:
    value = saved.get(field, "")
    return value if value else default


def option_index(options: list[str], saved: dict[str, str], field: str, default: str) -> int:
    value = saved_value(saved, field, default)
    return options.index(value) if value in options else options.index(default)


st.title("AURA — Day 06 WHAM stereo listening audit")
st.write(
    "Audit the selected WHAM development recordings as natural binaural stereo ambience. "
    "Listen to the stereo recording first, then inspect each ear separately and record a judgement."
)
st.info(
    "WHAM is treated as a recorded stereo/binaural source. Do not collapse it to mono or apply the SADIE HRIR renderer. "
    "Any playback gain below is applied in memory as one shared gain to both channels; source WAV files are never changed."
)

records = inventory_audio()
if not records:
    st.error(
        "No selected WHAM WAV files were found. Expected files under "
        f"`{AUDIO_ROOT.relative_to(PROJECT_ROOT)}/<file-id>/*.wav`. "
        "Check that the selective extraction completed and that the project folder is correct."
    )
    st.stop()

all_locations = sorted({r["location"] for r in records})
all_reverbs = sorted({r["reverberation"] for r in records})
all_noise_bands = sorted({r["noise_band"] for r in records})
all_spacings = sorted({r["spacing"] for r in records})

with st.sidebar:
    st.header("Review set")
    locations = st.multiselect("Locations", all_locations, default=all_locations)
    reverbs = st.multiselect("Reverberation categories", all_reverbs, default=all_reverbs)
    noise_bands = st.multiselect("Noise-band metadata codes", all_noise_bands, default=all_noise_bands)
    spacings = st.multiselect("L–R microphone spacing values", all_spacings, default=all_spacings)
    spread = st.checkbox("Spread sample across locations", value=True)
    default_count = len(records)
    count = st.number_input("Number of recordings", min_value=1, max_value=len(records), value=default_count, step=1)
    seed = st.number_input("Random seed", min_value=0, max_value=2_147_483_647, value=20261227, step=1)
    create_set = st.button("Create review set", type="primary", use_container_width=True)
    st.caption("Default is all extracted recordings, in a reproducible random order.")

filtered = [
    r for r in records
    if r["location"] in locations and r["reverberation"] in reverbs
    and r["noise_band"] in noise_bands and r["spacing"] in spacings
]
if create_set:
    st.session_state["wham_review_paths"] = draw_review_set(filtered, int(count), int(seed), spread)
    st.session_state["wham_review_seed"] = int(seed)
    st.session_state["wham_review_index"] = 0
    st.session_state.pop("wham_current_recording_index", None)

if "wham_review_paths" not in st.session_state:
    st.session_state["wham_review_paths"] = draw_review_set(records, len(records), 20261227, True)
    st.session_state["wham_review_seed"] = 20261227
    st.session_state["wham_review_index"] = 0

review_paths = st.session_state["wham_review_paths"]
lookup = {r["relative_path"]: r for r in records}
review_records = [lookup[p] for p in review_paths if p in lookup]

st.subheader("WHAM inventory")
inv1, inv2, inv3, inv4 = st.columns(4)
inv1.metric("Extracted stereo recordings", len(records))
inv2.metric("Locations represented", len(all_locations))
inv3.metric("Review set", len(review_records))
existing = load_existing_audit()
inv4.metric("Saved judgements", len(existing))
st.caption(
    "The `noise-band` values are metadata category codes, not frequency-band labels. "
    "`L–R microphone spacing` describes the recording microphone geometry, not the width of an individual sound source."
)

if not review_records:
    st.warning("No recordings match the selected filters. Adjust the sidebar filters and create a new review set.")
    st.stop()

index_options = list(range(len(review_records)))
current_index = min(int(st.session_state.get("wham_review_index", 0)), len(review_records) - 1)
selected_index = st.selectbox(
    "Recording to review",
    options=index_options,
    index=current_index,
    format_func=lambda i: f"{i + 1}/{len(review_records)} — {review_records[i]['label']}",
    key="wham_current_recording_index",
)
st.session_state["wham_review_index"] = selected_index
record = review_records[selected_index]
path: Path = record["path"]

try:
    audio, sample_rate = load_stereo_audio(str(path), path.stat().st_mtime_ns)
except Exception as exc:
    st.error(f"Could not read {path.name}: {exc}")
    st.stop()

if sample_rate != 16000:
    st.warning(f"Expected 16 kHz according to the extraction validation; this file reports {sample_rate} Hz.")
metrics = stereo_metrics(audio)
duration = len(audio) / sample_rate

st.markdown(f"### {record['file_id']} — {record['source_file']}")
meta_cols = st.columns(5)
meta_cols[0].metric("Sample rate", f"{sample_rate:,} Hz")
meta_cols[1].metric("Duration", f"{duration:.2f} s")
meta_cols[2].metric("Channels", str(audio.shape[1]))
meta_cols[3].metric("Location", record["location"])
meta_cols[4].metric("Reverberation", record["reverberation"])

with st.expander("WHAM recording metadata", expanded=False):
    m1, m2, m3, m4 = st.columns(4)
    m1.write(f"**File ID**\n\n{record['file_id']}")
    m2.write(f"**Noise-band category code**\n\n{record['noise_band']}")
    m3.write(f"**L–R microphone spacing**\n\n{record['spacing']}")
    m4.write(f"**Day**\n\n{record['day']}")
    st.caption("These are dataset metadata descriptors. The numeric noise-band code is not interpreted here as a frequency band.")

left, right = st.columns(2)
left.metric("Left RMS", f"{metrics['left_rms_dbfs']:.1f} dBFS")
right.metric("Right RMS", f"{metrics['right_rms_dbfs']:.1f} dBFS")
left, right, col3, col4 = st.columns(4)
left.metric("Left peak", f"{metrics['left_peak_dbfs']:.1f} dBFS")
right.metric("Right peak", f"{metrics['right_peak_dbfs']:.1f} dBFS")
col3.metric("L/R level difference", f"{metrics['interchannel_level_difference_db']:+.2f} dB")
correlation = metrics["interchannel_correlation"]
col4.metric("Interchannel correlation", f"{correlation:.3f}" if np.isfinite(correlation) else "n/a")

st.markdown("### Listening")
gain_db = st.slider(
    "Audition gain (shared across left and right channels)",
    min_value=-12.0, max_value=18.0, value=0.0, step=1.0,
    help="Playback only. A common gain is used for both channels. If necessary, a common peak guard prevents digital clipping. The source WAV is not modified.",
)
if gain_db == 0.0:
    stereo_playback = path.read_bytes()
    playback_left, playback_right = audio[:, 0], audio[:, 1]
    effective_gain_db = 0.0
else:
    adjusted, effective_gain_db = apply_shared_playback_gain(audio, gain_db)
    stereo_playback = wav_bytes(adjusted, sample_rate)
    playback_left, playback_right = adjusted[:, 0], adjusted[:, 1]
st.caption(f"Effective shared playback gain: {effective_gain_db:+.1f} dB. No channel-by-channel normalisation is applied.")

st.write("**Original stereo recording**")
st.audio(stereo_playback, format="audio/wav")
with st.expander("Listen to left and right channels separately"):
    ch_left, ch_right = st.columns(2)
    ch_left.write("**Left channel only**")
    ch_left.audio(wav_bytes(playback_left, sample_rate), format="audio/wav")
    ch_right.write("**Right channel only**")
    ch_right.audio(wav_bytes(playback_right, sample_rate), format="audio/wav")

st.pyplot(plot_stereo(audio, sample_rate), clear_figure=True, use_container_width=True)

st.markdown("### Record listening judgement")
saved = existing.get(record["relative_path"], {})
form_key = f"wham_audit_form_{record['file_id']}"
with st.form(form_key):
    reviewer = st.text_input("Reviewer initials / code (optional)", value=saved.get("reviewer", ""))
    suitability = st.selectbox(
        "Overall suitability as an evaluation recording", SUITABILITY_OPTIONS,
        index=option_index(SUITABILITY_OPTIONS, saved, "overall_suitability", "Uncertain"),
    )
    speech = st.selectbox(
        "Foreground / competing speech", SPEECH_OPTIONS,
        index=option_index(SPEECH_OPTIONS, saved, "foreground_speech", "Uncertain"),
    )
    content_default = [x for x in saved.get("audible_content", "").split("; ") if x in CONTENT_OPTIONS]
    content = st.multiselect("Other audible content", CONTENT_OPTIONS, default=content_default)
    binaural = st.selectbox(
        "Perceived binaural / spatial impression", BINAURAL_OPTIONS,
        index=option_index(BINAURAL_OPTIONS, saved, "binaural_impression", "Not assessed"),
    )
    balance = st.selectbox(
        "Perceived left–right balance", BALANCE_OPTIONS,
        index=option_index(BALANCE_OPTIONS, saved, "channel_balance", "Not sure"),
    )
    quality_default = [x for x in saved.get("audio_quality_issues", "").split("; ") if x in QUALITY_OPTIONS]
    issues = st.multiselect("Audio quality issues", QUALITY_OPTIONS, default=quality_default)
    rating_saved = saved.get("overall_quality_rating", "")
    rating_default = int(rating_saved) if rating_saved.isdigit() and 1 <= int(rating_saved) <= 5 else 3
    quality_rating = st.slider("Overall listening quality (1 = poor, 5 = excellent)", 1, 5, rating_default)
    notes = st.text_area("Notes", value=saved.get("notes", ""), height=110,
                         placeholder="Describe the audible scene, competing talkers, spatial impression, and any artefacts.")
    save_clicked = st.form_submit_button("Save judgement", type="primary", use_container_width=True)

if save_clicked:
    row = {
        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
        "reviewer": reviewer,
        "relative_path": record["relative_path"],
        "wham_file_id": record["file_id"],
        "source_file": record["source_file"],
        "sample_rate_hz": sample_rate,
        "channels": audio.shape[1],
        "duration_seconds": f"{duration:.5f}",
        "left_rms_dbfs": f"{metrics['left_rms_dbfs']:.5f}",
        "right_rms_dbfs": f"{metrics['right_rms_dbfs']:.5f}",
        "left_peak_dbfs": f"{metrics['left_peak_dbfs']:.5f}",
        "right_peak_dbfs": f"{metrics['right_peak_dbfs']:.5f}",
        "left_clipped_fraction": f"{metrics['left_clipped_fraction']:.8f}",
        "right_clipped_fraction": f"{metrics['right_clipped_fraction']:.8f}",
        "interchannel_correlation": f"{correlation:.6f}" if np.isfinite(correlation) else "",
        "interchannel_level_difference_db": f"{metrics['interchannel_level_difference_db']:.5f}",
        "location": record["location"],
        "day": record["day"],
        "noise_band_category_code": record["noise_band"],
        "reverberation": record["reverberation"],
        "left_to_right_mic_spacing_m": record["spacing"],
        "overall_suitability": suitability,
        "foreground_speech": speech,
        "audible_content": "; ".join(content),
        "binaural_impression": binaural,
        "channel_balance": balance,
        "audio_quality_issues": "; ".join(issues),
        "overall_quality_rating": quality_rating,
        "notes": notes,
        "random_seed": st.session_state.get("wham_review_seed", 20261227),
    }
    try:
        save_audit_row(row)
        st.success(f"Saved. Latest judgement is stored in `{AUDIT_PATH.relative_to(PROJECT_ROOT)}`.")
    except OSError as exc:
        st.error(f"Could not save the audit CSV: {exc}")

st.divider()
st.subheader("Audit progress")
latest = load_existing_audit()
reviewed_in_set = sum(1 for p in review_paths if p in latest)
p1, p2, p3 = st.columns(3)
p1.metric("Reviewed in current set", f"{reviewed_in_set}/{len(review_paths)}")
p2.metric("All saved recording judgements", len(latest))
p3.metric("Remaining in current set", max(0, len(review_paths) - reviewed_in_set))
if latest:
    rows = list(latest.values())
    st.dataframe(
        [{
            "file_id": row.get("wham_file_id", ""),
            "location": row.get("location", ""),
            "suitability": row.get("overall_suitability", ""),
            "speech": row.get("foreground_speech", ""),
            "spatial impression": row.get("binaural_impression", ""),
            "quality": row.get("overall_quality_rating", ""),
        } for row in rows],
        use_container_width=True,
        hide_index=True,
    )
    audit_bytes = AUDIT_PATH.read_bytes()
    st.download_button(
        "Download WHAM stereo listening audit CSV",
        data=audit_bytes,
        file_name="wham_stereo_listening_audit.csv",
        mime="text/csv",
    )
else:
    st.caption("No listening judgements have been saved yet.")

st.caption(
    "Method note: these are selected WHAM development recordings only. This listening audit is for source suitability "
    "and protocol development; it is not model evaluation. Keep the WHAM test split untouched for final evaluation."
)
