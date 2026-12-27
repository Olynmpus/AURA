# AURA Day 06 — Noise-source acquisition and inspection pilot

This is the first infrastructure step for AURA's noise-diverse binaural evaluation. It does **not** modify the Day 01 dataset, the existing mixer, trained models or checkpoints.

The patch provides:

- channel-preserving loading for mono, stereo and multichannel audio;
- explicit, rather than silent, mono downmixing;
- per-channel resampling that preserves channel order;
- reproducible segment extraction with source offset recorded by the caller;
- local audio inventory and CSV manifest generation;
- a small downloader for selected DEMAND environments and one SADIE II HRIR SOFA archive;
- tests for channel preservation, resampling, segment selection and source inventory.

## Why this is separate from Day 01

Day 01 is a controlled baseline with synthetic band-limited noise and a fixed relationship between speech and noise azimuth. Keep those files and results unchanged. Day 06 introduces external recordings and a different acquisition manifest so provenance and channel semantics are explicit.

## Initial repositories

| Repository | Use in AURA | Important limitation |
|---|---|---|
| [DEMAND](https://zenodo.org/records/1227121) | Real environmental recordings from a 16-microphone array | Released as 16 separate mono WAV channels per environment; this is not a binaural recording. Verify channel order and geometry from the dataset documentation before array processing. |
| [WHAM!](https://wham.whisper.ai/) | Real urban ambience recorded with binaural microphones; stereo 16 kHz WAV | Full archive is approximately 17 GB compressed / 35 GB extracted and is CC BY-NC 4.0. Do not download automatically in this pilot. |
| [MUSAN](https://www.openslr.org/17/) | Noise and speech subsets for noise and competing-speech conditions | Full archive is approximately 10.3 GiB. Defer bulk download; selectively inspect its file structure and usage requirements first. CC BY 4.0. |
| [SADIE II](https://www.york.ac.uk/sadie-project/database.html) | Measured HRIR/HRTF and BRIR data for controlled binaural rendering | Download one HRIR SOFA subject first. This patch does not yet decode SOFA or implement HRIR convolution. |
| [FSD50K](https://zenodo.org/records/4060432) | Transient and event-based sounds | Each recording's licence must be checked individually before use. |

### Licence handling

The DEMAND Zenodo record has inconsistent licence signals: its descriptive text states CC BY-SA 3.0, while the record's rights metadata has also been displayed as CC BY 4.0. The supplied register marks this as unresolved and applies the more restrictive CC BY-SA 3.0 interpretation until the record maintainers or documentation clarify it. Do not redistribute DEMAND-derived material until resolved.

WHAM is non-commercial (CC BY-NC 4.0). It may be suitable for non-commercial research evaluation, but it must be kept out of commercial deliverables unless separate permission is obtained. MUSAN is CC BY 4.0. SADIE II's University of York database page identifies Apache 2.0 and requests citation. FSD50K has clip-level licence variation.

The licence register is `data/manifests/source_licences.csv`. Treat licence conditions as part of the experimental provenance, not as an informal note.

## Installation into the AURA project

Extract the ZIP at the AURA project root. From WSL, with the project virtual environment activated, Python's built-in ZIP utility avoids the need to install `unzip`:

```bash
cd /mnt/c/Documentum/AURA
source .venv/bin/activate
python -m zipfile -e /path/to/AURA_Day06_Acquisition_Pilot.zip .
```

This adds `src/audio/noise/`, `scripts/day06/`, two tests, the Day 06 configuration and the manifest templates. It does not overwrite existing AURA files; review any path collision before extraction if you have already created these paths.

Dependencies used by the loader and inventory are already part of a typical AURA environment: `numpy`, `scipy`, `soundfile`. The downloader uses Python's standard library and `curl` when available for resumable downloads.

## Step 1 — list available pilot downloads

Run from the AURA root:

```bash
python scripts/day06/download_pilot_sources.py --list
```

This queries the current Zenodo record metadata and prints actual archive names and sizes. It does not download anything.

## Step 2 — acquire a small DEMAND pilot

The downloader prefers 16 kHz archives. Its default environment list is `DKITCHEN`, `DWASHING`, `DLIVING`, and `NFIELD`.

```bash
python scripts/day06/download_pilot_sources.py --download-demand
```

To request a specific set:

```bash
python scripts/day06/download_pilot_sources.py --download-demand DKITCHEN DWASHING DLIVING NFIELD
```

If an environment only has a 48 kHz archive, it is skipped by default. Use `--allow-48k` only after reviewing the file sizes shown by `--list`:

```bash
python scripts/day06/download_pilot_sources.py \
  --download-demand PCAFETER STRAFFIC NRIVER TBUS --allow-48k
```

Downloaded ZIPs are checksum-verified against Zenodo metadata, then extracted under:

```text
data/external/DEMAND/
  archives/      # original downloaded ZIPs retained by default
  raw/<ENV>/     # extracted WAV files
```

Use `--delete-archives` only if you deliberately want to remove the original downloaded ZIP after successful extraction. Keeping the archive is recommended for provenance.

## Step 3 — acquire one measured HRIR set

Download the D1 subject's HRIR SOFA archive only (not the full 3.1 GB SADIE II database):

```bash
python scripts/day06/download_pilot_sources.py --download-sadie-d1-hrir
```

The archive is downloaded and extracted to `data/external/SADIE_II/`. The code does not yet assume a specific SOFA variable layout; first inspect the extracted files and their embedded metadata.

## Step 4 — create a source inventory

After acquiring DEMAND:

```bash
python scripts/day06/inspect_noise_sources.py \
  --root data/external/DEMAND/raw \
  --dataset DEMAND \
  --licence-id CC-BY-SA-3.0-PROVISIONAL \
  --source-url https://zenodo.org/records/1227121 \
  --attribution "Thiemann, Ito and Vincent; DEMAND" \
  --output data/manifests/day06_demand_sources.csv
```

For WHAM, after a separately approved acquisition and extraction:

```bash
python scripts/day06/inspect_noise_sources.py \
  --root data/external/WHAM \
  --dataset WHAM \
  --licence-id CC-BY-NC-4.0 \
  --source-url https://wham.whisper.ai/ \
  --attribution "Wichern et al. (2019); WHAM!" \
  --output data/manifests/day06_wham_sources.csv
```

Add `--sha256` to calculate SHA-256 hashes. This reads every file completely and can take time on large corpora, so it is optional during the first scan.

## Channel semantics — do not conflate them

The loader always returns channel-first arrays `(channels, samples)`.

```python
from src.audio.noise.audio_io import load_audio, extract_segment

# Preserve every source channel. For WHAM stereo this keeps left/right intact.
loaded = load_audio("path/to/noise.wav", target_sample_rate=16000)
print(loaded.audio.shape, loaded.sample_rate, loaded.channel_policy)

# Select one DEMAND array microphone explicitly; do not call this binaural.
mono_mic = load_audio(
    "path/to/DEMAND/microphone.wav",
    target_sample_rate=16000,
    channel_policy="select",
    channel_index=0,
)

segment, offset_seconds, padded = extract_segment(
    loaded.audio,
    loaded.sample_rate,
    4.0,
    seed=123,
)
```

- WHAM two-channel files are recorded binaural stereo and must remain two-channel.
- DEMAND supplies separate mono WAV files for the individual microphones in its 16-channel array. The manifest records them as individual array channels and assigns a provisional grouping ID. Confirm the channel names/order and physical geometry using `DEMAND.pdf` before array-specific processing.
- An arbitrary two-channel file is labelled `stereo_semantics_unverified`; stereo alone does not prove it is binaural.
- `mono_average` is available only as an explicit choice. Do not use it for WHAM or multichannel array recordings.

## Initial experimental design

`config/experiments/day06_noise_pilot.json` contains a proposed pilot configuration:

- SNR: −6, 0, +6 dB.
- Five controlled relative spatial relationships for mono sources rendered using measured HRIRs (future stage).
- A separate recorded-binaural-ambience arm in which the original stereo field is retained and no single noise azimuth is invented.
- Grouped data splits by speech utterance and noise recording.

The configuration is a design document, not yet a complete stimulus generator. The next implementation stage, after the acquired files have been inspected, is the SOFA reader/HRIR rendering and a new Day 06 scene generator. Do not use the current simplified `render_binaural()` as a substitute for measured HRIR rendering while labelling outputs as measured-HRIR stimuli.

## Tests

From the AURA root:

```bash
python -m pytest tests/test_noise_audio_io.py tests/test_noise_manifest.py -q
```

The standalone patch was tested with 10 passing tests. Run the full AURA test suite after installing it to ensure integration with the current repository.

## Acquisition and citation references

- WHAM!: https://wham.whisper.ai/ — Wichern et al., “WHAM!: Extending Speech Separation to Noisy Environments”, Interspeech 2019.
- DEMAND: https://zenodo.org/records/1227121 — Thiemann, Ito and Vincent, 2013.
- MUSAN: https://www.openslr.org/17/ — Snyder, Chen and Povey, 2015.
- SADIE II: https://zenodo.org/records/12092466 and https://www.york.ac.uk/sadie-project/database.html — cite the SADIE II paper DOI 10.3390/app8112029.
- FSD50K: https://zenodo.org/records/4060432 — Freesound Dataset 50K; check each recording's licence.
