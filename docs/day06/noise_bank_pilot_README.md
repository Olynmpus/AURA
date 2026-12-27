# AURA Day 06 — DEMAND noise-bank pilot

This patch adds a reproducible, small DEMAND source bank for Day 06. It does
not modify Day 01, train models, render HRIRs, mix speech/noise, or apply SNR
scaling.

## What it does

- Uses the 11 acquired DEMAND environments.
- Selects DEMAND channels 6 and 11 as separate mono reference candidates.
- Records all 16 microphone positions from the supplied `arraypos.m` mapping.
- Creates five four-second excerpts per selected environment/channel, evenly
  spaced within a ten-second edge margin.
- Preserves the original waveform level and source subtype.
- Writes source, segment and microphone-geometry manifests.
- Includes a source licence register for acquired and prospective repositories.
- Stores only the selected short excerpts in the generated noise bank; original
  five-minute channel recordings remain untouched.

Default output:

```text
data/processed/day06/noise_bank/
├── audio/<environment>/<channel>/<segment>.wav
├── manifests/
│   ├── microphone_geometry.csv
│   ├── noise_sources.csv
│   └── noise_segments.csv
└── build_summary.json
```

## Install

Extract this ZIP directly at the AURA project root, preserving the `src/`,
`scripts/`, `tests/`, `config/` and `docs/` paths. The archive contains no
root-level README or `.gitignore`, so it will not replace those project files.

## Run tests

```bash
python -m pytest tests/test_demand_noise_bank.py -q
```

## Build the default pilot bank

```bash
python scripts/day06/build_noise_bank.py
```

Expected default size: 11 environments × 2 channels × 5 excerpts = 110
four-second WAV files, plus three CSV manifests and a JSON build summary.

To build only a subset:

```bash
python scripts/day06/build_noise_bank.py \
  --environments PRESTO PCAFETER OMEETING \
  --channels 6 11
```

To deliberately replace a previously generated bank, pass `--overwrite`.
The tool refuses to replace a non-empty bank by default.

## Scientific and signal-handling cautions

1. DEMAND channels are individual mono microphones in a planar microphone
   array, not binaural ears.
2. Channel 6 and channel 11 are geometrical centre-near candidates based on
   `arraypos.m`; they are not calibrated reference microphones.
3. DEMAND documentation reports that microphone gains are not calibrated
   relative to one another. This patch preserves original levels and does not
   independently normalise channels.
4. Each selected channel is kept separately. Do not average channels 6 and 11
   or treat them as a left/right pair.
5. Each mono environmental recording rendered through one SADIE HRIR pair will
   represent the complete recording as one virtual source direction. It does
   not reconstruct the original directions of individual sources in the
   environment.
6. Excerpts are selected deterministically at evenly spaced times. They are a
   listening/engineering pilot, not a complete statistical sample of each
   five-minute recording.
7. No target SNR is applied here. The later stimulus generator must spatially
   render speech and noise first, then apply one common gain to both noise ears
   and record achieved overall and per-ear SNR.

## Locked Day 06 conditions

`config/day06/source_licences.csv` records current and prospective source licence notes.

`config/day06/noise_conditions.json` records the current design: nine SNR
levels (+18, +12, +6, +3, 0, -3, -6, -8, -14 dB), five speech azimuths, five
noise azimuths, 25 ordered spatial combinations, and D1/H10 HRIR profiles.
