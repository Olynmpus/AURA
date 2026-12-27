# AURA Day 06 — Noise Library, Pilot QA and Full Design Handover

**Status date:** 27 December 2026  
**Purpose:** close out the current Day 06 preparation with reproducible files and explicit gates before full-scale generation and frozen-model evaluation.

## 1. Current material already generated in the AURA repository

### Combined noise library

Location: `data/processed/day06/combined_noise_library_v1/`

- 147 four-second audio clips, 16 kHz.
- DEMAND: 110 mono clips, from 11 environments and two selected microphone channels (`ch06`, `ch11`), with five four-second segments per environment/channel combination.
- WHAM: 37 selected development recordings, one per selected `file-id`, cropped to four seconds; native L/R stereo preserved.
- Manifest: `combined_noise_manifest.csv`.
- Summary: `library_summary.json`.
- User-run validation: 147 manifest rows, 147 WAV files, channel counts 110 mono / 37 stereo, 16 kHz, 64,000 frames, finite/non-silent samples; no problems found.
- Original source recordings were not modified.

This is one indexed and labelled library, not an acoustically interchangeable pool. DEMAND and WHAM remain separate experimental arms.

### Pilot v1

Location: `outputs/day06/pilot_mixtures_v1/`

- 450 mixtures: 375 DEMAND and 75 WHAM.
- Calibrated on average four-second/full-clip SNR.
- The active-speech SNR was approximately 1.5 dB higher because the four-second speech reference includes trailing silence.
- Retain as a historical pilot; do not overwrite.

### Pilot v2

Location: `outputs/day06/pilot_mixtures_v2/`

- 450 mixtures: 375 DEMAND and 75 WHAM.
- One clean LibriSpeech utterance: `1272-135031-0011`, speaker `1272`, 16 kHz mono, 3.18 seconds; right-padded with 0.82 seconds of silence (not stretched or looped).
- Speech azimuths: −60°, −30°, 0°, +30°, +60°.
- DEMAND noise azimuths: −60°, −30°, 0°, +30°, +60°.
- WHAM: native stereo preserved; no assigned noise azimuth and no HRIR rendering of noise.
- Active-speech target SNRs: −6, 0, +6 dB.
- Primary SNR definition: average binaural power ratio over an operational active mask formed from 20 ms frames at or above −40 dB relative to the peak frame RMS of the original clean mono utterance.
- A single common gain is applied to both noise ears. Per-ear SNR differences are preserved and reported; they are not calibration errors to be independently corrected.
- User-run checks: 450 rows; active binaural SNR exactly matched target at displayed precision; 0 mixtures exceeded unity peak; all WAVs readable, stereo, finite, 16 kHz and four seconds.
- The active mask covers 43,200/64,000 samples (67.5%). This is an operational pilot measure, not a standards-certified VAD.

Independent file-based verification completed successfully: 450/450 mixtures passed. Maximum absolute active-SNR error was 6.25e-08 dB and maximum reconstruction residual was 2.89e-08. The user completed listening QA and reported no audible issues in the reviewed conditions.

## 2. Experimental roles and signal handling

### DEMAND arm

- Source clips are mono.
- Apply the validated SADIE II D1 measured HRIR to mono noise at each selected noise azimuth.
- Apply SADIE II D1 to the clean speech at each speech azimuth.
- Apply one common scalar noise gain across left/right channels to achieve the specified active-speech binaural SNR.
- Do not describe the two selected DEMAND microphone channels as a left/right binaural pair. Their geometry is not a conventional binaural receiver pair.

### WHAM arm

- Preserve original stereo channels and their order.
- Render speech independently using SADIE D1 at the requested speech azimuth.
- Do not assign WHAM a single noise azimuth and do not HRIR-render or mono-average its noise.
- Apply one common scalar gain to both WHAM channels; preserve the recorded interaural relationship.

### Interpretation

The two arms test different noise modalities: controlled virtual spatialisation of mono environmental recordings versus recorded binaural ambience. Dataset identity and modality must remain explicit in all analysis. Do not pool them as if they were equivalent acoustic realisations.

## 3. Package contents

- `scripts/day06/verify_day06_pilot_v2.py` — independent verification of saved pilot WAV references, actual mixtures, active-mask sample count, active/full SNR, per-ear SNR, reconstructed peak and mixture residual.
- `apps/day06_pilot_listening_audit.py` — Streamlit listening tool for the 450 pilot conditions. Supports filtering, random selection, stereo playback, individual-ear mixture playback and structured ratings saved to CSV. Playback-only gain is shared across speech/noise/mixture and across ears so relative levels are preserved.
- `scripts/day06/prepare_day06_full_design.py` — validates the 147 source clips and SADIE measured directions, then writes a full condition manifest for one speech utterance. It does not create audio.

## 4. Recommended run order

Run these from the AURA repository root, with `.venv` activated.

### A. Independent verification

```bash
python scripts/day06/verify_day06_pilot_v2.py
```

Expected output directory:

`outputs/day06/pilot_mixtures_v2/qa_independent/`

Expected files:

- `independent_verification.csv`
- `independent_verification_summary.json`

All 450 rows should pass. Any failure must be investigated before relying on the pilot.

### B. Listening QA

```bash
python -m streamlit run apps/day06_pilot_listening_audit.py --server.port 8504
```

Open `http://localhost:8504` in a Windows browser. Leave the WSL terminal running. If the port is occupied, choose another port and update the URL.

Ratings are stored at:

`outputs/day06/pilot_mixtures_v2/qa_listening/listening_ratings.csv`

Suggested minimum listening coverage:

- Both datasets.
- All three active-SNR targets (−6, 0, +6 dB).
- Speech directions −60°, 0°, +60°.
- DEMAND: co-located, separated and opposing speech/noise directions; include all five selected DEMAND samples.
- WHAM: include all five selected WHAM samples at each SNR; inspect at least three speech directions.

Listen for speech distortion, coloration, abrupt boundaries, clicks, pumping, noise naturalness and spatial plausibility. Listening ratings are subjective QA observations, not objective performance metrics.

### C. Prepare the full condition design (manifest only)

Only after independent QA and listening review:

```bash
python scripts/day06/prepare_day06_full_design.py
```

Output:

`outputs/day06/full_design_v1/full_condition_manifest.csv`

The design uses the full noise library, one specified clean utterance, five speech azimuths and nine SNR values: +18, +12, +6, +3, 0, −3, −6, −8, −14 dB.

Expected per-utterance condition count:

- DEMAND: 110 × 5 speech azimuths × 5 noise azimuths × 9 SNRs = 24,750.
- WHAM: 37 × 5 speech azimuths × 9 SNRs = 1,665.
- Total: 26,415 conditions per speech utterance.

The script creates a condition manifest only; no mixture WAVs are generated at this stage.

## 5. Storage and scope caution

A four-second stereo 16 kHz FLOAT WAV contains 64,000 × 2 × 4 bytes of sample data, plus its WAV header. Approximately 26,415 mixture WAVs for one speech utterance therefore require about 13.5 GB for mixture audio alone. This excludes rendered reference speech, noise references, manifests and filesystem overhead.

The Day 01 baseline contains multiple speech utterances. Extending the same complete noise/SNR/spatial grid across 25 utterances would multiply the design by 25 and require roughly 338 GB for mixture WAVs alone. Do not generate that full volume without checking available storage and deciding whether all combinations need to be materialised or can be generated in controlled batches/on demand.

The 110 DEMAND clips are not 110 independent environmental recordings: multiple segments come from the same environment/channel recording. If a later training/test split is introduced, group DEMAND segments by original recording (environment + source channel), not by segment filename. Likewise retain WHAM `file-id` and source recording identity. WHAM's held-out test split must remain untouched during development and tuning.

## 6. What is not yet completed

- Independent v2 verification: complete, 450/450 passed.
- Pilot listening QA: complete; no issues reported in the reviewed conditions.
- Full condition manifest: generated and validated (26,415 conditions for one utterance).
- Full-scale mixture WAV generation: intentionally deferred pending storage and batching decisions.
- V1/V2 model checkpoints remain frozen and have not been trained or modified.

## 7. Completion criteria for this stage

This preparation stage is complete when:

1. Independent verification passes all 450 v2 mixtures.
2. Listening review finds no systematic defects requiring changes to source handling or rendering.
3. The full 26,415-condition manifest is generated and its counts/uniqueness are checked.
4. The storage plan and speech-utterance scope are fixed before materialising full audio.
5. Dataset identity, source recording IDs, source hashes, HRIR profile, spatial condition and SNR definition remain in the manifests.

Do not interpret a successful build or exact generator-reported SNR as proof of perceptual quality or model performance. Those require the independent and listening QA gates above.
