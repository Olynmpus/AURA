# AURA matched latent-state extraction (baseline_v1 vs baseline_v2)

This patch adds a read-only extraction/analysis utility. It does not train a
model, modify checkpoints, run speech metrics, or optimise denoising.

## Files

- `src/analysis/latent_state_extraction.py`
- `tests/test_latent_state_extraction.py`

The script runs the frozen V1 and V2 checkpoints on the **same 55 mixture
scenes**, using each checkpoint's own saved normaliser and the same B streaming
STFT configuration. It saves frame-level latent sequences, V2 mask sequences,
scene metadata, temporal summaries, within-utterance condition comparisons,
and cross-model linear CKA.

## Install

Extract this archive at the AURA project root. It creates `src/analysis/` if
that directory is not already present. No existing files are overwritten.

## Test

```bash
python -m pytest tests/test_latent_state_extraction.py -q
```

## Run

```bash
python -m src.analysis.latent_state_extraction \
  --project-root . \
  --output-dir outputs/day05/latent_analysis_B
```

## Outputs

- `latent_states_v1.npz`: scene-keyed `(frames, 64)` V1 latent sequences.
- `latent_states_v2.npz`: scene-keyed `(frames, 64)` V2 latent sequences.
- `mask_states_v2.npz`: scene-keyed `(frames, 129)` V2 masks.
- `scene_manifest.csv`: source conditions and train/validation split.
- `scene_latent_summary.csv`: norm, variation, temporal change and V2 mask summaries.
- `within_utterance_condition_comparisons.csv`: aligned trajectory comparisons between scenes made from the same source utterance.
- `frame_index.csv`: scene/frame index and STFT frame-centre time for NPZ arrays.
- `cross_model_cka.json`: descriptive V1/V2 linear CKA, across all scenes and validation scenes.
- `extraction_summary.json`: checkpoint/configuration provenance and limitations.

## Interpretation cautions

1. V1 and V2 have different learned coordinate bases. Do not compare latent
   dimensions one-to-one; use representation geometry such as CKA.
2. V2 fusion `[mean(left,right), abs(left-right), left*right]` is invariant
   to exchanging the two **encoded ear vectors**, so it has no explicit signed
   ear-order term. Since normalisation statistics are feature-specific, swapping
   raw waveform channels before normalisation is not necessarily an exact
   invariance. Interpret this as a structural constraint on the fusion stage,
   not proof that the full raw-audio pipeline is ear-swap invariant.
3. Scenes reuse utterances; pairwise scene comparisons within an utterance are
   repeated-measures/descriptive, not independent samples.
4. Frame-level observations are temporally correlated. CKA is descriptive and
   not an inferential test.
5. The primary purpose is to characterise latent-state responses to SNR,
   azimuth and processing architecture—not to rank denoising quality.
