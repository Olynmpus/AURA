# AURA — Binaural Auditory Representation Research

AURA is a CPU-first research codebase for investigating how binaural auditory input and auditory processing shape learned latent representations over time.

The central research question is **how do changes in acoustic and spatial input alter the structure, dynamics and stability of a model's latent states?** The project uses controlled binaural scenes and alternative causal model architectures to examine what information is retained, transformed, weakened or lost in learned representations.

AURA is not primarily a denoiser-development project. Denoising and masking are experimental mechanisms used to probe representation changes. Speech quality, reconstruction and spatial measures are supporting diagnostics; they are not the primary optimisation target.

## Research objectives

AURA is being developed to:

1. Characterise the temporal evolution and stability of latent trajectories produced by binaural audio models.
2. Measure latent-state sensitivity to acoustic conditions, including signal-to-noise ratio (SNR), source azimuth and interaural differences.
3. Examine the structure, dimensionality, separability and geometry of the learned representations.
4. Compare how different model architectures encode binaural information and constrain the information available to downstream representations.
5. Identify which input changes produce meaningful latent changes, and which distinctions are weakened or lost by a model's architecture or processing.

The research distinguishes **a model responding to a spatial change** from **a model representing spatial information correctly**. A latent change alone is not evidence of accurate spatial encoding.

## Current research status

The current baseline contains:

- A synthetic binaural scene dataset with 55 four-second scenes.
- A causal streaming STFT front-end and matching overlap-add reconstruction.
- A paired mixture/clean-speech dataset pipeline.
- Two frozen causal model variants, V1 and V2, trained as short CPU smoke experiments.
- Evaluation utilities for waveform, speech-quality and spatial diagnostics.
- A latent-state extraction and analysis pipeline for matched V1/V2 comparisons.
- Automated tests covering the new streaming, dataset, model, training, evaluation and analysis components.

The current implementation is a **pilot research baseline**, not a validated auditory model or a clinical system. Results are preliminary and should be interpreted in light of the small synthetic dataset, short training runs and current split design.

## Experimental dataset

### Scene design

The initial dataset contains 55 scenes formed by crossing:

- Five target speech azimuths: `-60`, `-30`, `0`, `30` and `60` degrees.
- Eleven target SNR values: `-12`, `-8`, `-6`, `-4`, `-2`, `0`, `2`, `4`, `6`, `8` and `12` dB.

Each scene is four seconds long, sampled at 16 kHz, with two binaural channels. The source material contains 25 speech utterances from five speakers.

For each scene, the generator stores separate speech, noise and mixture WAV files. The mixture is constructed as speech plus noise at the intended binaural SNR. The saved mixture has been checked against the corresponding component signals to floating-point precision.

### Spatial renderer and limitations

The current renderer uses a simplified interaural time difference (ITD) and frequency-dependent far-ear attenuation to approximate interaural level and spectral differences. It uses fractional-delay filtering and a simplified head-shadow effect.

It is **not an HRTF renderer**. The current scenes do not model measured head-related transfer functions, detailed pinna cues or room reverberation. Spatial findings therefore apply to the current controlled synthetic renderer, not directly to real-world localisation or externalisation.

The azimuth manipulation changes more than one acoustic cue: it affects both interaural timing and far-ear spectral/level characteristics. Consequently, the original azimuth conditions cannot isolate ITD and ILD effects independently.

### Data split

The current split contains:

| Split | Scenes | Source utterances |
|---|---:|---:|
| Train | 45 | 20 |
| Validation | 10 | 5 |

No utterance is shared between training and validation. All five speakers occur in both splits, however, so the split is utterance-independent but **not speaker-independent**. Validation performance must not be described as generalisation to unseen speakers.

A further limitation of the current condition comparisons is that all 70 within-utterance scene pairs change both SNR and azimuth. The present dataset therefore does not provide clean, independent estimates of SNR-only and azimuth-only effects.

## Causal streaming front-end

The new streaming front-end is implemented under `src/features/streaming/`.

It provides:

- A stateful, causal STFT operating on channel-first binaural input.
- Real and imaginary coefficient features, with left- and right-ear features retained in a defined order.
- A matching streaming inverse STFT using overlap-add reconstruction.
- A batch wrapper that uses the same causal feature extraction as streaming inference.

Three configurations are defined:

| Configuration | FFT size | Hop size | Feature width | Hop duration |
|---|---:|---:|---:|---:|
| A | 512 | 80 | 1,028 | 5 ms |
| B (current baseline) | 256 | 80 | 516 | 5 ms |
| C | 256 | 40 | 516 | 2.5 ms |

Configuration B is used for the current paired dataset, V1/V2 experiments and latent analysis. It uses a 16 ms analysis window and a 5 ms frame hop at 16 kHz. The implementation uses trailing causal windows and does not use future audio context.

The streaming reconstruction has been tested independently of either learned model. On the ten validation scenes, the STFT-to-ISTFT identity path achieved approximately `1e-8` waveform RMSE, confirming that the reconstruction path itself is not responsible for the learned model's observed quality or spatial-cue degradation.

## Paired training data

`src/training/paired_dataset.py` builds aligned mixture and clean-speech feature sequences using the same causal STFT configuration.

For configuration B, the current arrays have these shapes:

- Training mixture and target: `(45, 797, 516)`.
- Validation mixture and target: `(10, 797, 516)`.

The feature normaliser is fitted exclusively on training mixture features. Those same statistics are then applied to training targets and validation mixture/target features. This avoids fitting separate transforms to the mixture and clean target domains, which would make their normalised coefficients inconsistent.

## Model architectures

### V1 — Causal binaural latent model

Implementation: `src/training/causal_denoiser.py`

V1 concatenates the left- and right-ear complex-STFT features, encodes them into a 64-dimensional latent representation, processes the sequence through causal dilated temporal blocks and decodes a binaural spectral estimate.

Key properties:

- 516 input features per frame for configuration B.
- 64-dimensional latent state.
- Causal temporal blocks with dilation rates `[1, 2, 4]`.
- 15-frame receptive field, corresponding to 70 ms of prior frame context at a 5 ms hop, in addition to the STFT analysis window.
- 187,716 trainable parameters.

Because the left and right ear features are concatenated in a fixed order, V1 is sensitive to ear ordering. This is a property of the architecture; it does not by itself demonstrate that the latent representation accurately encodes source direction.

### V2 — Shared binaural encoder and symmetric fusion

Implementation: `src/training/causal_mask_denoiser.py`

V2 uses a shared-weight ear encoder and combines the encoded ear vectors using:

`[mean(left, right), abs(left - right), left * right]`

The fused representation is processed by causal temporal blocks. A mask head estimates one non-negative real-valued mask per time-frequency bin and applies that same mask to both ears and to the real and imaginary components.

Key properties:

- 516 input features per frame for configuration B.
- 64-dimensional latent state.
- 129 mask values per frame.
- 15-frame receptive field.
- 137,729 trainable parameters.

The fusion is mathematically invariant to exchanging the two **encoded ear vectors**. It retains unsigned interaural difference information but has no explicit signed ear-order term. Thus, the fusion stage cannot preserve left-versus-right ordering as an explicit distinction. A small difference observed after swapping raw waveform channels can arise from the feature-specific normalisation statistics before fusion; it does not negate the exact symmetry of the fusion operation itself.

V2's shared mask preserves the input interaural complex ratio at each time-frequency bin when both channels are non-zero. That constraint does not guarantee waveform-level preservation or recovery of ITD, ILD, IACC or other spatial cues after reconstruction.

## Training and evaluation

Training modules:

- V1: `src/training/denoiser_training.py`
- V2: `src/training/denoiser_mask_training.py`

Both current runs are short two-epoch CPU smoke experiments. The training objective is a normalised complex-STFT mean-squared error (MSE), compared with an identity spectral pass-through baseline. This is a development objective, not a claim that spectral MSE is a sufficient measure of auditory function.

### Initial training results

| Model | Identity baseline validation MSE | Final validation MSE | Relative reduction |
|---|---:|---:|---:|
| V1 | 0.64530 | 0.23213 | 64.03% |
| V2 | 0.64530 | 0.06074 | 90.59% |

These values describe the small pilot training runs and their current validation set only. They do not establish perceptual benefit, spatial fidelity, robustness, clinical effectiveness or generalisation beyond this dataset.

### V1 evaluation findings

The V1 evaluator is implemented in `src/evaluation/denoiser_evaluation.py`. The initial validation evaluation showed an important difference between spectral training loss and auditory/spatial behaviour:

- Mean normalised spectral MSE improved against the identity mixture baseline.
- The processed output had lower waveform RMSE than the mixture, but mean SI-SDR was worse (`-3.64 dB` processed versus `+0.84 dB` mixture).
- Under a common-gain comparison, mean STOI decreased from `0.740` for the mixture to `0.549` after processing; ESTOI decreased from `0.488` to `0.180`.
- Mean absolute ITD error increased from approximately `328 µs` for the mixture to `369 µs` after processing. The processed estimates also showed a tendency to collapse toward similar negative ITD values.
- Mean absolute ILD error was essentially unchanged (`0.128 dB` processed versus `0.129 dB` mixture).
- IACC error decreased, but this should not be interpreted in isolation as proof of spatial fidelity.
- The processed output level was substantially lower than the clean reference, so level and gain behaviour require continued scrutiny.

The initial V1 result is therefore a negative result for treating this model as a viable binaural processor. It is still useful as a research probe: a model can improve its spectral training objective while degrading speech and spatial measures.

V2 has been trained and its latent and mask behaviour examined, but equivalent comprehensive waveform and perceptual validation has not yet been established. Do not infer V2 perceptual or spatial performance from its lower spectral MSE.

## Latent-state analysis

The read-only extraction utility is `src/analysis/latent_state_extraction.py`. It runs the frozen V1 and V2 checkpoints on the same 55 mixture scenes, using each checkpoint's own saved normaliser and the same configuration B causal STFT.

The extraction produces:

- Scene-keyed V1 and V2 latent sequences, each with 797 frames and 64 dimensions per scene.
- V2 time-frequency mask sequences with 129 values per frame.
- Scene metadata and frame-centre time indices.
- Scene-level latent summaries and within-utterance condition comparisons.
- Cross-model linear CKA summaries.

Run from the project root:

```bash
python -m src.analysis.latent_state_extraction \
  --project-root . \
  --output-dir outputs/day05/latent_analysis_B
```

The primary analysis output is stored in `outputs/day05/latent_analysis_B/`.

### Current observations

The current results show that the two architectures organise information differently:

- V1 has a larger proportion of its total latent variance in within-scene temporal variation (about 91%) than between-scene variation (about 9%).
- V2 has a larger between-scene component (about 55%) and a smaller within-scene temporal component (about 45%).
- After removing each scene's temporal mean, V1 has a higher temporal residual effective rank (about 6.95) than V2 (about 2.20).
- V2's raw adjacent-frame cosine similarity is strongly influenced by a large scene-level offset. After temporal centring, the adjacent-frame cosine is lower and the dynamics are more interpretable; raw cosine alone would overstate temporal stability.
- Pooled cross-model linear CKA is about 0.195 across all scenes and 0.224 on validation scenes. This is descriptive evidence that the two representations are not simply aligned coordinate systems; it is not an inferential result.
- Within-utterance centred trajectory comparisons show higher average CKA and lower relative displacement for V2 than V1 in this dataset. Because those pairs change SNR and azimuth together, the result cannot identify which acoustic factor drives the difference.

The V2 mask analysis also indicates a highly concentrated, nearly scene-invariant frequency pattern in the current run. Its mean mask is approximately 0.241, with a strongly bimodal distribution and high similarity between scene-level frequency templates. This suggests that the mask may have learned a largely fixed frequency-selective pattern, with relatively little scene-specific or time-varying behaviour. Further targeted analysis is needed before making a stronger claim.

### Interpretation requirements

1. V1 and V2 have different learned coordinate bases. Do not compare latent dimensions one-to-one. Use representation-level comparisons such as CKA and compare trajectory geometry.
2. Frame observations are temporally correlated. Frame counts are not independent sample sizes, and frame-level CKA is descriptive rather than an inferential test.
3. Repeated scenes from the same utterance are repeated-measures observations, not independent samples.
4. A latent displacement is not automatically evidence of useful information, accurate spatial representation or improved auditory performance.
5. Architecture-driven invariance must be distinguished from empirical robustness. In particular, V2's symmetric fusion removes signed ear ordering at the fusion stage.

## Tests and reproducibility

Run the full automated test suite from the repository root:

```bash
python -m pytest -q
```

The latest recorded full-suite result for this checkpoint is:

```text
226 passed
```

The project is designed to run CPU-first on constrained hardware. Current development was conducted with a two-thread CPU configuration and no GPU requirement for these experiments.

Training and analysis outputs should retain their checkpoint, configuration, normaliser and source-scene provenance. Do not overwrite existing checkpoints when running a new experiment; use a new output directory or experiment identifier.

## Current limitations

The current baseline has important limitations:

- Small synthetic dataset: 55 scenes, 25 utterances and five speakers.
- Validation is utterance-independent but not speaker-independent.
- SNR and azimuth are confounded in the current within-utterance condition pairs.
- The spatial renderer is simplified and does not use measured HRTFs or room acoustics.
- The current training runs are only two epochs and are not evidence of convergence.
- V1's spectral objective improved while several speech and spatial measures degraded.
- V2's symmetric fusion cannot explicitly retain signed ear order.
- V2's mask behaviour appears strongly frequency-template driven and needs further investigation.
- There is no basis at this stage for claims of clinical efficacy, real-world localisation performance or generalisation to unseen speakers or environments.

## Next experimental priorities

The next work should improve experimental identifiability before changing model architectures or training objectives:

1. **Independent ITD intervention:** vary relative interaural delay while keeping ear levels and source content fixed.
2. **Independent ILD intervention:** vary relative ear gain while keeping timing and source content fixed.
3. **Independent SNR intervention:** vary noise gain while holding speech source, azimuth and noise recording fixed.
4. **Validate realised cues:** measure the actual ITD and ILD in the rendered signals rather than relying only on requested parameter values.
5. **Apply frozen V1 and V2:** compare latent trajectory displacement, geometry, temporal dynamics and V2 masks under these controlled interventions.
6. **Evaluate V2 beyond spectral loss:** conduct equivalent waveform, speech and spatial evaluation before drawing performance conclusions.

These interventions will help determine which latent changes are attributable to timing, level, SNR or architecture. They should precede another architecture redesign or another round of training.

## Repository structure

The current AURA research components are organised as follows:

```text
src/
  analysis/
    latent_state_extraction.py
  audio/
    spatial.py
    scene_generator.py
  evaluation/
    denoiser_evaluation.py
  features/
    streaming/
      config.py
      stft.py
      reconstruction.py
      batch.py
  training/
    paired_dataset.py
    causal_denoiser.py
    causal_mask_denoiser.py
    denoiser_training.py
    denoiser_mask_training.py

tests/
  test_streaming_stft.py
  test_streaming_reconstruction.py
  test_paired_dataset.py
  test_causal_denoiser.py
  test_causal_mask_denoiser.py
  test_denoiser_training.py
  test_denoiser_mask_training.py
  test_denoiser_evaluation.py
  test_latent_state_extraction.py

outputs/
  day01/   # initial binaural scenes
  day02/   # data split
  day03/   # V1 training experiment
  day04/   # V2 training experiment
  day05/   # matched latent-state analysis
```

This is a guide to the current research components, not an exhaustive listing of every project file.

## Research principle

AURA evaluates models as representations of binaural auditory input, not merely as systems that produce a cleaner output signal. A lower reconstruction or spectral loss is insufficient to establish that a model has preserved the information needed to represent timing, level, spatial relationships or evolving auditory scenes.

The key question remains: **what information about the binaural auditory scene is represented in the latent state, how does that representation evolve, and what does the model architecture make possible or impossible to encode?**
