# AURA
## Adaptive Understanding and Representation of Auditory Environments

**A CPU-first research prototype for learning predictive, spatially informative representations of binaural auditory environments.**

## 1. Overview

AURA investigates whether compact predictive neural architectures can learn useful representations of dynamic binaural auditory environments while preserving acoustic and spatial information.

The project examines acoustic reconstruction, spatial cue preservation, latent representation learning, predictive modelling and computational efficiency. It begins with controlled binaural mixtures generated from speech recordings and spatially distributed noise.

AURA is an early-stage research prototype, not a hearing aid, clinical tool or validated speech-enhancement system.

## 2. Research question

Can compact predictive neural architectures learn spatially informative latent representations of dynamic binaural auditory environments, and how do these representations compare with conventional reconstruction-based approaches in terms of:

- Acoustic information preservation
- Predictive performance
- Spatial cue preservation
- Latent representation structure
- Computational efficiency

## 3. Research objectives

1. Develop a controlled binaural auditory dataset with reproducible spatial and acoustic conditions.
2. Establish conventional reconstruction-based autoencoder baselines.
3. Develop a predictive latent representation model inspired by Joint-Embedding Predictive Architecture (JEPA).
4. Quantify the preservation of binaural spatial information.
5. Compare reconstruction-based and predictive approaches using objective measures.
6. Evaluate model complexity, training time and computational requirements.

## 4. Conceptual architecture

The planned architecture comprises:

1. **Binaural input:** left and right audio channels.
2. **Acoustic encoder:** extracts frequency-domain acoustic information.
3. **Spatial representation:** encodes information available through binaural relationships.
4. **Latent representation:** compresses auditory information into a compact feature space.
5. **Predictive model:** predicts future latent states.
6. **Analysis and decoding branches:** evaluate reconstruction, prediction and preservation of spatial information.

Development proceeds incrementally, beginning with conventional autoencoders before introducing predictive latent learning.

## 5. Experimental approach

### Dataset

The initial dataset uses the Mini LibriSpeech `dev-clean-2` speech corpus.

| Characteristic | Configuration |
|---|---:|
| Sample rate | 16 kHz |
| Source recordings | 25 |
| Speakers | 5 |
| Spatial azimuths | -60°, -30°, 0°, 30°, 60° |
| Signal-to-noise ratios | -12 to +12 dB |
| Experimental scenes | 55 |
| Random seed | 42 |

Speech and noise sources are spatially rendered and combined to generate controlled binaural scenes.

The current renderer uses simplified interaural time difference (ITD) and interaural level difference (ILD) approximations. It is not a measured head-related transfer function (HRTF) renderer.

### Planned model comparisons

- Linear autoencoder
- Multilayer perceptron (MLP) autoencoder
- Transformer autoencoder
- Predictive latent model (JEPA-inspired)

The initial target latent dimensionality is 64.

### Objective evaluation

AURA focuses on quantitative acoustic and computational measures.

| Evaluation domain | Measures |
|---|---|
| Acoustic reconstruction | Reconstruction error |
| Spatial preservation | ITD, ILD and interaural cross-correlation (IACC) |
| Predictive performance | Latent prediction error |
| Latent structure | Representation similarity and geometry |
| Computational efficiency | Parameter count, training time and inference time |

The current experimental scope excludes behavioural and listener-reported outcome measures. Informal listening may be used only as a technical sanity check, not as an outcome measure.

## 6. Development environment

AURA is designed to run on modest CPU hardware without requiring a dedicated GPU.

Current development environment:

- Python 3.12.16
- PyTorch CPU 2.16.0+cpu
- NumPy
- SciPy
- Librosa
- SoundFile
- Scikit-learn
- Matplotlib
- Pytest

Development and experimentation are conducted using WSL Ubuntu.

## 7. Installation

Clone the repository:

```bash
git clone git@github.com:Olynmpus/AURA.git
cd AURA
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install project dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch is also required. Install the CPU build using the instructions for your platform in the official [PyTorch installation selector](https://pytorch.org/get-started/locally/). The development environment used for the current prototype has PyTorch `2.16.0+cpu`.

## 8. Current experimental progress

### Day 1 — Dataset generation and spatial baselines

**Completed**

- Mini LibriSpeech subset preparation.
- Controlled binaural scene generation.
- Fractional-delay renderer refinement.
- Spatial renderer comparison and verification.
- ITD, ILD and IACC baseline calculations.
- Dataset validation.
- Experimental record generation.

The current dataset contains 55 controlled scenes. Each scene has corresponding speech, noise and mixture audio files (165 audio files in total).

### Day 2 — Feature extraction and data preparation

**Completed**

- Short-time Fourier transform (STFT) feature extraction.
- Binaural complex-spectrum representation.
- Feature normalisation using training data only.
- Utterance-level training and validation split.
- Leakage checks.

The current feature representation contains 1,028 values per frame, with 251 frames per four-second scene.

Training and validation are separated by source utterance. The current split tests generalisation to unseen recordings from the same five speakers; it does not test generalisation to unseen speakers.

### Next stages

| Stage | Focus | Status |
|---|---|---|
| Day 3 | Baseline autoencoder development | Planned |
| Day 4 | Predictive latent model | Planned |
| Day 5 | Objective evaluation and reporting | Planned |

## 9. Repository structure

```text
AURA/
├── config/
├── data/
│   ├── raw/
│   ├── processed/
│   └── metadata/
├── outputs/
│   ├── day01/
│   └── day02/
├── reports/
├── scripts/
├── src/
│   ├── audio/
│   ├── evaluation/
│   ├── features/
│   └── training/
├── tests/
├── requirements.txt
├── requirements-lock.txt
└── pyproject.toml
```

Generated audio datasets and model checkpoints are excluded from version control. Selected experimental metadata, evaluation results and research records are retained.

## 10. Reproducibility and validation

The experimental pipeline uses controlled random seeds and explicit dataset metadata.

Validation includes:

- Audio file integrity and sample-rate checks.
- Signal mixture and SNR verification.
- Spatial metric calculations.
- Training and validation leakage checks.
- Feature normalisation checks.
- Automated unit tests.

Run the test suite from the project root:

```bash
python -m pytest
```

Day 1 and Day 2 validation scripts are located in `scripts/`.

## 11. Limitations

The current prototype has important limitations:

- The dataset is relatively small and uses five speakers.
- Multiple experimental scenes reuse source utterances.
- The spatial renderer is a simplified ITD/ILD approximation, not a measured HRTF.
- The initial experiments do not model realistic room acoustics, reverberation or pinna-related spectral cues.
- Results from this prototype cannot establish clinical effectiveness, improved speech intelligibility or reduced listening effort.

These limitations will inform subsequent experimental development.

## 12. Research direction

AURA provides an experimental foundation for investigating predictive representations of binaural auditory environments.

The longer-term research direction is to determine whether predictive latent architectures can preserve and organise spatially informative acoustic features more efficiently than conventional reconstruction-based models.

Future extensions may investigate more realistic spatial rendering, dynamic auditory scenes, speech-source separation and speech reconstruction.

---

**Project:** AURA — Adaptive Understanding and Representation of Auditory Environments  
**Repository:** [Olynmpus/AURA](https://github.com/Olynmpus/AURA)  
**Status:** Early-stage research prototype  
**Development:** Python / PyTorch / CPU-first
