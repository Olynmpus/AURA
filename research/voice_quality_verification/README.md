# AURA Voice Quality Verification Experiments

## 1. Purpose

This directory contains experimental results and supporting data from the AURA voice-quality verification work.

The experiments investigate the behaviour of voice-quality features under controlled signal conditions, including changes in signal-to-noise ratio (SNR).

The work supports the evaluation and verification of AURA's voice-quality feature extraction and provides comparison data for subsequent analysis and development.

## 2. Directory structure

```text
voice_quality_verification/
├── README.md
└── results/
    ├── all_results.csv
    ├── detailed_results.json
    ├── experiment_1_results.csv
    ├── experiment_2_results.csv
    ├── experiment_metadata.json
    ├── synthetic_signals.npz
    ├── snr_sensitivity/
    └── snr_sensitivity_cpps/
```

## 3. Initial Synthetic Technical Verification

The initial verification dataset comprises 25 synthetic signals generated at a sampling frequency of 16 kHz.

The standard signal duration was 3 seconds, with a random seed of 20261223.

### Experiment 1: Fundamental frequency, harmonic structure and noise contamination

Experiment 1 examined three signal characteristics:

- Fundamental frequency, using nominal values of 100, 150, 200 and 250 Hz.
- Harmonic structure, using three different harmonic amplitude configurations.
- Noise contamination, including clean signals and nominal SNR conditions of 20, 10, 5 and 0 dB.

### Experiment 2: Perturbation and recording conditions

Experiment 2 examined controlled changes in signal periodicity, amplitude and recording characteristics.

Conditions included:

- Stable periodic baseline.
- Period perturbation (jitter), with target coefficients of variation of 0.005, 0.010 and 0.020.
- Amplitude perturbation (shimmer), with target coefficients of variation of 0.02, 0.05 and 0.10.
- Combined jitter and shimmer perturbation.
- Recording amplitude scaling of 1.0, 0.1 and 0.01.
- Short recording duration of 0.05 seconds.
- Stereo input with different fundamental frequencies in each channel.

The metadata records both target and actual perturbation values where applicable.

## 4. SNR Sensitivity Experiments

The SNR sensitivity work extends the initial synthetic verification by generating controlled noisy versions of a clean reference signal.

### 4.1 Stimulus generation

The initial stimulus-generation stage used:

- Sampling frequency: 16 kHz.
- Signal duration: 3 seconds.
- Reference signal: `E1_NOISE_CLEAN`.
- Noise type: independent, zero-mean Gaussian white noise.
- SNR definition:

  `10 × log10(mean(clean²) / mean(added_noise²))`

The target SNR conditions were:

30, 25, 20, 15, 12, 10, 8, 6, 5, 4, 3, 2, 1 and 0 dB.

Ten replicates were generated for each SNR condition, using a seed base of 20261224.

The stimulus-generation metadata records 141 signals.

### 4.2 Interpretation of stimulus-generation results

The initial SNR metadata identifies this stage as stimulus generation only.

The AURA feature-extraction pipeline was not executed at this stage. Consequently, these stimuli must not be interpreted as measured AURA feature responses, sensitivity estimates or detection thresholds.

Subsequent analysis outputs are retained separately in the SNR sensitivity directories.

### 4.3 CPPS-specific analysis

The `snr_sensitivity_cpps/` directory retains a separate analysis incorporating CPPS-related outputs.

It is maintained independently to preserve the experimental and analytical distinction between the standard SNR analysis and the CPPS-specific work.

## 5. Experimental provenance

The principal metadata files are:

- `experiment_metadata.json`: documents the initial 25-signal synthetic verification dataset.
- `snr_sensitivity/snr_sensitivity_metadata.json`: documents the initial SNR stimulus-generation stage.
- `snr_sensitivity/snr_sensitivity_manifest.csv`: provides the stimulus manifest.
- `snr_sensitivity/snr_sensitivity_detailed_results.json`: retains detailed subsequent analysis outputs.
- `snr_sensitivity_cpps/`: retains the separate CPPS-related analysis outputs.

The metadata and result files should be retained alongside the corresponding scripts and experimental datasets.
## 6. Data preservation

The experimental outputs are retained as research records.

The following binary archives require particular attention:

- `synthetic_signals.npz`
- `snr_sensitivity/snr_sensitivity_stimuli.npz`
- `snr_sensitivity_cpps/snr_sensitivity_stimuli.npz`

The two SNR stimulus archives have previously been found to have identical SHA-256 checksums. This should be verified again before considering any deduplication.

Binary archives should be backed up separately before any removal from the working project.

CSV, JSON and PNG outputs should be retained as research evidence and supporting analysis records.

## 7. Reproducibility and interpretation

For reproducibility:

1. Retain the associated analysis scripts.
2. Preserve experiment metadata and run records.
3. Retain the original experimental result files.
4. Preserve the synthetic signal and stimulus archives.
5. Record any changes to analysis methods or feature extraction implementations.
6. Avoid overwriting previous experimental outputs when conducting revised analyses.

The results should be interpreted in conjunction with the relevant scripts, metadata and experimental methodology.

## 8. Research status

This directory represents experimental verification and analysis work supporting AURA development.

The outputs are intended to inform further technical evaluation, feature refinement and research reporting.

They should not be interpreted as independent clinical validation of the voice-quality measures.

---

**Project:** AURA  
**Research area:** Voice-quality feature verification and SNR sensitivity  
**Location:** `research/voice_quality_verification/`
