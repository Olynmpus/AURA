# AURA — Day 1 Experimental Record

## 1. Objective

Establish a controlled, reproducible binaural auditory-scene dataset
for investigating spatial information preservation in compact neural
representations.

Day 1 establishes the dataset and objective acoustic reference
measurements. It does not evaluate neural model performance.

## 2. Speech dataset

- Source: Mini LibriSpeech dev-clean-2
- Selected recordings: 25
- Speakers: 5
- Recordings per speaker: 5
- Sampling rate: 16 kHz
- Audio format: mono source recordings
- Generated scene duration: 4 seconds

## 3. Experimental design

A full factorial design was generated using:

Speech azimuths:
- -60, -30, 0, +30, +60 degrees

Target SNR levels:
- -12, -8, -6, -4, -2, 0, +2, +4, +6, +8, +12 dB

Total generated scenes: 55

Each speech-azimuth/SNR combination occurs exactly once.
Noise is positioned at the opposing azimuth to the speech source.

The 55 scenes are generated conditions, not 55 independent speech
recordings. Twenty source utterances appear in two scenes and five
appear in three scenes.

Each of the five speakers contributes 11 scenes.

## 4. Binaural renderer

Renderer: simplified ITD/ILD
Renderer version: 2.0

Fractional-delay method:
Kaiser-windowed sinc FIR approximation, beta = 8.6.

The renderer applies interaural time differences and far-ear
high-frequency attenuation to approximate head-shadow effects.

This is a simplified spatial renderer. It is not a measured HRTF
and does not model full pinna acoustics or realistic room reflections.

## 5. Noise and mixing

Noise type: band-limited synthetic noise.

Speech and noise are spatially rendered separately before mixing.
Noise is scaled to the target average binaural SNR.

Measured binaural, left-ear and right-ear SNR values are retained
in the scene metadata.

## 6. Objective reference metrics

The following metrics were calculated for speech, noise and mixtures:

- Interaural Time Difference (ITD)
- Interaural Level Difference (ILD)
- Interaural Cross-Correlation (IACC)

These measurements provide acoustic reference values for later
analysis of learned representations.

## 7. Renderer verification

The original fractional-delay implementation was compared with
the revised Kaiser-windowed sinc implementation.

Controlled broadband-noise tests examined:
- Fractional-delay-only behaviour
- Low-pass-only behaviour
- Combined renderer behaviour
- Frequency-dependent ILD
- Left/right symmetry

The revised implementation substantially reduced unintended ILD
introduced by the previous fractional-delay implementation.

The original and revised datasets were retained separately.
The revised dataset is the working reference dataset.

## 8. Dataset validation

Reference dataset:
outputs/day01/datasets_v2/

Validation results:
- Metadata records: 55
- Unique speakers: 5
- Verified audio files: 165
- Verified mixtures: 55
- Maximum measured SNR error: 0.00000 dB
- Validation errors: 0

Dataset audit:
- Unique source utterances: 25
- Unique speakers: 5
- Utterances per speaker: 5
- Scenes per speaker: 11
- Unique speech azimuths: 5
- Unique SNR conditions: 11
- Each azimuth/SNR combination occurs once

## 9. Reproducibility

The scene metadata records:
- Source utterance and speaker identifiers
- Source recording path
- Sampling rate and duration
- Speech and noise azimuths
- Target and measured SNR
- Noise type
- Renderer and renderer version
- Fractional-delay method
- Random seed

The dataset was generated using seed 42.

## 10. Limitations

1. Only five speakers and 25 source recordings are included.
2. Generated scenes reuse source utterances across conditions.
3. The spatial renderer is simplified and is not an HRTF-based
   acoustic simulation.
4. Room acoustics, reverberation and pinna-related spectral cues
   are not represented.
5. The dataset does not establish perceptual or clinical benefit.
6. Generalisation to unseen speakers and realistic acoustic
   environments remains untested.

## 11. Day 1 conclusion

Day 1 established a controlled binaural dataset, objective spatial
reference measurements, renderer verification and dataset validation.

The revised dataset is retained as the reference input for Day 2.

Day 2 will investigate acoustic and spatial information preservation
in compact learned representations.

No neural-model performance conclusions are drawn from Day 1.
