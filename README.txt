AURA causal denoiser training patch
===================================

New file
--------
src/training/denoiser_training.py
    CPU-first training loop for CausalBinauralDenoiser. It uses MSE on the
    paired dataset's already-normalised binaural complex-STFT coefficients,
    evaluates an identity spectral pass-through baseline, applies gradient
    clipping and early stopping, and saves reproducibility information.

tests/test_denoiser_training.py
    Tests training configuration validation, identity-baseline calculation,
    checkpoint/history/summary creation, and fitted-normaliser validation.

No existing project files are changed.

Install
-------
Extract the ZIP at the AURA project root, preserving src/ and tests/ paths.

Test
----
python -m pytest tests/test_denoiser_training.py -q
python -m pytest -q

First controlled smoke run
--------------------------
python -m src.training.denoiser_training --config B --epochs 2 --batch-size 2

The default output directory is:
outputs/day03/causal_denoiser_B/

Expected run outputs:
- best_model.pt
- last_checkpoint.pt
- training_history.csv
- experiment_summary.json

Important interpretation
------------------------
The identity baseline is the MSE obtained by treating the noisy mixture
features as the prediction. Model improvement on this baseline is only a
spectral-domain training result. It does not establish perceptual benefit,
spatial-cue preservation, clinical efficacy, or generalisation to unseen
speakers. The current validation split holds out utterances but contains the
same speakers as training.

The initial objective intentionally excludes explicit ITD, ILD, IACC,
waveform, STOI, ESTOI, PESQ, and ViSQOL losses. These should be assessed
separately before changing the objective.
