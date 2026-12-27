# AURA Day 06 — SADIE II measured-HRIR renderer

This patch adds a read-only SOFA loader and a mono-to-binaural FIR renderer. It does not modify the existing `src/audio/spatial.py`, Day 01 data, model checkpoints, or training code.

## Validated source files

- SADIE II D1: `D1_48K_24bit_256tap_FIR_SOFA.sofa`
- SADIE II H10: `H10_48K_24bit_256tap_FIR_SOFA.sofa`
- Both were inspected as `SimpleFreeFieldHRIR`, 48 kHz, `Data.IR=(M, 2, 256)`.
- Both have `Data.Delay=(1, 2)` with zero values. The renderer verifies this and does not add another delay.
- Receiver positions identify receiver 0 as left (+Y) and receiver 1 as right (-Y). The loader derives this from `ReceiverPosition` and reorders responses to `[left, right]`.
- `SourcePosition` is spherical with columns `[azimuth, elevation, radius]` in degrees, degrees, metres.

## Coordinate convention

AURA uses negative azimuth for left and positive for right. These SADIE files use positive azimuth for left. Conversion:

```python
sadie_azimuth = (-aura_azimuth) % 360
```

The initial renderer uses exact measured horizontal positions at 0-degree elevation. It does not interpolate. The validated directions are AURA `[-60, -30, 0, 30, 60]` degrees.

## Install

Copy the files in this patch into the AURA project root, preserving paths. `h5py` is required and should be installed in the existing project environment:

```bash
python -m pip install h5py
```

## Run the real-file validation

From the AURA project root:

```bash
python scripts/day06/validate_hrir_renderer.py
```

The script validates exact directional lookups and impulse-convolution output for D1 and H10, then writes:

`outputs/day06/hrir_validation/hrir_validation.csv`

## Unit tests

```bash
python -m pytest tests/test_hrir_renderer.py tests/test_day06_spatial_config.py -q
```

The tests create small synthetic SOFA fixtures; they do not require the external SADIE files.

## Rendering behaviour

`render_mono_hrir()` accepts mono audio `(samples,)` and returns float32 audio `(2, samples + taps - 1)` in left/right order. Full convolution is retained, including the HRIR onset and FIR tail. No per-ear gain normalisation, peak alignment, or truncation is applied.

## Scientific limitations

- D1 is the KU100 dummy-head profile; H10 is one human-subject profile. They are not interchangeable listener samples.
- The initial renderer uses one exact horizontal measurement per requested azimuth, not interpolation.
- These are free-field HRIRs. They do not add room reverberation.
- This patch renders one mono source at a time. Recorded DEMAND array channels are not relabelled as binaural ears. Their geometry still needs to be read from DEMAND documentation before any array-based spatial reconstruction.
- The current output preserves the natural HRIR delay. It is longer than the input by `taps - 1` samples.
- This is a renderer component only. It does not yet implement the Day 06 factorial scene generator, SNR scaling, dataset manifest, or model evaluation.
