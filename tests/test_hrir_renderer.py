from __future__ import annotations

import h5py
import numpy as np
import pytest
from scipy.signal import fftconvolve

from src.audio.hrir import load_sofa_hrir, render_mono_hrir


def _write_test_sofa(path, *, delay=(0.0, 0.0), sample_rate=48000.0):
    # SOFA order is intentionally right then left here, to ensure the loader
    # derives receiver order from ReceiverPosition instead of array position.
    positions = np.array(
        [
            [60.0, 0.0, 1.2],   # AURA -60 degrees
            [330.0, 0.0, 1.2],  # AURA +30 degrees
        ],
        dtype=np.float64,
    )
    ir = np.zeros((2, 2, 6), dtype=np.float64)
    ir[0, 0, 2] = 0.25  # receiver 0 is right
    ir[0, 1, 3] = 0.50  # receiver 1 is left
    ir[1, 0, 1] = 0.40
    ir[1, 1, 2] = 0.80

    with h5py.File(path, "w") as f:
        f.attrs["SOFAConventions"] = np.bytes_("SimpleFreeFieldHRIR")
        f.attrs["ListenerShortName"] = np.bytes_("TEST")
        f.create_dataset("SourcePosition", data=positions)
        f["SourcePosition"].attrs["Type"] = np.bytes_("spherical")
        f["SourcePosition"].attrs["Units"] = np.bytes_("degree, degree, metre")
        f.create_dataset("Data.IR", data=ir)
        f.create_dataset("Data.SamplingRate", data=np.array([sample_rate]))
        f.create_dataset("Data.Delay", data=np.array([delay], dtype=np.float64))
        # Receiver 0 has negative Y (right); receiver 1 has positive Y (left).
        receiver = np.array(
            [[[0.0], [-0.09], [0.0]], [[0.0], [0.09], [0.0]]],
            dtype=np.float64,
        )
        f.create_dataset("ReceiverPosition", data=receiver)
    return path


def test_loader_maps_receivers_and_aura_azimuth(tmp_path):
    path = _write_test_sofa(tmp_path / "test.sofa")
    db = load_sofa_hrir(path, target_sample_rate=48000)

    measurement = db.lookup(-60.0, radius_m=1.2)
    assert measurement.index == 0
    assert measurement.sofa_azimuth_deg == pytest.approx(60.0)
    # Left is receiver 1, right is receiver 0.
    assert measurement.hrir[0, 3] == pytest.approx(0.50)
    assert measurement.hrir[1, 2] == pytest.approx(0.25)


def test_lookup_uses_circular_azimuth_at_zero_boundary(tmp_path):
    path = _write_test_sofa(tmp_path / "test.sofa")
    db = load_sofa_hrir(path, target_sample_rate=48000)

    measurement = db.lookup(30.0, radius_m=1.2)
    assert measurement.index == 1
    assert measurement.sofa_azimuth_deg == pytest.approx(330.0)


def test_lookup_fails_instead_of_silently_interpolating(tmp_path):
    path = _write_test_sofa(tmp_path / "test.sofa")
    db = load_sofa_hrir(path, target_sample_rate=48000)

    with pytest.raises(ValueError, match="does not interpolate"):
        db.lookup(0.0)


def test_nonzero_unsupported_data_delay_is_rejected(tmp_path):
    path = _write_test_sofa(tmp_path / "delay.sofa", delay=(0.0, 1.0))
    with pytest.raises(NotImplementedError, match="Non-zero Data.Delay"):
        load_sofa_hrir(path, target_sample_rate=48000)


def test_full_convolution_preserves_hrir_and_tail(tmp_path):
    path = _write_test_sofa(tmp_path / "test.sofa")
    db = load_sofa_hrir(path, target_sample_rate=48000)
    impulse = np.zeros(20, dtype=np.float32)
    impulse[0] = 1.0

    output = render_mono_hrir(impulse, db, -60.0, radius_m=1.2)
    expected_length = impulse.size + db.tap_count - 1

    assert output.shape == (2, expected_length)
    expected_hrir = db.lookup(-60.0, radius_m=1.2).hrir
    np.testing.assert_allclose(output[:, :db.tap_count], expected_hrir, rtol=2e-5, atol=2e-7)
    assert np.max(np.abs(output[:, db.tap_count:])) < 2e-7


def test_resampling_to_16khz_is_applied(tmp_path):
    path = _write_test_sofa(tmp_path / "test.sofa", sample_rate=48000.0)
    db = load_sofa_hrir(path, target_sample_rate=16000)

    assert db.sample_rate == 16000
    assert db.original_sample_rate == pytest.approx(48000.0)
    assert db.original_tap_count == 6
    assert db.tap_count == 2  # ceil(6 / 3) for polyphase resampling
    assert np.all(np.isfinite(db.ir))


def test_renderer_rejects_stereo_input(tmp_path):
    path = _write_test_sofa(tmp_path / "test.sofa")
    db = load_sofa_hrir(path, target_sample_rate=48000)

    with pytest.raises(ValueError, match="Expected mono source"):
        render_mono_hrir(np.zeros((2, 20), dtype=np.float32), db, -60.0)
