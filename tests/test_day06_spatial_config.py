import json
from pathlib import Path


def test_day06_spatial_config_has_requested_snr_and_grid():
    path = Path("config/day06/spatial_experiment.json")
    config = json.loads(path.read_text(encoding="utf-8"))

    assert config["snr_levels_db"] == [18, 12, 6, 3, 0, -3, -6, -8, -14]
    assert config["speech_azimuths_aura_deg"] == [-60, -30, 0, 30, 60]
    assert config["noise_azimuths_aura_deg"] == [-60, -30, 0, 30, 60]
    assert len(config["snr_levels_db"]) * len(config["speech_azimuths_aura_deg"]) * len(config["noise_azimuths_aura_deg"]) == 225
    assert config["day01_unchanged"] is True
