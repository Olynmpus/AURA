"""Independent STFT configurations for AURA streaming experiments."""

from dataclasses import dataclass


@dataclass(frozen=True)
class StreamingSTFTConfig:
    name: str
    n_fft: int
    hop_length: int
    sample_rate: int = 16000

    def __post_init__(self):
        if self.n_fft <= 0:
            raise ValueError("n_fft must be positive.")
        if self.hop_length <= 0:
            raise ValueError("hop_length must be positive.")
        if self.hop_length > self.n_fft:
            raise ValueError("hop_length cannot exceed n_fft.")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")

    @property
    def frequency_bins(self):
        return self.n_fft // 2 + 1

    @property
    def features_per_frame(self):
        return 2 * self.frequency_bins * 2

    @property
    def hop_duration_ms(self):
        return 1000.0 * self.hop_length / self.sample_rate

    @property
    def window_duration_ms(self):
        return 1000.0 * self.n_fft / self.sample_rate


STFT_CONFIGS = {
    "A": StreamingSTFTConfig("A", n_fft=512, hop_length=80),
    "B": StreamingSTFTConfig("B", n_fft=256, hop_length=80),
    "C": StreamingSTFTConfig("C", n_fft=256, hop_length=40),
}

DEFAULT_STREAMING_CONFIG = "B"


def get_streaming_config(name=DEFAULT_STREAMING_CONFIG):
    try:
        return STFT_CONFIGS[name.upper()]
    except (KeyError, AttributeError):
        raise ValueError(
            f"Unknown streaming configuration: {name!r}. "
            f"Choose from {tuple(STFT_CONFIGS)}."
        ) from None