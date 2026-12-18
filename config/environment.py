"""Runtime configuration for AURA."""

import os

# CPU configuration: set before importing PyTorch
CPU_THREADS = 2
INTEROP_THREADS = 1

os.environ["OMP_NUM_THREADS"] = str(CPU_THREADS)
os.environ["MKL_NUM_THREADS"] = str(CPU_THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(CPU_THREADS)

SAMPLE_RATE = 16000
N_MELS = 40
DEVICE = "cpu"


def configure_torch():
    """Configure PyTorch for CPU-only execution."""
    import torch

    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(INTEROP_THREADS)

    return torch.device(DEVICE)
