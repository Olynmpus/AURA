from config.environment import configure_torch
import numpy
import scipy
import pandas
import librosa
import soundfile
import sklearn
import matplotlib
import torch

device = configure_torch()

print("AURA environment verification")
print("------------------------------")
print("Python packages imported successfully")
print(f"PyTorch:       {torch.__version__}")
print(f"NumPy:         {numpy.__version__}")
print(f"SciPy:         {scipy.__version__}")
print(f"Librosa:       {librosa.__version__}")
print(f"SoundFile:     {soundfile.__version__}")
print(f"Scikit-learn:  {sklearn.__version__}")
print(f"Device:        {device}")
print(f"CPU threads:   {torch.get_num_threads()}")

x = torch.randn(1, 2, 16000)
print(f"Test tensor:   {tuple(x.shape)}")
print("Environment test completed successfully.")
