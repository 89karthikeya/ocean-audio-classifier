import librosa
import numpy as np


def extract_mfcc_from_wav(file_path, n_mfcc=13):
    """Load a WAV audio file and return the mean MFCC feature vector."""
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc.T, axis=0)


def parse_mfcc_string(mfcc_text, expected_len=13):
    """Parse a comma-separated string of MFCC values into a 1D NumPy array."""
    values = [float(x.strip()) for x in mfcc_text.split(",") if x.strip() != ""]
    if len(values) != expected_len:
        raise ValueError(f"Please provide exactly {expected_len} MFCC values.")
    return np.array(values, dtype=float)
