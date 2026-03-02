"""
Utility functions for audio processing
"""

import wave
import struct
from pathlib import Path
from typing import Tuple, Optional
import numpy as np


def load_audio(file_path: str) -> Tuple[np.ndarray, int]:
    """
    Load audio file as numpy array.
    
    Args:
        file_path: Path to audio file
        
    Returns:
        Tuple of (audio_data, sample_rate)
    """
    import soundfile as sf
    audio, sr = sf.read(file_path)
    return audio, sr


def save_audio(
    audio: np.ndarray,
    file_path: str,
    sample_rate: int = 22050,
    normalize: bool = True
) -> None:
    """
    Save numpy array as audio file.
    
    Args:
        audio: Audio data as numpy array
        file_path: Output file path
        sample_rate: Sample rate
        normalize: Whether to normalize audio
    """
    import soundfile as sf
    
    if normalize:
        audio = audio / np.max(np.abs(audio)) * 0.95
    
    sf.write(file_path, audio, sample_rate)


def resample_audio(
    audio: np.ndarray,
    orig_sr: int,
    target_sr: int
) -> np.ndarray:
    """
    Resample audio to target sample rate.
    
    Args:
        audio: Audio data
        orig_sr: Original sample rate
        target_sr: Target sample rate
        
    Returns:
        Resampled audio
    """
    import librosa
    return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)


def split_audio_silence(
    audio: np.ndarray,
    sample_rate: int,
    min_silence_ms: int = 500,
    silence_thresh_db: float = -40
) -> list:
    """
    Split audio at silence points.
    
    Args:
        audio: Audio data
        sample_rate: Sample rate
        min_silence_ms: Minimum silence duration in ms
        silence_thresh_db: Silence threshold in dB
        
    Returns:
        List of audio segments
    """
    # TODO: Implement silence-based splitting
    pass