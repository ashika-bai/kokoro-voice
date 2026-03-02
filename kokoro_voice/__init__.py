"""
Kokoro Voice - Voice module for OpenClaw assistant
Focus on TTS with voice cloning capabilities.
"""

__version__ = "0.2.0"

from .tts import synthesize, TTSEngine
from .preprocess import AudioPreprocessor

__all__ = ["synthesize", "TTSEngine", "AudioPreprocessor"]