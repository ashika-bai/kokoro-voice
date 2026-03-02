"""
Kokoro Voice - Voice module for OpenClaw assistant
"""

__version__ = "0.1.0"

from .asr import transcribe
from .tts import synthesize

__all__ = ["transcribe", "synthesize"]