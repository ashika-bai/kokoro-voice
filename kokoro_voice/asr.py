"""
ASR (Automatic Speech Recognition) module using faster-whisper
"""

import os
from pathlib import Path
from typing import Optional, Union
from loguru import logger

# Default model size
DEFAULT_MODEL = "large-v3"


class ASR:
    """Speech-to-Text using faster-whisper"""
    
    def __init__(
        self,
        model_size: str = DEFAULT_MODEL,
        device: str = "cuda",
        compute_type: str = "float16"
    ):
        """
        Initialize ASR model.
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large-v3)
            device: Device to use (cuda, cpu)
            compute_type: Computation type (float16, float32, int8)
        """
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None
    
    @property
    def model(self):
        """Lazy load model on first use"""
        if self._model is None:
            from faster_whisper import WhisperModel
            logger.info(f"Loading Whisper model: {self.model_size}")
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type
            )
            logger.info("Model loaded successfully")
        return self._model
    
    def transcribe(
        self,
        audio: Union[str, Path, bytes],
        language: Optional[str] = None,
        task: str = "transcribe"
    ) -> dict:
        """
        Transcribe audio to text.
        
        Args:
            audio: Audio file path or bytes
            language: Language code (e.g., "zh", "en"). Auto-detect if None.
            task: "transcribe" or "translate" (to English)
            
        Returns:
            dict with "text", "segments", "language", "language_probability"
        """
        segments, info = self.model.transcribe(
            str(audio) if isinstance(audio, (str, Path)) else audio,
            language=language,
            task=task
        )
        
        # Collect segments
        segment_list = []
        full_text = ""
        for segment in segments:
            segment_list.append({
                "start": segment.start,
                "end": segment.end,
                "text": segment.text
            })
            full_text += segment.text
        
        return {
            "text": full_text.strip(),
            "segments": segment_list,
            "language": info.language,
            "language_probability": info.language_probability
        }


# Convenience function
_default_asr = None

def transcribe(
    audio: Union[str, Path, bytes],
    language: Optional[str] = None,
    model_size: str = DEFAULT_MODEL
) -> str:
    """
    Transcribe audio to text using default ASR model.
    
    Args:
        audio: Audio file path or bytes
        language: Language code (e.g., "zh", "en")
        model_size: Whisper model size
        
    Returns:
        Transcribed text
    """
    global _default_asr
    if _default_asr is None or _default_asr.model_size != model_size:
        _default_asr = ASR(model_size=model_size)
    
    result = _default_asr.transcribe(audio, language=language)
    return result["text"]


if __name__ == "__main__":
    import click
    
    @click.command()
    @click.option("--input", "-i", "audio_file", required=True, help="Input audio file")
    @click.option("--language", "-l", default=None, help="Language code (auto-detect if not set)")
    @click.option("--model", "-m", "model_size", default=DEFAULT_MODEL, help="Whisper model size")
    def main(audio_file: str, language: Optional[str], model_size: str):
        """Transcribe audio file to text"""
        logger.info(f"Transcribing: {audio_file}")
        result = transcribe(audio_file, language=language, model_size=model_size)
        print(f"\n[{result['language']} ({result['language_probability']:.2%})]")
        print(result["text"])
    
    main()