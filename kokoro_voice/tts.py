"""
TTS (Text-to-Speech) module using Piper / Fish Speech
"""

import os
from pathlib import Path
from typing import Optional, Union
from loguru import logger

# Default TTS engine
DEFAULT_ENGINE = "piper"


class TTS:
    """Text-to-Speech synthesis"""
    
    def __init__(
        self,
        engine: str = DEFAULT_ENGINE,
        model_path: Optional[str] = None,
        speaker_id: Optional[int] = None
    ):
        """
        Initialize TTS engine.
        
        Args:
            engine: TTS engine to use ("piper", "bark", "fish")
            model_path: Path to voice model
            speaker_id: Speaker ID for multi-speaker models
        """
        self.engine = engine
        self.model_path = model_path
        self.speaker_id = speaker_id
        self._synthesizer = None
    
    def synthesize(
        self,
        text: str,
        output: Optional[Union[str, Path]] = None,
        sample_rate: int = 22050
    ) -> Optional[bytes]:
        """
        Synthesize speech from text.
        
        Args:
            text: Text to synthesize
            output: Output file path (optional)
            sample_rate: Output sample rate
            
        Returns:
            Audio bytes if no output path specified, None otherwise
        """
        if self.engine == "piper":
            return self._synthesize_piper(text, output)
        elif self.engine == "bark":
            return self._synthesize_bark(text, output)
        elif self.engine == "fish":
            return self._synthesize_fish(text, output)
        else:
            raise ValueError(f"Unknown TTS engine: {self.engine}")
    
    def _synthesize_piper(self, text: str, output: Optional[Union[str, Path]]) -> Optional[bytes]:
        """Synthesize using Piper TTS"""
        from piper import PiperVoice
        
        if self._synthesizer is None:
            if self.model_path is None:
                # Use default voice
                self.model_path = self._download_default_voice()
            logger.info(f"Loading Piper voice: {self.model_path}")
            self._synthesizer = PiperVoice.load(self.model_path)
        
        if output:
            self._synthesizer.synthesize(text, output)
            logger.info(f"Saved audio to: {output}")
            return None
        else:
            import io
            buffer = io.BytesIO()
            self._synthesizer.synthesize(text, buffer)
            return buffer.getvalue()
    
    def _download_default_voice(self) -> str:
        """Download a default voice model"""
        # For Chinese, we'll use a Chinese voice
        # TODO: Add voice download logic
        voice_dir = Path.home() / ".cache" / "kokoro-voice" / "piper"
        voice_dir.mkdir(parents=True, exist_ok=True)
        
        # Default to a voice that supports multiple languages
        # User can override with model_path
        default_voice = voice_dir / "zh_CN-huayan-medium.onnx"
        
        if not default_voice.exists():
            logger.warning("No default voice found. Please download a Piper voice model.")
            logger.info("Visit: https://huggingface.co/rhasspy/piper-voices")
            raise FileNotFoundError(
                "No voice model found. Download from https://huggingface.co/rhasspy/piper-voices "
                "and specify model_path."
            )
        
        return str(default_voice)
    
    def _synthesize_bark(self, text: str, output: Optional[Union[str, Path]]) -> Optional[bytes]:
        """Synthesize using Bark (requires more GPU memory)"""
        try:
            from bark import SAMPLE_RATE, generate_audio, preload_models
        except ImportError:
            raise ImportError("bark not installed. Run: pip install git+https://github.com/suno-ai/bark.git")
        
        if self._synthesizer is None:
            logger.info("Loading Bark models...")
            preload_models()
            self._synthesizer = True
        
        audio_array = generate_audio(text)
        
        if output:
            import soundfile as sf
            sf.write(str(output), audio_array, SAMPLE_RATE)
            logger.info(f"Saved audio to: {output}")
            return None
        else:
            import soundfile as sf
            import io
            buffer = io.BytesIO()
            sf.write(buffer, audio_array, SAMPLE_RATE, format="WAV")
            return buffer.getvalue()
    
    def _synthesize_fish(self, text: str, output: Optional[Union[str, Path]]) -> Optional[bytes]:
        """Synthesize using Fish Speech (best for Chinese)"""
        # TODO: Implement Fish Speech integration
        raise NotImplementedError("Fish Speech integration coming soon!")


# Convenience function
_default_tts = None

def synthesize(
    text: str,
    output: Optional[Union[str, Path]] = None,
    engine: str = DEFAULT_ENGINE
) -> Optional[bytes]:
    """
    Synthesize speech from text using default TTS engine.
    
    Args:
        text: Text to synthesize
        output: Output file path (optional)
        engine: TTS engine to use
        
    Returns:
        Audio bytes if no output path specified, None otherwise
    """
    global _default_tts
    if _default_tts is None or _default_tts.engine != engine:
        _default_tts = TTS(engine=engine)
    
    return _default_tts.synthesize(text, output)


if __name__ == "__main__":
    import click
    
    @click.command()
    @click.option("--text", "-t", required=True, help="Text to synthesize")
    @click.option("--output", "-o", default=None, help="Output audio file")
    @click.option("--engine", "-e", default=DEFAULT_ENGINE, help="TTS engine")
    def main(text: str, output: Optional[str], engine: str):
        """Synthesize speech from text"""
        logger.info(f"Synthesizing: {text}")
        
        if output is None:
            output = "output.wav"
        
        synthesize(text, output, engine=engine)
        logger.info(f"Done! Saved to: {output}")
    
    main()