"""
TTS (Text-to-Speech) module with multiple engines
Supports: GPT-SoVITS, Fish Speech
"""

import os
from pathlib import Path
from typing import Optional, Union, Literal
from enum import Enum
from loguru import logger


class TTSEngine(str, Enum):
    """Available TTS engines"""
    GPT_SOVITS = "gpt-sovits"
    FISH_SPEECH = "fish-speech"


class BaseTTS:
    """Base class for TTS engines"""
    
    def __init__(self, model_path: Optional[str] = None, device: str = "cuda"):
        self.model_path = model_path
        self.device = device
        self._model = None
    
    def synthesize(
        self,
        text: str,
        output: Optional[Union[str, Path]] = None,
        reference_audio: Optional[str] = None,
        reference_text: Optional[str] = None,
        **kwargs
    ) -> Optional[bytes]:
        raise NotImplementedError
    
    def is_loaded(self) -> bool:
        return self._model is not None


class GPTSoVITSEngine(BaseTTS):
    """
    GPT-SoVITS TTS Engine
    
    Features:
    - Voice cloning with few-shot learning
    - Cross-language synthesis (Japanese ref → Chinese output)
    - Zero-shot or fine-tuned models
    
    GitHub: https://github.com/RVC-Boss/GPT-SoVITS
    """
    
    def __init__(
        self,
        sovits_path: Optional[str] = None,
        gpt_path: Optional[str] = None,
        device: str = "cuda"
    ):
        """
        Initialize GPT-SoVITS engine.
        
        Args:
            sovits_path: Path to SoVITS model (.pth)
            gpt_path: Path to GPT model (.ckpt)
            device: cuda or cpu
        """
        super().__init__(device=device)
        self.sovits_path = sovits_path
        self.gpt_path = gpt_path
    
    def load_model(self):
        """Load GPT-SoVITS models"""
        if self._model is None:
            try:
                # Import GPT-SoVITS modules
                from GPT_SoVITS.inference_cli import TTS as GPTSoVITS_TTS
                
                logger.info("Loading GPT-SoVITS models...")
                self._model = GPTSoVITS_TTS(
                    sovits_path=self.sovits_path,
                    gpt_path=self.gpt_path,
                    device=self.device
                )
                logger.info("GPT-SoVITS loaded successfully")
            except ImportError:
                raise ImportError(
                    "GPT-SoVITS not installed. "
                    "Run: git clone https://github.com/RVC-Boss/GPT-SoVITS.git && "
                    "cd GPT-SoVITS && pip install -r requirements.txt"
                )
    
    def synthesize(
        self,
        text: str,
        output: Optional[Union[str, Path]] = None,
        reference_audio: Optional[str] = None,
        reference_text: Optional[str] = None,
        language: str = "zh",
        top_k: int = 5,
        top_p: float = 1.0,
        temperature: float = 1.0,
        **kwargs
    ) -> Optional[bytes]:
        """
        Synthesize speech from text.
        
        Args:
            text: Text to synthesize
            output: Output file path
            reference_audio: Reference audio for voice cloning
            reference_text: Text content of reference audio
            language: Output language (zh, ja, en)
            top_k: Sampling parameter
            top_p: Sampling parameter
            temperature: Sampling parameter
            
        Returns:
            Audio bytes if no output path, None otherwise
        """
        self.load_model()
        
        logger.info(f"Synthesizing with GPT-SoVITS: {text[:50]}...")
        
        result = self._model.tts(
            text=text,
            text_lang=language,
            ref_audio_path=reference_audio,
            prompt_text=reference_text,
            prompt_lang="ja" if reference_text else "auto",
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            text_split_method="cut5"
        )
        
        if output:
            import soundfile as sf
            sf.write(str(output), result, 32000)
            logger.info(f"Saved audio to: {output}")
            return None
        else:
            import io
            import soundfile as sf
            buffer = io.BytesIO()
            sf.write(buffer, result, 32000, format="WAV")
            return buffer.getvalue()


class FishSpeechEngine(BaseTTS):
    """
    Fish Speech TTS Engine
    
    Features:
    - Excellent Chinese synthesis
    - Fast inference
    - Fine-tuning support
    
    GitHub: https://github.com/fishaudio/fish-speech
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda"
    ):
        """
        Initialize Fish Speech engine.
        
        Args:
            model_path: Path to fine-tuned model (optional)
            device: cuda or cpu
        """
        super().__init__(model_path, device)
    
    def load_model(self):
        """Load Fish Speech models"""
        if self._model is None:
            try:
                from fish_speech.text_to_speech import TTS as FishTTS
                
                logger.info("Loading Fish Speech models...")
                self._model = FishTTS(
                    model_path=self.model_path,
                    device=self.device
                )
                logger.info("Fish Speech loaded successfully")
            except ImportError:
                raise ImportError(
                    "Fish Speech not installed. "
                    "Run: pip install fish-speech or "
                    "git clone https://github.com/fishaudio/fish-speech.git"
                )
    
    def synthesize(
        self,
        text: str,
        output: Optional[Union[str, Path]] = None,
        reference_audio: Optional[str] = None,
        language: str = "zh",
        **kwargs
    ) -> Optional[bytes]:
        """
        Synthesize speech from text.
        
        Args:
            text: Text to synthesize
            output: Output file path
            reference_audio: Reference audio for voice cloning
            language: Output language
            
        Returns:
            Audio bytes if no output path, None otherwise
        """
        self.load_model()
        
        logger.info(f"Synthesizing with Fish Speech: {text[:50]}...")
        
        result = self._model.tts(
            text=text,
            language=language,
            reference_audio=reference_audio,
            device=self.device
        )
        
        if output:
            import soundfile as sf
            sf.write(str(output), result, 44100)
            logger.info(f"Saved audio to: {output}")
            return None
        else:
            import io
            import soundfile as sf
            buffer = io.BytesIO()
            sf.write(buffer, result, 44100, format="WAV")
            return buffer.getvalue()


# Engine registry
_ENGINES = {
    TTSEngine.GPT_SOVITS: GPTSoVITSEngine,
    TTSEngine.FISH_SPEECH: FishSpeechEngine,
}


class TTS:
    """
    Multi-engine TTS system.
    Switch between GPT-SoVITS and Fish Speech seamlessly.
    """
    
    def __init__(
        self,
        engine: Union[str, TTSEngine] = TTSEngine.GPT_SOVITS,
        model_path: Optional[str] = None,
        device: str = "cuda"
    ):
        """
        Initialize TTS with specified engine.
        
        Args:
            engine: TTS engine to use
            model_path: Path to model weights
            device: cuda or cpu
        """
        if isinstance(engine, str):
            engine = TTSEngine(engine)
        
        self.engine_name = engine
        self._engine = _ENGINES[engine](model_path=model_path, device=device)
    
    def synthesize(
        self,
        text: str,
        output: Optional[Union[str, Path]] = None,
        reference_audio: Optional[str] = None,
        reference_text: Optional[str] = None,
        **kwargs
    ) -> Optional[bytes]:
        """
        Synthesize speech from text.
        
        Args:
            text: Text to synthesize
            output: Output file path
            reference_audio: Reference audio for voice cloning
            reference_text: Text content of reference audio (for GPT-SoVITS)
            
        Returns:
            Audio bytes if no output path, None otherwise
        """
        return self._engine.synthesize(
            text=text,
            output=output,
            reference_audio=reference_audio,
            reference_text=reference_text,
            **kwargs
        )
    
    def switch_engine(self, engine: Union[str, TTSEngine]) -> None:
        """Switch to a different TTS engine"""
        if isinstance(engine, str):
            engine = TTSEngine(engine)
        
        if engine != self.engine_name:
            logger.info(f"Switching TTS engine: {self.engine_name} → {engine}")
            self.engine_name = engine
            self._engine = _ENGINES[engine]()
    
    @property
    def current_engine(self) -> str:
        return self.engine_name.value


# Convenience function
_default_tts: Optional[TTS] = None


def synthesize(
    text: str,
    output: Optional[Union[str, Path]] = None,
    engine: Union[str, TTSEngine] = TTSEngine.GPT_SOVITS,
    reference_audio: Optional[str] = None,
    reference_text: Optional[str] = None,
    **kwargs
) -> Optional[bytes]:
    """
    Synthesize speech from text.
    
    Args:
        text: Text to synthesize
        output: Output file path (optional)
        engine: TTS engine to use
        reference_audio: Reference audio for voice cloning
        reference_text: Text content of reference audio
        
    Returns:
        Audio bytes if no output path specified, None otherwise
    """
    global _default_tts
    
    if _default_tts is None or _default_tts.engine_name != engine:
        _default_tts = TTS(engine=engine)
    
    return _default_tts.synthesize(
        text=text,
        output=output,
        reference_audio=reference_audio,
        reference_text=reference_text,
        **kwargs
    )


if __name__ == "__main__":
    import click
    
    @click.command()
    @click.option("--text", "-t", required=True, help="Text to synthesize")
    @click.option("--output", "-o", default="output.wav", help="Output audio file")
    @click.option("--engine", "-e", 
                  type=click.Choice(["gpt-sovits", "fish-speech"]),
                  default="gpt-sovits",
                  help="TTS engine to use")
    @click.option("--ref-audio", "-r", default=None, help="Reference audio for voice cloning")
    @click.option("--ref-text", default=None, help="Reference audio text content")
    def main(text: str, output: str, engine: str, ref_audio: Optional[str], ref_text: Optional[str]):
        """Synthesize speech from text"""
        logger.info(f"Engine: {engine}")
        logger.info(f"Synthesizing: {text}")
        
        synthesize(
            text=text,
            output=output,
            engine=engine,
            reference_audio=ref_audio,
            reference_text=ref_text
        )
        
        logger.info(f"Done! Saved to: {output}")
    
    main()