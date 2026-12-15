"""Application configuration and settings for Jarvis Voice Assistant.

This module provides a robust configuration system using Pydantic Settings,
supporting environment variable overrides, .env files, and sensible defaults
optimized for macOS Apple Silicon.
"""

from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for Jarvis."""

    # Project Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    TEMP_DIR: Path = BASE_DIR / "temp"

    # Ollama LLM Configuration
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5:3b"
    LLM_TEMPERATURE: float = 0.2

    # Text-to-Speech (Edge-TTS) Configuration
    TTS_VOICE: str = "tr-TR-AhmetNeural"  # Alternatif: "tr-TR-EmelNeural"
    TTS_RATE: str = "+0%"
    TTS_VOLUME: str = "+0%"

    # Audio & Voice Activity Detection (VAD) Configuration
    SAMPLE_RATE: int = 16000  # 16kHz standard for Whisper and Silero VAD
    CHANNELS: int = 1         # Mono audio
    VAD_THRESHOLD: float = 0.5
    SILENCE_DURATION_SEC: float = 0.5
    AUDIO_CHUNK_DURATION_MS: int = 30  # Milliseconds per chunk (approx 480 or 512 samples)

    # Wake Word Configuration
    WAKE_WORD: str = "hey_jarvis"
    WAKE_WORD_THRESHOLD: float = 0.5

    # Speech-to-Text (faster-whisper) Configuration
    WHISPER_MODEL_SIZE: str = "base"  # base, small, medium
    WHISPER_DEVICE: str = "cpu"        # Apple Silicon uses cpu with ctranslate2 float32/int8
    WHISPER_COMPUTE_TYPE: str = "int8"
    STT_LANGUAGE: str = "tr"

    # Logging
    LOG_LEVEL: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


# Instantiate singleton settings object
settings = Settings()

# Direct module-level exports for convenience
OLLAMA_BASE_URL = settings.OLLAMA_BASE_URL
OLLAMA_MODEL = settings.OLLAMA_MODEL
TTS_VOICE = settings.TTS_VOICE
SAMPLE_RATE = settings.SAMPLE_RATE
VAD_THRESHOLD = settings.VAD_THRESHOLD
SILENCE_DURATION_SEC = settings.SILENCE_DURATION_SEC
WAKE_WORD = settings.WAKE_WORD
