"""Speech-to-Text (STT) module using faster-whisper.

Provides fast, accurate transcription for Turkish and other languages
optimized for Apple Silicon, with hallucination and background noise filtering.
"""

import logging
import re
from typing import Optional
from faster_whisper import WhisperModel
import numpy as np

from config.settings import settings

logger = logging.getLogger("jarvis.stt")

# Singleton WhisperModel instance
_whisper_model: Optional[WhisperModel] = None

# Known common Whisper hallucinations on low-energy/breathing audio
HALLUCINATION_PATTERNS = [
    r"^\[.*\]$",                # e.g., [Müzik], [Ses], [Gülme]
    r"^\(.*\)$",                # e.g., (nefes), (gülüyor)
    r"^Altyazı.*",              # e.g., Altyazı: ...
    r".*altyazı.*",             # e.g., altyazı çevirisi
    r"^Teşekkür(ler| ederim).*$",
    r"^Abone ol.*$",
    r"^İzlediğiniz için teşekkürler.*$",
    r"^[\s\.\,\!\?\-\_]+$",    # Only punctuation/whitespace
]
_HALLUCINATION_REGEX = re.compile("|".join(f"(?:{p})" for p in HALLUCINATION_PATTERNS), re.IGNORECASE)


def get_whisper_model() -> WhisperModel:
    """Load and cache the faster-whisper model (singleton)."""
    global _whisper_model
    if _whisper_model is None:
        model_size = settings.WHISPER_MODEL_SIZE
        device = settings.WHISPER_DEVICE
        compute_type = settings.WHISPER_COMPUTE_TYPE

        logger.info(
            f"Loading faster-whisper model '{model_size}' (device={device}, compute_type={compute_type})..."
        )
        _whisper_model = WhisperModel(
            model_size_or_path=model_size,
            device=device,
            compute_type=compute_type,
        )
        logger.info("faster-whisper model loaded successfully.")
    return _whisper_model


def _is_valid_speech(text: str) -> bool:
    """Check if the transcribed text represents actual speech rather than noise/hallucination."""
    cleaned = text.strip()
    if not cleaned:
        return False

    # Filter out single/repeated punctuation or hallucinated subtitles/tags
    if _HALLUCINATION_REGEX.match(cleaned):
        logger.debug(f"Filtered out hallucination/tag: '{cleaned}'")
        return False

    # Filter out strings with no alphanumeric characters
    if not any(char.isalnum() for char in cleaned):
        return False

    return True


def transcribe(
    audio_data: np.ndarray,
    language: Optional[str] = None,
    beam_size: int = 1,
    no_speech_threshold: float = 0.6,
) -> str:
    """Transcribe raw 16kHz float32 audio data into text.

    Args:
        audio_data: 1D numpy array of audio samples at 16kHz (normalized between -1.0 and 1.0).
        language: Language code for transcription (defaults to settings.STT_LANGUAGE, e.g., 'tr').
        beam_size: Beam search width for decoding (higher = more accurate, 5 is standard).
        no_speech_threshold: Probability above which a segment is discarded as non-speech.

    Returns:
        Cleaned transcription string. Returns empty string if no valid speech is found.
    """
    if audio_data is None or len(audio_data) == 0:
        return ""

    # Minimum duration check: 0.3 seconds at 16kHz is 4800 samples
    if len(audio_data) < 4800:
        logger.debug("Audio too short for transcription (<0.3s).")
        return ""

    # Ensure audio is float32 and 1D
    if audio_data.dtype != np.float32:
        audio_data = audio_data.astype(np.float32)

    if audio_data.ndim > 1:
        audio_data = audio_data.squeeze()

    # Normalize volume if necessary
    max_val = np.max(np.abs(audio_data))
    if max_val > 0.001:
        # Avoid division by zero, scale to ~0.95 peak
        normalized_audio = audio_data / max_val * 0.95
    else:
        # Near absolute silence
        logger.debug("Audio amplitude near zero, skipping transcription.")
        return ""

    target_lang = language or settings.STT_LANGUAGE
    model = get_whisper_model()

    try:
        segments, info = model.transcribe(
            audio=normalized_audio,
            language=target_lang,
            beam_size=beam_size,
            vad_filter=False,  # Audio is already pre-filtered by Silero-VAD
            temperature=0.0,
            condition_on_previous_text=False,
        )

        valid_texts = []
        for segment in segments:
            # Skip segments with high probability of no speech
            if segment.no_speech_prob > no_speech_threshold:
                logger.debug(
                    f"Skipping segment with high no_speech_prob ({segment.no_speech_prob:.2f}): '{segment.text}'"
                )
                continue

            seg_text = segment.text.strip()
            if _is_valid_speech(seg_text):
                valid_texts.append(seg_text)

        result_text = " ".join(valid_texts).strip()

        # Final cleanup for punctuation spacing
        result_text = re.sub(r"\s+([,\.!\?])", r"\1", result_text)

        logger.info(f"Transcription result ({info.language}): '{result_text}'")
        return result_text

    except Exception as e:
        logger.error(f"Error during transcription: {e}")
        return ""
