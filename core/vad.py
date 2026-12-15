"""Voice Activity Detection (VAD) module using PyTorch and Silero VAD.

Provides real-time microphone stream listening, speech boundary detection,
pre-speech buffering to prevent clipping initial syllables, and automatic silence detection.
"""

import asyncio
import collections
import logging
from typing import Deque, List, Optional
import numpy as np
import sounddevice as sd
import torch

from config.settings import settings

logger = logging.getLogger("jarvis.vad")

# Silero VAD requires exact 512 samples for 16kHz audio (32ms frames)
VAD_CHUNK_SIZE: int = 512
SAMPLE_RATE: int = 16000

_vad_model: Optional[torch.nn.Module] = None


def get_vad_model() -> torch.nn.Module:
    """Load and cache the Silero VAD PyTorch model (singleton)."""
    global _vad_model
    if _vad_model is None:
        logger.info("Loading Silero-VAD PyTorch model...")
        model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            onnx=False,
            trust_repo=True,
        )
        model.eval()
        _vad_model = model
        logger.info("Silero-VAD loaded successfully.")
    return _vad_model


async def listen_until_silence(
    vad_threshold: Optional[float] = None,
    silence_duration_sec: Optional[float] = None,
    pre_speech_sec: float = 0.4,
    timeout_sec: float = 30.0,
    max_duration_sec: float = 20.0,
    interrupt_event: Optional[asyncio.Event] = None,
) -> np.ndarray:
    """Listen to the microphone and record audio until user stops speaking.

    Listens via sounddevice.InputStream at 16kHz mono. Once speech activity
    exceeds `vad_threshold`, audio is buffered until silence persists for
    `silence_duration_sec`.

    Args:
        vad_threshold: Speech probability threshold (0.0 to 1.0, defaults to settings.VAD_THRESHOLD).
        silence_duration_sec: Silence duration in seconds to consider speech finished (defaults to settings.SILENCE_DURATION_SEC).
        pre_speech_sec: Audio window kept before speech trigger to avoid clipping first words (default 0.4s).
        timeout_sec: Maximum seconds to wait for speech to begin before returning empty.
        max_duration_sec: Maximum total duration for a single recording session.
        interrupt_event: Event to abort recording immediately.

    Returns:
        np.ndarray: Recorded raw audio samples as 1D float32 array, normalized between -1.0 and 1.0.
                    Returns empty array if timeout or interrupt occurs without speech.
    """
    threshold = vad_threshold if vad_threshold is not None else settings.VAD_THRESHOLD
    silence_limit = silence_duration_sec if silence_duration_sec is not None else settings.SILENCE_DURATION_SEC

    model = get_vad_model()

    # Pre-speech ring buffer size in chunks
    pre_speech_chunks = max(1, int(pre_speech_sec * SAMPLE_RATE / VAD_CHUNK_SIZE))
    ring_buffer: Deque[np.ndarray] = collections.deque(maxlen=pre_speech_chunks)

    # Recorded speech buffer
    speech_buffer: List[np.ndarray] = []

    is_speaking = False
    consecutive_silence_samples = 0
    silence_threshold_samples = int(silence_limit * SAMPLE_RATE)
    max_samples = int(max_duration_sec * SAMPLE_RATE)
    total_recorded_samples = 0

    # Thread-safe queue between sounddevice callback and asyncio loop
    loop = asyncio.get_running_loop()
    audio_queue: asyncio.Queue[np.ndarray] = asyncio.Queue()

    def audio_callback(indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            logger.warning(f"Audio stream status: {status}")
        # Copy chunk to ensure data is not overwritten by next audio frame
        chunk = indata[:, 0].copy()
        loop.call_soon_threadsafe(audio_queue.put_nowait, chunk)

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=VAD_CHUNK_SIZE,
        callback=audio_callback,
    )

    start_time = loop.time()

    with stream:
        logger.debug("Microphone stream opened. Listening for speech...")

        while True:
            # Check interruption
            if interrupt_event is not None and interrupt_event.is_set():
                logger.info("Listening interrupted by event.")
                break

            # Check timeout waiting for speech
            if not is_speaking and (loop.time() - start_time) > timeout_sec:
                logger.debug(f"Listening timed out after {timeout_sec}s with no speech.")
                break

            try:
                # Wait for next audio chunk from queue
                chunk = await asyncio.wait_for(audio_queue.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue

            # Ensure chunk is exactly VAD_CHUNK_SIZE (512)
            if len(chunk) != VAD_CHUNK_SIZE:
                continue

            # Run VAD inference
            tensor_chunk = torch.from_numpy(chunk)
            with torch.no_grad():
                speech_prob = model(tensor_chunk, SAMPLE_RATE).item()

            if speech_prob >= threshold:
                if not is_speaking:
                    logger.debug(f"Speech detected (prob={speech_prob:.2f}). Recording started.")
                    is_speaking = True
                    # Prepend pre-speech ring buffer so initial syllables are preserved
                    speech_buffer.extend(list(ring_buffer))
                    ring_buffer.clear()

                speech_buffer.append(chunk)
                total_recorded_samples += len(chunk)
                consecutive_silence_samples = 0

            else:
                if not is_speaking:
                    # Keep accumulating in pre-speech ring buffer
                    ring_buffer.append(chunk)
                else:
                    # Currently in speech mode, accumulating trailing silence
                    speech_buffer.append(chunk)
                    total_recorded_samples += len(chunk)
                    consecutive_silence_samples += len(chunk)

                    # Check if silence duration exceeded
                    if consecutive_silence_samples >= silence_threshold_samples:
                        logger.debug(
                            f"Silence threshold reached ({silence_limit}s). Recording complete."
                        )
                        break

            # Safety check: maximum duration limit
            if is_speaking and total_recorded_samples >= max_samples:
                logger.info(f"Max speech duration reached ({max_duration_sec}s). Stopping.")
                break

    if not speech_buffer:
        return np.array([], dtype=np.float32)

    # Concatenate all recorded chunks into single contiguous array
    audio_data = np.concatenate(speech_buffer, dtype=np.float32)
    logger.info(
        f"Captured {len(audio_data)} audio samples ({len(audio_data) / SAMPLE_RATE:.2f} seconds)."
    )
    return audio_data
