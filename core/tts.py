"""High-quality Text-to-Speech (TTS) module using edge-tts and pygame.mixer.

Features:
- Asynchronous speech synthesis with natural Turkish neural voices
- Low-latency audio playback via pygame.mixer
- Barge-in (interruption) support through asyncio.Event
- Automatic retry and fallback mechanisms for network resilience
- Safe temporary resource cleanup
"""

import asyncio
import logging
import os
import tempfile
from typing import AsyncGenerator, Callable, List, Optional
import pygame
import edge_tts

from config.settings import settings

logger = logging.getLogger("jarvis.tts")


def init_mixer(frequency: int = 24000, buffer_size: int = 512) -> None:
    """Initialize pygame mixer if not already initialized.

    Args:
        frequency: Audio frequency in Hz (24kHz matches Edge-TTS output).
        buffer_size: Buffer size for minimal playback latency.
    """
    if not pygame.mixer.get_init():
        try:
            pygame.mixer.init(frequency=frequency, buffer=buffer_size)
            logger.debug("Pygame mixer initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize pygame mixer: {e}")
            raise


async def _synthesize_audio(
    text: str,
    voice: Optional[str] = None,
    rate: Optional[str] = None,
    volume: Optional[str] = None,
    interrupt_event: Optional[asyncio.Event] = None,
    max_retries: int = 3,
) -> Optional[bytes]:
    """Synthesize text to audio bytes using edge-tts with retry logic.

    Args:
        text: Text to synthesize.
        voice: Voice name (defaults to settings.TTS_VOICE).
        rate: Speech rate adjustment (defaults to settings.TTS_RATE).
        volume: Speech volume adjustment (defaults to settings.TTS_VOLUME).
        interrupt_event: Event to cancel synthesis midway.
        max_retries: Number of retry attempts per voice.

    Returns:
        Audio data in bytes if successful, None if cancelled or failed.
    """
    selected_voice = voice or settings.TTS_VOICE
    selected_rate = rate or settings.TTS_RATE
    selected_volume = volume or settings.TTS_VOLUME

    # Define fallback voice hierarchy
    fallback_voice = "tr-TR-EmelNeural" if "Ahmet" in selected_voice else "tr-TR-AhmetNeural"
    voices_to_try = [selected_voice, fallback_voice]

    for current_voice in voices_to_try:
        for attempt in range(1, max_retries + 1):
            if interrupt_event is not None and interrupt_event.is_set():
                logger.info("TTS synthesis interrupted before request.")
                return None

            try:
                communicate = edge_tts.Communicate(
                    text=text,
                    voice=current_voice,
                    rate=selected_rate,
                    volume=selected_volume,
                )
                audio_buffer = bytearray()
                async for chunk in communicate.stream():
                    if interrupt_event is not None and interrupt_event.is_set():
                        logger.info("TTS synthesis cancelled during streaming.")
                        return None
                    if chunk["type"] == "audio":
                        audio_buffer.extend(chunk["data"])

                if audio_buffer:
                    return bytes(audio_buffer)

            except Exception as e:
                logger.warning(
                    f"TTS attempt {attempt}/{max_retries} with voice '{current_voice}' failed: {e}"
                )
                if attempt < max_retries:
                    await asyncio.sleep(0.2 * attempt)

    logger.error(f"Failed to synthesize speech for text: {text}")
    return None


async def speak(
    text: str,
    interrupt_event: Optional[asyncio.Event] = None,
    voice: Optional[str] = None,
) -> None:
    """Asynchronously synthesize text to speech and play it with barge-in support.

    Args:
        text: Text to be spoken aloud.
        interrupt_event: An asyncio.Event that, when set, immediately terminates
                         synthesis or playback (barge-in capability).
        voice: Optional override for the voice name.
    """
    cleaned_text = text.strip()
    if not cleaned_text:
        return

    # Early exit if interruption is already requested
    if interrupt_event is not None and interrupt_event.is_set():
        logger.info("Speak called but interrupt_event is already set.")
        return

    # Ensure audio mixer is ready
    init_mixer()

    # Synthesize audio bytes
    audio_data = await _synthesize_audio(
        text=cleaned_text,
        voice=voice,
        interrupt_event=interrupt_event,
    )

    if not audio_data:
        return

    # Check interruption after synthesis
    if interrupt_event is not None and interrupt_event.is_set():
        logger.info("Interrupted after synthesis; playback skipped.")
        return

    # Write to temporary file for low-latency pygame playback
    temp_file = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    temp_path = temp_file.name

    try:
        temp_file.write(audio_data)
        temp_file.close()

        # Load and play audio
        pygame.mixer.music.load(temp_path)
        pygame.mixer.music.play()

        # Monitor playback with responsive barge-in checking
        while pygame.mixer.music.get_busy():
            if interrupt_event is not None and interrupt_event.is_set():
                logger.info("Barge-in interrupt detected! Stopping audio playback.")
                pygame.mixer.music.stop()
                break
            await asyncio.sleep(0.04)

    except Exception as e:
        logger.error(f"Error during audio playback: {e}")
        raise
    finally:
        # Unload music to release file lock on OS
        try:
            pygame.mixer.music.unload()
        except Exception:
            pass

        # Cleanup temporary audio file
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError as err:
                logger.warning(f"Could not delete temp file '{temp_path}': {err}")


async def speak_stream(
    sentence_iterator: AsyncGenerator[str, None],
    interrupt_event: Optional[asyncio.Event] = None,
    voice: Optional[str] = None,
    on_sentence_start: Optional[Callable[[str], None]] = None,
) -> str:
    """Stream and speak sentences with pipelined audio pre-fetching.

    Synthesizes sentence N+1 in the background while sentence N is playing via pygame,
    resulting in seamless sentence-by-sentence continuous speech with minimal latency.

    Args:
        sentence_iterator: An async generator yielding individual sentence strings.
        interrupt_event: Optional asyncio.Event for barge-in interruption.
        voice: Optional voice name override.
        on_sentence_start: Optional callback invoked when a sentence begins playing.

    Returns:
        The accumulated full response text.
    """
    init_mixer()
    audio_queue: asyncio.Queue[Optional[tuple[str, bytes]]] = asyncio.Queue(maxsize=3)
    full_text_accumulated: List[str] = []

    async def producer() -> None:
        try:
            async for sentence in sentence_iterator:
                if interrupt_event is not None and interrupt_event.is_set():
                    break

                clean_s = sentence.strip()
                if not clean_s:
                    continue

                full_text_accumulated.append(clean_s)

                # Synthesize in background while previous sentence is playing
                audio_bytes = await _synthesize_audio(
                    text=clean_s,
                    voice=voice,
                    interrupt_event=interrupt_event,
                )

                if audio_bytes:
                    await audio_queue.put((clean_s, audio_bytes))

        except Exception as err:
            logger.error(f"Error in TTS streaming producer: {err}", exc_info=True)
        finally:
            await audio_queue.put(None)

    producer_task = asyncio.create_task(producer())

    try:
        while True:
            if interrupt_event is not None and interrupt_event.is_set():
                logger.info("speak_stream stopped due to interrupt_event.")
                break

            item = await audio_queue.get()
            if item is None:
                # End of stream
                break

            sentence_text, audio_bytes = item

            if interrupt_event is not None and interrupt_event.is_set():
                break

            if on_sentence_start:
                try:
                    on_sentence_start(sentence_text)
                except Exception:
                    pass

            temp_file = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
            temp_path = temp_file.name

            try:
                temp_file.write(audio_bytes)
                temp_file.close()

                pygame.mixer.music.load(temp_path)
                pygame.mixer.music.play()

                while pygame.mixer.music.get_busy():
                    if interrupt_event is not None and interrupt_event.is_set():
                        pygame.mixer.music.stop()
                        break
                    await asyncio.sleep(0.03)

            except Exception as e:
                logger.error(f"Error during audio playback in speak_stream: {e}")
            finally:
                try:
                    pygame.mixer.music.unload()
                except Exception:
                    pass
                if os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass

    finally:
        if not producer_task.done():
            producer_task.cancel()

    return " ".join(full_text_accumulated)

