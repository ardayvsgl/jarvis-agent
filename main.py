"""Jarvis Voice Assistant - Main Orchestrator and Asynchronous State Machine.

States:
1. IDLE: Continuous wake word scanning ("Hey Jarvis") with minimal CPU usage.
2. LISTENING: Silero-VAD real-time microphone stream buffering until silence.
3. THINKING: faster-whisper STT transcription + Ollama BrainEngine decision/tool execution.
4. SPEAKING: Edge-TTS natural voice playback with barge-in interruption capability.
"""

import argparse
import asyncio
import logging
import signal
import sys
from enum import Enum, auto
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

import tools  # Auto-registers macOS tools
from config.settings import settings
from core.llm import BrainEngine
from core.stt import transcribe
from core.tts import speak, speak_stream
from core.vad import listen_until_silence
from core.wakeword import wait_for_wake_word

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.FileHandler("jarvis.log", encoding="utf-8")],
)
logger = logging.getLogger("jarvis.orchestrator")
console = Console()


class AssistantState(Enum):
    """Core operating states of Jarvis."""
    IDLE = auto()
    LISTENING = auto()
    THINKING = auto()
    SPEAKING = auto()


class JarvisAssistant:
    """Central orchestrator managing audio streaming, state machine, and interruptions."""

    def __init__(self, skip_wakeword: bool = False) -> None:
        self.skip_wakeword = skip_wakeword
        self.state: AssistantState = AssistantState.IDLE
        self.shutdown_event = asyncio.Event()
        self.barge_in_event = asyncio.Event()
        self.brain = BrainEngine()

    def display_status(
        self,
        state: AssistantState,
        subtext: Optional[str] = None,
        transcription: Optional[str] = None,
    ) -> None:
        """Render a high-aesthetic, color-coded terminal panel reflecting the current state."""
        self.state = state

        state_styles = {
            AssistantState.IDLE: ("💤 BEKLEMEDE", "dim cyan", "Uyanma kelimesi dinleniyor ('Hey Jarvis')..."),
            AssistantState.LISTENING: ("🎙️ DİNLİYOR", "bold green", "Sizi dinliyorum, lütfen konuşun..."),
            AssistantState.THINKING: ("🧠 DÜŞÜNÜYOR", "bold magenta", "Anlaşılıyor ve çözüm üretiliyor..."),
            AssistantState.SPEAKING: ("🔊 KONUŞUYOR", "bold blue", "Cevap seslendiriliyor..."),
        }

        title, color, default_msg = state_styles[state]
        msg = subtext or default_msg

        content = Text()
        content.append(f"{msg}\n", style="white")

        if transcription:
            content.append("\nSiz: ", style="bold yellow")
            content.append(f"\"{transcription}\"\n", style="italic white")

        console.print(
            Panel(
                content,
                title=f"[{color}][ {title} ][/{color}]",
                border_style=color,
                expand=False,
                padding=(0, 2),
            )
        )

    async def run(self) -> None:
        """Main lifecycle state machine loop."""
        console.rule("[bold cyan]🤖 Jarvis macOS Sesli Asistan Devrede[/bold cyan]")
        console.print(
            f"[dim]Model: [bold]{settings.OLLAMA_MODEL}[/bold] | "
            f"Ses: [bold]{settings.TTS_VOICE}[/bold] | "
            f"VAD Eşiği: [bold]{settings.VAD_THRESHOLD}[/bold][/dim]\n"
            f"[dim]Kapatmak için [bold red]Ctrl+C[/bold red] tuşlarına basın.[/dim]\n"
        )

        try:
            while not self.shutdown_event.is_set():
                # -------------------------------------------------
                # DURUM 1: [IDLE / BEKLEMEDE]
                # -------------------------------------------------
                if not self.skip_wakeword:
                    self.display_status(AssistantState.IDLE)
                    detected = await wait_for_wake_word(
                        interrupt_event=self.shutdown_event,
                        play_feedback_chime=True,
                    )

                    if not detected or self.shutdown_event.is_set():
                        break
                else:
                    console.print("[dim]Uyanma kelimesi atlandı (--skip-wakeword aktif).[/dim]")

                # -------------------------------------------------
                # DURUM 2: [LISTENING / DİNLİYOR]
                # -------------------------------------------------
                self.display_status(AssistantState.LISTENING)
                audio_data = await listen_until_silence(
                    silence_duration_sec=settings.SILENCE_DURATION_SEC,
                    interrupt_event=self.shutdown_event,
                    timeout_sec=12.0,
                )

                if self.shutdown_event.is_set():
                    break

                if len(audio_data) == 0:
                    console.print("[dim yellow]⚠️ Ses algılanamadı, bekleme moduna dönülüyor.[/dim yellow]\n")
                    if self.skip_wakeword:
                        # Prevent busy loop in skip-wakeword mode
                        await asyncio.sleep(1.0)
                    continue

                # -------------------------------------------------
                # DURUM 3: [THINKING / DÜŞÜNÜYOR]
                # -------------------------------------------------
                self.display_status(AssistantState.THINKING, subtext="Ses metne dönüştürülüyor (STT)...")

                user_text = transcribe(audio_data, language=settings.STT_LANGUAGE)
                if not user_text:
                    console.print("[dim yellow]⚠️ Anlaşılır bir sözcük tespit edilemedi.[/dim yellow]\n")
                    continue

                self.display_status(
                    AssistantState.THINKING,
                    subtext="Yapay zeka yanıtı ve araçlar hazırlanıyor...",
                    transcription=user_text,
                )

                # Reset barge-in event for new playback turn
                self.barge_in_event.clear()

                def on_sentence(current_sentence: str) -> None:
                    self.display_status(
                        AssistantState.SPEAKING,
                        subtext=f"Jarvis: \"{current_sentence}\"",
                        transcription=user_text,
                    )

                # Stream and speak sentences with pipelined audio pre-fetching
                full_spoken_text = await speak_stream(
                    sentence_iterator=self.brain.think_and_stream(user_text),
                    interrupt_event=self.barge_in_event,
                    on_sentence_start=on_sentence,
                )

                if self.shutdown_event.is_set():
                    break

                if not full_spoken_text and not self.barge_in_event.is_set():
                    fallback_msg = "İsteğinizi işlerken bir sorun oluştu efendim."
                    self.display_status(
                        AssistantState.SPEAKING,
                        subtext=f"Jarvis: \"{fallback_msg}\"",
                        transcription=user_text,
                    )
                    await speak(fallback_msg, interrupt_event=self.barge_in_event)

                console.print()

        except asyncio.CancelledError:
            logger.info("Main loop cancelled.")
        except Exception as e:
            logger.error(f"Unexpected error in main loop: {e}", exc_info=True)
            console.print(f"[bold red]Beklenmeyen hata:[/bold red] {e}")
        finally:
            self.cleanup()

    def cleanup(self) -> None:
        """Gracefully release audio and system resources upon termination."""
        console.print("\n[bold yellow]⚡ Jarvis sistemleri kapatılıyor... Görüşmek üzere efendim.[/bold yellow]")
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
                pygame.mixer.quit()
        except Exception:
            pass


async def main() -> None:
    parser = argparse.ArgumentParser(description="Jarvis Voice Assistant")
    parser.add_argument(
        "--skip-wakeword",
        action="store_true",
        help="Skip wake word detection and start listening immediately (useful for direct testing)",
    )
    args = parser.parse_args()

    assistant = JarvisAssistant(skip_wakeword=args.skip_wakeword)

    loop = asyncio.get_running_loop()

    # Graceful shutdown handler on SIGINT (Ctrl+C) and SIGTERM
    def shutdown_signal():
        logger.info("Shutdown signal received.")
        assistant.shutdown_event.set()
        assistant.barge_in_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, shutdown_signal)
        except NotImplementedError:
            # For environments where loop.add_signal_handler is unsupported
            pass

    await assistant.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        console.print("\n[bold yellow]Jarvis kapatıldı.[/bold yellow]")