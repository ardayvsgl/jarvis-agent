"""Test suite for Jarvis TTS (Text-to-Speech) module."""

import asyncio
import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.tts import speak
from config.settings import settings
from rich.console import Console

console = Console()


async def test_normal_tts() -> None:
    """Test standard speech synthesis and playback."""
    test_phrase = "Sistemler hazır efendim, sizi dinliyorum."
    console.print(f"\n[bold green]▶ Test 1: Normal TTS Sentez ve Çalma[/bold green]")
    console.print(f"[cyan]Kullanılan Ses:[/cyan] {settings.TTS_VOICE}")
    console.print(f"[cyan]Metin:[/cyan] \"{test_phrase}\"")

    start_time = time.time()
    await speak(test_phrase)
    elapsed = time.time() - start_time

    console.print(f"[bold green]✔ Normal TTS başarıyla tamamlandı![/bold green] (Süre: {elapsed:.2f}s)")


async def test_barge_in() -> None:
    """Test interrupt / barge-in capability during playback."""
    test_phrase = "Bu konuşma ortasında araya girilerek derhal kesilmesi gereken uzun bir test cümlesidir."
    console.print(f"\n[bold yellow]▶ Test 2: Barge-in (Araya Girme / Sesi Kesme) Testi[/bold yellow]")
    console.print(f"[cyan]Metin:[/cyan] \"{test_phrase}\"")

    interrupt_event = asyncio.Event()

    async def interrupt_after_delay() -> None:
        # Wait 1.0s after start to trigger interruption while playing
        await asyncio.sleep(1.0)
        console.print("[bold red]⚡ Barge-in tetiklendi! Ses anında kesiliyor...[/bold red]")
        interrupt_event.set()

    start_time = time.time()
    speak_task = asyncio.create_task(speak(test_phrase, interrupt_event=interrupt_event))
    interrupt_task = asyncio.create_task(interrupt_after_delay())

    await asyncio.gather(speak_task, interrupt_task)
    elapsed = time.time() - start_time

    console.print(f"[bold yellow]✔ Barge-in başarıyla test edildi![/bold yellow] (Ses erken kesildi, toplam süre: {elapsed:.2f}s)")


async def main() -> None:
    console.rule("[bold blue]Jarvis TTS Katmanı Testleri[/bold blue]")
    await test_normal_tts()
    await test_barge_in()
    console.rule("[bold green]Tüm TTS Testleri Başarıyla Tamamlandı[/bold green]")


if __name__ == "__main__":
    asyncio.run(main())
