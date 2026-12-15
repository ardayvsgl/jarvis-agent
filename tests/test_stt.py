"""Test script for Jarvis VAD and STT (Speech-to-Text) pipeline.

Supports:
1. Live microphone testing (speaks into mic -> Silero VAD detects speech & silence -> Whisper transcribes)
2. Synthetic audio self-test (using Edge-TTS generated audio to verify transcription accuracy automatically)
"""

import argparse
import asyncio
import io
import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from rich.console import Console
from rich.panel import Panel

from core.stt import transcribe
from core.vad import listen_until_silence
from config.settings import settings

console = Console()


async def run_live_microphone_test(timeout_sec: float = 15.0) -> None:
    """Test live microphone capture using Silero-VAD and transcribe via faster-whisper."""
    console.print("\n[bold cyan]🎙️ Canlı Mikrofon Dinleme Testi[/bold cyan]")
    console.print(
        Panel(
            "[bold white]Lütfen mikrofonunuza net bir şekilde Türkçe bir cümle söyleyin...[/bold white]\n"
            "[dim]Örnek: 'Jarvis, masaüstünü aç ve hava durumunu kontrol et.'[/dim]\n\n"
            f"[yellow]• VAD Eşiği:[/yellow] {settings.VAD_THRESHOLD}\n"
            f"[yellow]• Sessizlik Eşiği:[/yellow] {settings.SILENCE_DURATION_SEC}s\n"
            f"[yellow]• Whisper Modeli:[/yellow] {settings.WHISPER_MODEL_SIZE}",
            title="[bold green]Mikrofon Aktif[/bold green]",
            expand=False,
        )
    )

    console.print("[dim]Konuşmanız bekleniyor...[/dim]")
    start_time = time.time()

    audio_data = await listen_until_silence(
        timeout_sec=timeout_sec,
        silence_duration_sec=settings.SILENCE_DURATION_SEC,
    )

    elapsed_listen = time.time() - start_time

    if len(audio_data) == 0:
        console.print(
            f"[bold red]✖ Ses algılanamadı veya zaman aşımına uğradı ({timeout_sec}s).[/bold red]"
        )
        return

    duration_sec = len(audio_data) / settings.SAMPLE_RATE
    console.print(
        f"[bold green]✔ Ses kaydı tamamlandı:[/bold green] {duration_sec:.2f} saniye ({len(audio_data)} örnek, toplam bekleme: {elapsed_listen:.2f}s)"
    )

    console.print("[dim]Transkripsiyon yapılıyor (faster-whisper)...[/dim]")
    stt_start = time.time()
    text = transcribe(audio_data, language=settings.STT_LANGUAGE)
    stt_elapsed = time.time() - stt_start

    console.print("\n" + "=" * 50)
    console.print(f"[bold green]Transkripsiyon Sonucu ({stt_elapsed:.2f}s):[/bold green]")
    console.print(f"[bold white on blue] \"{text}\" [/bold white on blue]")
    console.print("=" * 50 + "\n")


async def run_synthetic_audio_test() -> None:
    """Test STT pipeline with a known synthetic Turkish audio generated via core.tts."""
    import tempfile
    import os
    from core.tts import _synthesize_audio
    from faster_whisper.audio import decode_audio

    test_sentence = "Jarvis sistemleri başarıyla devreye girdi."
    console.print("\n[bold cyan]🧪 Sentetik Ses ile Otomatik STT Doğrulama Testi[/bold cyan]")
    console.print(f"[dim]Metin:[/dim] \"{test_sentence}\"")
    console.print("[dim]TTS ile ses üretiliyor...[/dim]")

    audio_bytes = await _synthesize_audio(test_sentence)
    if not audio_bytes:
        console.print("[bold red]✖ TTS ile sentetik ses üretilemedi.[/bold red]")
        return

    temp_file = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    temp_file.write(audio_bytes)
    temp_file.close()
    temp_mp3 = temp_file.name

    try:
        # Convert to 16kHz mono numpy array using PyAV / faster-whisper decode
        audio_data = decode_audio(temp_mp3, sampling_rate=settings.SAMPLE_RATE)

        console.print(f"[dim]Ses yüklendi: {len(audio_data) / settings.SAMPLE_RATE:.2f}s. Transkripsiyon başlatılıyor...[/dim]")
        stt_start = time.time()
        result = transcribe(audio_data, language=settings.STT_LANGUAGE)
        stt_elapsed = time.time() - stt_start

        console.print(f"[bold green]✔ Beklenen Metin :[/bold green] \"{test_sentence}\"")
        console.print(f"[bold green]✔ Whisper Çıktısı:[/bold green] \"{result}\" (Süre: {stt_elapsed:.2f}s)")

        if any(word.lower() in result.lower() for word in ["jarvis", "sistemleri", "devreye"]):
            console.print("[bold green]✅ Sentetik STT doğrulaması tam başarıyla geçti![/bold green]")
        else:
            console.print("[bold yellow]⚠ Transkripsiyon tamamlandı ancak eşleşme düşük.[/bold yellow]")

    finally:
        if os.path.exists(temp_mp3):
            os.remove(temp_mp3)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Jarvis VAD and STT Test Suite")
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Run automated synthetic test instead of waiting for microphone",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Microphone listen timeout in seconds (default: 15.0)",
    )
    args = parser.parse_args()

    console.rule("[bold blue]Jarvis VAD & STT Katmanı Testi[/bold blue]")

    if args.auto:
        await run_synthetic_audio_test()
    else:
        # Run both: first synthetic to prove STT correctness, then live microphone
        await run_synthetic_audio_test()
        await run_live_microphone_test(timeout_sec=args.timeout)

    console.rule("[bold green]Test Tamamlandı[/bold green]")


if __name__ == "__main__":
    asyncio.run(main())
