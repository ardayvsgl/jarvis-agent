"""Test script for Jarvis LLM BrainEngine: Conversational & Tool Calling capabilities."""

import asyncio
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.panel import Panel

from core.llm import BrainEngine
from config.settings import settings

console = Console()


async def test_conversation(brain: BrainEngine) -> None:
    """Test general conversational response without any tool calls."""
    query = "Bugün nasılsın? Kısaca kendini tanıtır mısın?"
    console.print(f"\n[bold cyan]1. Sohbet / Konuşma Testi[/bold cyan]")
    console.print(f"[dim]Kullanıcı:[/dim] \"{query}\"")

    response = await brain.think_and_act(query)

    console.print(Panel(response, title="[bold green]Jarvis Yanıtı[/bold green]", border_style="green"))
    assert response, "Model boş yanıt döndürdü!"
    assert len(response) > 5, "Model yanıtı çok kısa!"
    console.print("[bold green]✔ Sohbet testi başarıyla geçti![/bold green]")


async def test_tool_calling(brain: BrainEngine) -> None:
    """Test tool execution through LLM decision: creating a folder on the Desktop."""
    folder_name = "Yapilacaklar"
    query = f"Masaüstünde {folder_name} diye klasör aç."
    desktop_folder = Path.home() / "Desktop" / folder_name

    console.print(f"\n[bold cyan]2. Araç Çağırma (Tool Calling) Testi[/bold cyan]")
    console.print(f"[dim]Kullanıcı:[/dim] \"{query}\"")

    # Clean if exists beforehand
    if desktop_folder.exists():
        desktop_folder.rmdir()

    try:
        response = await brain.think_and_act(query)
        console.print(Panel(response, title="[bold green]Jarvis Yanıtı (Araç İcrası Sonrası)[/bold green]", border_style="blue"))

        # Verify physical folder creation
        assert desktop_folder.exists(), f"'{folder_name}' klasörü masaüstünde fiziksel olarak oluşturulamadı!"
        console.print(f"[bold green]✔ Klasör masaüstünde fiziksel olarak doğrulandı:[/bold green] {desktop_folder}")
        console.print("[bold green]✔ Tool calling döngüsü ve sonuç bildirimi başarıyla geçti![/bold green]")

    finally:
        # Cleanup
        if desktop_folder.exists():
            desktop_folder.rmdir()
            console.print(f"[dim]Test klasörü '{folder_name}' temizlendi.[/dim]")


async def test_system_status_tool(brain: BrainEngine) -> None:
    """Test system status tool execution via natural query."""
    query = "Bilgisayarımın pilini ve disk durumunu kontrol eder misin?"
    console.print(f"\n[bold cyan]3. İkinci Araç Çağrısı Testi (Sistem Durumu)[/bold cyan]")
    console.print(f"[dim]Kullanıcı:[/dim] \"{query}\"")

    response = await brain.think_and_act(query)
    console.print(Panel(response, title="[bold green]Jarvis Sistem Durumu Yanıtı[/bold green]", border_style="magenta"))
    assert any(k in response.lower() for k in ["pil", "disk", "durum", "%", "şarj", "gb"]), "Sistem durumu bilgisi yanıtta bulunamadı!"
    console.print("[bold green]✔ Sistem durumu araç testi başarıyla geçti![/bold green]")


async def main() -> None:
    console.rule("[bold blue]Jarvis LLM Karar Motoru (Brain) Testleri[/bold blue]")
    console.print(f"[dim]Model:[/dim] {settings.OLLAMA_MODEL} | [dim]Uç Nokta:[/dim] {settings.OLLAMA_BASE_URL}")

    brain = BrainEngine()
    await test_conversation(brain)
    await test_tool_calling(brain)
    await test_system_status_tool(brain)

    console.rule("[bold green]Tüm LLM Testleri Başarıyla Tamamlandı[/bold green]")


if __name__ == "__main__":
    asyncio.run(main())
