"""Test suite for Jarvis macOS Tools and Registry."""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

import tools
from tools.base import registry

console = Console()


def test_registry_and_schemas() -> None:
    """Verify tool discovery, registrations, and Ollama function schemas."""
    console.print("\n[bold cyan]1. Tool Registry ve Şema Doğrulama Testi[/bold cyan]")

    all_tools = registry.get_all()
    ollama_tools = registry.get_ollama_tools()

    table = Table(title="Kayıtlı Araçlar ve Şemalar")
    table.add_column("Araç Adı", style="bold green")
    table.add_column("Açıklama", style="dim")
    table.add_column("Parametreler", style="yellow")

    for tool in all_tools:
        params = list(tool.parameters.model_fields.keys())
        table.add_row(tool.name, tool.description[:50] + "...", ", ".join(params) if params else "(Yok)")

    console.print(table)
    assert len(all_tools) >= 5, f"Beklenen en az 5 araç, bulunan: {len(all_tools)}"
    assert len(ollama_tools) == len(all_tools), "Ollama şemaları araç sayısıyla eşleşmiyor!"
    console.print(f"[bold green]✔ Registry doğrulaması başarılı! ({len(all_tools)} araç hazır)[/bold green]")


def test_system_status() -> None:
    """Test get_system_status reporting battery, CPU, and disk."""
    console.print("\n[bold cyan]2. macOS Sistem Durumu (get_system_status) Testi[/bold cyan]")
    output = registry.execute("get_system_status")
    console.print(Panel(output, title="Sistem Durumu", border_style="green"))
    assert "macOS Sistem Durumu Raporu" in output
    assert "Disk" in output or "CPU" in output
    console.print("[bold green]✔ get_system_status başarıyla çalıştı![/bold green]")


def test_set_volume() -> None:
    """Test setting master volume via osascript."""
    console.print("\n[bold cyan]3. Ses Seviyesi Ayarlama (set_volume) Testi[/bold cyan]")
    output = registry.execute("set_volume", level=25)
    console.print(f"[dim]Sonuç:[/dim] {output}")
    assert "%25" in output
    console.print("[bold green]✔ set_volume başarıyla çalıştı![/bold green]")


def test_desktop_folder_creation() -> None:
    """Test creating and cleaning up a test folder on the Desktop."""
    console.print("\n[bold cyan]4. Masaüstü Klasör Oluşturma (create_desktop_folder) Testi[/bold cyan]")
    test_folder = "jarvis_otomasyon_test"
    target_path = Path.home() / "Desktop" / test_folder

    try:
        # Clean if previously existed
        if target_path.exists():
            target_path.rmdir()

        output = registry.execute("create_desktop_folder", folder_name=test_folder)
        console.print(f"[dim]Sonuç:[/dim] {output}")
        assert target_path.exists(), "Klasör fiziksel olarak masaüstünde oluşturulamadı!"
        console.print(f"[bold green]✔ Masaüstü klasörü başarıyla oluşturuldu ve doğrulandı:[/bold green] {target_path}")

        # Test duplicate creation
        dup_output = registry.execute("create_desktop_folder", folder_name=test_folder)
        assert "zaten mevcut" in dup_output
        console.print("[bold green]✔ Yinelenen klasör kontrolü başarılı.[/bold green]")

    finally:
        # Cleanup test folder
        if target_path.exists():
            target_path.rmdir()
            console.print("[dim]Test klasörü temizlendi.[/dim]")


def test_spotlight_search() -> None:
    """Test Spotlight search via mdfind."""
    console.print("\n[bold cyan]5. Spotlight Dosya Arama (search_files) Testi[/bold cyan]")
    output = registry.execute("search_files", query="Desktop", limit=3)
    console.print(Panel(output, title="Spotlight Sonuçları", border_style="cyan"))
    assert "Desktop" in output
    console.print("[bold green]✔ search_files (mdfind) başarıyla çalıştı![/bold green]")


def test_spotify_control() -> None:
    """Test Spotify control via AppleScript with safe error handling."""
    console.print("\n[bold cyan]6. Spotify Medya Kontrolü (control_spotify) Testi[/bold cyan]")
    output = registry.execute("control_spotify", action="pause")
    console.print(f"[dim]Sonuç:[/dim] {output}")
    # Either Spotify paused or gracefully caught that it is not running
    assert "Spotify:" in output or "açık değil" in output or "yanıt vermiyor" in output
    console.print("[bold green]✔ control_spotify güvenli yürütme başarılı![/bold green]")


def main() -> None:
    console.rule("[bold blue]Jarvis macOS Araç Katmanı (Tools) Testleri[/bold blue]")
    test_registry_and_schemas()
    test_system_status()
    test_set_volume()
    test_desktop_folder_creation()
    test_spotlight_search()
    test_spotify_control()
    console.rule("[bold green]Tüm Araç Testleri Başarıyla Tamamlandı[/bold green]")


if __name__ == "__main__":
    main()
