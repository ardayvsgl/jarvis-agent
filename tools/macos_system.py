"""macOS system automation tools: Applications, volume, system status, and desktop management."""

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Type
from pydantic import BaseModel, Field

from tools.base import BaseTool, registry


# ---------------------------------------------------------
# 1. Open Application Tool
# ---------------------------------------------------------
class OpenApplicationArgs(BaseModel):
    app_name: str = Field(..., description="Açılacak macOS uygulamasının adı (örn: Safari, Notes, Spotify, Terminal, VS Code)")


def open_application(app_name: str) -> str:
    """Launch an application on macOS safely."""
    clean_name = app_name.strip()
    if not clean_name:
        return "Hata: Uygulama adı belirtilmedi."

    try:
        result = subprocess.run(
            ["open", "-a", clean_name],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return f"'{clean_name}' uygulaması başarıyla açıldı."
        else:
            return f"'{clean_name}' uygulaması açılamadı: {result.stderr.strip()}"
    except Exception as e:
        return f"Uygulama açılırken hata: {str(e)}"


@registry.register
class OpenApplicationTool(BaseTool):
    name = "open_application"
    description = "macOS üzerinde belirtilen bir masaüstü uygulamasını açar (örnek: Safari, Notes, Spotify, Terminal)."
    parameters: Type[BaseModel] = OpenApplicationArgs

    def execute(self, app_name: str) -> str:
        return open_application(app_name)


# ---------------------------------------------------------
# 2. Set Volume Tool
# ---------------------------------------------------------
class SetVolumeArgs(BaseModel):
    level: int = Field(..., description="0 ile 100 arasında ayarlanacak ses seviyesi yüzdesi")


def set_volume(level: int) -> str:
    """Set macOS master output volume between 0 and 100."""
    clamped_level = max(0, min(100, int(level)))
    script = f"set volume output volume {clamped_level}"
    try:
        subprocess.run(["osascript", "-e", script], check=True, capture_output=True)
        return f"Sistem ses seviyesi %{clamped_level} olarak ayarlandı."
    except Exception as e:
        return f"Ses seviyesi ayarlanamadı: {str(e)}"


@registry.register
class SetVolumeTool(BaseTool):
    name = "set_volume"
    description = "macOS ana ses çıkış seviyesini 0 ile 100 arasında bir yüzdeye ayarlar."
    parameters: Type[BaseModel] = SetVolumeArgs

    def execute(self, level: int) -> str:
        return set_volume(level)


# ---------------------------------------------------------
# 3. System Status Tool
# ---------------------------------------------------------
class EmptyArgs(BaseModel):
    pass


def get_system_status() -> str:
    """Retrieve battery level, CPU load averages, and free disk space on macOS."""
    report_lines = []

    # 1. Battery Status via pmset
    try:
        pm_output = subprocess.run(
            ["pmset", "-g", "batt"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        match = re.search(r"(\d+)%", pm_output)
        if match:
            percent = match.group(1)
            charging_state = "Şarj Oluyor" if "charging" in pm_output.lower() else "Pilde / Deşarj"
            if "charged" in pm_output.lower() or "finishing charge" in pm_output.lower():
                charging_state = "Tam Dolu (Prizde)"
            report_lines.append(f"• Pil: %{percent} ({charging_state})")
        else:
            report_lines.append("• Güç: Harici Güç Kaynağı (Masaüstü veya Pil Algılanamadı)")
    except Exception:
        report_lines.append("• Pil durumu alınamadı.")

    # 2. CPU Load Average
    try:
        load1, load5, load15 = os.getloadavg()
        report_lines.append(f"• CPU Yükü: Son 1 dk: {load1:.2f}, 5 dk: {load5:.2f}, 15 dk: {load15:.2f}")
    except Exception:
        report_lines.append("• CPU yükü alınamadı.")

    # 3. Disk Space
    try:
        usage = shutil.disk_usage(Path.home())
        free_gb = usage.free / (1024 ** 3)
        total_gb = usage.total / (1024 ** 3)
        percent_free = (usage.free / usage.total) * 100
        report_lines.append(f"• Disk Alanı: {free_gb:.1f} GB boş / Toplam: {total_gb:.1f} GB (%{percent_free:.1f} boş)")
    except Exception:
        report_lines.append("• Disk bilgisi alınamadı.")

    return "macOS Sistem Durumu Raporu:\n" + "\n".join(report_lines)


@registry.register
class GetSystemStatusTool(BaseTool):
    name = "get_system_status"
    description = "macOS sistem durumunu (pil yüzdesi, CPU yükü ve boş disk alanı) raporlar."
    parameters: Type[BaseModel] = EmptyArgs

    def execute(self, **kwargs) -> str:
        return get_system_status()


# ---------------------------------------------------------
# 4. Create Desktop Folder Tool
# ---------------------------------------------------------
class CreateDesktopFolderArgs(BaseModel):
    folder_name: str = Field(..., description="Masaüstünde oluşturulacak yeni klasörün adı")


def create_desktop_folder(folder_name: str) -> str:
    """Safely create a new folder on the user's macOS Desktop."""
    clean_name = folder_name.strip()
    if not clean_name:
        return "Hata: Klasör adı boş olamaz."

    # Prevent path traversal attacks
    safe_name = Path(clean_name).name
    desktop_path = Path.home() / "Desktop" / safe_name

    try:
        if desktop_path.exists():
            return f"Masaüstünde '{safe_name}' adında bir klasör zaten mevcut."

        desktop_path.mkdir(parents=True, exist_ok=False)
        return f"Masaüstünde '{safe_name}' adında yeni klasör başarıyla oluşturuldu."
    except Exception as e:
        return f"Klasör oluşturulamadı: {str(e)}"


@registry.register
class CreateDesktopFolderTool(BaseTool):
    name = "create_desktop_folder"
    description = "Kullanıcının macOS Masaüstünde (Desktop) güvenle yeni bir klasör oluşturur."
    parameters: Type[BaseModel] = CreateDesktopFolderArgs

    def execute(self, folder_name: str) -> str:
        return create_desktop_folder(folder_name)
