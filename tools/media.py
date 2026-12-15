"""macOS Media and Spotify control tool via AppleScript."""

import subprocess
from typing import Literal, Type
from pydantic import BaseModel, Field

from tools.base import BaseTool, registry

# Supported Spotify playback actions
SpotifyAction = Literal["play", "pause", "playpause", "next", "previous"]


class ControlSpotifyArgs(BaseModel):
    action: SpotifyAction = Field(
        ...,
        description="Spotify üzerinde gerçekleştirilecek eylem: 'play' (başlat), 'pause' (durdur), 'playpause' (durum değiştir), 'next' (sonraki parça), 'previous' (önceki parça)"
    )


def control_spotify(action: str) -> str:
    """Control Spotify playback on macOS using AppleScript."""
    clean_action = action.lower().strip()

    action_map = {
        "play": "play",
        "pause": "pause",
        "playpause": "playpause",
        "next": "next track",
        "previous": "previous track",
    }

    as_command = action_map.get(clean_action)
    if not as_command:
        return f"Geçersiz eylem: '{action}'. Desteklenenler: {', '.join(action_map.keys())}"

    applescript = f'tell application "Spotify" to {as_command}'

    try:
        result = subprocess.run(
            ["osascript", "-e", applescript],
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode == 0:
            tr_actions = {
                "play": "çalınıyor",
                "pause": "duraklatıldı",
                "playpause": "oynatma durumu değiştirildi",
                "next": "sonraki parçaya geçildi",
                "previous": "önceki parçaya dönüldü",
            }
            return f"Spotify: {tr_actions.get(clean_action, clean_action)}."
        else:
            stderr = result.stderr.strip()
            if "Application isn’t running" in stderr or "not running" in stderr.lower():
                return "Spotify şu anda açık değil. Önce Spotify uygulamasını başlatmalısınız."
            return f"Spotify kontrol edilemedi: {stderr}"

    except Exception as e:
        return f"Spotify komutu yürütülürken hata oluştu: {str(e)}"


@registry.register
class ControlSpotifyTool(BaseTool):
    name = "control_spotify"
    description = "AppleScript aracılığıyla Spotify oynatmasını kontrol eder (oynat, duraklat, sonraki/önceki parça)."
    parameters: Type[BaseModel] = ControlSpotifyArgs

    def execute(self, action: str) -> str:
        return control_spotify(action)
