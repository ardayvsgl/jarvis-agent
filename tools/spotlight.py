"""macOS Spotlight file search tool using native mdfind command."""

import subprocess
from typing import List, Type
from pydantic import BaseModel, Field

from tools.base import BaseTool, registry


class SearchFilesArgs(BaseModel):
    query: str = Field(..., description="Aranacak dosya veya klasörün adı ya da anahtar kelimesi (örn: 'rapor.pdf', 'fotoğraflar')")
    limit: int = Field(5, description="Döndürülecek maksimum sonuç sayısı (varsayılan: 5)")


def search_files(query: str, limit: int = 5) -> str:
    """Search for files and directories on macOS using the high-speed mdfind index."""
    clean_query = query.strip()
    if not clean_query:
        return "Hata: Arama sorgusu boş olamaz."

    max_results = max(1, min(20, int(limit)))

    try:
        # mdfind -name performs an indexed filename search across the filesystem
        result = subprocess.run(
            ["mdfind", "-name", clean_query],
            capture_output=True,
            text=True,
            check=False,
        )

        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]

        if not lines:
            return f"'{clean_query}' aramasıyla eşleşen herhangi bir dosya veya klasör bulunamadı."

        total_found = len(lines)
        selected_lines = lines[:max_results]

        output = [f"'{clean_query}' için Spotlight Arama Sonuçları (Toplam {total_found} eşleşmeden ilk {len(selected_lines)} tanesi):"]
        for idx, path in enumerate(selected_lines, 1):
            output.append(f"{idx}. {path}")

        return "\n".join(output)

    except Exception as e:
        return f"Dosya araması sırasında hata oluştu: {str(e)}"


@registry.register
class SearchFilesTool(BaseTool):
    name = "search_files"
    description = "macOS Spotlight indeksini (mdfind) kullanarak bilgisayardaki dosya ve klasörleri ışık hızında bulur."
    parameters: Type[BaseModel] = SearchFilesArgs

    def execute(self, query: str, limit: int = 5) -> str:
        return search_files(query, limit)
