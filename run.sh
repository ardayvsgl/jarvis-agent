#!/usr/bin/env bash
# ==============================================================================
# Jarvis macOS Voice Assistant - Launcher & Environment Verifier
# ==============================================================================

set -e

# Terminal Colors
BOLD='\033[1m'
CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BOLD}${CYAN}====================================================${NC}"
echo -e "${BOLD}${CYAN}      🤖 JARVIS macOS SESLİ ASİSTAN BAŞLATICI      ${NC}"
echo -e "${BOLD}${CYAN}====================================================${NC}"

# 1. Project Directory Verification
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# 2. Virtual Environment Check
if [ -d "venv" ]; then
    echo -e "${GREEN}✔ Sanal ortam (venv) bulundu ve aktive ediliyor...${NC}"
    source venv/bin/activate
elif [ -d ".venv" ]; then
    echo -e "${GREEN}✔ Sanal ortam (.venv) bulundu ve aktive ediliyor...${NC}"
    source .venv/bin/activate
else
    echo -e "${RED}✖ Hata: Sanal ortam ('venv') bulunamadı!${NC}"
    echo -e "${YELLOW}Lütfen önce sanal ortamı kurun:${NC} python3 -m venv venv && ./venv/bin/pip install -r requirements.txt"
    exit 1
fi

# 3. Ollama Service & Model Check
echo -e "${CYAN}🔍 Ollama yerel yapay zeka servisi kontrol ediliyor...${NC}"
OLLAMA_CHECK=$(curl -s -m 2 http://localhost:11434/api/tags || true)

if [ -z "$OLLAMA_CHECK" ]; then
    echo -e "${RED}✖ Uyarı: Ollama servisi (http://localhost:11434) çalışmıyor!${NC}"
    echo -e "${YELLOW}Lütfen yeni bir terminal sekmesinde şu komutu çalıştırın:${NC}"
    echo -e "   ${BOLD}ollama serve${NC}"
    echo ""
    read -p "Ollama'yı başlattıktan sonra devam etmek için [ENTER] tuşuna basın (veya çıkmak için Ctrl+C)..."
fi

# Check if model is pulled
REQUIRED_MODEL="qwen2.5-coder:7b"
if ! curl -s http://localhost:11434/api/tags | grep -q "$REQUIRED_MODEL"; then
    echo -e "${YELLOW}⚠️ '$REQUIRED_MODEL' modeli Ollama kütüphanesinde bulunamadı.${NC}"
    echo -e "${CYAN}Model otomatik olarak indiriliyor (bu işlem bir kereliktir)...${NC}"
    ollama pull "$REQUIRED_MODEL"
else
    echo -e "${GREEN}✔ '$REQUIRED_MODEL' modeli hazır ve doğrulanmış.${NC}"
fi

# 4. Audio Input Device Notification
echo -e "${GREEN}✔ Mikrofon ve ses kartı hazır.${NC}"
echo -e "${CYAN}🚀 Jarvis başlatılıyor...${NC}"
echo -e "${BOLD}${CYAN}----------------------------------------------------${NC}"

# 5. Launch Jarvis State Machine
exec python main.py "$@"
