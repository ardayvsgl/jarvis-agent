# Jarvis: offline Turkish voice assistant for macOS

A local voice assistant that runs on macOS (Apple Silicon). It wakes on "Hey Jarvis", listens until you stop speaking, transcribes Turkish speech, decides what to do with a local LLM, runs macOS tools and answers in a natural voice. Speech recognition and the LLM run on your machine; only the text-to-speech step uses the Edge TTS service.

## How it works

The assistant is an async state machine (`main.py`):

1. **Idle**: wake-word detection with [openWakeWord](https://github.com/dscripka/openWakeWord) (`hey_jarvis`).
2. **Listening**: microphone stream with Silero VAD, recorded until silence.
3. **Thinking**: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) transcription, then an [Ollama](https://ollama.com) model chooses a tool or writes an answer.
4. **Speaking**: [edge-tts](https://github.com/rany2/edge-tts) Turkish voice, which you can interrupt by speaking (barge-in).

## Tools

| Tool | What it does |
|---|---|
| `open_application` | Opens a macOS app (Safari, Notes, Spotify, …) |
| `control_spotify` | Play, pause, next and previous track via AppleScript |
| `set_volume` | Sets the system output volume (0–100) |
| `get_system_status` | Battery, CPU load and free disk space |
| `create_desktop_folder` | Creates a folder on the Desktop |
| `search_files` | Finds files with Spotlight (`mdfind`) |

New tools subclass `tools/base.py` and register themselves automatically.

## Setup

Requirements: macOS, Python 3.11+, [Ollama](https://ollama.com), a microphone.

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
ollama pull qwen2.5:3b
./run.sh                 # checks the venv and Ollama, then starts Jarvis
./run.sh --skip-wakeword # start listening immediately (for testing)
```

## Configuration

All settings live in `config/settings.py` and can be overridden with environment variables or a `.env` file, for example:

```env
OLLAMA_MODEL=qwen2.5:3b
TTS_VOICE=tr-TR-EmelNeural
WHISPER_MODEL_SIZE=small
STT_LANGUAGE=tr
```

## Project layout

```
config/   settings (pydantic-settings)
core/     wakeword, vad, stt, llm, tts
tools/    macOS tools the LLM can call
tests/    unit tests for stt, tts, llm and tools
main.py   state machine / orchestrator
run.sh    launcher and environment check
```

## Tests

```bash
./venv/bin/python -m pytest tests
```

## License

MIT
