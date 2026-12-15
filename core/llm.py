"""LLM Orchestration and Decision Engine (Brain) for Jarvis.

Features:
- Asynchronous communication with Ollama /api/chat
- Sliding window conversation memory (last N turns)
- Dual-mode tool call extraction (standard Ollama tool_calls and structured JSON)
- Automatic tool execution loop and result feedback
- Professional, concise Turkish assistant persona
"""

import json
import logging
import re
from typing import Any, AsyncGenerator, Dict, List, Optional
import httpx

import tools  # Ensure all tools are registered in ToolRegistry
from config.settings import settings
from tools.base import registry

logger = logging.getLogger("jarvis.llm")

DEFAULT_SYSTEM_PROMPT = """Sen macOS üzerinde çalışan "Jarvis" adında profesyonel, zeki ve son derece yetenekli bir kişisel asistansın.

Kişilik ve Davranış İlkeleri:
1. Hitap ve Ton: Kibar, net, doğrudan ve çözüm odaklısın. Gereksiz laf kalabalığı, yapay nezaket uzatmaları ve boş giriş cümleleri yapmazsın.
2. Dil: Kullanıcı Türkçe konuşur, sen de her zaman akıcı, doğal ve anlaşılır bir Türkçe ile cevap verirsin.
3. Araç Kullanımı: Kullanıcı bilgisayarda bir işlem yapılmasını istediğinde (uygulama açma, ses ayarlama, sistem durumu öğrenme, klasör oluşturma, dosya arama, Spotify kontrolü vb.), MUTLAKA sağlanan araçları (tools) çağır.
4. Sohbet ve Bilgi: Eğer kullanıcı genel bir soru soruyorsa veya sohbet ediyorsa, herhangi bir araç çağırmadan doğrudan kısa, öz ve zekice yanıt ver.
5. Araç Sonuçları: Bir araç çalıştırıldıktan sonra gelen sonucu kullanıcıya doğal ve doğrudan bir dille özetle (Örn: "Masaüstünde 'Projeler' klasörünü oluşturdum efendim.").
"""


def split_sentences_from_buffer(buffer: str) -> tuple[List[str], str]:
    """Split text buffer into completed sentences and leftover text."""
    pattern = re.compile(r'([^.!?\n]+[.!?]+(?:\s+|\n|$)|[^\n]+\n)')
    sentences = []
    pos = 0
    for match in pattern.finditer(buffer):
        s = match.group().strip()
        if s:
            sentences.append(s)
        pos = match.end()
    remaining = buffer[pos:]
    return sentences, remaining



class ConversationMemory:
    """Sliding-window conversation memory maintaining the last N dialogue turns."""

    def __init__(self, system_prompt: str = DEFAULT_SYSTEM_PROMPT, max_turns: int = 8) -> None:
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt}
        ]

    def add_message(self, role: str, content: str, **kwargs: Any) -> None:
        """Add a single message to history."""
        msg: Dict[str, Any] = {"role": role, "content": content}
        msg.update(kwargs)
        self.messages.append(msg)
        self._truncate()

    def add_tool_call(self, tool_call_data: Any, content: str = "") -> None:
        """Record assistant's tool calling action."""
        self.messages.append({
            "role": "assistant",
            "content": content,
            "tool_calls": tool_call_data if isinstance(tool_call_data, list) else [tool_call_data]
        })
        self._truncate()

    def add_tool_result(self, tool_name: str, result: str) -> None:
        """Record the tool execution outcome for model context."""
        self.messages.append({
            "role": "tool",
            "name": tool_name,
            "content": str(result),
        })
        self._truncate()

    def get_messages(self) -> List[Dict[str, Any]]:
        """Return the current active message sequence."""
        return list(self.messages)

    def clear(self) -> None:
        """Reset conversation memory back to initial system prompt."""
        self.messages = [{"role": "system", "content": self.system_prompt}]

    def _truncate(self) -> None:
        """Keep system prompt intact and trim older conversation turns beyond max_turns."""
        if len(self.messages) <= 1:
            return

        system_msg = self.messages[0]
        conversation = self.messages[1:]

        # Each turn usually consists of user + assistant (+ potential tool messages)
        # Limit to max_turns * 3 messages to preserve recent context
        max_messages = self.max_turns * 3
        if len(conversation) > max_messages:
            conversation = conversation[-max_messages:]

        self.messages = [system_msg] + conversation


class BrainEngine:
    """Jarvis Decision and LLM Orchestration Engine interacting with Ollama."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        max_memory_turns: int = 8,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self.model = model or settings.OLLAMA_MODEL
        self.memory = ConversationMemory(
            system_prompt=system_prompt or DEFAULT_SYSTEM_PROMPT,
            max_turns=max_memory_turns,
        )
        self.timeout = timeout
        self.chat_endpoint = f"{self.base_url}/api/chat"

    async def think_and_act(self, user_input: str) -> str:
        """Process user input through the LLM, execute tool calls if requested, and return response."""
        clean_input = user_input.strip()
        if not clean_input:
            return ""

        logger.info(f"User query: '{clean_input}'")
        self.memory.add_message("user", clean_input)

        tools_schema = registry.get_ollama_tools()

        payload = {
            "model": self.model,
            "messages": self.memory.get_messages(),
            "tools": tools_schema,
            "stream": False,
            "options": {
                "temperature": settings.LLM_TEMPERATURE,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(self.chat_endpoint, json=payload)
                response.raise_for_status()
                data = response.json()

            message = data.get("message", {})
            raw_content = message.get("content", "").strip()
            tool_calls = message.get("tool_calls", [])

            # Check if model returned tool calls via standard Ollama tool_calls or JSON content
            detected_calls = self._extract_tool_calls(tool_calls, raw_content)

            if detected_calls:
                logger.info(f"Model triggered {len(detected_calls)} tool call(s).")
                # Record assistant's intent
                self.memory.add_tool_call(detected_calls, content=raw_content)

                # Execute each detected tool
                for call in detected_calls:
                    fn = call.get("function", {})
                    fn_name = fn.get("name")
                    fn_args = fn.get("arguments", {})

                    if isinstance(fn_args, str):
                        try:
                            fn_args = json.loads(fn_args)
                        except Exception:
                            fn_args = {}

                    logger.info(f"Executing tool '{fn_name}' with args {fn_args}")
                    tool_output = registry.execute(fn_name, **fn_args)
                    logger.info(f"Tool '{fn_name}' output: {tool_output}")

                    # Feed result back into memory
                    self.memory.add_tool_result(tool_name=fn_name, result=tool_output)

                # Second turn: Feed tool outputs back to LLM for final natural response
                followup_payload = {
                    "model": self.model,
                    "messages": self.memory.get_messages(),
                    "stream": False,
                    "options": {
                        "temperature": settings.LLM_TEMPERATURE,
                    },
                }

                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    followup_resp = await client.post(self.chat_endpoint, json=followup_payload)
                    followup_resp.raise_for_status()
                    followup_data = followup_resp.json()

                final_content = followup_data.get("message", {}).get("content", "").strip()
                self.memory.add_message("assistant", final_content)
                logger.info(f"Jarvis response: '{final_content}'")
                return final_content

            else:
                # Direct conversational response without tool execution
                self.memory.add_message("assistant", raw_content)
                logger.info(f"Jarvis response: '{raw_content}'")
                return raw_content

        except httpx.ConnectError:
            err_msg = "Ollama servisine bağlanılamadı. Lütfen 'ollama serve' komutunun çalıştığından emin olun."
            logger.error(err_msg)
            return err_msg
        except Exception as e:
            err_msg = f"İşlem sırasında bir hata oluştu: {str(e)}"
            logger.error(err_msg)
            return err_msg

    async def think_and_stream(self, user_input: str) -> AsyncGenerator[str, None]:
        """Process user input with sentence-level streaming.

        Yields individual sentences as soon as they are completed,
        reducing time-to-first-voice to ~1 second.
        """
        clean_input = user_input.strip()
        if not clean_input:
            return

        logger.info(f"User query (stream): '{clean_input}'")
        self.memory.add_message("user", clean_input)

        tools_schema = registry.get_ollama_tools()

        payload = {
            "model": self.model,
            "messages": self.memory.get_messages(),
            "tools": tools_schema,
            "stream": False,
            "options": {
                "temperature": settings.LLM_TEMPERATURE,
            },
        }

        try:
            # Turn 1: Quick check for tools or direct response (qwen2.5:3b takes ~0.2s - 0.3s)
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(self.chat_endpoint, json=payload)
                response.raise_for_status()
                data = response.json()

            message = data.get("message", {})
            raw_content = message.get("content", "").strip()
            tool_calls = message.get("tool_calls", [])

            detected_calls = self._extract_tool_calls(tool_calls, raw_content)

            if detected_calls:
                logger.info(f"Model triggered {len(detected_calls)} tool call(s).")
                self.memory.add_tool_call(detected_calls, content=raw_content)

                for call in detected_calls:
                    fn = call.get("function", {})
                    fn_name = fn.get("name")
                    fn_args = fn.get("arguments", {})

                    if isinstance(fn_args, str):
                        try:
                            fn_args = json.loads(fn_args)
                        except Exception:
                            fn_args = {}

                    logger.info(f"Executing tool '{fn_name}' with args {fn_args}")
                    tool_output = registry.execute(fn_name, **fn_args)
                    logger.info(f"Tool '{fn_name}' output: {tool_output}")
                    self.memory.add_tool_result(tool_name=fn_name, result=tool_output)

                # Turn 2: Stream follow-up response from LLM
                followup_payload = {
                    "model": self.model,
                    "messages": self.memory.get_messages(),
                    "stream": True,
                    "options": {
                        "temperature": settings.LLM_TEMPERATURE,
                    },
                }

                accumulated_parts: List[str] = []
                buffer = ""

                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    async with client.stream("POST", self.chat_endpoint, json=followup_payload) as stream_resp:
                        stream_resp.raise_for_status()
                        async for line in stream_resp.aiter_lines():
                            if not line.strip():
                                continue
                            try:
                                chunk_json = json.loads(line)
                                token = chunk_json.get("message", {}).get("content", "")
                                if token:
                                    buffer += token
                                    sentences, buffer = split_sentences_from_buffer(buffer)
                                    for s in sentences:
                                        accumulated_parts.append(s)
                                        yield s
                            except Exception:
                                pass

                if buffer.strip():
                    accumulated_parts.append(buffer.strip())
                    yield buffer.strip()

                final_text = " ".join(accumulated_parts).strip()
                self.memory.add_message("assistant", final_text)
                logger.info(f"Jarvis streamed response (after tool): '{final_text}'")

            else:
                # Direct conversational response without tool calling
                self.memory.add_message("assistant", raw_content)
                logger.info(f"Jarvis response: '{raw_content}'")
                sentences, leftover = split_sentences_from_buffer(raw_content)
                if leftover.strip():
                    sentences.append(leftover.strip())
                for s in sentences:
                    yield s

        except httpx.ConnectError:
            err_msg = "Ollama servisine bağlanılamadı. Lütfen 'ollama serve' komutunun çalıştığından emin olun."
            logger.error(err_msg)
            yield err_msg
        except Exception as e:
            err_msg = f"İşlem sırasında bir hata oluştu: {str(e)}"
            logger.error(err_msg)
            yield err_msg


    def _extract_tool_calls(self, standard_tool_calls: Any, content: str) -> List[Dict[str, Any]]:
        """Extract tool calls from standard tool_calls list or raw JSON content."""
        extracted: List[Dict[str, Any]] = []

        # 1. Check standard Ollama tool_calls field
        if standard_tool_calls and isinstance(standard_tool_calls, list):
            for tc in standard_tool_calls:
                if isinstance(tc, dict) and "function" in tc:
                    extracted.append(tc)

        if extracted:
            return extracted

        # 2. Check if content itself is a JSON object with name & arguments
        if content.startswith("{") and content.endswith("}"):
            try:
                data = json.loads(content)
                if isinstance(data, dict) and "name" in data and "arguments" in data:
                    extracted.append({"function": {"name": data["name"], "arguments": data["arguments"]}})
                    return extracted
            except Exception:
                pass

        # 3. Check for embedded markdown json block ```json { "name": ... } ```
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(1))
                if isinstance(data, dict) and "name" in data:
                    args = data.get("arguments", {})
                    extracted.append({"function": {"name": data["name"], "arguments": args}})
                    return extracted
            except Exception:
                pass

        return extracted
