# ai_brain.py
# Developed by Abdulrahman Shaalan

import json
import os
import urllib.request
from typing import List, Optional


class SarasAIBrain:
    """
    SARAS AI Brain.

    Providers:
    1. Ollama (local, default) - nothing leaves the machine
    2. OpenRouter (cloud) - used only if SARAS_AI_PROVIDER=openrouter,
       or as a fallback when Ollama is unavailable and an API key is set

    Rules:
    - Always answer in English only.
    - Use camera context only for scene/vision questions.
    - Use general AI for knowledge, coding, explanations, summaries, and ideas.
    """

    def __init__(self, model: Optional[str] = None):
        self.provider = os.getenv("SARAS_AI_PROVIDER", "ollama").lower().strip()

        self.openrouter_api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        self.openrouter_model = os.getenv(
            "OPENROUTER_MODEL",
            "meta-llama/llama-3.1-8b-instruct:free",
        ).strip()
        self.openrouter_url = "https://openrouter.ai/api/v1/chat/completions"

        self.ollama_requested_model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
        self.ollama_model = self.ollama_requested_model
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        self.last_error = None
        self.active_provider = None

    def _post_json(
        self,
        url: str,
        payload: dict,
        headers: Optional[dict] = None,
        timeout: int = 120,
    ) -> dict:
        data = json.dumps(payload).encode("utf-8")

        request = urllib.request.Request(
            url,
            data=data,
            headers=headers or {"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _get_json(self, url: str, timeout: int = 5) -> dict:
        request = urllib.request.Request(url, method="GET")

        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _is_scene_question(self, user_message: str) -> bool:
        text = (user_message or "").lower().strip()

        scene_keywords = [
            "what do you see",
            "describe the scene",
            "describe scene",
            "analyze scene",
            "analyze view",
            "camera",
            "live vision",
            "visible",
            "main object",
            "how many people",
            "how many objects",
            "count people",
            "count objects",
            "where is the person",
            "where is the object",
            "is there a person",
            "do you see a person",
            "focus",
            "tracking",
            "track",
            "what changed",
            "memory",
            "remember",
            "snapshot",
            "read text",
        ]

        return any(keyword in text for keyword in scene_keywords)

    def _is_coding_question(self, user_message: str) -> bool:
        text = (user_message or "").lower().strip()

        coding_keywords = [
            "code",
            "python",
            "javascript",
            "html",
            "css",
            "java",
            "c++",
            "c#",
            "php",
            "sql",
            "flask",
            "django",
            "react",
            "program",
            "script",
            "function",
            "class",
            "algorithm",
            "debug",
            "fix code",
            "fix this",
            "calculator",
            "api",
            "website",
            "web app",
            "application",
        ]

        return any(keyword in text for keyword in coding_keywords)

    def _build_system_prompt(self, user_message: str) -> str:
        is_coding = self._is_coding_question(user_message)

        system_prompt = """
You are SARAS AI Hub, a smart AI assistant connected to a robot-brain project.

Critical language rule:
- Always answer in English only.
- Even if the user writes in another language, reply in English only.

Main rules:
- Answer any safe user question: general knowledge, explanations, coding, ideas, planning, summaries, and simple problem solving.
- Do not force answers to be about the camera.
- Use camera context only when the user clearly asks about the live scene, objects, focus, tracking, or memory.
- Do not claim physical movement unless a real robot body or motor controller is connected.
- Keep the answer clear, practical, and not too long.
- Do not invent facts.
- If you are unsure about a factual detail, say you are not fully sure.
- For current or time-sensitive facts, mention that the information may need verification.
- Do not provide code unless the user asks for code or programming help.

Known verified facts:
- If the user asks about "Ittihad Club", "Al Ittihad", "Al-Ittihad Club", or "Ittihad Club in Saudi Arabia", assume they mean Al-Ittihad Club of Jeddah, Saudi Arabia unless they specify another country.
- Al-Ittihad Club of Jeddah is based in Jeddah, Saudi Arabia.
- It was founded in 1927.
- It is one of Saudi Arabia's oldest and most successful sports clubs.
- It is commonly associated with nicknames such as "The Tigers" and "Al-Amid".
- It won the AFC Champions League in 2004 and 2005.
- Do not confuse it with Al Ahly, Sudanese clubs, Egyptian clubs, or clubs based in Khartoum.
"""

        if is_coding:
            system_prompt += """
Coding mode:
- The user is asking for programming help.
- Provide working code directly.
- Use the programming language requested by the user.
- If the request is vague, give a simple useful example.
- Add a short explanation after the code.
"""

        return system_prompt.strip()

    def _build_messages(
        self,
        user_message: str,
        scene_summary: Optional[str],
        focus_target: Optional[str],
        memory_summary: Optional[str],
    ) -> list:
        user_message = user_message or ""
        scene_summary = scene_summary or "No current scene summary is available."
        focus_target = focus_target or "None"
        memory_summary = memory_summary or "No memory summary is available."

        is_scene = self._is_scene_question(user_message)
        system_prompt = self._build_system_prompt(user_message)

        if is_scene:
            user_prompt = f"""
User request:
{user_message}

SARAS live scene context:
{scene_summary}

SARAS current focus target:
{focus_target}

SARAS memory context:
{memory_summary}
"""
        else:
            user_prompt = f"""
User request:
{user_message}

No camera context is needed for this request.
Answer using general knowledge, reasoning, and the user's request only.
"""

        return [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt.strip(),
            },
        ]

    def _build_ollama_prompt(
        self,
        user_message: str,
        scene_summary: Optional[str],
        focus_target: Optional[str],
        memory_summary: Optional[str],
    ) -> str:
        messages = self._build_messages(
            user_message=user_message,
            scene_summary=scene_summary,
            focus_target=focus_target,
            memory_summary=memory_summary,
        )

        return f"{messages[0]['content']}\n\n{messages[1]['content']}"

    def _answer_openrouter(
        self,
        user_message: str,
        scene_summary: Optional[str],
        focus_target: Optional[str],
        memory_summary: Optional[str],
    ) -> str:
        if not self.openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set.")

        messages = self._build_messages(
            user_message=user_message,
            scene_summary=scene_summary,
            focus_target=focus_target,
            memory_summary=memory_summary,
        )

        payload = {
            "model": self.openrouter_model,
            "messages": messages,
            "temperature": 0.15,
            "max_tokens": 900,
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "HTTP-Referer": "http://localhost:5001",
            "X-Title": "SARAS AI Hub",
        }

        result = self._post_json(
            url=self.openrouter_url,
            payload=payload,
            headers=headers,
            timeout=120,
        )

        choices = result.get("choices", [])

        if not choices:
            raise RuntimeError(f"OpenRouter returned no choices: {result}")

        message = choices[0].get("message", {})
        content = message.get("content", "")

        if not content:
            raise RuntimeError(f"OpenRouter returned empty content: {result}")

        return content.strip()

    def _installed_ollama_models(self) -> List[str]:
        try:
            result = self._get_json(
                f"{self.ollama_base_url}/api/tags",
                timeout=5,
            )

            models = result.get("models", [])
            names = []

            for item in models:
                name = item.get("name")
                if name:
                    names.append(name)

            return names

        except Exception as exc:
            self.last_error = str(exc)
            return []

    def _select_ollama_model(self) -> Optional[str]:
        installed = self._installed_ollama_models()

        if not installed:
            return None

        if self.ollama_requested_model in installed:
            self.ollama_model = self.ollama_requested_model
            return self.ollama_model

        preferred_order = [
            "qwen2.5:3b",
            "qwen2.5-coder:3b",
            "gemma3:1b",
            "llama3.2:3b",
            "llama3.2:1b",
        ]

        for model_name in preferred_order:
            if model_name in installed:
                self.ollama_model = model_name
                return self.ollama_model

        self.ollama_model = installed[0]
        return self.ollama_model

    def _answer_ollama(
        self,
        user_message: str,
        scene_summary: Optional[str],
        focus_target: Optional[str],
        memory_summary: Optional[str],
    ) -> str:
        selected_model = self._select_ollama_model()

        if not selected_model:
            raise RuntimeError(
                "No Ollama model is installed. Run: ollama pull qwen2.5:3b"
            )

        prompt = self._build_ollama_prompt(
            user_message=user_message,
            scene_summary=scene_summary,
            focus_target=focus_target,
            memory_summary=memory_summary,
        )

        payload = {
            "model": selected_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.15,
                "top_p": 0.9,
                "num_predict": 700,
            },
        }

        result = self._post_json(
            url=f"{self.ollama_base_url}/api/generate",
            payload=payload,
            headers={"Content-Type": "application/json"},
            timeout=120,
        )

        answer = result.get("response", "").strip()

        if not answer:
            raise RuntimeError(f"Ollama returned empty response: {result}")

        return answer

    def answer(
        self,
        user_message: str,
        scene_summary: Optional[str] = None,
        focus_target: Optional[str] = None,
        memory_summary: Optional[str] = None,
    ) -> str:
        provider = self.provider

        if provider == "openrouter":
            try:
                self.active_provider = "openrouter"
                return self._answer_openrouter(
                    user_message=user_message,
                    scene_summary=scene_summary,
                    focus_target=focus_target,
                    memory_summary=memory_summary,
                )

            except Exception as exc:
                self.last_error = f"OpenRouter error: {exc}"

                try:
                    self.active_provider = "ollama_fallback"
                    return self._answer_ollama(
                        user_message=user_message,
                        scene_summary=scene_summary,
                        focus_target=focus_target,
                        memory_summary=memory_summary,
                    )

                except Exception as fallback_exc:
                    self.last_error += f" | Ollama fallback error: {fallback_exc}"
                    return f"AI connection error: {self.last_error}"

        if provider == "ollama":
            try:
                self.active_provider = "ollama"
                return self._answer_ollama(
                    user_message=user_message,
                    scene_summary=scene_summary,
                    focus_target=focus_target,
                    memory_summary=memory_summary,
                )

            except Exception as exc:
                self.last_error = f"Ollama error: {exc}"

                # Cloud fallback only when the user has configured an API key.
                if not self.openrouter_api_key:
                    return (
                        "AI connection error: Ollama is not reachable. "
                        "Start it with 'ollama serve' and pull a model, e.g. "
                        f"'ollama pull {self.ollama_requested_model}'."
                    )

                try:
                    self.active_provider = "openrouter_fallback"
                    return self._answer_openrouter(
                        user_message=user_message,
                        scene_summary=scene_summary,
                        focus_target=focus_target,
                        memory_summary=memory_summary,
                    )

                except Exception as fallback_exc:
                    self.last_error += f" | OpenRouter fallback error: {fallback_exc}"
                    return f"AI connection error: {self.last_error}"

        try:
            self.active_provider = "openrouter"
            return self._answer_openrouter(
                user_message=user_message,
                scene_summary=scene_summary,
                focus_target=focus_target,
                memory_summary=memory_summary,
            )

        except Exception as exc:
            self.last_error = f"OpenRouter error: {exc}"

            try:
                self.active_provider = "ollama_fallback"
                return self._answer_ollama(
                    user_message=user_message,
                    scene_summary=scene_summary,
                    focus_target=focus_target,
                    memory_summary=memory_summary,
                )

            except Exception as fallback_exc:
                self.last_error += f" | Ollama fallback error: {fallback_exc}"
                return f"AI connection error: {self.last_error}"

    def status(self) -> dict:
        installed_models = self._installed_ollama_models()

        return {
            "available": True,
            "active_provider": self.active_provider,
            "selected_provider": self.provider,
            "openrouter_model": self.openrouter_model,
            "openrouter_configured": bool(self.openrouter_api_key),
            "ollama_requested_model": self.ollama_requested_model,
            "ollama_active_model": self.ollama_model,
            "ollama_installed_models": installed_models,
            "language": "English only",
            "last_error": self.last_error,
        }