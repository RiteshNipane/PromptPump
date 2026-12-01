"""Small non-streaming Ollama client used only for intent classification."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import requests


class IntentOllamaError(RuntimeError):
    """The local Ollama service could not classify a prompt."""


class IntentOllamaClient:
    """Minimal Ollama API client; keeps classification separate from compilation."""

    def __init__(self, endpoint: str = "http://localhost:11434", timeout: float = 30.0) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout

    def list_models(self) -> list[str]:
        try:
            response = requests.get(f"{self.endpoint}/api/tags", timeout=min(self.timeout, 10.0))
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Ollama model response must be an object")
            models = payload.get("models", [])
            if not isinstance(models, list):
                raise ValueError("models must be a list")
            return [entry["name"] for entry in models if isinstance(entry, dict) and isinstance(entry.get("name"), str)]
        except (requests.RequestException, ValueError, KeyError) as exc:
            raise IntentOllamaError(
                f"Cannot list Ollama models at {self.endpoint}. Is Ollama running?"
            ) from exc

    def chat(self, model: str, messages: list[dict[str, str]], schema: dict[str, Any]) -> str:
        """Request one JSON response, with JSON-mode fallback for older Ollama servers."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "format": schema,
            # Classification results are compact; bound generation so a verbose model cannot
            # turn a short routing decision into a long, user-blocking response.
            "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 256},
            "keep_alive": "2m",
        }
        try:
            response = requests.post(
                f"{self.endpoint}/api/chat", json=payload, timeout=self.timeout
            )
            if response.status_code == 400 and any(
                word in response.text.lower() for word in ("format", "schema", "json")
            ):
                payload["format"] = "json"
                response = requests.post(
                    f"{self.endpoint}/api/chat", json=payload, timeout=self.timeout
                )
            response.raise_for_status()
            body = response.json()
            content = body.get("message", {}).get("content")
            if not isinstance(content, str) or not content.strip():
                raise IntentOllamaError("Ollama returned an empty intent-classification response.")
            return content
        except requests.Timeout as exc:
            raise IntentOllamaError(f"Intent classification timed out after {self.timeout:g}s.") from exc
        except requests.ConnectionError as exc:
            raise IntentOllamaError(
                f"Cannot reach Ollama at {self.endpoint}. Start it with `ollama serve`."
            ) from exc
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "?"
            detail = exc.response.text[:240] if exc.response is not None else str(exc)
            raise IntentOllamaError(f"Ollama returned HTTP {status}: {detail}") from exc
        except requests.RequestException as exc:
            raise IntentOllamaError(f"Intent classification request failed: {exc}") from exc
        except (ValueError, AttributeError) as exc:
            raise IntentOllamaError("Ollama returned an invalid chat response.") from exc

    def pull(self, model: str, progress: Callable[[dict[str, Any]], None] | None = None) -> None:
        """Pull a model only when the caller has already received explicit user approval."""
        try:
            with requests.post(
                f"{self.endpoint}/api/pull",
                json={"name": model, "stream": True},
                stream=True,
                timeout=(5.0, None),
            ) as response:
                response.raise_for_status()
                for chunk in response.iter_lines():
                    if not chunk:
                        continue
                    data = json.loads(chunk)
                    if not isinstance(data, dict):
                        raise ValueError("model-download response must be an object")
                    if "error" in data:
                        raise IntentOllamaError(str(data["error"]))
                    if progress:
                        progress(data)
        except requests.RequestException as exc:
            raise IntentOllamaError(f"Could not download Ollama model '{model}'.") from exc
        except ValueError as exc:
            raise IntentOllamaError("Ollama returned an invalid model-download response.") from exc
