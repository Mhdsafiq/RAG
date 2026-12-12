"""Local embedding generation and Ollama availability diagnostics."""

from dataclasses import dataclass, field
import shutil
from typing import Iterable

from langchain_ollama import OllamaEmbeddings
import requests

from config import DEFAULT_EMBEDDING_MODEL, OLLAMA_BASE_URL, OLLAMA_REQUEST_TIMEOUT


class OllamaConnectionError(RuntimeError):
    """Raised when the local Ollama service cannot be reached."""


class OllamaModelNotFoundError(RuntimeError):
    """Raised when a required Ollama model has not been pulled locally."""


@dataclass
class OllamaHealthStatus:
    """Diagnostic snapshot of the local Ollama installation and models."""

    cli_installed: bool
    service_running: bool
    base_url: str
    available_models: list[str] = field(default_factory=list)
    missing_models: list[str] = field(default_factory=list)
    error_message: str = ""

    @property
    def is_ready(self) -> bool:
        """Return True when Ollama is reachable and all checked models are present."""
        return self.service_running and len(self.missing_models) == 0


def is_ollama_cli_installed() -> bool:
    """Check whether the `ollama` binary is available on PATH."""
    return shutil.which("ollama") is not None


def _normalize_model_name(name: str) -> str:
    """Normalize Ollama model names for matching (`name` vs `name:latest`)."""
    cleaned = name.strip().lower()
    if ":" not in cleaned:
        return f"{cleaned}:latest"
    return cleaned


def model_is_available(target_model: str, installed_models: Iterable[str]) -> bool:
    """Return True if target_model matches one of the installed Ollama models."""
    normalized_target = _normalize_model_name(target_model)
    target_base = target_model.strip().lower()

    for installed in installed_models:
        norm_installed = _normalize_model_name(installed)
        if norm_installed == normalized_target or installed.strip().lower() == target_base:
            return True
    return False


def list_installed_models(
    base_url: str = OLLAMA_BASE_URL,
    timeout: float = OLLAMA_REQUEST_TIMEOUT,
) -> list[str]:
    """Query Ollama's local REST API for pulled models."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except requests.ConnectionError as exc:
        raise OllamaConnectionError(
            f"Cannot connect to Ollama at {base_url}. "
            "Make sure Ollama is installed and running (`ollama serve`)."
        ) from exc
    except requests.Timeout as exc:
        raise OllamaConnectionError(
            f"Timed out connecting to Ollama at {base_url} after {timeout}s."
        ) from exc
    except (requests.RequestException, ValueError) as exc:
        raise OllamaConnectionError(
            f"Unexpected response from Ollama at {base_url}: {exc}"
        ) from exc

    models = payload.get("models", [])
    return [m["name"] for m in models if isinstance(m, dict) and m.get("name")]


def check_ollama_health(
    base_url: str = OLLAMA_BASE_URL,
    required_models: Iterable[str] = (),
    timeout: float = OLLAMA_REQUEST_TIMEOUT,
) -> OllamaHealthStatus:
    """Check Ollama CLI installation, running service, and required model presence."""
    cli_installed = is_ollama_cli_installed()

    try:
        installed = list_installed_models(base_url=base_url, timeout=timeout)
    except OllamaConnectionError as exc:
        return OllamaHealthStatus(
            cli_installed=cli_installed,
            service_running=False,
            base_url=base_url,
            available_models=[],
            missing_models=list(required_models),
            error_message=str(exc),
        )

    missing = [
        model for model in required_models if not model_is_available(model, installed)
    ]

    error_message = ""
    if missing:
        pull_cmds = " && ".join(f"ollama pull {m}" for m in missing)
        error_message = (
            f"Missing required Ollama model(s): {', '.join(missing)}. "
            f"Run: {pull_cmds}"
        )

    return OllamaHealthStatus(
        cli_installed=cli_installed,
        service_running=True,
        base_url=base_url,
        available_models=installed,
        missing_models=missing,
        error_message=error_message,
    )


def ensure_model_available(
    model_name: str,
    base_url: str = OLLAMA_BASE_URL,
    timeout: float = OLLAMA_REQUEST_TIMEOUT,
) -> None:
    """Verify Ollama is running and the specified model is pulled."""
    status = check_ollama_health(
        base_url=base_url,
        required_models=[model_name],
        timeout=timeout,
    )
    if not status.service_running:
        raise OllamaConnectionError(status.error_message)
    if status.missing_models:
        raise OllamaModelNotFoundError(
            f"Ollama model '{model_name}' is not installed locally. "
            f"Install it with: ollama pull {model_name}"
        )


def format_ollama_troubleshooting(status: OllamaHealthStatus) -> str:
    """Build user-friendly troubleshooting steps when Ollama is unavailable or incomplete."""
    lines: list[str] = []
    if not status.cli_installed:
        lines.append("1. Install Ollama for Windows from https://ollama.com/download")
    if not status.service_running:
        lines.append(
            f"2. Start the Ollama service (`ollama serve` or launch the Ollama desktop app) "
            f"so it listens on `{status.base_url}`."
        )
    if status.missing_models:
        cmds = "\n".join(f"   - `ollama pull {m}`" for m in status.missing_models)
        lines.append(f"3. Pull missing model(s):\n{cmds}")
    return "\n".join(lines)


def get_embeddings_client(
    model: str = DEFAULT_EMBEDDING_MODEL,
    base_url: str = OLLAMA_BASE_URL,
) -> OllamaEmbeddings:
    """Create a local OllamaEmbeddings client."""
    return OllamaEmbeddings(model=model, base_url=base_url)

