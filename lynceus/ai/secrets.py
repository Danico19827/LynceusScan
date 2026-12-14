# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Local secret & provider-preference storage outside project files.

API keys live strictly in the user's application data directory and are
never written to ``.lynx`` projects, ``provenance.json``, or session metadata.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

PROVIDERS: dict[str, dict[str, Any]] = {
    "gemini": {
        "label": "Google Gemini",
        "default_model": "gemini-2.5-flash",
        "requires_key": True,
        "default_base_url": "https://generativelanguage.googleapis.com/v1beta",
    },
    "openai": {
        "label": "OpenAI",
        "default_model": "gpt-4o-mini",
        "requires_key": True,
        "default_base_url": "https://api.openai.com/v1",
    },
    "anthropic": {
        "label": "Anthropic Claude",
        "default_model": "claude-3-5-sonnet-latest",
        "requires_key": True,
        "default_base_url": "https://api.anthropic.com/v1",
    },
    "deepseek": {
        "label": "DeepSeek",
        "default_model": "deepseek-chat",
        "requires_key": True,
        "default_base_url": "https://api.deepseek.com/v1",
    },
    "ollama": {
        "label": "Ollama (Local)",
        "default_model": "qwen2.5:7b",
        "requires_key": False,
        "default_base_url": "http://localhost:11434/v1",
    },
}


def secrets_path() -> Path:
    """Return the user-scoped secrets file path (outside any project)."""
    override = os.environ.get("LYNCEUS_SECRETS_PATH")
    if override:
        return Path(override)
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return base / "LynceusScan" / "secrets.json"


def _read_store() -> dict[str, Any]:
    path = secrets_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_store(data: dict[str, Any]) -> None:
    path = secrets_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    if os.name != "nt":
        try:
            path.chmod(0o600)
        except OSError:
            pass


def get_api_key(provider: str) -> str:
    store = _read_store()
    keys = store.get("api_keys") or {}
    return str(keys.get(provider, "") or "")


def set_api_key(provider: str, api_key: str) -> None:
    store = _read_store()
    keys = dict(store.get("api_keys") or {})
    cleaned = api_key.strip()
    if cleaned:
        keys[provider] = cleaned
    else:
        keys.pop(provider, None)
    store["api_keys"] = keys
    _write_store(store)


def delete_api_key(provider: str) -> None:
    set_api_key(provider, "")


def has_api_key(provider: str) -> bool:
    info = PROVIDERS.get(provider)
    if info and not info.get("requires_key", True):
        return True
    return bool(get_api_key(provider))


def mask_key(api_key: str) -> str:
    if not api_key:
        return ""
    if len(api_key) <= 6:
        return "•" * len(api_key)
    return f"{'•' * 8}{api_key[-4:]}"


def get_ai_settings() -> dict[str, str]:
    """Return active AI provider, model, and base_url (never includes API keys)."""
    store = _read_store()
    provider = str(store.get("active_provider") or "gemini")
    if provider not in PROVIDERS:
        provider = "gemini"
    meta = PROVIDERS[provider]
    models = store.get("models") or {}
    urls = store.get("base_urls") or {}
    return {
        "provider": provider,
        "model": str(models.get(provider) or meta["default_model"]),
        "base_url": str(urls.get(provider) or meta["default_base_url"]),
    }


def set_ai_settings(provider: str, model: str = "", base_url: str = "") -> None:
    if provider not in PROVIDERS:
        raise ValueError(f"Unsupported provider: {provider}")
    store = _read_store()
    store["active_provider"] = provider
    if model.strip():
        models = dict(store.get("models") or {})
        models[provider] = model.strip()
        store["models"] = models
    if base_url.strip():
        urls = dict(store.get("base_urls") or {})
        urls[provider] = base_url.strip().rstrip("/")
        store["base_urls"] = urls
    _write_store(store)


def get_proxy_password() -> str:
    """Return stored corporate proxy password from secrets.json (never logged)."""
    store = _read_store()
    net = store.get("network") or {}
    return str(net.get("proxy_password") or "")


def set_proxy_password(password: str) -> None:
    """Persist or clear the corporate proxy password inside user secrets.json."""
    store = _read_store()
    net = dict(store.get("network") or {})
    if password:
        net["proxy_password"] = password
    else:
        net.pop("proxy_password", None)
    if net:
        store["network"] = net
    else:
        store.pop("network", None)
    _write_store(store)
