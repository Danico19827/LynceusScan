# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Lightweight multi-provider LLM client with tool-calling (stdlib HTTP only)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from lynceus.ai.products_io import model_supports_vision
from lynceus.ai.secrets import PROVIDERS, get_ai_settings, get_api_key


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ProviderResponse:
    text: str
    tool_calls: list[ToolCall]
    raw_message: Any


class AIProviderError(RuntimeError):
    """Raised on configuration, network, or provider API failures."""


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 90) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise AIProviderError(f"HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise AIProviderError(f"Network error: {exc.reason}") from exc
    except Exception as exc:
        raise AIProviderError(str(exc)) from exc


def _call_openai_compat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> ProviderResponse:
    url = f"{base_url.rstrip('/')}/chat/completions"
    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("parameters", {"type": "object", "properties": {}}),
            },
        }
        for t in tools
    ]
    clean_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "tool" and "_image_attachment" in m:
            att = m.get("_image_attachment")
            clean_messages.append(
                {k: v for k, v in m.items() if k != "_image_attachment"}
            )
            if isinstance(att, dict) and att.get("data_b64"):
                mime = str(att.get("mime_type") or "image/png")
                b64 = str(att["data_b64"])
                t_name = str(m.get("name") or "tool")
                clean_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"[Visual preview returned by tool {t_name}]",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime};base64,{b64}"},
                            },
                        ],
                    }
                )
        else:
            clean_messages.append(m)

    payload: dict[str, Any] = {
        "model": model,
        "messages": clean_messages,
    }
    if openai_tools:
        payload["tools"] = openai_tools
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = _post_json(url, payload, headers)
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    calls: list[ToolCall] = []
    for raw_call in msg.get("tool_calls") or ():
        fn = raw_call.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except ValueError:
            args = {}
        calls.append(
            ToolCall(
                id=str(raw_call.get("id") or fn.get("name") or "call"),
                name=str(fn.get("name") or ""),
                arguments=args if isinstance(args, dict) else {},
            )
        )
    return ProviderResponse(
        text=str(msg.get("content") or ""),
        tool_calls=calls,
        raw_message=msg,
    )


def _call_gemini(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> ProviderResponse:
    url = f"{base_url.rstrip('/')}/models/{model}:generateContent?key={api_key}"
    contents: list[dict[str, Any]] = []
    for m in messages:
        role = "model" if m["role"] == "assistant" else "user"
        if m["role"] == "tool":
            parts: list[dict[str, Any]] = [
                {
                    "functionResponse": {
                        "name": m.get("name", "tool"),
                        "response": {"result": m.get("content", "")},
                    }
                }
            ]
            att = m.get("_image_attachment")
            if isinstance(att, dict) and att.get("data_b64"):
                parts.append(
                    {
                        "inlineData": {
                            "mimeType": str(att.get("mime_type") or "image/png"),
                            "data": str(att["data_b64"]),
                        }
                    }
                )
            contents.append({"role": "user", "parts": parts})
        elif m["role"] == "assistant" and m.get("_gemini_parts"):
            contents.append({"role": "model", "parts": m["_gemini_parts"]})
        else:
            contents.append({"role": role, "parts": [{"text": str(m.get("content") or "")}]})

    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
    }
    if tools:
        payload["tools"] = [
            {
                "functionDeclarations": [
                    {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                    }
                    for t in tools
                ]
            }
        ]
    data = _post_json(url, payload, {})
    cand = (data.get("candidates") or [{}])[0]
    parts = (cand.get("content") or {}).get("parts") or []
    texts: list[str] = []
    calls: list[ToolCall] = []
    for idx, part in enumerate(parts):
        if "text" in part:
            texts.append(str(part["text"]))
        if "functionCall" in part:
            fc = part["functionCall"]
            calls.append(
                ToolCall(
                    id=f"gemini_{idx}_{fc.get('name', 'call')}",
                    name=str(fc.get("name") or ""),
                    arguments=dict(fc.get("args") or {}),
                )
            )
    return ProviderResponse(text="\n".join(texts).strip(), tool_calls=calls, raw_message=parts)


def _call_anthropic(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> ProviderResponse:
    url = f"{base_url.rstrip('/')}/messages"
    anth_messages: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] == "tool":
            att = m.get("_image_attachment")
            if isinstance(att, dict) and att.get("data_b64"):
                tool_content: Any = [
                    {"type": "text", "text": str(m.get("content") or "")},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": str(att.get("mime_type") or "image/png"),
                            "data": str(att["data_b64"]),
                        },
                    },
                ]
            else:
                tool_content = str(m.get("content") or "")
            anth_messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": m.get("tool_call_id", ""),
                            "content": tool_content,
                        }
                    ],
                }
            )
        elif m["role"] == "assistant" and m.get("_anthropic_content"):
            anth_messages.append({"role": "assistant", "content": m["_anthropic_content"]})
        else:
            anth_messages.append({"role": m["role"], "content": str(m.get("content") or "")})

    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": 2048,
        "system": system_prompt,
        "messages": anth_messages,
    }
    if tools:
        payload["tools"] = [
            {
                "name": t["name"],
                "description": t.get("description", ""),
                "input_schema": t.get("parameters", {"type": "object", "properties": {}}),
            }
            for t in tools
        ]
    data = _post_json(
        url,
        payload,
        {"x-api-key": api_key, "anthropic-version": "2023-06-01"},
    )
    content = data.get("content") or []
    texts: list[str] = []
    calls: list[ToolCall] = []
    for block in content:
        btype = block.get("type")
        if btype == "text":
            texts.append(str(block.get("text") or ""))
        elif btype == "tool_use":
            calls.append(
                ToolCall(
                    id=str(block.get("id") or "tool"),
                    name=str(block.get("name") or ""),
                    arguments=dict(block.get("input") or {}),
                )
            )
    return ProviderResponse(text="\n".join(texts).strip(), tool_calls=calls, raw_message=content)


def _strip_transient_attachments(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for m in msgs:
        if isinstance(m, dict) and "_image_attachment" in m:
            cleaned.append({k: v for k, v in m.items() if k != "_image_attachment"})
        else:
            cleaned.append(m)
    return cleaned


def run_agent_turn(
    *,
    user_prompt: str,
    history: list[dict[str, Any]],
    system_prompt: str,
    tools: list[dict[str, Any]],
    tool_executor: Callable[[str, dict[str, Any]], Any],
    max_steps: int = 25,
    on_tool_event: Callable[[str, dict[str, Any], Any], None] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Execute one user turn with multi-step tool calling across any configured provider."""
    cfg = get_ai_settings()
    provider = cfg["provider"]
    model = cfg["model"]
    base_url = cfg["base_url"]
    api_key = get_api_key(provider)
    can_vision = model_supports_vision(provider, model)

    if PROVIDERS[provider].get("requires_key", True) and not api_key:
        raise AIProviderError(
            f"No API key configured for {PROVIDERS[provider]['label']}."
        )

    messages: list[dict[str, Any]] = [*history, {"role": "user", "content": user_prompt}]
    for _step in range(max_steps):
        if provider == "gemini":
            resp = _call_gemini(
                base_url=base_url,
                api_key=api_key,
                model=model,
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
            )
        elif provider == "anthropic":
            resp = _call_anthropic(
                base_url=base_url,
                api_key=api_key,
                model=model,
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
            )
        else:
            resp = _call_openai_compat(
                base_url=base_url,
                api_key=api_key,
                model=model,
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
            )

        if not resp.tool_calls:
            messages.append({"role": "assistant", "content": resp.text})
            return resp.text, _strip_transient_attachments(messages)

        if provider == "gemini":
            messages.append({"role": "assistant", "content": resp.text, "_gemini_parts": resp.raw_message})
        elif provider == "anthropic":
            messages.append({"role": "assistant", "content": resp.text, "_anthropic_content": resp.raw_message})
        else:
            messages.append(resp.raw_message)

        for tc in resp.tool_calls:
            try:
                result = tool_executor(tc.name, tc.arguments)
            except Exception as exc:
                result = {"error": str(exc)}
            attachment = None
            if isinstance(result, dict) and "_image_attachment" in result:
                result = dict(result)
                candidate = result.pop("_image_attachment", None)
                if (
                    can_vision
                    and isinstance(candidate, dict)
                    and candidate.get("data_b64")
                ):
                    attachment = candidate
            if on_tool_event is not None:
                on_tool_event(tc.name, tc.arguments, result)
            tool_msg: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": tc.id,
                "name": tc.name,
                "content": json.dumps(result, ensure_ascii=False, default=str),
            }
            if attachment is not None:
                tool_msg["_image_attachment"] = attachment
            messages.append(tool_msg)

    return (
        "Reached maximum tool steps for this request.",
        _strip_transient_attachments(messages),
    )
