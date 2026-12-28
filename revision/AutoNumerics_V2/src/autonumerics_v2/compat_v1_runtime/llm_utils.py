import json
import os
import threading
import urllib.error
import urllib.request
from typing import Any


DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 4096
DEFAULT_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT")

PRICING_SNAPSHOT_DATE = "2026-04-27"

# USD per 1M tokens. Unknown models still report token usage, but cost is left
# unestimated unless a matching rate is added here or via LLM_PRICE_OVERRIDES_JSON.
DEFAULT_PRICE_RATES_PER_MILLION: dict[str, dict[str, float]] = {
    "openai:gpt-4.1-mini": {"input": 0.40, "cached_input": 0.10, "output": 1.60},
    "openai:gpt-4.1-nano": {"input": 0.10, "cached_input": 0.025, "output": 0.40},
    "openai:gpt-4.1": {"input": 2.00, "cached_input": 0.50, "output": 8.00},
    "anthropic:claude-3-7-sonnet": {"input": 3.00, "output": 15.00},
    "anthropic:claude-3.7-sonnet": {"input": 3.00, "output": 15.00},
    "google:gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "google:models/gemini-2.5-pro": {"input": 1.25, "output": 10.00},
}

_COST_LOCK = threading.Lock()
_COST_CALLS: list[dict[str, Any]] = []


def _load_price_rates() -> dict[str, dict[str, float]]:
    rates = {key: value.copy() for key, value in DEFAULT_PRICE_RATES_PER_MILLION.items()}
    raw = os.getenv("LLM_PRICE_OVERRIDES_JSON")
    if not raw:
        return rates
    try:
        overrides = json.loads(raw)
    except json.JSONDecodeError:
        return rates
    if not isinstance(overrides, dict):
        return rates
    for key, value in overrides.items():
        if isinstance(key, str) and isinstance(value, dict):
            cleaned = {k: float(v) for k, v in value.items() if k in {"input", "cached_input", "cache_write", "output"}}
            if cleaned:
                rates[key.lower()] = cleaned
    return rates


def _pricing_key(provider: str, model: str) -> str:
    return f"{provider.lower()}:{model.lower()}"


def _find_price_rate(provider: str, model: str) -> tuple[str | None, dict[str, float] | None]:
    key = _pricing_key(provider, model)
    rates = _load_price_rates()
    if key in rates:
        return key, rates[key]

    matches = [(rate_key, rate) for rate_key, rate in rates.items() if key.startswith(rate_key)]
    if matches:
        return max(matches, key=lambda item: len(item[0]))
    return None, None


def _estimate_cost_usd(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> tuple[float | None, str | None]:
    matched_key, rate = _find_price_rate(provider, model)
    if not rate:
        return None, None

    uncached_input_tokens = max(input_tokens - cached_input_tokens - cache_write_tokens, 0)
    cost = (
        uncached_input_tokens * rate.get("input", 0.0)
        + cached_input_tokens * rate.get("cached_input", rate.get("input", 0.0))
        + cache_write_tokens * rate.get("cache_write", rate.get("input", 0.0))
        + output_tokens * rate.get("output", 0.0)
    ) / 1_000_000.0
    return cost, matched_key


def _record_api_usage(
    provider: str,
    model: str,
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: int | None = None,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> None:
    if total_tokens is None:
        total_tokens = input_tokens + output_tokens
    estimated_cost_usd, pricing_key = _estimate_cost_usd(
        provider,
        model,
        input_tokens,
        output_tokens,
        cached_input_tokens=cached_input_tokens,
        cache_write_tokens=cache_write_tokens,
    )
    record = {
        "provider": provider,
        "model": model,
        "input_tokens": int(input_tokens or 0),
        "cached_input_tokens": int(cached_input_tokens or 0),
        "cache_write_tokens": int(cache_write_tokens or 0),
        "output_tokens": int(output_tokens or 0),
        "total_tokens": int(total_tokens or 0),
        "estimated_cost_usd": estimated_cost_usd,
        "pricing_key": pricing_key,
    }
    with _COST_LOCK:
        _COST_CALLS.append(record)


def reset_api_cost_tracker() -> None:
    with _COST_LOCK:
        _COST_CALLS.clear()


def get_api_cost_report() -> dict[str, Any]:
    with _COST_LOCK:
        calls = [call.copy() for call in _COST_CALLS]

    totals = {
        "requests": len(calls),
        "input_tokens": sum(call["input_tokens"] for call in calls),
        "cached_input_tokens": sum(call["cached_input_tokens"] for call in calls),
        "cache_write_tokens": sum(call["cache_write_tokens"] for call in calls),
        "output_tokens": sum(call["output_tokens"] for call in calls),
        "total_tokens": sum(call["total_tokens"] for call in calls),
        "estimated_cost_usd": (
            None if any(call["estimated_cost_usd"] is None for call in calls)
            else sum(call["estimated_cost_usd"] for call in calls)
        ),
        "known_cost_subtotal_usd": sum(call["estimated_cost_usd"] or 0.0 for call in calls),
        "unestimated_requests": sum(1 for call in calls if call["estimated_cost_usd"] is None),
    }

    by_model: dict[str, dict[str, Any]] = {}
    for call in calls:
        key = _pricing_key(call["provider"], call["model"])
        item = by_model.setdefault(
            key,
            {
                "provider": call["provider"],
                "model": call["model"],
                "requests": 0,
                "input_tokens": 0,
                "cached_input_tokens": 0,
                "cache_write_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "unestimated_requests": 0,
                "pricing_key": call["pricing_key"],
            },
        )
        item["requests"] += 1
        item["input_tokens"] += call["input_tokens"]
        item["cached_input_tokens"] += call["cached_input_tokens"]
        item["cache_write_tokens"] += call["cache_write_tokens"]
        item["output_tokens"] += call["output_tokens"]
        item["total_tokens"] += call["total_tokens"]
        if call["estimated_cost_usd"] is None:
            item["unestimated_requests"] += 1
        else:
            item["estimated_cost_usd"] += call["estimated_cost_usd"]

    for item in by_model.values():
        item["known_cost_subtotal_usd"] = item["estimated_cost_usd"]
        if item["unestimated_requests"]:
            item["estimated_cost_usd"] = None

    return {
        "pricing_snapshot_date": PRICING_SNAPSHOT_DATE,
        "pricing_note": (
            "Estimated from API usage metadata and built-in per-1M-token rates. "
            "Override or extend rates with LLM_PRICE_OVERRIDES_JSON."
        ),
        "totals": totals,
        "by_model": sorted(by_model.values(), key=lambda item: item["estimated_cost_usd"], reverse=True),
        "calls": calls,
    }


def format_api_cost_report(report: dict[str, Any] | None = None, prefix: str = "[API Cost]") -> str:
    report = report or get_api_cost_report()
    totals = report.get("totals", {})
    lines = [
        (
            f"{prefix} requests={totals.get('requests', 0)} "
            f"input={totals.get('input_tokens', 0)} "
            f"cached_input={totals.get('cached_input_tokens', 0)} "
            f"output={totals.get('output_tokens', 0)} "
            f"total_tokens={totals.get('total_tokens', 0)} "
            f"estimated_cost=${totals.get('estimated_cost_usd', 0.0):.6f}"
        )
    ]
    if totals.get("unestimated_requests"):
        lines.append(f"{prefix} unestimated_requests={totals['unestimated_requests']} (missing pricing rate)")
    for item in report.get("by_model", []):
        lines.append(
            f"{prefix} {item.get('provider')}:{item.get('model')} "
            f"requests={item.get('requests', 0)} "
            f"tokens={item.get('total_tokens', 0)} "
            f"estimated_cost=${item.get('estimated_cost_usd', 0.0):.6f}"
        )
    return "\n".join(lines)


def _is_openai_reasoning_model(model: str) -> bool:
    model_lower = model.lower()
    return model_lower.startswith(("gpt-5", "o1", "o3", "o4"))


def _normalize_reasoning_effort(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in ("", "none", "off", "false", "0"):
        return None
    return normalized


def _infer_provider(model: str, provider: str | None = None) -> str:
    if provider:
        return provider.lower()

    model_lower = model.lower()
    env_provider = os.getenv("LLM_PROVIDER")
    if env_provider:
        return env_provider.lower()
    if model_lower.startswith(("gpt", "o1", "o3", "o4")):
        return "openai"
    if model_lower.startswith("claude"):
        return "anthropic"
    if model_lower.startswith("gemini"):
        return "google"
    raise ValueError(
        f"Could not infer provider from model '{model}'. "
        "Pass provider='openai' | 'anthropic' | 'google' or set LLM_PROVIDER."
    )


def get_model_for_stage(stage: str, default_model: str) -> str:
    """
    Resolve a model name for a pipeline stage.

    Precedence:
    1. LLM_MODEL_<STAGE>
    2. LLM_MODEL
    3. provided default_model
    """
    stage_key = f"LLM_MODEL_{stage.upper()}"
    return os.getenv(stage_key) or os.getenv("LLM_MODEL") or default_model


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM HTTP {e.code} error from {url}: {err_body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Could not reach {url}: {e}") from e

    try:
        return json.loads(body)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Provider returned non-JSON response: {body[:500]}") from e


def _call_openai(
    system_prompt: str,
    user_prompt: str,
    model: str,
    temperature: float,
    max_tokens: int,
    response_format: dict[str, Any] | None = None,
    reasoning_effort: str | None = None,
) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY for OpenAI provider.")

    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    is_reasoning_model = _is_openai_reasoning_model(model)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if is_reasoning_model:
        payload["max_completion_tokens"] = max_tokens
        normalized_effort = _normalize_reasoning_effort(reasoning_effort)
        if normalized_effort:
            payload["reasoning_effort"] = normalized_effort
    else:
        payload["temperature"] = temperature
        payload["max_tokens"] = max_tokens
    if response_format is not None:
        payload["response_format"] = response_format
    data = _post_json(
        f"{base_url}/chat/completions",
        payload,
        headers={"Authorization": f"Bearer {api_key}"},
    )
    usage = data.get("usage") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    _record_api_usage(
        "openai",
        model,
        input_tokens=usage.get("prompt_tokens", 0),
        output_tokens=usage.get("completion_tokens", 0),
        total_tokens=usage.get("total_tokens"),
        cached_input_tokens=prompt_details.get("cached_tokens", 0),
    )
    try:
        choice = data["choices"][0]
        content = choice["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(
                "OpenAI returned no text for the requested model "
                f"{model!r} (finish_reason={choice.get('finish_reason')!r}, "
                f"completion_tokens={usage.get('completion_tokens')!r})."
            )
        return content
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"Unexpected OpenAI response format: {json.dumps(data)[:1000]}") from e


def _call_anthropic(system_prompt: str, user_prompt: str, model: str, temperature: float, max_tokens: int) -> str:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("Missing ANTHROPIC_API_KEY for Anthropic provider.")

    payload = {
        "model": model,
        "system": system_prompt,
        "messages": [
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = _post_json(
        "https://api.anthropic.com/v1/messages",
        payload,
        headers={
            "x-api-key": api_key,
            "anthropic-version": os.getenv("ANTHROPIC_VERSION", "2023-06-01"),
        },
    )
    usage = data.get("usage") or {}
    input_tokens = int(usage.get("input_tokens", 0) or 0)
    cache_read_tokens = int(usage.get("cache_read_input_tokens", 0) or 0)
    cache_write_tokens = int(usage.get("cache_creation_input_tokens", 0) or 0)
    _record_api_usage(
        "anthropic",
        model,
        input_tokens=input_tokens + cache_read_tokens + cache_write_tokens,
        output_tokens=usage.get("output_tokens", 0),
        cached_input_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
    )
    try:
        blocks = data["content"]
        text_parts = [block.get("text", "") for block in blocks if isinstance(block, dict) and block.get("type") == "text"]
        return "".join(text_parts).strip()
    except Exception as e:
        raise RuntimeError(f"Unexpected Anthropic response format: {json.dumps(data)[:1000]}") from e


def _call_google(system_prompt: str, user_prompt: str, model: str, temperature: float, max_tokens: int) -> str:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GOOGLE_API_KEY or GEMINI_API_KEY for Google provider.")

    model_name = model if "/" in model else f"models/{model}"
    payload = {
        "system_instruction": {
            "parts": [{"text": system_prompt}],
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": user_prompt}],
            }
        ],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    data = _post_json(
        f"https://generativelanguage.googleapis.com/v1beta/{model_name}:generateContent?key={api_key}",
        payload,
        headers={},
    )
    usage = data.get("usageMetadata") or {}
    prompt_tokens = int(usage.get("promptTokenCount", 0) or 0)
    output_tokens = int(usage.get("candidatesTokenCount", 0) or 0) + int(usage.get("thoughtsTokenCount", 0) or 0)
    _record_api_usage(
        "google",
        model_name,
        input_tokens=prompt_tokens,
        output_tokens=output_tokens,
        total_tokens=usage.get("totalTokenCount"),
        cached_input_tokens=usage.get("cachedContentTokenCount", 0),
    )
    try:
        candidates = data["candidates"]
        parts = candidates[0]["content"]["parts"]
        return "".join(part.get("text", "") for part in parts if isinstance(part, dict)).strip()
    except Exception as e:
        raise RuntimeError(f"Unexpected Google/Gemini response format: {json.dumps(data)[:1000]}") from e


def call_llm(
    system_prompt: str,
    user_prompt: str,
    model: str = "gpt-4.1",
    *,
    provider: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    response_format: dict[str, Any] | None = None,
    reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
) -> str:
    """
    Provider-agnostic LLM wrapper.

    Supported providers:
    - openai   via OPENAI_API_KEY
    - anthropic via ANTHROPIC_API_KEY
    - google   via GOOGLE_API_KEY or GEMINI_API_KEY

    Provider is inferred from model name by default:
    - gpt-* / o*      -> openai
    - claude-*        -> anthropic
    - gemini-*        -> google
    """
    resolved_provider = _infer_provider(model, provider=provider)
    if resolved_provider == "openai":
        return _call_openai(
            system_prompt,
            user_prompt,
            model,
            temperature,
            max_tokens,
            response_format=response_format,
            reasoning_effort=reasoning_effort,
        )
    if resolved_provider == "anthropic":
        return _call_anthropic(system_prompt, user_prompt, model, temperature, max_tokens)
    if resolved_provider in ("google", "gemini"):
        return _call_google(system_prompt, user_prompt, model, temperature, max_tokens)
    raise ValueError(f"Unsupported provider '{resolved_provider}'.")
