"""Client for a local llama.cpp server and its LoRA control API."""
import time

import requests

from reviewerbrain.inference import llm_client

DEFAULT_ENDPOINT = "http://127.0.0.1:8080"
DEFAULT_TIMEOUT_S = 300
LLMError = llm_client.LLMError


def _url(endpoint, route):
    """Build a route only after enforcing the loopback-only policy."""
    llm_client.validate_endpoint(endpoint)
    return endpoint.rstrip("/") + route


def _check_response(response, url):
    if response.status_code != 200:
        raise LLMError(
            f"{url} returned HTTP {response.status_code}: "
            f"{response.text[:300]}"
        )


def list_lora_adapters(endpoint=DEFAULT_ENDPOINT,
                       timeout_s=DEFAULT_TIMEOUT_S):
    """Return adapters currently loaded by the local server."""
    url = _url(endpoint, "/lora-adapters")
    try:
        response = requests.get(
            url, timeout=timeout_s, allow_redirects=False
        )
    except requests.RequestException as exc:
        raise LLMError(f"cannot reach local llama.cpp server at {url}: "
                       f"{exc}") from exc

    _check_response(response, url)
    adapters = response.json()
    if not isinstance(adapters, list):
        raise LLMError("unexpected response from /lora-adapters")
    return adapters


def configure_lora(endpoint, mode, reviewer,
                   timeout_s=DEFAULT_TIMEOUT_S):
    """Enable only the requested reviewer's adapter for LoRA modes."""
    uses_adapter = mode in ("lora", "lora_rag")
    loaded = list_lora_adapters(endpoint, timeout_s)

    if not loaded:
        if uses_adapter:
            raise LLMError(
                f"{mode} requires a loaded {reviewer} LoRA adapter; "
                "the llama.cpp server has no adapters loaded"
            )
        return {
            "active_adapter": None,
            "lora_scale": 0.0,
            "loaded_adapters": 0,
        }

    active = None
    if uses_adapter:
        marker = reviewer.lower()
        matches = [
            item for item in loaded
            if marker in str(item.get("path", ""))
            .replace("\\", "/").lower().split("/")
        ]
        if len(matches) != 1:
            raise LLMError(
                f"expected exactly one loaded LoRA adapter for "
                f"{reviewer!r}, found {len(matches)}; "
                "check the server's --lora paths"
            )
        active = matches[0]

    scales = [
        {
            "id": item["id"],
            "scale": (
                1.0 if active is not None
                and item["id"] == active["id"] else 0.0
            ),
        }
        for item in loaded
    ]

    url = _url(endpoint, "/lora-adapters")
    try:
        response = requests.post(
            url, json=scales, timeout=timeout_s,
            allow_redirects=False
        )
    except requests.RequestException as exc:
        raise LLMError(f"cannot configure LoRA adapters at {url}: "
                       f"{exc}") from exc

    _check_response(response, url)
    return {
        "active_adapter": reviewer if uses_adapter else None,
        "lora_scale": 1.0 if uses_adapter else 0.0,
        "loaded_adapters": len(loaded),
    }


def request_lora_settings(endpoint, mode, reviewer,
                          timeout_s=DEFAULT_TIMEOUT_S):
    """Build an explicit per-request adapter map without changing server state."""
    if mode not in ("base", "base_rag", "lora", "lora_rag"):
        raise ValueError(f"unknown mode {mode!r}")
    loaded = list_lora_adapters(endpoint, timeout_s)
    if not loaded:
        raise LLMError("diagnostic mode requires loaded adapters so every "
                       "request can set an explicit LoRA scale")

    uses_adapter = mode in ("lora", "lora_rag")
    active = None
    if uses_adapter:
        marker = reviewer.lower()
        matches = [
            item for item in loaded
            if marker in str(item.get("path", ""))
            .replace("\\", "/").lower().split("/")
        ]
        if len(matches) != 1:
            raise LLMError(
                f"expected exactly one loaded LoRA adapter for "
                f"{reviewer!r}, found {len(matches)}; check the server's "
                "--lora paths"
            )
        active = matches[0]

    lora = []
    for item in loaded:
        if "id" not in item:
            raise LLMError("loaded LoRA adapter is missing its server id")
        is_active = active is not None and item["id"] == active.get("id")
        lora.append({"id": item["id"],
                     "scale": 1.0 if is_active else 0.0})
    return {
        "lora": lora,
        "active_adapter": reviewer if uses_adapter else None,
        "lora_scale": 1.0 if uses_adapter else 0.0,
        "loaded_adapters": len(loaded),
    }


def chat(endpoint, model, messages, options=None,
         timeout_s=DEFAULT_TIMEOUT_S, request_lora=None):
    """Call llama.cpp's OpenAI-compatible chat-completions API."""
    url = _url(endpoint, "/v1/chat/completions")
    settings = options or {}
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
    }

    for key in (
        "temperature", "top_p", "seed", "stop",
        "frequency_penalty", "presence_penalty",
        "top_k", "min_p", "repeat_penalty",
        "cache_prompt", "timings_per_token",
    ):
        if key in settings and settings[key] is not None:
            payload[key] = settings[key]

    if request_lora is not None:
        payload["lora"] = request_lora

    if "max_tokens" in settings:
        payload["max_tokens"] = settings["max_tokens"]
    elif "num_predict" in settings:
        payload["max_tokens"] = settings["num_predict"]

    started = time.perf_counter()
    try:
        response = requests.post(
            url, json=payload, timeout=timeout_s,
            allow_redirects=False
        )
    except requests.RequestException as exc:
        raise LLMError(f"cannot reach local llama.cpp server at {url}: "
                       f"{exc}") from exc

    latency = time.perf_counter() - started
    _check_response(response, url)
    body = response.json()
    choices = body.get("choices") or []
    content = (
        choices[0].get("message", {}).get("content", "")
        if choices else ""
    )

    if not isinstance(content, str) or not content.strip():
        raise LLMError(
            f"empty completion from local llama.cpp server: "
            f"{str(body)[:300]}"
        )

    usage = body.get("usage") or {}
    usage_details = usage.get("prompt_tokens_details") or {}
    request_settings = {key: value for key, value in payload.items()
                        if key != "messages"}
    meta = {
        "backend": "llama.cpp",
        "latency_s": round(latency, 2),
        "prompt_eval_count": usage.get("prompt_tokens"),
        "eval_count": usage.get("completion_tokens"),
        "done_reason": choices[0].get("finish_reason"),
        "request_settings": request_settings,
        "server_build": body.get("system_fingerprint"),
        "server_timings": body.get("timings"),
        "prompt_tokens_cached": usage_details.get("cached_tokens"),
    }
    return content.strip(), meta
