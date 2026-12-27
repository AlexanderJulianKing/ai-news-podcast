import anthropic
import httpx

import newscaster.config as _config
from newscaster.logging import print_and_write
from newscaster.llm.errors import (
    LLMMalformedResponseError,
    classify,
)


_ANTHROPIC_PRICING_PER_MTOK = {
    # Opus 5.6: same rates as Opus 5.5 (platform.claude.com pricing page, checked 2026-12-21).
    "claude-opus-5-6": {
        "input": 4.00,
        "output": 20.00,
        "cache_write_5m": 5.00,
        "cache_write_1h": 8.00,
        "cache_read": 0.20,
    },
    # Opus 5.5: $4/$20 is the OpenRouter list price (2026-09-22); the cache rates assume the usual
    # 1.25x / 2x / 0.1x multipliers and are not verified.
    "claude-opus-5-5": {
        "input": 4.00,
        "output": 20.00,
        "cache_write_5m": 5.00,
        "cache_write_1h": 8.00,
        "cache_read": 0.20,   # 0.05x input on Opus 5.5 (Anthropic's prompt-caching docs, checked 2026-10-02)
    },
    # Sonnet 5.6 (platform.claude.com model page, checked 2026-12-27).
    "claude-sonnet-5-6": {
        "input": 2.00,
        "output": 10.00,
        "cache_write_5m": 2.50,
        "cache_write_1h": 4.00,
        "cache_read": 0.10,
    },
    # Sonnet 5.5 (platform.claude.com pricing page, checked 2026-10-18).
    "claude-sonnet-5-5": {
        "input": 2.00,
        "output": 10.00,
        "cache_write_5m": 2.50,
        "cache_write_1h": 4.00,
        "cache_read": 0.10,
    },
    # Haiku 5.5, prompts up to 100k tokens (platform.claude.com pricing page, checked 2026-10-10);
    # longer prompts cost 5x, which this table does not model.
    "claude-haiku-5-5": {
        "input": 0.10,
        "output": 0.50,
        "cache_write_5m": 0.125,
        "cache_write_1h": 0.20,
        "cache_read": 0.01,
    },
    "claude-opus-4-8": {
        "input": 5.00,
        "output": 25.00,
        "cache_write_5m": 6.25,
        "cache_write_1h": 10.00,
        "cache_read": 0.50,
    },
}


def _usage_to_dict(usage, model_to_use):
    """Normalize Anthropic usage into JSON-safe audit fields."""
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        raw = usage.model_dump()
    elif isinstance(usage, dict):
        raw = dict(usage)
    else:
        raw = {
            name: getattr(usage, name)
            for name in (
                "input_tokens",
                "output_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
                "cache_creation",
            )
            if hasattr(usage, name)
        }

    cache_creation = raw.get("cache_creation") or {}
    if hasattr(cache_creation, "model_dump"):
        cache_creation = cache_creation.model_dump()
    if not isinstance(cache_creation, dict):
        cache_creation = {}

    input_tokens = raw.get("input_tokens") or 0
    output_tokens = raw.get("output_tokens") or 0
    cache_read_tokens = raw.get("cache_read_input_tokens") or 0
    cache_creation_tokens = raw.get("cache_creation_input_tokens") or 0
    cache_write_5m_tokens = cache_creation.get("ephemeral_5m_input_tokens")
    cache_write_1h_tokens = cache_creation.get("ephemeral_1h_input_tokens")

    # Older SDKs may only expose the aggregate cache_creation_input_tokens.
    if cache_write_5m_tokens is None and cache_write_1h_tokens is None:
        cache_write_5m_tokens = cache_creation_tokens
        cache_write_1h_tokens = 0

    total_input_tokens = input_tokens + cache_read_tokens + cache_creation_tokens
    pricing = _ANTHROPIC_PRICING_PER_MTOK.get(model_to_use)
    estimated_cost = None
    if pricing:
        estimated_cost = (
            (input_tokens * pricing["input"])
            + (output_tokens * pricing["output"])
            + ((cache_write_5m_tokens or 0) * pricing["cache_write_5m"])
            + ((cache_write_1h_tokens or 0) * pricing["cache_write_1h"])
            + (cache_read_tokens * pricing["cache_read"])
        ) / 1_000_000

    return {
        "provider": "anthropic",
        "model": model_to_use,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_creation_input_tokens": cache_creation_tokens,
        "cache_read_input_tokens": cache_read_tokens,
        "cache_creation": cache_creation,
        "total_input_tokens": total_input_tokens,
        "total_tokens": total_input_tokens + output_tokens,
        "estimated_cost_usd": round(estimated_cost, 8) if estimated_cost is not None else None,
        "raw": raw,
    }


def _create_message(client, **kwargs):
    """Stream the reply and return the final Message.

    The SDK refuses non-streaming requests whose max_tokens could take over 10 minutes (32000 does) whenever the
    client timeout equals its default (600 s read, 5 s connect), and long replies are safer streamed anyway.
    """
    with client.messages.stream(**kwargs) as stream:
        return stream.get_final_message()


# Put this between the part of a prompt that repeats across calls and the part that
# changes. Claude caches everything before it for an hour (cache reads cost 5% of the
# input price on Opus 5.5 and 5.6); other providers get the marker replaced by a newline.
CACHE_BREAK = "\n<<<CACHE_BREAK>>>\n"
# Same, with the 5-minute cache: cheaper to write (1.25x input vs 2x), for repeats within minutes.
# The fact-check editor's rounds on one script come minutes apart (2026-10-18).
CACHE_BREAK_5M = "\n<<<CACHE_BREAK_5M>>>\n"


def _user_content(user_prompt):
    for marker, cache in ((CACHE_BREAK, {"type": "ephemeral", "ttl": "1h"}), (CACHE_BREAK_5M, {"type": "ephemeral"})):
        if marker in (user_prompt or ""):
            stable, changing = user_prompt.split(marker, 1)
            return [{"type": "text", "text": stable, "cache_control": cache}, {"type": "text", "text": changing}]
    return [{"type": "text", "text": user_prompt}]


def claude(user_prompt, model_to_use="claude-sonnet-4-20250514", system_prompt='You are an intelligent assistant.',
           include_usage=False, effort="high", max_tokens=32000):
    """One logical attempt against the Anthropic API.

    Raises a typed LLMError on failure; the router decides whether to retry or fall back.
    """
    max_output_tokens = max_tokens
    thinking = True

    try:
        client = anthropic.Anthropic(api_key=_config.ANTHROPIC_API_KEY, timeout=httpx.Timeout(600.0, connect=5.0))
        if thinking == False:
            message = _create_message(
                client,
                model=model_to_use,
                max_tokens=max_output_tokens,
                system=system_prompt,
                messages=[
                    {
                        "role": "user",
                        "content": _user_content(user_prompt)
                    }
                ]
            )
        else:
            message = _create_message(
                client,
                model=model_to_use,
                max_tokens=max_output_tokens,
                system=system_prompt,
                messages=[
                    {
                        "role": "user",
                        "content": _user_content(user_prompt)
                    }
                ],
                thinking={"type": "adaptive"},
                extra_body={"output_config": {"effort": effort}},
            )
    except anthropic.APIStatusError as e:
        status_code = getattr(e, 'status_code', None)
        cls = classify(e, status_code=status_code)
        raise cls(str(e), provider='anthropic', model=model_to_use, status_code=status_code) from e
    except Exception as e:
        cls = classify(e)
        raise cls(str(e), provider='anthropic', model=model_to_use) from e

    if getattr(message, "stop_reason", None) == "refusal":
        backup = _config.CLAUDE_REFUSAL_FALLBACK.get(model_to_use)
        if backup:
            print_and_write(f"LLM-REFUSAL [{model_to_use}]: refused; asking {backup}")
            return claude(user_prompt, backup, system_prompt, include_usage=include_usage, effort=effort,
                          max_tokens=max_tokens)
        raise LLMMalformedResponseError(f"Claude {model_to_use} refused the request",
                                        provider='anthropic', model=model_to_use)

    if getattr(message, "stop_reason", None) == "max_tokens":
        usage = getattr(message, "usage", None)
        output_tokens = getattr(usage, "output_tokens", None)
        if isinstance(usage, dict):
            output_tokens = usage.get("output_tokens")
        count = f" ({output_tokens} output tokens)" if output_tokens is not None else ""
        raise LLMMalformedResponseError(
            f"Claude reply hit the output cap{count}",
            provider='anthropic', model=model_to_use,
        )

    for block in message.content:
        if block.type == 'text':
            text = block.text
            if not text or not text.strip():
                raise LLMMalformedResponseError(
                    'Claude returned empty/whitespace text block',
                    provider='anthropic', model=model_to_use,
                )
            if include_usage:
                return text, _usage_to_dict(getattr(message, "usage", None), model_to_use)
            return text

    raise LLMMalformedResponseError(
        f'Claude response had no text block: {[b.type for b in message.content]}',
        provider='anthropic', model=model_to_use,
    )
