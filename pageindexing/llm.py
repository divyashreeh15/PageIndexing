"""
LLM abstraction layer using LiteLLM for multi-provider support.
Defaults to Groq free tier (Llama 3.3 70B).
"""

import logging
import os
import time
import asyncio
import litellm
from dotenv import load_dotenv

load_dotenv()

litellm.drop_params = True
# Suppress noisy litellm info messages
litellm.suppress_debug_info = True
logging.getLogger("LiteLLM").setLevel(logging.WARNING)
logging.getLogger("litellm").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

# Request pacing — Groq free tier needs 8s, Gemini is generous (1s safety margin)
_REQUEST_DELAY = float(os.getenv("LLM_REQUEST_DELAY", os.getenv("GROQ_REQUEST_DELAY", "0")))
_last_request_time = 0.0


def _get_delay(model: str = None) -> float:
    """Get appropriate delay based on provider."""
    if _REQUEST_DELAY > 0:
        return _REQUEST_DELAY
    if model and 'groq/' in model:
        return 8.0
    if model and 'cerebras/' in model:
        return 0.0  # Cerebras has generous rate limits
    if model and 'gemini/' in model:
        return 4.0  # Gemini free tier: ~15 RPM
    return 0.5  # reduced default safety margin


def _pace_request(model: str = None):
    """Add delay between requests to respect rate limits."""
    global _last_request_time
    delay = _get_delay(model)
    now = time.time()
    elapsed = now - _last_request_time
    if elapsed < delay:
        time.sleep(delay - elapsed)
    _last_request_time = time.time()


async def _async_pace_request(model: str = None):
    """Async version of request pacing."""
    global _last_request_time
    delay = _get_delay(model)
    now = time.time()
    elapsed = now - _last_request_time
    if elapsed < delay:
        await asyncio.sleep(delay - elapsed)
    _last_request_time = time.time()


def count_tokens(text: str, model: str = None) -> int:
    if not text:
        return 0
    return litellm.token_counter(model=model, text=text)


def llm_completion(
    model: str,
    prompt: str,
    chat_history: list = None,
    return_finish_reason: bool = False,
    temperature: float = 0,
    max_retries: int = 10,
    max_tokens: int = 8192,
):
    """Synchronous LLM completion with retry logic and rate-limit handling."""
    messages = (
        list(chat_history) + [{"role": "user", "content": prompt}]
        if chat_history
        else [{"role": "user", "content": prompt}]
    )

    # Gemini 2.5 models have extended thinking ON by default — disable it so
    # each call takes ~1-2s instead of 20-60s.  Budget=0 = no thinking tokens.
    extra_kwargs: dict = {}
    if model and "gemini-2.5" in model:
        extra_kwargs["thinking"] = {"type": "disabled"}

    for attempt in range(max_retries):
        _pace_request(model)
        try:
            response = litellm.completion(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=120,
                **extra_kwargs,
            )
            content = response.choices[0].message.content
            # Gemini thinking models may return None content if max_tokens is too low
            if content is None:
                content = ""
            if return_finish_reason:
                reason = (
                    "max_output_reached"
                    if response.choices[0].finish_reason == "length"
                    else "finished"
                )
                return content, reason
            return content

        except litellm.RateLimitError:
            wait = min(3 * (attempt + 1), 90)
            print(f"  [rate-limit] Waiting {wait}s... (attempt {attempt + 1}/{max_retries})")
            time.sleep(wait)

        except Exception as e:
            err_str = str(e).lower()
            if '429' in err_str or 'rate' in err_str or 'quota' in err_str or 'resource_exhausted' in err_str:
                wait = min(5 * (attempt + 1), 90)
                print(f"  [quota-limit] Waiting {wait}s... (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait)
                continue
            if 'timeout' in err_str or 'timed out' in err_str or 'read timed out' in err_str:
                print(f"  [timeout] Retrying... (attempt {attempt + 1}/{max_retries})")
                time.sleep(2)
                continue
            logger.error(f"LLM error (attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2)
            else:
                logger.error("Max retries reached")
                if return_finish_reason:
                    return "", "error"
                return ""


async def llm_acompletion(
    model: str,
    prompt: str,
    temperature: float = 0,
    max_retries: int = 10,
    max_tokens: int = 8192,
):
    """Async LLM completion with retry logic and rate-limit handling."""
    messages = [{"role": "user", "content": prompt}]

    extra_kwargs: dict = {}
    if model and "gemini-2.5" in model:
        extra_kwargs["thinking"] = {"type": "disabled"}

    for attempt in range(max_retries):
        await _async_pace_request(model)
        try:
            response = await litellm.acompletion(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **extra_kwargs,
            )
            content = response.choices[0].message.content
            return content if content is not None else ""

        except litellm.RateLimitError:
            wait = min(3 * (attempt + 1), 90)
            print(f"  [rate-limit] Waiting {wait}s... (attempt {attempt + 1}/{max_retries})")
            await asyncio.sleep(wait)

        except Exception as e:
            err_str = str(e).lower()
            if '429' in err_str or 'rate' in err_str or 'quota' in err_str or 'resource_exhausted' in err_str:
                wait = min(5 * (attempt + 1), 90)
                print(f"  [quota-limit] Waiting {wait}s... (attempt {attempt + 1}/{max_retries})")
                await asyncio.sleep(wait)
                continue
            logger.error(f"Async LLM error (attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                await asyncio.sleep(2)
            else:
                logger.error("Max retries reached")
                return ""
