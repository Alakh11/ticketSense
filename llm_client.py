import asyncio
import hashlib
import json
import os
import random
import tempfile
import time

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

load_dotenv()

GROQ_BASE_URL = os.environ.get("GROQ_BASE_URL") or "https://api.groq.com/openai/v1"
SMALL = os.environ.get("SMALL") or "openai/gpt-oss-20b"
LARGE = os.environ.get("LARGE") or "openai/gpt-oss-120b"


def running_in_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


IN_COLAB = running_in_colab()


def find_groq_key():
    key = (os.environ.get("GROQ_API_KEY") or "").strip()
    if key:
        return key
    if IN_COLAB:
        try:
            from google.colab import userdata
            key = userdata.get("GROQ_API_KEY")
        except Exception:
            key = None
        if key:
            return key
        from getpass import getpass
        return getpass("Groq API key: ").strip() or None
    return None


_groq_key = find_groq_key()

SAVE_CACHE_TO_DRIVE = True
HTTP_TIMEOUT_S = 30
MAX_TOKENS = 800


def make_clients(api_key=None):
    key = api_key or _groq_key
    if not key:
        return None, None
    return (
        OpenAI(base_url=GROQ_BASE_URL, api_key=key, max_retries=0, timeout=HTTP_TIMEOUT_S),
        AsyncOpenAI(base_url=GROQ_BASE_URL, api_key=key, max_retries=0, timeout=HTTP_TIMEOUT_S),
    )


client, aclient = make_clients()


def verify_groq_models():
    """Verify configured SMALL/LARGE models are available for the current Groq key."""
    if client is None:
        raise RuntimeError(
            "No Groq API key found. Add GROQ_API_KEY to your .env file (or environment) and try again."
        )
    try:
        available = {m.id for m in client.models.list().data}
        for m in (SMALL, LARGE):
            print(f"{m}: {'available' if m in available else 'NOT AVAILABLE to this key'}")
    except AuthenticationError:
        raise RuntimeError("Groq rejected the key (401). Check GROQ_API_KEY in .env.") from None


def pick_cache_dir():
    if os.environ.get("TS_CACHE_DIR"):
        return os.environ["TS_CACHE_DIR"]
    if not IN_COLAB:
        return os.path.join(tempfile.gettempdir(), "ticketsense_cache")
    if SAVE_CACHE_TO_DRIVE:
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            return "/content/drive/MyDrive/ticketsense_cache"
        except Exception as err:
            print(f"Could not mount Google Drive ({type(err).__name__}): using ./.cache for this session only.")
    else:
        print("cache is in ./.cache: Colab deletes it when this session ends (set SAVE_CACHE_TO_DRIVE = True to keep it)")
    return ".cache"


CACHE_DIR = pick_cache_dir()
CACHE_PATH = os.path.join(CACHE_DIR, "llm_cache.json")
os.makedirs(CACHE_DIR, exist_ok=True)
try:
    with open(CACHE_PATH, encoding="utf8") as f:
        CACHE = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    CACHE = {}


def _save_cache():
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(CACHE, f, ensure_ascii=False)
    os.replace(tmp, CACHE_PATH)


def _request(model, messages, json_mode, max_tokens):
    kwargs = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if model.startswith("openai/gpt-oss"):
        kwargs["extra_body"] = {"reasoning_effort": "low"}
    return kwargs


def _cache_key(model, messages, json_mode, max_tokens):
    blob = json.dumps(
        {
            "model": model,
            "messages": messages,
            "json_mode": json_mode,
            "max_tokens": max_tokens,
            "temperature": 0,
            "reasoning_effort": "low",
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode("utf8")).hexdigest()


USAGE = []

TPM_BUDGET = 6500
RPM_BUDGET = 25
_WINDOW = {}
_DAILY_WARNED = []


def _estimate_tokens(messages):
    return int(sum(len(str(m["content"])) for m in messages) / 4) + 200


def _try_reserve(model, est):
    now = time.time()
    window = [e for e in _WINDOW.get(model, []) if now - e["t"] < 60]
    _WINDOW[model] = window
    used = sum(e["tokens"] for e in window)
    if not window or (used + est <= TPM_BUDGET and len(window) < RPM_BUDGET):
        entry = {"t": now, "tokens": est, "settled": False}
        window.append(entry)
        return 0.0, entry
    return window[0]["t"] + 60.05 - now, None


def _settle(model, tokens):
    for e in _WINDOW.get(model, []):
        if not e["settled"]:
            e["tokens"], e["settled"] = tokens, True
            return
    _WINDOW.setdefault(model, []).append({"t": time.time(), "tokens": tokens, "settled": True})


def _wait_for_room(model, messages):
    est = _estimate_tokens(messages)
    while True:
        wait, entry = _try_reserve(model, est)
        if entry:
            return
        time.sleep(wait)


async def pace(model, messages):
    """Async pacing (live only). Call it right before each attempt, OUTSIDE your timeout."""
    if _cache_key(model, messages, True, MAX_TOKENS) in CACHE:
        return
    est = _estimate_tokens(messages)
    while True:
        wait, entry = _try_reserve(model, est)
        if entry:
            return
        await asyncio.sleep(wait)


RETRYABLE = (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)
MAX_TRIES = 3


def retry_after_of(err):
    """The retry-after header (seconds) of a 429, or None."""
    response = getattr(err, "response", None)
    value = response.headers.get("retry-after") if response is not None else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _backoff(attempt, retry_after=None):
    if retry_after is not None:
        return min(retry_after, 60.0) + random.uniform(0, 1)
    return min(20, 2 ** attempt) + random.uniform(0, 1)


def _note_daily_limit(err):
    if "per day" in str(err).lower() and not _DAILY_WARNED:
        _DAILY_WARNED.append(1)
        print(
            "⚠️  Groq says the DAILY token limit (TPD) is used up for this model. Calls will fall back until it "
            "resets. Re-runs of finished cells are free thanks to the cache."
        )


def _finish(model, messages, response, t0, call_id, key, use_cache):
    content = response.choices[0].message.content or ""
    usage = getattr(response, "usage", None)
    reply = {
        "content": content,
        "model": model,
        "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "cached": False,
    }
    reply["tokens"] = reply["prompt_tokens"] + reply["completion_tokens"]
    if use_cache:
        _settle(model, reply["tokens"])
        if content:
            CACHE[key] = {k: reply[k] for k in ("content", "prompt_tokens", "completion_tokens", "latency_ms")}
            _save_cache()
    USAGE.append(
        {
            "call_id": call_id,
            "model": model,
            "prompt_tokens": reply["prompt_tokens"],
            "completion_tokens": reply["completion_tokens"],
            "latency_ms": reply["latency_ms"],
            "cached": False,
            "live": use_cache,
        }
    )
    return reply


def _from_cache(model, key, call_id):
    hit = CACHE[key]
    reply = {**hit, "model": model, "cached": True, "tokens": hit["prompt_tokens"] + hit["completion_tokens"]}
    USAGE.append(
        {
            "call_id": call_id,
            "model": model,
            "prompt_tokens": hit["prompt_tokens"],
            "completion_tokens": hit["completion_tokens"],
            "latency_ms": hit["latency_ms"],
            "cached": True,
            "live": True,
        }
    )
    return reply


def llm(messages, model, json_mode=True, max_tokens=MAX_TOKENS, call_id=None, use=None):
    """Sync model call: cache -> pacing -> request -> retry on 429/timeout/5xx (honours retry-after)."""
    use = use or client
    live = use is client
    key = _cache_key(model, messages, json_mode, max_tokens)
    if live and key in CACHE:
        return _from_cache(model, key, call_id)
    if use is None:
        raise RuntimeError("No Groq API key found. Add GROQ_API_KEY to .env and reload.")
    for attempt in range(1, MAX_TRIES + 1):
        if live:
            _wait_for_room(model, messages)
        t0 = time.perf_counter()
        try:
            response = use.chat.completions.create(**_request(model, messages, json_mode, max_tokens))
        except RETRYABLE as err:
            _note_daily_limit(err)
            if attempt == MAX_TRIES:
                raise
            wait = _backoff(attempt, retry_after_of(err))
            print(f"  ↻ {type(err).__name__} on {model}; retrying in {wait:.0f}s")
            time.sleep(wait)
            continue
        return _finish(model, messages, response, t0, call_id, key, live)


async def allm(messages, model, json_mode=True, max_tokens=MAX_TOKENS, call_id=None, use=None):
    """Async model call: ONE attempt, no retries, no pacing (added in Part 5)."""
    use = use or aclient
    live = use is aclient
    key = _cache_key(model, messages, json_mode, max_tokens)
    if live and key in CACHE:
        return _from_cache(model, key, call_id)
    if use is None:
        raise RuntimeError("No Groq API key found. Add GROQ_API_KEY to .env and reload.")
    t0 = time.perf_counter()
    try:
        response = await use.chat.completions.create(**_request(model, messages, json_mode, max_tokens))
    except RETRYABLE as err:
        _note_daily_limit(err)
        raise
    return _finish(model, messages, response, t0, call_id, key, live)


try:
    import httpx2 as _http
except ImportError:
    import httpx as _http


def make_api_error(kind):
    """Build the real openai exception objects, as the SDK would raise them."""
    request = _http.Request("POST", GROQ_BASE_URL + "/chat/completions")
    if kind == "429":
        response = _http.Response(429, headers={"retry-after": "1"}, request=request)
        return RateLimitError("Rate limit reached (simulated)", response=response, body=None)
    if kind == "timeout":
        return APITimeoutError(request=request)
    if kind == "500":
        return InternalServerError("Server error (simulated)", response=_http.Response(500, request=request), body=None)
    raise ValueError(kind)


def garbage_llm(messages, model, **kwargs):
    """An off-script model: the answer is not JSON. No tokens used."""
    return {
        "content": "Sure! I think this is about an order :)",
        "model": model,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "tokens": 0,
        "latency_ms": 0.0,
        "cached": False,
    }


def broken_llm(messages, model, **kwargs):
    """The model is down: every call raises a 500."""
    raise make_api_error("500")


FLAKY_FAILURES = ["429", "timeout"]
_flaky_seen = {}


def reset_flaky():
    _flaky_seen.clear()


async def flaky_allm(messages, model, **kwargs):
    """Like allm(), but each distinct request fails with a 429, then a timeout, before it reaches Groq."""
    key = json.dumps(messages, sort_keys=True)
    tries = _flaky_seen.get(key, 0)
    _flaky_seen[key] = tries + 1
    if tries < len(FLAKY_FAILURES):
        raise make_api_error(FLAKY_FAILURES[tries])
    return await allm(messages, model, **kwargs)
