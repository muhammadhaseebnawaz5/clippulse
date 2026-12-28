"""Gemini handles clip analysis; Groq handles lightweight text work and Whisper transcription."""
import base64
import hashlib
import json
import os
import re
import threading
import time

import httpx

from . import config

# name -> (label shown on the pages, address, how it is spoken to, where to get a key, an example model id)
PROVIDERS = {
    "gemini": ("Gemini", "https://generativelanguage.googleapis.com/v1beta/models", "gemini", "https://aistudio.google.com/apikey", "gemini-3.5-flash-lite"),
    "groq": ("Groq", config.GROQ_BASE_URL, "groq", "https://console.groq.com/keys", "llama-3.3-70b-versatile"),
}
ALIASES = {"google": "gemini"}

# How much a model may say about one picture. The answer itself is one short line ("CAM x=..% y=..%"), so
# the room here is for a model that thinks before it answers: a thinking model can spend a few hundred
# tokens working out what it is looking at, and a limit set just above the visible answer cuts the answer
# off entirely, leaving no text at all for the caller to read.
SEE_TOKENS = 3000

# ---------------------------------------------------------------- the settings in use
_lock = threading.Lock()
_saved = {"at": None, "data": {}}
_cache_lock = threading.Lock()
_cache: dict = {}
_cache_key_locks: dict = {}
CACHE_SECONDS = 24 * 60 * 60
CACHE_MAX = 512


def _file():
    return config.DATA_DIR / "ai.json"


def _from_dashboard() -> dict:
    """What was saved from the dashboard, read again only when the file changes."""
    f = _file()
    try:
        at = f.stat().st_mtime_ns
    except OSError:
        at = 0
    if _saved["at"] != at:
        try:
            data = json.loads(f.read_text(encoding="utf-8")) if at else {}
        except (OSError, ValueError):
            data = {}
        _saved.update(at=at, data=data if isinstance(data, dict) else {})
    return _saved["data"]


def _saved_provider(name: str) -> dict:
    d = _from_dashboard()
    nested = d.get(name)
    if isinstance(nested, dict):
        return nested
    return d if d.get("provider") == name else {}


def current() -> dict:
    """Gemini analysis settings. The Gemini environment key takes priority."""
    d = _saved_provider("gemini")
    k = str(d.get("key") or "")
    k = os.environ.get("GEMINI_API_KEY", "").strip() or config.gemini_key() or k
    return {"provider": "gemini", "models": list(d.get("models") or config.AI_MODELS), "base_url": "", "key": k}


def groq_current() -> dict:
    """Groq text and Whisper settings. The Groq environment key takes priority."""
    d = _saved_provider("groq")
    k = os.environ.get("GROQ_API_KEY", "").strip() or (
        str(d["key"]) if "key" in d else config.groq_key())
    return {"provider": "groq", "models": list(d.get("models") or config.GROQ_MODELS), "key": k,
            "transcription_model": str(d.get("transcription_model") or config.GROQ_TRANSCRIPTION_MODELS[0])}


def provider() -> str:
    return "gemini"


def models() -> list:
    return current()["models"]


def key() -> str:
    return current()["key"]


def label() -> str:
    return PROVIDERS.get(provider(), ("",))[0]


def base_url() -> str:
    return PROVIDERS["gemini"][1]


def ready() -> bool:
    return analysis_ready() and groq_ready()


def analysis_ready() -> bool:
    c = current()
    return bool(c["models"] and c["key"])


def groq_ready() -> bool:
    c = groq_current()
    return bool(c["models"] and c["key"] and c["transcription_model"])


def public() -> dict:
    """Settings metadata only; key values never leave the server."""
    g, q = current(), groq_current()
    return {"ready": ready(),
            "providers": [{"id": k, "label": v[0], "address": v[1], "needs_key": True,
                           "key_url": v[3], "example": v[4]} for k, v in PROVIDERS.items()],
            "gemini": {"models": g["models"], "has_key": bool(g["key"]), "ready": analysis_ready()},
            "groq": {"models": q["models"], "transcription_model": q["transcription_model"],
                     "has_key": bool(q["key"]), "ready": groq_ready()}}


def _write_settings(data: dict):
    with _lock:
        f = _file()
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(f)
        _saved["at"] = None
        _cache.clear()


def _model_list(model_ids) -> list:
    if isinstance(model_ids, str):
        model_ids = model_ids.split(",")
    ms = [str(m).strip()[:120] for m in (model_ids or []) if str(m).strip()][:5]
    if not ms or any(not re.fullmatch(r"[\w.\-:/@]+", m) for m in ms):
        raise ValueError("Enter one or more valid model ids.")
    return ms


def save_settings(gemini_models=None, gemini_key=None, groq_models=None, groq_key=None,
                  transcription_model=None, remove_gemini=False, remove_groq=False) -> dict:
    """Save only Gemini and Groq configurations, retaining keys left blank in the form."""
    old_g, old_q = current(), groq_current()
    gm = _model_list(gemini_models if gemini_models is not None else old_g["models"])
    qm = _model_list(groq_models if groq_models is not None else old_q["models"])
    tm = str(transcription_model or old_q["transcription_model"]).strip()
    if not re.fullmatch(r"[\w.-]{1,120}", tm):
        raise ValueError("Choose a valid Groq Whisper model.")
    gk = "" if remove_gemini else (str(gemini_key).strip()[:400] if gemini_key else old_g["key"])
    qk = "" if remove_groq else (str(groq_key).strip()[:400] if groq_key else old_q["key"])
    env_g = os.environ.get("GEMINI_API_KEY", "").strip() or config.gemini_key()
    env_q = os.environ.get("GROQ_API_KEY", "").strip()
    _write_settings({"gemini": {"models": gm, "key": gk if not env_g else ""},
                     "groq": {"models": qm, "transcription_model": tm, "key": qk if not env_q else ""}})
    return public()


def save(provider_id: str, model_ids, address: str = "", new_key=None) -> dict:
    """Save the choice made in the dashboard. `new_key` None keeps the key that is already there (the page never
    has it to send back); an empty string removes it."""
    p = ALIASES.get(str(provider_id or "").strip().lower(), str(provider_id or "").strip().lower())
    if p not in ("gemini", "groq"):
        raise ValueError("Only Gemini and Groq are supported.")
    _model_list(model_ids)
    if p == "gemini":
        return save_settings(gemini_models=model_ids, gemini_key=new_key)
    return save_settings(groq_models=model_ids, groq_key=new_key)


def remove_key(provider_id="gemini") -> dict:
    """Forget a saved key; an environment-provided key remains available."""
    g, q = current(), groq_current()
    if provider_id == "gemini":
        g["key"] = ""
    elif provider_id == "groq":
        q["key"] = ""
    else:
        raise ValueError("Choose Gemini or Groq.")
    env_g = os.environ.get("GEMINI_API_KEY", "").strip()
    env_q = os.environ.get("GROQ_API_KEY", "").strip()
    _write_settings({"gemini": {"models": g["models"], "key": "" if env_g else g["key"]},
                     "groq": {"models": q["models"], "transcription_model": q["transcription_model"],
                              "key": "" if env_q else q["key"]}})
    _checked.clear()
    clear_problem()
    return public()


def list_models(provider_id=None, address=None, with_key=None) -> list:
    """The model ids a service offers, so the settings page can show a list to pick from."""
    c = current()
    p = ALIASES.get(str(provider_id or c["provider"]).lower(), str(provider_id or c["provider"]).lower())
    if p not in PROVIDERS:
        raise ValueError("Choose one of the AI services in the list.")
    k = str(with_key or "").strip() or (current()["key"] if p == "gemini" else groq_current()["key"])
    base = PROVIDERS[p][1]
    how = PROVIDERS[p][2]
    if how == "gemini":
        r = httpx.get(base, params={"pageSize": 200}, headers={"x-goog-api-key": k}, timeout=10)
    else:
        r = httpx.get(f"{base}/models", headers={"Authorization": f"Bearer {k}"} if k else {}, timeout=20)
    if r.status_code != 200:
        raise AIError(f"HTTP {r.status_code} {_redact(r.text[:200])}")
    data = r.json()
    if how == "gemini":
        found = []
        for m in data.get("models", []):
            if "generateContent" not in (m.get("supportedGenerationMethods") or []):
                continue
            mid = m.get("name", "").split("/")[-1]
            low_id = mid.lower()
            if mid and low_id != "aqa" and not any(t in low_id for t in ("-tts", "-image", "imagen-", "veo-", "lyria-", "embedding")):
                found.append(mid)
    else:
        rows = data if isinstance(data, list) else data.get("data", [])
        found = [m.get("id", "") for m in rows if isinstance(m, dict) and _serves_chat(m)]
    found = sorted({m for m in found if m and _writes_text(m)}, key=_rank)[:400]
    return _usable(found, base, k) if how == "gemini" and k else found


_checked: dict = {}          # (address, key) -> (when, the models that answered), so a page visit doesn't ask again
CHECK_FOR = 3600
CHECK_WAIT = 6              # seconds the page waits for the models to answer


def _usable(found: list, base: str, k: str) -> list:
    """Google lists models a key can't use (retired ones such as the 2.5 family for newer keys, paid-only ones,
    ones for another kind of request). Each is asked for a single word, and only those that answer, or are just
    busy for the moment, are offered."""
    import time
    from concurrent.futures import ThreadPoolExecutor, wait
    mark = (base, hashlib.sha256(k.encode()).hexdigest())
    had = _checked.get(mark)
    if had and time.time() - had[0] < CHECK_FOR:
        return had[1]

    def ask(m):
        try:
            r = httpx.post(f"{base}/{_gem(m)}:generateContent", headers={"x-goog-api-key": k}, timeout=CHECK_WAIT,
                           json={"contents": [{"parts": [{"text": "ok"}]}], "generationConfig": {"maxOutputTokens": 1}})
            return r.status_code
        except httpx.HTTPError:
            return 0                        # slow to answer: not proof that it can't be used

    pool = ThreadPoolExecutor(32)
    asked = [pool.submit(ask, m) for m in found[:60]]
    done = wait(asked, timeout=CHECK_WAIT).done
    pool.shutdown(wait=False, cancel_futures=True)          # stragglers are not waited for
    codes = [f.result() if f in done else 0 for f in asked]
    good = [m for m, c in zip(found, codes) if c == 200]
    busy = [m for m, c in zip(found, codes) if c == 0 or c >= 500]
    if not good and not busy and 429 in codes:
        raise AIError("HTTP 429 The key has hit its limit for now.")
    out = good + busy
    _checked[mark] = (time.time(), out)
    return out


# Models a service lists that cannot write the text ClipPulse asks for: speech, pictures, video, embeddings, safety
# checks, decisions and the like. They are left out of the list so nobody picks one by mistake.
_NOT_TEXT = ("whisper", "tts", "transcribe", "speech", "audio", "realtime", "dall-e", "image", "imagen", "veo-", "sora",
             "lyria", "banana", "robotics", "embed", "moderation", "guard", "rerank", "babbage", "davinci", "-search",
             "computer-use", "aqa", "decision", "decider", "detector", "classifier", "retriev", "gliner", "nvclip",
             "calibration")


def _writes_text(model_id: str) -> bool:
    low = model_id.lower()
    return not any(t in low for t in _NOT_TEXT)


def _serves_chat(m: dict) -> bool:
    """Some provider catalogs list supported endpoints; keep only models that support chat completions."""
    ends = m.get("supported_endpoints")
    if isinstance(ends, str):
        ends = [ends]
    if isinstance(ends, list) and ends:
        return any("chat" in str(e).lower() for e in ends)
    return True


def _rank(model_id: str):
    """The order models are offered in: finished models before previews and experiments, the fast and inexpensive
    kinds first (what ClipPulse needs), and newer versions before older ones."""
    low = model_id.lower()
    parts = set(re.split(r"[-_/:.@\s]+", low))             # whole name parts: "gemini" must not count as "mini"
    unfinished = bool(parts & {"preview", "exp", "experimental", "beta", "alpha"})
    cheap = 0 if "flash-lite" in low or parts & {"mini", "haiku", "nano", "small", "instant", "lite", "8b"} else \
        1 if parts & {"flash", "fast", "turbo"} else 2
    nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", low)[:2]] or [0.0]
    return (unfinished, cheap, [-n for n in nums], low)


def recommended(found: list) -> str:
    """The model to suggest from a service's list: the first one in the order above."""
    return found[0] if found else ""


def test() -> dict:
    """One tiny request with the settings in use, to prove the key, the address and the model all work. Every
    chosen model is tried in turn, as clipping does, so a retired first choice does not stop a working one."""
    ms = models()
    if not analysis_ready():
        raise ValueError("Save a Gemini model and key first.")
    import time
    failed, busy = None, None
    for model in ms:
        for attempt in (1, 2):
            try:
                out, sent, wrote = call(model, 'Answer with a JSON array that holds the single string "ok".',
                                        {"type": "ARRAY", "items": {"type": "STRING"}}, use_cache=False)
                clear_problem()
                return {"ok": True, "model": model, "tokens": sent + wrote, "answer": str(out)[:80]}
            except Exception as e:  # noqa: BLE001
                if is_busy(e):
                    if attempt == 1:
                        time.sleep(2)
                        continue
                    busy = busy or model
                    break
                try:
                    e.model = model             # so a message about it names this model, not just the first one
                except Exception:  # noqa: BLE001
                    pass
                failed = e
                break
    if failed is not None:
        note_problem(failed)                    # the warning on the pages says why
        raise failed
    clear_problem()                             # the service answered: the key is fine, the model is just busy
    return {"ok": True, "busy": True, "model": busy, "tokens": 0, "answer": ""}


def test_groq() -> dict:
    """Check the configured Groq text model without exposing its key."""
    if not groq_ready():
        raise ValueError("Save a Groq model and key first.")
    error = None
    for model in groq_current()["models"]:
        try:
            out, sent, wrote = groq_call(
                model, 'Answer with a JSON array that holds the single string "ok".',
                {"type": "ARRAY", "items": {"type": "STRING"}}, use_cache=False)
            return {"ok": True, "model": model, "tokens": sent + wrote, "answer": str(out)[:80]}
        except Exception as e:  # noqa: BLE001
            error = e
    if error:
        note_problem(error, "groq")
        raise error
    raise ValueError("No Groq text model is configured.")


class AIError(RuntimeError):
    """A failed AI call. `wait` is how many seconds the service asked us to wait before trying again, when it
    said so (a Retry-After header, or Gemini's retryDelay)."""
    def __init__(self, message, wait=None, daily=False, model=""):
        super().__init__(_redact(message))
        self.wait = wait
        self.daily = daily        # the limit is for the whole day, so waiting a minute won't help
        self.model = model


class Unreadable(AIError):
    """The AI answered (and the service counts its tokens), but the answer can't be used: cut off, blocked, broken."""
    def __init__(self, message, sent=0, wrote=0):
        super().__init__(message)
        self.sent, self.wrote = sent, wrote


problem = {"text": "", "at": 0.0, "provider": ""}  # why the last provider failed


def _redact(value) -> str:
    text = str(value or "")
    for secret in (os.environ.get("GEMINI_API_KEY", ""), os.environ.get("GROQ_API_KEY", ""),
                   os.environ.get("CLIPPULSE_AI_KEY", ""), os.environ.get("CLIPPULSE_GROQ_API_KEY", ""),
                   key(), groq_current()["key"]):
        if secret:
            text = text.replace(secret, "<key>")
    return re.sub(r"\b(?:gsk_[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{20,})\b", "<key>", text)


def is_busy(e) -> bool:
    """The service itself is overloaded or down for the moment (HTTP 5xx): the key and the setup are fine."""
    return bool(re.search(r"\bHTTP 5\d\d\b", str(e)))


class Busy(RuntimeError):
    """The live request was skipped because its time budget ran out."""


def _endpoint_missing(service: str) -> str:
    """A 404 to the chat request itself: the model, account or address can't use chat completions."""
    return (f"{service} answered 404 for the chat request. The key works for listing models, but this model or "
            f"account can't use chat completions (some listed models are retired or meant for a different "
            "endpoint). Pick another model on the AI page.")


def explain(e, about: str = "") -> str:
    """What went wrong with an AI call, in words the owner can act on."""
    if isinstance(e, Unreadable):
        return str(e)                           # written in plain words where the answer was read
    text, low = str(e), str(e).lower()
    who = ALIASES.get(about, about) if about else provider()      # the service being asked about
    service = PROVIDERS.get(who, ("The AI service",))[0]
    fallback_models = groq_current()["models"] if who == "groq" else models()
    name = getattr(e, "model", "") or (fallback_models or ["?"])[0]
    m = re.match(r"HTTP (\d{3})\b", text)
    status = m.group(1) if m else ""
    if is_busy(e):
        return f"{service} is very busy right now. Try again in a minute, or pick another model."
    if status in ("401", "403") or "api key" in low or "api_key" in low or "unauthorized" in low or "permission" in low:
        return f"{service} refused the key. Paste a working key on the AI page."
    # A complaint about one request setting ("`temperature` is deprecated for this model") is not a retired model.
    refused_setting = bool(re.search(r"\b(temperature|top_p|top_k|max_tokens|stop_sequences|response_format|tool_choice|"
                                     r"frequency_penalty|presence_penalty|thinking)\b", low))
    if not refused_setting and (status == "410" or "no longer available" in low or "deprecated" in low or "retired" in low
                                or "discontinued" in low or "end of life" in low or "end-of-life" in low):
        return f"{service} has retired \"{name}\" (or it isn't available to new keys). Open the AI page, press Find models and pick a newer model."
    # A 404 from the chat endpoint itself is different from an unknown model name.
    if status == "404" and ("page not found" in low or "not found for account" in low or ("function" in low and "not found" in low)):
        return _endpoint_missing(service)
    # Only a 404 that is about a model says the model is unknown. A 400 like "API key not found" or a stray
    # "404" inside some other message must not be reported as an unknown model.
    if (status == "404" and "model" in low) or (not status and ("404" in text or "not found" in low or "does not exist" in low or "unknown model" in low or "not_found" in low)) \
            or (status and "is not found for api version" in low):
        return f"{service} doesn't know the model \"{name}\". Open the AI page, press Find models and pick one from the list."
    if status == "404":
        return _endpoint_missing(service)
    if "did not answer with json" in low:
        return f"{service} answered, but not with the JSON ClipPulse needs. Try again, or pick another model on the AI page."
    if "429" in text or "quota" in low or "rate limit" in low or "exhausted" in low:
        return f"{service} says the key has hit its limit or has no credit left. Check the account with {service}, or try again later."
    if "connect" in low or "timed out" in low or "timeout" in low or "getaddrinfo" in low or "refused" in low or "nodename" in low or "servname" in low or "nameresolutionerror" in low or "name resolution" in low:
        return f"ClipPulse couldn't reach {service}. Check the internet connection."
    return ""


def note_problem(e, about=""):
    why = explain(e, about)
    if why:
        problem.update(text=why, at=time.time(), provider=about or provider())


def clear_problem():
    problem.update(text="", at=0.0, provider="")


def asked_wait(r) -> float | None:
    """How long the service asked us to wait, in seconds, or None when it didn't say."""
    try:
        v = (r.headers.get("retry-after") or "").strip()
        if v:
            try:
                return max(0.0, float(v))
            except ValueError:
                from email.utils import parsedate_to_datetime
                return max(0.0, parsedate_to_datetime(v).timestamp() - time.time())
    except (ValueError, AttributeError, TypeError, OverflowError):
        pass
    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', getattr(r, "text", "") or "")
    return float(m.group(1)) if m else None


def _fail(r, model, secret=None):
    text = _redact(r.text[:300])
    if secret:
        text = text.replace(secret, "<key>")
    limited = r.status_code in (429, 503)
    raise AIError(f"HTTP {r.status_code} {text}", wait=asked_wait(r) if limited else None,
                  daily=limited and bool(re.search(r"PerDay|per day|daily", r.text or "", re.I)), model=model)


# ---------------------------------------------------------------- the schema, said in words for chat models
def _json_schema(s):
    """Gemini's schema spelling (ARRAY, OBJECT...) as ordinary JSON Schema."""
    if isinstance(s, dict):
        return {k: (v.lower() if k == "type" and isinstance(v, str) else _json_schema(v)) for k, v in s.items()}
    if isinstance(s, list):
        return [_json_schema(x) for x in s]
    return s


def _wrapped(prompt, schema):
    return (prompt + "\n\nAnswer with JSON only, no other text and no code fences: one object with a single key "
            "\"items\", whose value follows this JSON Schema:\n" + json.dumps(_json_schema(schema)))


def _json_chunks(text: str):
    """Every balanced {...} or [...] in the text, in the order they appear."""
    out, depth, start, in_str, esc = [], 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            if depth == 0:
                start = i
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0 and start is not None:
                out.append(text[start:i + 1])
                start = None
            elif depth < 0:
                depth = 0
    return out


def _parse(text):
    """The JSON in an answer, even if the model wrapped it in a code fence or a sentence.

    A model that is not careful sometimes puts a sentence in front of the JSON,
    or a second object after it, or forgets a comma. The JSON is looked for
    inside the answer rather than demanded of it."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    out = None
    try:
        out = json.loads(text)
    except ValueError:
        for chunk in _json_chunks(text):
            try:
                out = json.loads(chunk)
                break
            except ValueError:
                continue
        if out is None:
            m = re.search(r"[\[{].*[\]}]", text, re.S)
            if not m:
                raise AIError("The AI did not answer with JSON.")
            try:
                out = json.loads(m.group(0))
            except ValueError:
                raise AIError("The AI did not answer with JSON.")
    if isinstance(out, dict) and "items" in out:
        out = out["items"]
    return out


# ---------------------------------------------------------------- one call
def _cache_identity(provider_id, model, prompt, schema, task, images=None, audio=None, settings=None):
    media = [(hashlib.sha256(raw).hexdigest(), typ) for raw, typ in (images or [])]
    if audio:
        media.append((hashlib.sha256(audio[0]).hexdigest(), audio[1]))
    identity = json.dumps([provider_id, model, prompt, schema, task, media, settings or {}],
                          sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(identity.encode()).hexdigest()


def _cached(identity, make, use_cache):
    if not use_cache:
        return make()
    with _cache_lock:
        gate = _cache_key_locks.setdefault(identity, threading.Lock())
    with gate:
        now = time.time()
        with _cache_lock:
            saved = _cache.get(identity)
            if saved and now - saved[0] < CACHE_SECONDS:
                return saved[1], 0, 0
            _cache.pop(identity, None)
        result = make()
        with _cache_lock:
            _cache[identity] = (now, result[0])
            if len(_cache) > CACHE_MAX:
                oldest = sorted(_cache, key=lambda k: _cache[k][0])[:len(_cache) - CACHE_MAX]
                for k in oldest:
                    _cache.pop(k, None)
                    _cache_key_locks.pop(k, None)
        return result


def call(model: str, prompt: str, schema: dict, timeout: float | None = None, temperature: float = 0.4,
         images=None, audio=None, thinking: str = "", use_cache=True, task="analysis"):
    """Ask Gemini for analysis JSON. Calls with identical inputs share a one-day cached result."""
    identity = _cache_identity("gemini", model, prompt, schema, task, images=images, audio=audio,
                               settings={"temperature": temperature, "thinking": thinking})
    return _cached(identity, lambda: _gemini(model, prompt, schema, timeout, temperature, images=images,
                                              audio=audio, thinking=thinking), use_cache)


def groq_call(model: str, prompt: str, schema: dict, timeout: float | None = None, temperature: float = 0.4,
              use_cache=True, task="lightweight"):
    """Ask Groq for a small text task using the configured Groq key."""
    identity = _cache_identity("groq", model, prompt, schema, task, settings={"temperature": temperature})
    return _cached(identity, lambda: _groq(model, prompt, schema, timeout, temperature), use_cache)


def groq_transcribe(audio: bytes, lang: str = "", timeout: float = 180, model: str | None = None) -> list:
    """Transcribe a WAV payload with Groq Whisper and return word-level timestamps."""
    if not groq_ready():
        raise ValueError("Save a Groq API key in AI settings before transcribing.")
    chosen = model or groq_current()["transcription_model"]
    identity = _cache_identity("groq", chosen, lang, {}, "transcription", audio=(audio, "audio/wav"))

    def request():
        secret = groq_current()["key"]
        fields = {"model": chosen, "response_format": "verbose_json", "timestamp_granularities[]": "word"}
        if re.fullmatch(r"[a-z]{2,3}(?:-[A-Za-z]{2})?", lang or ""):
            fields["language"] = lang.split("-")[0]
        for attempt in range(3):
            try:
                response = httpx.post(
                    f"{config.GROQ_BASE_URL}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {secret}"},
                    data=fields,
                    files={"file": ("audio.wav", audio, "audio/wav")},
                    timeout=timeout,
                )
            except httpx.HTTPError as e:
                if attempt == 2:
                    raise AIError(_redact(str(e))) from e
                time.sleep(2 ** attempt)
                continue
            if response.status_code == 200:
                data = response.json()
                words = data.get("words") or []
                from . import usage
                usage.record(0, 0, "Audio transcription", "Groq", chosen, "transcription")
                return [{"w": re.sub(r"[\x00-\x1f\x7f]+", " ", str(w.get("word") or "")).strip()[:60],
                         "s": round(float(w.get("start") or 0), 2), "e": round(float(w.get("end") or 0), 2)}
                        for w in words if str(w.get("word") or "").strip()]
            wait = asked_wait(response)
            daily = response.status_code == 429 and bool(re.search(r"per ?day|daily|per_day", response.text, re.I))
            if response.status_code not in (429, 503) or daily or attempt == 2:
                _fail(response, chosen, secret)
            time.sleep(min(wait if wait is not None else 2 ** attempt, 60))
        raise AIError("Groq did not return a transcription.")

    return _cached(identity, lambda: (request(), 0, 0), True)[0]


# ---------------------------------------------------------------- Gemini only: hearing sound
# Gemini can listen to a stretch of audio for final clip review; Groq Whisper transcribes source videos.
def can_hear() -> bool:
    """Gemini can review audio on a finished clip; Groq Whisper transcribes source videos."""
    return analysis_ready()


def fix_models() -> list:
    """Models used for lightweight text processing."""
    return groq_current()["models"]


def hear(model: str, prompt: str, audio: tuple, schema: dict, timeout: float | None = None, temperature: float = 0.4):
    return call(model, prompt, schema, timeout, temperature, audio=audio, task="final_analysis")


def _gemini_text(data):
    """The text in a Gemini answer, or "" when the model answered without any: a safety block, or an
    answer cut off before it began, leaves no candidates, no content, or no parts."""
    cands = data.get("candidates") or []
    if not cands:
        return ""
    parts = (cands[0].get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts)


def see(prompt: str, image: bytes, timeout: float | None = None) -> tuple[str, int, int]:
    """Ask Gemini about one picture."""
    if not analysis_ready() or not image or not models():
        return "", 0, 0
    model = models()[0]
    identity = _cache_identity("gemini", model, prompt, {}, "image-analysis", images=[(image, "image/jpeg")])

    def inspect_image():
        b64 = base64.b64encode(image).decode()
        body = {"contents": [{"role": "user", "parts": [
            {"text": prompt},
            {"inline_data": {"mimeType": "image/jpeg", "data": b64}}]}]}
        r = httpx.post(f"{base_url()}/{_gem(model)}:generateContent", json=body,
                       headers={"x-goog-api-key": key()}, timeout=timeout or 120)
        if r.status_code != 200:
            _fail(r, model)
        data = r.json()
        text = _gemini_text(data)
        u = data.get("usageMetadata", {})
        sent = int(u.get("promptTokenCount") or 0)
        return text, sent, max(0, int(u.get("totalTokenCount") or 0) - sent)
    return _cached(identity, inspect_image, True)


def _gem(model: str) -> str:
    """Gemini names models "models/gemini-2.5-flash"; the address already ends in /models, so only the bare id is used."""
    return model.removeprefix("models/")


def _media_parts(images=None, audio=None) -> list:
    """Pictures and sound as Gemini parts, in order, before the words."""
    parts = [{"inlineData": {"mimeType": typ, "data": base64.b64encode(raw).decode()}} for raw, typ in (images or [])]
    if audio:
        parts.append({"inlineData": {"mimeType": audio[1], "data": base64.b64encode(audio[0]).decode()}})
    return parts


_GEMINI_SCHEMA_ERRORS = (
    "schema",
    "responsemimetype",
    "response_mime_type",
    "json mode",
    "json_mode",
    "application/json",
    "controlled generation",
    "thinking",         # a model that rejects thinkingConfig or temperature still answers a plain request
    "temperature",
)


def _gemini(model, prompt, schema, timeout=None, temperature=0.4, images=None, audio=None, thinking=""):
    url = f"{base_url()}/{_gem(model)}:generateContent"
    headers = {"x-goog-api-key": key()}
    media = _media_parts(images, audio)
    gen = {"temperature": temperature, "responseMimeType": "application/json", "responseSchema": schema}
    if thinking:                   # a number is a thinking budget (older models), a word a thinking level (newer ones)
        gen["thinkingConfig"] = {"thinkingBudget": int(thinking)} if str(thinking).isdigit() else {"thinkingLevel": str(thinking)}
    body = {"contents": [{"role": "user", "parts": media + [{"text": prompt}]}], "generationConfig": gen}
    r = httpx.post(url, json=body, headers=headers, timeout=timeout or 120)
    used_plain = False
    low = (r.text or "").lower() if r.status_code in (400, 422) else ""
    if low and any(t in low for t in _GEMINI_SCHEMA_ERRORS):
        # Models like Gemma in the Gemini list support generateContent without responseSchema, JSON mode, thinking or temperature.
        plain = {"contents": [{"role": "user", "parts": media + [{"text": _wrapped(prompt, schema)}]}]}
        r = httpx.post(url, json=plain, headers=headers, timeout=timeout or 120)
        used_plain = True
    if r.status_code != 200:
        _fail(r, model)
    data = r.json()
    u = data.get("usageMetadata", {})
    sent = int(u.get("promptTokenCount") or 0)
    wrote = max(0, int(u.get("totalTokenCount") or 0) - sent)    # the answer, and any thinking counted with it
    try:
        text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
        parsed = _parse(text) if used_plain else json.loads(text)
    except (KeyError, IndexError, TypeError, ValueError, AIError) as e:
        raise Unreadable("The AI's answer could not be read.", sent, wrote) from e
    return parsed, sent, wrote


def _groq_body(r):
    return r.json()


def _groq(model, prompt, schema, timeout=None, temperature=0.4):
    groq_key_value = groq_current()["key"]
    headers = {"Authorization": f"Bearer {groq_key_value}"}
    content = _wrapped(prompt, schema)
    body = {"model": model, "messages": [{"role": "user", "content": content}], "stream": False}
    body["temperature"] = temperature
    r = httpx.post(f"{config.GROQ_BASE_URL}/chat/completions", json=body, headers=headers, timeout=timeout or 180)
    if r.status_code != 200:
        _fail(r, model, groq_key_value)
    data = _groq_body(r)
    u = data.get("usage") or {}
    sent, wrote = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
    first = (data.get("choices") or [{}])[0]
    text = str((first.get("message") or {}).get("content") or "").strip()
    if not text:
        raise Unreadable("The model sent back an empty answer.", sent, wrote)
    return _parse(text), sent, wrote
