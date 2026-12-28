"""Gemini analysis, Groq lightweight work and transcription, caching, and usage attribution."""
import json as jsonlib
import os
import sys
import tempfile
from unittest.mock import patch

os.environ["CLIPPULSE_DATA"] = tempfile.mkdtemp(prefix="pc-ai-")
os.environ.update(DATABASE_URL="", GEMINI_API_KEY="", GROQ_API_KEY="")
sys.path.insert(0, ".")
from studio import ai, auth, brain, ctx, db, jobs, usage  # noqa: E402

db.init()
ai.save_settings(gemini_models="gemini-3.5-flash-lite,gemini-3.1-flash-lite",
                 gemini_key="gemini-test-secret", groq_models="llama-3.3-70b-versatile",
                 groq_key="groq-test-secret", transcription_model="whisper-large-v3-turbo")
fails = []


def check(name, got, want=True):
    ok = want(got) if callable(want) else got == want
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   got {got!r}"))
    ok or fails.append(name)


class Reply:
    def __init__(self, status, data, headers=None):
        self.status_code, self._data = status, data
        self.text, self.headers = jsonlib.dumps(data), headers or {}

    def json(self):
        return self._data


clip_result = {"items": [{"hook": "A moment", "score": 90}]}
seen = []


def fake_post(url, json=None, headers=None, timeout=None, data=None, files=None, **_):
    seen.append((url, json, headers or {}, data, files))
    if url.endswith(":generateContent"):
        return Reply(200, {"candidates": [{"content": {"parts": [{"text": jsonlib.dumps(clip_result["items"])}]}}],
                           "usageMetadata": {"promptTokenCount": 9, "totalTokenCount": 14}})
    if url.endswith("/chat/completions"):
        return Reply(200, {"choices": [{"message": {"content": jsonlib.dumps(clip_result)}}],
                           "usage": {"prompt_tokens": 7, "completion_tokens": 3}})
    if url.endswith("/audio/transcriptions"):
        return Reply(200, {"words": [{"word": " Hello", "start": 0.0, "end": 0.5}]})
    return Reply(404, {"error": "unexpected endpoint"})


u, _ = auth._create("ai-test@example.com", "AI test", password_hash="x")
with ctx.as_user(u.id), patch.object(ai.httpx, "post", side_effect=fake_post):
    result, model, tokens = brain.ask_ai("find a clip")
    check("analysis uses Gemini and counts its tokens", (result, model, tokens), (clip_result["items"], "gemini-3.5-flash-lite", 14))
    first_call_count = len(seen)
    brain.ask_ai("find a clip")
    check("identical analysis is served from cache", len(seen), first_call_count)

    result, model, tokens = brain.ask_ai("clean these captions", cheap=True)
    check("lightweight processing uses Groq and counts its tokens",
          (result, model, tokens), (clip_result["items"], "llama-3.3-70b-versatile", 10))
    gemini_call = next(request for request in seen if request[0].endswith(":generateContent"))
    groq_call = next(request for request in seen if request[0].endswith("/chat/completions"))
    check("Gemini receives the Gemini key and no other provider is called",
          ("generativelanguage.googleapis.com" in gemini_call[0],
           gemini_call[2].get("x-goog-api-key"), len([r for r in seen if "generativelanguage.googleapis.com" in r[0]])),
          (True, "gemini-test-secret", 1))
    check("Groq receives the Groq key at its own API endpoint",
          ("api.groq.com" in groq_call[0], groq_call[2].get("Authorization")),
          (True, "Bearer groq-test-secret"))

    words = ai.groq_transcribe(b"small audio payload", "en")
    calls_after_transcription = len(seen)
    again = ai.groq_transcribe(b"small audio payload", "en")
    check("Whisper transcription is cached with word timestamps",
          (words, again, len(seen)), ([{"w": "Hello", "s": 0.0, "e": 0.5}],
                                     [{"w": "Hello", "s": 0.0, "e": 0.5}], calls_after_transcription))
    transcription_call = next(request for request in seen if request[0].endswith("/audio/transcriptions"))
    check("transcription uses Groq Whisper and the configured model",
          (transcription_call[0].endswith("/audio/transcriptions"),
           dict(transcription_call[3])["model"], transcription_call[2].get("Authorization")),
          (True, "whisper-large-v3-turbo", "Bearer groq-test-secret"))
    with ai.httpx.Client() as client:
        multipart = client.build_request("POST", transcription_call[0], headers=transcription_call[2],
                                         data=transcription_call[3], files=transcription_call[4])
        body = b"".join(multipart.stream)
    check("transcription fields encode with the audio multipart body",
          b"whisper-large-v3-turbo" in body and b"audio.wav" in body)

    check("Gemini clip-audio review is enabled when Gemini is configured", jobs.can_listen(), True)
    brain.ask_ai("review the final clip", audio=(b"final clip audio", "audio/wav"))
    review_call = next(request for request in seen
                       if request[0].endswith(":generateContent") and request[1]["contents"][0]["parts"][0].get("inlineData"))
    check("final clip audio is sent to Gemini for analysis",
          review_call[1]["contents"][0]["parts"][0]["inlineData"]["mimeType"], "audio/wav")

    summary = usage.summary({})
    providers = {row[0]: row[1:] for row in summary["by_provider"]}
    tasks = {row[0] for row in summary["by_task"]}
    check("usage is attributed to both providers and their tasks",
          (set(providers), tasks),
          lambda values: {"Gemini", "Groq"} <= values[0]
          and {"analysis", "lightweight", "transcription", "final_analysis"} <= values[1])

public = jsonlib.dumps(ai.public())
check("public settings do not expose either API key",
      "gemini-test-secret" not in public and "groq-test-secret" not in public and "key_hint" not in public)
try:
    ai._fail(Reply(401, {"error": "gemini-test-secret invalid"}), "gemini-3.5-flash-lite", "gemini-test-secret")
except ai.AIError as e:
    check("provider errors redact API keys", "gemini-test-secret" not in str(e) and "<key>" in str(e))
else:
    check("provider errors redact API keys", False)
try:
    ai._fail(Reply(404, {"error": "model not found"}), "llama-3.3-70b-versatile", "groq-test-secret")
except ai.AIError as e:
    check("provider errors retain the requested model", e.model, "llama-3.3-70b-versatile")
    check("Groq errors name the Groq model, not Gemini's", "llama-3.3-70b-versatile" in ai.explain(e, "groq")
          and "gemini-3.5-flash-lite" not in ai.explain(e, "groq"))
else:
    check("provider errors retain the requested model", False)
    check("Groq errors name the Groq model, not Gemini's", False)

print("ALL PASSED" if not fails else f"{len(fails)} failed")
import shutil  # noqa: E402
db.engine.dispose()
shutil.rmtree(os.environ["CLIPPULSE_DATA"], ignore_errors=True)
sys.exit(1 if fails else 0)
