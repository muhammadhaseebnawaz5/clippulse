"""Model discovery lists only usable Gemini text models and Groq chat models."""
import os
import sys
import tempfile
from unittest.mock import patch

os.environ["CLIPPULSE_DATA"] = tempfile.mkdtemp(prefix="pc-ai-catalog-")
os.environ.update(DATABASE_URL="", GEMINI_API_KEY="", GROQ_API_KEY="")
sys.path.insert(0, ".")
from studio import ai  # noqa: E402

fails = []


def check(name, got, want=True):
    ok = want(got) if callable(want) else got == want
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   got {got!r}"))
    ok or fails.append(name)


class Reply:
    def __init__(self, data):
        self.status_code, self._data = 200, data
        self.text = str(data)

    def json(self):
        return self._data


gemini_models = {"models": [
    {"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/gemini-3.1-flash-lite", "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/gemini-3.5-flash-tts", "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/embedding-001", "supportedGenerationMethods": ["embedContent"]}]}
with patch.object(ai.httpx, "get", return_value=Reply(gemini_models)), \
     patch.object(ai, "_usable", side_effect=lambda found, *_: found) as usable:
    found = ai.list_models("gemini", with_key="gemini-catalog-key")
check("Gemini discovery returns generation models and excludes audio or embeddings",
      found, ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"])
check("model order prefers the requested Gemini 3.5 Flash Lite",
      ai.recommended(found), "gemini-3.5-flash-lite")

groq_catalog = {"data": [{"id": "whisper-large-v3-turbo"},
                         {"id": "llama-3.3-70b-versatile", "supported_endpoints": ["/v1/chat/completions"]},
                         {"id": "llama-embed-english", "supported_endpoints": ["/v1/embeddings"]}]}
with patch.object(ai.httpx, "get", return_value=Reply(groq_catalog)) as get:
    found = ai.list_models("groq", with_key="groq-catalog-key")
check("Groq discovery returns only chat models", found, ["llama-3.3-70b-versatile"])
check("Groq model discovery sends its own bearer key",
      get.call_args.kwargs["headers"].get("Authorization"), "Bearer groq-catalog-key")
check("Gemini usability filtering was only used for Gemini", usable.call_count, 1)

print("ALL PASSED" if not fails else f"{len(fails)} failed")
import shutil  # noqa: E402
shutil.rmtree(os.environ["CLIPPULSE_DATA"], ignore_errors=True)
sys.exit(1 if fails else 0)
