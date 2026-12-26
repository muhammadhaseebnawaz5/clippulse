"""Default single-user setup, AI provider configuration, and removed social routes."""
import os
import sys
import tempfile
from unittest.mock import patch

os.environ["CLIPPULSE_DATA"] = tempfile.mkdtemp(prefix="pc-local-")
os.environ.update(DATABASE_URL="", CLIPPULSE_ACCOUNTS="0", CLIPPULSE_AI_MODELS="",
                  GEMINI_API_KEY="", GROQ_API_KEY="", CLIPPULSE_PUBLIC_URL="http://127.0.0.1:8765")
sys.path.insert(0, ".")
from fastapi.testclient import TestClient  # noqa: E402

from studio import ai, auth, ctx, db, jobs, server  # noqa: E402

db.init()
fails = []
BASE = "http://127.0.0.1:8765"
ORIGIN = {"Origin": BASE}
c = TestClient(server.app, base_url=BASE, follow_redirects=False)


def check(name, got, want=True):
    ok = want(got) if callable(want) else got == want
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   got {got!r}"))
    ok or fails.append(name)


check("the dashboard opens with no sign-in", c.get("/app").status_code, 200)
check("the front page opens the dashboard directly", (c.get("/").status_code, c.get("/").headers.get("location")), (303, "/app"))
status = c.get("/api/status").json()
check("there is one owner, who may do everything", (status["user"]["is_admin"], status["user"]["name"]), (True, "You"))
check("nobody can make an account", c.post("/api/auth/signup", json={"email": "x@example.com", "password": "test-pass-123"}, headers=ORIGIN).status_code, 404)
check("the owner can still create a streamer workspace", c.post("/api/creators", json={"name": "Someone"}, headers=ORIGIN).status_code, 200)

# ---- both supported AI providers can be configured without returning either secret
gkey, qkey = "gemini-secret-for-test-123", "groq-secret-for-test-456"
body = {"gemini_models": "gemini-3.5-flash-lite,gemini-3.1-flash-lite", "gemini_key": gkey,
        "groq_models": "llama-3.3-70b-versatile", "groq_key": qkey,
        "transcription_model": "whisper-large-v3-turbo"}
r = c.put("/api/ai", json=body, headers=ORIGIN)
out = r.json()
check("only Gemini and Groq are exposed", sorted(p["id"] for p in out["providers"]), ["gemini", "groq"])
check("both services become ready", (r.status_code, out["ready"], out["gemini"]["models"], out["groq"]["transcription_model"]),
      (200, True, ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"], "whisper-large-v3-turbo"))
check("neither key nor a partial key is returned", gkey not in r.text and qkey not in r.text
      and "key_hint" not in r.text)
check("both keys remain only in server-side settings",
      (ai.current()["key"], ai.groq_current()["key"]), (gkey, qkey))
with patch.object(ai, "test", return_value={"ok": True, "model": "gemini-3.5-flash-lite"}), \
     patch.object(ai, "test_groq", return_value={"ok": True, "model": "llama-3.3-70b-versatile"}):
    check("Gemini connection testing selects Gemini", c.post("/api/ai/test", json={"provider": "gemini"}).json()["model"],
          "gemini-3.5-flash-lite")
    check("Groq connection testing selects Groq", c.post("/api/ai/test", json={"provider": "groq"}).json()["model"],
          "llama-3.3-70b-versatile")
r = c.request("DELETE", "/api/ai/key", json={"provider": "groq"}, headers=ORIGIN)
check("removing one key leaves the other intact", (r.status_code, ai.current()["key"], ai.groq_current()["key"]),
      (200, gkey, ""))

# ---- active duplicate URL jobs are refused; completed jobs do not block a new run
user_id = auth.local_user().id
with ctx.as_user(user_id):
    active = jobs.create({"type": "url", "url": "https://www.youtube.com/watch?v=abcdefghijk", "name": "Video"},
                         {}, enqueue=False)
    try:
        jobs.create({"type": "url", "url": "https://youtu.be/abcdefghijk?si=share", "name": "Same video"},
                    {}, enqueue=False)
        duplicate_status = "created"
    except jobs.DuplicateJobError:
        duplicate_status = "refused"
    check("equivalent YouTube links do not create concurrent jobs", duplicate_status, "refused")
    active["status"] = "done"
    jobs.save(active)
    another = jobs.create({"type": "url", "url": "https://youtu.be/abcdefghijk?si=share", "name": "Same video"},
                          {}, enqueue=False)
    check("a completed source can be processed again", another["id"] != active["id"])

# ---- old publishing, scheduling, social-account and speech-model endpoints are gone
for path in ("/api/accounts", "/api/posts", "/api/schedule", "/api/speech/en", "/oauth/youtube/start"):
    check(f"removed endpoint {path} is unavailable", c.get(path).status_code, 404)

print("ALL PASSED" if not fails else f"{len(fails)} failed")
import shutil  # noqa: E402
db.engine.dispose()
shutil.rmtree(os.environ["CLIPPULSE_DATA"], ignore_errors=True)
sys.exit(1 if fails else 0)
