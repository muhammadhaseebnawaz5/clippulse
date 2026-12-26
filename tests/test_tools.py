"""Fresh-install guidance for FFmpeg and AI configuration errors."""
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ["CLIPPULSE_DATA"] = tempfile.mkdtemp(prefix="pc-tools-")
os.environ.update(DATABASE_URL="", CLIPPULSE_AI_MODELS="gemini-old", GEMINI_API_KEY="test-key-123456")
sys.path.insert(0, ".")
from studio import ai, safe, tools  # noqa: E402

fails = []


def check(name, got, want=True):
    ok = want(got) if callable(want) else got == want
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   got {got!r}"))
    ok or fails.append(name)


real_path = os.environ.get("PATH", "")
exe = ".exe" if sys.platform == "win32" else ""
hidden = Path(tempfile.mkdtemp(prefix="pc-ff-"))
for name in tools.NEEDED:
    f = hidden / (name + exe)
    f.write_bytes(b"x")
    f.chmod(0o755)
os.environ["PATH"] = tempfile.mkdtemp(prefix="pc-empty-")
real_places = tools._places
tools._places = lambda: []
check("missing FFmpeg programs are reported", tools.setup(), ["ffmpeg", "ffprobe"])
err = FileNotFoundError(2, "The system cannot find the file specified")
check("the Windows missing-file error says what to do", "ffmpeg" in safe.friendly(err) and "install" in safe.friendly(err))
tools._places = lambda: [hidden]
check("FFmpeg is found in its configured folder", tools.setup(), [])
os.environ["PATH"] = real_path
tools._places = real_places

check("an unknown Gemini model is explained", ai.explain("HTTP 404 models/gemini-old is not found for API version v1beta"),
      lambda text: "gemini-old" in text and "Find models" in text)
check("a refused API key is explained", ai.explain("HTTP 400 API key not valid"), lambda text: "refused the key" in text)
check("rate limits are explained", ai.explain("HTTP 429 You exceeded your current quota"), lambda text: "limit" in text)
check("an unreachable provider is explained", ai.explain("[Errno 11001] getaddrinfo failed"),
      lambda text: "couldn't reach" in text)
check("unrecognized errors are not guessed at", ai.explain("something odd"), "")
ai.note_problem("HTTP 404 model not found")
check("the dashboard error clears after recovery",
      (bool(ai.problem["text"]), ai.clear_problem(), ai.problem["text"]), (True, None, ""))

print("ALL PASSED" if not fails else f"{len(fails)} failed")
shutil.rmtree(os.environ["CLIPPULSE_DATA"], ignore_errors=True)
shutil.rmtree(hidden, ignore_errors=True)
sys.exit(1 if fails else 0)
