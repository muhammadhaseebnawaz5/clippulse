"""Transcribe audio with Groq Whisper and return word-level timestamps."""
import io
import re
import wave

import numpy as np

from . import ai

ARABIC_MARKS = re.compile(r"[ً-ْٰـ]")


def _chunks(audio: np.ndarray, lo=12.0, hi=24.0):
    """Split audio at quiet points, keeping words intact while respecting an API-size limit."""
    sr, hop = 16000, 800
    n = len(audio)
    frames = n // hop
    if frames == 0:
        return
    x = audio[:frames * hop].reshape(frames, hop).astype(np.float32)
    rms = np.sqrt((x ** 2).mean(axis=1))
    pos = 0
    while pos < n:
        if n - pos <= hi * sr:
            yield pos, n
            return
        a, b = (pos + int(lo * sr)) // hop, (pos + int(hi * sr)) // hop
        cut = (a + int(np.argmin(rms[a:b]))) * hop + hop // 2
        yield pos, cut
        pos = cut


def transcribe(audio: np.ndarray, on_progress=None, lang: str = "en") -> list:
    """Send bounded WAV chunks to Groq Whisper, preserving timestamps on the full recording."""
    if not ai.groq_ready():
        raise RuntimeError("Set up Groq in AI settings to transcribe audio.")
    samples = np.asarray(audio).reshape(-1)
    if samples.dtype.kind == "f":
        samples = np.clip(samples * 32768, -32768, 32767).astype(np.int16)
    else:
        samples = samples.astype(np.int16, copy=False)
    spans = list(_chunks(samples, 225, 240))
    words = []
    model = ai.groq_current()["transcription_model"]
    total = max(1, len(spans))
    for index, (start, end) in enumerate(spans):
        part = samples[start:end]
        normalized = part.astype(np.float32) / 32768.0
        if len(part) < 4800 or float(np.sqrt(np.mean(normalized ** 2))) < 0.003:
            if on_progress:
                on_progress((index + 1) / total)
            continue
        stream = io.BytesIO()
        with wave.open(stream, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(part.astype("<i2", copy=False).tobytes())
        found = ai.groq_transcribe(stream.getvalue(), lang, model=model)
        if not found:
            raise RuntimeError("Groq Whisper returned no word timestamps for this audio chunk.")
        offset = start / 16000
        words.extend({"w": word["w"], "s": round(word["s"] + offset, 2), "e": round(word["e"] + offset, 2)}
                     for word in found)
        if on_progress:
            on_progress((index + 1) / total)
    for index, word in enumerate(words):
        next_start = words[index + 1]["s"] if index + 1 < len(words) else word["e"] + 0.4
        word["e"] = round(max(word["s"] + 0.08, min(next_start, max(word["e"], word["s"] + 0.6))), 2)
    return words
