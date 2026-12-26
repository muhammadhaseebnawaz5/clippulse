"""Russian captions, headings and hashtags stay in Cyrillic, with correct font coverage."""
import os, re, sys, tempfile
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ["CLIPPULSE_DATA"] = tempfile.mkdtemp(prefix="pc-ru-"); os.environ["DATABASE_URL"] = ""
sys.path.insert(0, ".")
from studio import brain, creators, hashtags, jobs, live, render, roman, templates   # noqa: E402
fails = []


def check(n, got, want=True):
    ok = want(got) if callable(want) else got == want
    print(("PASS " if ok else "FAIL ") + n + ("" if ok else f"   got {got!r}")); ok or fails.append(n)


def ws(text, step=0.5):
    return [{"w": w, "s": round(i * step, 2), "e": round(i * step + 0.4, 2)} for i, w in enumerate(text.split())]


# ---- Russian is a choice for the streamer, the video and the captions
check("a streamer can be set to speak Russian", creators._clean({"lang": "ru"}).get("lang"), "ru")
check("a supported Whisper code needs no local model", creators._clean({"lang": "ar"}).get("lang"), "ar")
check("a malformed language falls back to English", creators._clean({"lang": "not-a-language"}).get("lang"), "en")
check("a video can be marked as spoken in Russian", jobs.clean_options({"lang": "ru"}).get("lang"), "ru")
check("Russian is a caption language one can pick", ("ru" in brain.CAP_LANGS, jobs.clean_options({"cap_lang": "ru"}).get("cap_lang")), (True, "ru"))
check("...and a translation into it is told to stay in Cyrillic", "Cyrillic" in brain.SCRIPT_NOTE["ru"])

# ---- Cyrillic stays Cyrillic
check("Russian words are left as they are, never spelled in Latin letters", roman.to_roman("Ты это видел? Ёжик, йод"), "Ты это видел? Ёжик, йод")
check("...they need no Roman spelling", roman.needs_roman("клипайте"), False)
check("...and the caption fonts can draw them", roman.drawable("ПРИВЕТ, МИР Ёё"), True)
check("Greek and Korean are still spelled in Roman letters", (roman.to_roman("Ελλάδα"), roman.to_roman("안녕")), ("Ellada", "annyeong"))
check("Hindi still is too", roman.to_roman("चूना जो उसको"), "chuna jo usko")
check("a Russian video keeps its captions in Russian, not English", brain.needs_translation("ru"), False)
check("...so do Ukrainian, Belarusian and Bulgarian", [brain.needs_translation(x) for x in ("uk", "be", "bg")], [False] * 3)
check("Arabic and Japanese are still made English", (brain.needs_translation("ar"), brain.needs_translation("ja")), (True, True))
check("the AI is told Russian captions stay Russian, in Cyrillic", "Russian, Ukrainian" in brain.LISTEN and "Cyrillic" in brain.LISTEN
      and "Russian" not in re.search(r"Any other language not written\s+in Latin letters \(([^)]*)\)", brain.LISTEN).group(1))
check("...and so do headings, titles and descriptions", "Cyrillic" in brain.RULES and "(Arabic, Russian" not in brain.RULES)

brain.ask_ai = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("The AI is not set up on this server."))
src = ws("ну ты это видел вообще")
got = brain.english_captions(src, "ru", "Стрим")
check("with no AI, Russian captions come out exactly as said, in Cyrillic", " ".join(w["w"] for w in got), "ну ты это видел вообще")
answer = {}
brain.ask_ai = lambda prompt, schema=None, purpose="", **k: (answer["now"], "m", 10)
answer["now"] = ["Ну,", "ты", "это", "видел", "вообще?"]
got = brain.fix_caption_words(src, "Стрим", "ru")
check("the AI's tidying of Russian is used (capitals, punctuation)", " ".join(w["w"] for w in got), "Ну, ты это видел вообще?")
answer["now"] = ["ну", "ты", "это", "машина", "вообще"]
got = brain.fix_caption_words(src, "Стрим", "ru")
check("...but a different Russian word swapped in is not", " ".join(w["w"] for w in got), "ну ты это видел вообще")
answer["now"] = ["well", "you", "this", "saw", "really"]
got = brain.fix_caption_words(src, "Стрим", "ru")
check("...nor a translation into English", " ".join(w["w"] for w in got), "ну ты это видел вообще")
check("...every word keeps its own moment", [(w["s"], w["e"]) for w in got], [(w["s"], w["e"]) for w in src])

# ---- Gemini reviews Russian audio while reusing Whisper transcript timing
russian = [{"text": t, "start": s, "end": s + 0.4} for t, s in (("Ты", 9.0), ("это", 12.0), ("видел?", 15.0), ("Жесть.", 20.0))]
local = [{"w": t, "s": s, "e": s + 0.3} for t, s in (("ты", 10.0), ("это", 10.5), ("видел", 11.0), ("жесть", 11.4))]
brain.ask_ai = lambda prompt, schema=None, purpose="", audio=None, **k: ({"start": 8.0, "end": 30.0, "language": "ru", "spoken": "ru",
                                                                          "phrases": russian}, "m", {})
brain.can_listen = lambda: True                    # as with Gemini, the one AI that can hear
g = brain.listen((b"x", "audio/ogg"), None, 40.0, 8.0, 30.0, 15, 60, local, spoken="ru")
check("Russian already transcribed by Whisper keeps its language", g["lang"], "ru")
check("...its captions keep the transcript's exact times", ([w["w"] for w in g["words"]], [w["s"] for w in g["words"]]),
      (["Ты", "это", "видел?", "Жесть."], [10.0, 10.5, 11.0, 11.4]))
g = brain.listen((b"x", "audio/ogg"), None, 40.0, 8.0, 30.0, 15, 60, [], spoken="ru")
check("an empty Whisper transcript still uses Gemini's Russian phrases", ([w["w"] for w in g["words"]], g["lang"]),
      (["Ты", "это", "видел?", "Жесть."], "ru"))

# ---- headings of a Russian video are asked for in Russian, and an English one is not used
ru_lines = "\n".join(f"[{i}] ну ты это видел вообще, это просто жесть какая-то" for i in range(6))
check("finding clips in a Russian video says plainly: headings in Russian, in Cyrillic",
      "Cyrillic letters: never in" in brain._rules(15, 60, ru_lines))
check("...an English video gets no such note", "Cyrillic letters: never in" in brain._rules(15, 60, "[0] he really thought that would work " * 10), False)
check("the AI that hears the clip is told a Russian clip gets a Russian heading", "Russian captions, a Russian heading" in brain.LISTEN)
brain.ask_ai = lambda prompt, schema=None, purpose="", audio=None, **k: ({"start": 8.0, "end": 30.0, "language": "ru", "spoken": "ru",
                                                                          "phrases": russian, "hook": "He really saw that 💀"}, "m", {})
g = brain.listen((b"x", "audio/ogg"), None, 40.0, 8.0, 30.0, 15, 60, local, spoken="ru", hook="Он это реально видел")
check("...and an English heading it writes for a Russian clip is dropped (the earlier one stays)", g["hook"], "")
brain.ask_ai = lambda prompt, schema=None, purpose="", audio=None, **k: ({"start": 8.0, "end": 30.0, "language": "ru", "spoken": "ru",
                                                                          "phrases": russian, "hook": "Он реально это видел 💀"}, "m", {})
g = brain.listen((b"x", "audio/ogg"), None, 40.0, 8.0, 30.0, 15, 60, local, spoken="ru")
check("...a Russian one is used", g["hook"], "Он реально это видел 💀")

# ---- drawn with a font that has Cyrillic letters
try:
    from fontTools.ttLib import TTFont
    for name, f in {n: render.FONT_FILES[n] for n in render.HAS_CYRILLIC}.items():
        cm = TTFont(Path("studio/fonts") / f).getBestCmap()
        check(f"{name} has every Russian and Ukrainian letter", all(ord(c) in cm for c in "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюяІЇЄҐіїєґ"))
except ImportError:
    print("(fontTools is not installed: the fonts' letters are not checked)")
for name, f in render.CYRILLIC_FONTS.items():
    check(f"{name} comes with ClipPulse, with its licence", (Path("studio/fonts") / f).is_file())
check("...the licences are there", all((Path("studio/fonts") / n).is_file() for n in ("OFL-montserrat.txt", "OFL-oswald.txt", "OFL-russoone.txt")))
check("Russo One is a caption font one can pick, and it draws Cyrillic itself", ("Russo One" in templates.FONTS,
      render.cyrillic_font("Russo One", "привет")), (True, "Russo One"))
check("a playful style (Bangers) draws Russian in Russo One", render.cyrillic_font("Bangers", "привет"), "Russo One")
check("...a narrow one (Anton) in Oswald", render.cyrillic_font("Anton", "привет"), "Oswald Bold")
check("...and English text keeps the style's own font", render.cyrillic_font("Bangers", "hello"), "Bangers")


def cap_font(ass):
    return re.search(r"^Style: Cap,([^,]+),", ass, re.M).group(1)


ass = render.build_ass(ws("ну ты это видел вообще"), 0, 3, "Он реально поверил 💀", "bounce", ["видел"], 300, 1380)
check("Russian captions in a Poppins style are drawn in Montserrat ExtraBold", cap_font(ass), "Montserrat ExtraBold")
check("...the Russian heading too", "\\fnMontserrat ExtraBold" in ass)
hype = lambda hl: render.build_ass(ws("ну ты это видел вообще"), 0, 3, "", "hype", hl, 300, 1380)   # noqa: E731
check("a Russian highlight word lights up, as English ones do", hype(["Видел"]) != hype([]))
check("...in capitals, as the style says", "ВООБЩЕ" in ass)
check("narrow styles (Anton) get the narrow Cyrillic font", cap_font(render.build_ass(ws("жесть полная"), 0, 2, "", "hype", [], 300, 1380)), "Oswald Bold")
check("English captions keep the style's own font", cap_font(render.build_ass(ws("no way bro"), 0, 2, "He did it", "bounce", [], 300, 1380)), "Poppins ExtraBold")
check("...and an English heading has no font change", "\\fnMontserrat" not in render.build_ass(ws("no way bro"), 0, 2, "He did it", "bounce", [], 300, 1380))
check("Russian words are placed one by one, like English (not as a whole line)",
      not any("\\q0" in l for l in ass.splitlines() if ",Cap," in l))
check("Russian is measured with the Cyrillic font's own widths", render._Font.get("Montserrat ExtraBold").width("ЖЖЖ", 100) > render._Font.get("Montserrat ExtraBold").width("i", 100))

check("a Russian text added in the Studio is drawn with a Cyrillic font too",
      "Oswald Bold" in render.text_layers_ass([{"text": "привет", "at": 0, "dur": 2, "font": "Anton"}], lambda t: t))

# ---- hashtags the AI writes in Russian are kept
check("a Russian hashtag is kept", hashtags._tag("Лабубу"), "лабубу")
check("...a Ukrainian one too, with its own letters", hashtags._tag("Україна"), "україна")
check("...and Latin ones as before", hashtags._tag("#GTA6"), "gta6")
check("a Cyrillic channel name becomes its tag", hashtags.channel_tag("Братишкин Live"), "братишкин")
check("words said again and again become tags, everyday Russian words don't",
      hashtags.keywords("Опять купил лабубу. Лабубу дорогая, лабубу новая, ну это просто вообще просто"), ["лабубу"])

# ---- someone asks for a clip, in Russian
for w in ("клипни", "Клипните!", "клипаните", "КЛИПАЙТЕ", "заклипай,", "заклипайте", "клипаем", "clip", "Clip"):
    check(f"\"{w}\" asks for a clip", live.Session.asks_for_clip(w), True)
for w in ("клип", "клипы", "клипом", "клипать", "клиника", "eclipse", "чипсы"):
    check(f"\"{w}\" does not", live.Session.asks_for_clip(w), False)
check("a streamer's own Russian trigger matches whether ё is written or not", (live._plain("Ещё!"), live._plain("еще")), ("еще", "еще"))

if fails:
    print(f"\n{len(fails)} FAILED:", *fails, sep="\n  ")
    sys.exit(1)
print("ALL PASSED")
