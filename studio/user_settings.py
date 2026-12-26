"""Per-user app preferences and notification settings."""
import json
import threading

from . import config, ctx

_lock = threading.RLock()
_settings_mem: dict = {}
SECRET_KEYS = ("discord_webhook", "telegram_token")
SETTING_DEFAULTS = {"discord_webhook": "", "telegram_token": "", "telegram_chat": "",
                    "digest_hour": 8, "last_digest": "", "tour_done": False, "os_seen": False, "rated": False}


def _dir():
    d = config.user_dir(ctx.uid()) / "accounts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read():
    try:
        data = json.loads((_dir() / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    return data if isinstance(data, dict) else {}


def settings() -> dict:
    uid = ctx.uid()
    if uid not in _settings_mem:
        saved = _read()
        _settings_mem[uid] = {**SETTING_DEFAULTS, **{k: v for k, v in saved.items() if k in SETTING_DEFAULTS}}
    return dict(_settings_mem[uid])


def save_settings(patch: dict) -> dict:
    with _lock:
        saved = settings()
        for k, v in patch.items():
            if k not in SETTING_DEFAULTS:
                continue
            if k in ("tour_done", "os_seen", "rated"):
                v = bool(v)
            elif k == "digest_hour":
                v = max(0, min(23, int(v)))
            else:
                v = str(v).strip()[:300]
                if k == "discord_webhook" and v and not v.startswith("https://discord.com/api/webhooks/"):
                    raise ValueError("That doesn't look like a Discord webhook link.")
                if k in SECRET_KEYS and not v:
                    continue
            saved[k] = v
        directory = _dir()
        temp = directory / "settings.json.tmp"
        temp.write_text(json.dumps(saved, indent=1), encoding="utf-8")
        try:
            temp.chmod(0o600)
        except OSError:
            pass
        temp.replace(directory / "settings.json")
        _settings_mem[ctx.uid()] = saved
        ctx.bump()
        return dict(saved)


def public_settings() -> dict:
    saved = settings()
    return {k: (bool(v) if k in SECRET_KEYS else v) for k, v in saved.items()}
