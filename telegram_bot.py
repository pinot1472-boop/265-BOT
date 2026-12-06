"""Envío de mensajes a Telegram. Si faltan TELEGRAM_BOT_TOKEN o TELEGRAM_CHAT_ID, solo escribe en el log (nunca tumba el bot)."""
import logging

import requests

import config

log = logging.getLogger("telegram")
MAX_LEN = 4000


def _chunks(text):
    while text:
        cut = text.rfind("\n", 0, MAX_LEN) if len(text) > MAX_LEN else -1
        cut = cut if cut > 0 else min(MAX_LEN, len(text))
        yield text[:cut]
        text = text[cut:].lstrip("\n")


def send(text):
    log.info("TG: %s", text.replace("\n", " | ")[:300])
    if not (config.TG_TOKEN and config.TG_CHAT):
        return False
    url = f"https://api.telegram.org/bot{config.TG_TOKEN}/sendMessage"
    ok = True
    for part in _chunks(str(text)):
        try:
            r = requests.post(url, json={"chat_id": config.TG_CHAT, "text": part,
                                         "parse_mode": "HTML", "disable_web_page_preview": True}, timeout=15)
            if r.status_code != 200:
                log.warning("Telegram %s: %s", r.status_code, r.text[:200])
                ok = False
        except Exception as e:  # noqa
            log.warning("Telegram error: %s", e)
            ok = False
    return ok
