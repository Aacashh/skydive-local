"""Mistral transcription only. No redirects, disk audio, or response logging."""
from http.client import HTTPSConnection, HTTPException
from pathlib import Path
import io
import json
import os
import secrets
import wave

from app.api_cost import record_audio_usage

ROOT = Path(__file__).resolve().parent.parent
NAMES = ("MISTRAL_API_KEY", "MISTRAL_KEY")
MODEL = "voxtral-mini-latest"


class SpeechError(Exception):
    pass


def configured_key(root=ROOT):
    for name in NAMES:
        if value := os.getenv(name, "").strip():
            return value
    for path in (root / ".env", root.parent / ".env"):
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeError):
            continue
        for line in lines:
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() in NAMES:
                value = value.split(" #", 1)[0].strip().strip("'\"").strip()
                if value:
                    return value
    return ""


def wav_bytes(samples):
    import numpy as np
    with io.BytesIO() as buf:
        with wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
        return buf.getvalue()


def transcribe(samples, key, cancel):
    import numpy as np
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise SpeechError("Enter a valid Mistral API key or choose Local.")
    if not len(samples) or np.max(np.abs(samples)) < .001:
        raise SpeechError("No microphone signal. Check the input device and volume.")
    boundary = secrets.token_hex(20)
    parts = []
    for name, value in (("model", MODEL), ("language", "en")):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append((f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="command.wav"'
                  '\r\nContent-Type: audio/wav\r\n\r\n').encode())
    parts.extend([wav_bytes(samples), f"\r\n--{boundary}--\r\n".encode()])
    conn = HTTPSConnection("api.mistral.ai", timeout=18)
    try:
        body = b"".join(parts)
        if cancel.is_set():
            return ""
        conn.request("POST", "/v1/audio/transcriptions", body=body, headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "multipart/form-data; boundary=" + boundary,
        })
        response = conn.getresponse()
        if response.status in (401, 403):
            raise SpeechError("Mistral denied access. Check your key and transcription permissions.")
        if response.status in (402, 429):
            raise SpeechError("Mistral quota or rate limit reached. Try later or choose Local.")
        if response.status != 200:
            raise SpeechError(f"Mistral error ({response.status}). Try again or choose Local.")
        data = json.loads(response.read(65536))
        if not isinstance(data, dict) or not isinstance(data.get("text"), str):
            raise SpeechError("Unexpected Mistral response. Try again or choose Local.")
        record_audio_usage(
            MODEL,
            seconds=len(samples) / 16000.0,
            usage=data.get("usage") if isinstance(data.get("usage"), dict) else None,
            source="stt_batch",
        )
        return "" if cancel.is_set() else data["text"].strip()
    except (OSError, HTTPException, ValueError):
        raise SpeechError("Mistral connection or response failed. Check network or choose Local.") from None
    finally:
        conn.close()
