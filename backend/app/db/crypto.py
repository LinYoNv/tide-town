from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ENC_PREFIX = "enc:v1:"
_PURE_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
_SENSITIVE_HEADER_KEYS = frozenset(
    {
        "authorization",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "cookie",
        "set-cookie",
        "proxy-authorization",
    }
)


def atomic_write_bytes(path: Path, data: bytes, mode: int = 0o600) -> None:
    """Atomically write binary bytes with O_BINARY, full write loop, fsync, and restrictive permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
    fd = os.open(str(tmp_path), flags, mode)
    try:
        try:
            view = memoryview(data)
            written = 0
            total = len(view)
            while written < total:
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError(f"Short write to {tmp_path}: wrote {written}/{total} bytes")
                written += n
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.chmod(tmp_path, mode)
        except OSError:
            pass
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class SecretManager:
    """Manages 32-byte AES-256-GCM master key at data_dir/app.secret."""

    def __init__(self, secret_path: Path) -> None:
        self.secret_path = secret_path
        self._key = self._load_or_create_key()
        self._aesgcm = AESGCM(self._key)

    def _load_or_create_key(self) -> bytes:
        if self.secret_path.exists():
            raw = self.secret_path.read_bytes()
            if len(raw) == 32:
                return raw
            decoded = base64.urlsafe_b64decode(raw.strip() + b"===")
            if len(decoded) == 32:
                return decoded
            raise ValueError(f"Invalid master secret length in {self.secret_path}")
        key = os.urandom(32)
        atomic_write_bytes(self.secret_path, key, mode=0o600)
        return key

    def encrypt(self, plaintext: str) -> str:
        nonce = os.urandom(12)
        ct = self._aesgcm.encrypt(nonce, plaintext.encode("utf-8"), None)
        b64 = base64.urlsafe_b64encode(nonce + ct).decode("ascii").rstrip("=")
        return f"{ENC_PREFIX}{b64}"

    def decrypt(self, ciphertext: str) -> str:
        if not ciphertext.startswith(ENC_PREFIX):
            raise ValueError("Ciphertext missing enc:v1: prefix")
        payload = ciphertext[len(ENC_PREFIX) :]
        padding = "=" * (-len(payload) % 4)
        raw = base64.urlsafe_b64decode(payload + padding)
        if len(raw) < 12 + 16:
            raise ValueError("Ciphertext too short")
        nonce, ct = raw[:12], raw[12:]
        pt = self._aesgcm.decrypt(nonce, ct, None)
        return pt.decode("utf-8")


def mask_secret_tail(secret: str | None) -> str | None:
    if not secret:
        return None
    if len(secret) <= 4:
        return "****"
    return f"****{secret[-4:]}"


def is_pure_hex(value: str) -> bool:
    return bool(_PURE_HEX_RE.fullmatch(value))


def generate_base64url_token(num_bytes: int = 32) -> str:
    """Generate a high-entropy base64url token guaranteed never to be pure hex."""
    for _ in range(16):
        token = secrets.token_urlsafe(num_bytes)
        if not is_pure_hex(token):
            return token
    return f"t_{secrets.token_urlsafe(num_bytes)}"


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt_bytes = salt if salt is not None else os.urandom(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt_bytes, n=2**14, r=8, p=1, dklen=32)
    s_b64 = base64.urlsafe_b64encode(salt_bytes).decode("ascii").rstrip("=")
    k_b64 = base64.urlsafe_b64encode(dk).decode("ascii").rstrip("=")
    return f"scrypt:16384:8:1:{s_b64}:{k_b64}"


def verify_password(password: str, stored: str) -> bool:
    parts = stored.split(":")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        salt = base64.urlsafe_b64decode(parts[4] + "=" * (-len(parts[4]) % 4))
        expected = base64.urlsafe_b64decode(parts[5] + "=" * (-len(parts[5]) % 4))
    except Exception:
        return False
    actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=len(expected))
    return hmac.compare_digest(actual, expected)


def redact_headers(headers: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for k, v in headers.items():
        if k.lower() in _SENSITIVE_HEADER_KEYS:
            cleaned[k] = "[REDACTED]"
        else:
            cleaned[k] = v
    return cleaned
