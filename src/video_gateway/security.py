from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass


PBKDF2_ITERATIONS = 120_000


@dataclass(frozen=True)
class GeneratedCredential:
    client_id: str
    client_secret: str
    client_secret_hash: str


def generate_team_id() -> str:
    return f"team_{secrets.token_hex(6)}"


def generate_client_id() -> str:
    return f"client_{secrets.token_hex(8)}"


def generate_client_secret() -> str:
    return secrets.token_urlsafe(32)


def hash_secret(secret: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", secret.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_secret(secret: str, encoded_hash: str) -> bool:
    try:
        algorithm, iterations_raw, salt_hex, digest_hex = encoded_hash.split("$", 3)
    except ValueError:
        return False
    if algorithm != "pbkdf2_sha256":
        return False
    try:
        iterations = int(iterations_raw)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except ValueError:
        return False

    actual = hashlib.pbkdf2_hmac("sha256", secret.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


def generate_credential() -> GeneratedCredential:
    client_id = generate_client_id()
    client_secret = generate_client_secret()
    return GeneratedCredential(
        client_id=client_id,
        client_secret=client_secret,
        client_secret_hash=hash_secret(client_secret),
    )
