"""
Practical "AES-512 style" scheme.

There is no standard AES-512 cipher. This module uses a 512-bit master key
(64 bytes) and derives a 256-bit AES key per message, then encrypts with
AES-256-GCM (authenticated encryption).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from typing import Dict

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


SCHEME_ID = "AES512-MASTERKEY+AES256-GCM-v1"
NONCE_SIZE = 12
MASTER_KEY_SIZE = 64
DERIVED_AES_KEY_SIZE = 32


def generate_master_key() -> bytes:
    return os.urandom(MASTER_KEY_SIZE)


def _derive_aes_key(master_key: bytes, nonce: bytes) -> bytes:
    if len(master_key) != MASTER_KEY_SIZE:
        raise ValueError("master_key must be exactly 64 bytes (512 bits)")
    if len(nonce) != NONCE_SIZE:
        raise ValueError("nonce must be exactly 12 bytes")

    hkdf = HKDF(
        algorithm=hashes.SHA512(),
        length=DERIVED_AES_KEY_SIZE,
        salt=nonce,
        info=b"aes512-scheme-derive-aes256-key-v1",
    )
    return hkdf.derive(master_key)


def encrypt(master_key: bytes, plaintext: bytes) -> str:
    nonce = os.urandom(NONCE_SIZE)
    aad = SCHEME_ID.encode("utf-8")
    aes_key = _derive_aes_key(master_key, nonce)
    ciphertext = AESGCM(aes_key).encrypt(nonce, plaintext, aad)

    payload: Dict[str, str] = {
        "v": "1",
        "alg": SCHEME_ID,
        "n": base64.b64encode(nonce).decode("ascii"),
        "ct": base64.b64encode(ciphertext).decode("ascii"),
    }
    return base64.b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii")


def decrypt(master_key: bytes, token: str) -> bytes:
    payload_raw = base64.b64decode(token.encode("ascii"))
    payload = json.loads(payload_raw.decode("utf-8"))

    if payload.get("alg") != SCHEME_ID:
        raise ValueError("unsupported algorithm identifier")

    nonce = base64.b64decode(payload["n"])
    ciphertext = base64.b64decode(payload["ct"])
    aad = SCHEME_ID.encode("utf-8")
    aes_key = _derive_aes_key(master_key, nonce)
    return AESGCM(aes_key).decrypt(nonce, ciphertext, aad)


def _cmd_genkey() -> None:
    key = generate_master_key()
    print(base64.b64encode(key).decode("ascii"))


def _cmd_encrypt(key_b64: str, text: str) -> None:
    key = base64.b64decode(key_b64.encode("ascii"))
    print(encrypt(key, text.encode("utf-8")))


def _cmd_decrypt(key_b64: str, token: str) -> None:
    key = base64.b64decode(key_b64.encode("ascii"))
    plaintext = decrypt(key, token).decode("utf-8")
    print(plaintext)


def main() -> None:
    parser = argparse.ArgumentParser(description="AES-512-style scheme using AES-256-GCM")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("genkey", help="Generate a base64 512-bit master key")

    enc = sub.add_parser("encrypt", help="Encrypt text")
    enc.add_argument("--key", required=True, help="Base64 512-bit master key")
    enc.add_argument("--text", required=True, help="Plaintext")

    dec = sub.add_parser("decrypt", help="Decrypt token")
    dec.add_argument("--key", required=True, help="Base64 512-bit master key")
    dec.add_argument("--token", required=True, help="Encrypted token")

    args = parser.parse_args()
    if args.cmd == "genkey":
        _cmd_genkey()
    elif args.cmd == "encrypt":
        _cmd_encrypt(args.key, args.text)
    elif args.cmd == "decrypt":
        _cmd_decrypt(args.key, args.token)


if __name__ == "__main__":
    main()
