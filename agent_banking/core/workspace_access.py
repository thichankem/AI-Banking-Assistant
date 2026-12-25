"""Workspace accounts, roles, and isolated conversation identifiers."""

import argparse
import base64
import binascii
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from getpass import getpass
from hashlib import sha256, scrypt
from hmac import compare_digest, digest as mac
import json
from pathlib import Path
import secrets
from string import ascii_letters, digits
from threading import BoundedSemaphore, Lock

from agent_banking.chunking.publication_io import atomic_json, publication_lock

ACCOUNT_SESSION_PREFIX = "acct_"
ROLES = {"customer", "operator"}
_PROOF_KEY = secrets.token_bytes(32)
_VERIFIED = {}
_PROOF_LOCK = Lock()
_PASSWORD_SLOTS = BoundedSemaphore(4)


@dataclass(frozen=True)
class Account:
    """Authenticated workspace account carrying username and assigned role."""

    username: str
    role: str

    @property
    def session_prefix(self):
        """Return the account-scoped prefix isolating this user's session identifiers."""
        return ACCOUNT_SESSION_PREFIX + sha256(self.username.encode()).hexdigest()[:32] + "_"


current_account = ContextVar("workspace_account", default=None)


def parse_basic(credential):
    """Decode an HTTP Basic credential string into lowercase (username, password) or empty strings."""
    if len(credential) > 1024:
        return "", ""
    try:
        username, separator, password = base64.b64decode(credential, validate=True).decode("utf-8").partition(":")
    except (binascii.Error, UnicodeError):
        return "", ""
    if not separator:
        return "", ""
    return username.strip().lower(), password


def _username(value):
    """Normalize and validate an account username against length and character rules."""
    clean = value.strip().lower()
    if not 1 <= len(clean) <= 64 or any(char not in ascii_letters + digits + "._-" for char in clean):
        raise ValueError("Invalid account name")
    return clean


def _password_digest(password, salt):
    """Hash password with scrypt using the provided salt and return the hex digest."""
    return scrypt(password.encode("utf-8"), salt=salt, n=2**15, r=8, p=1, maxmem=64 * 1024**2).hex()


@lru_cache(maxsize=4)
def _load_accounts(path, revision):
    """Read, validate, and cache the JSON accounts registry keyed by file revision."""
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, dict):
        raise ValueError("Accounts file must contain an object")
    for name, record in records.items():
        if _username(name) != name or not isinstance(record, dict) or record.get("role") not in ROLES:
            raise ValueError("Invalid account record")
        salt, digest = record.get("salt"), record.get("digest")
        if not isinstance(salt, str) or len(bytes.fromhex(salt)) != 16:
            raise ValueError("Invalid account salt")
        if not isinstance(digest, str) or len(bytes.fromhex(digest)) != 64:
            raise ValueError("Invalid account hash")
    return records


def _accounts(path):
    """Return validated account records reloaded whenever the file's stat signature changes."""
    stat = path.stat()
    return _load_accounts(path, (stat.st_ino, stat.st_mtime_ns, stat.st_size))


def authenticate(path, username, password):
    """Verify a password against the current account file."""
    record = _accounts(path).get(username)
    if not 1 <= len(password) <= 256:
        return None
    salt = bytes(16)
    digest = "0" * 128
    if record:
        salt = bytes.fromhex(record["salt"])
        digest = record["digest"]
    proof = mac(_PROOF_KEY, (username + "\0" + password).encode("utf-8"), "sha256")
    key = (path, username)
    with _PROOF_LOCK:
        verified = _VERIFIED.get(key)
    if record and verified and verified[:2] == (record["salt"], digest) and compare_digest(proof, verified[2]):
        return Account(username, record["role"])
    if not _PASSWORD_SLOTS.acquire(blocking=False):
        raise RuntimeError("Authentication is busy")
    try:
        candidate = _password_digest(password, salt)
    finally:
        _PASSWORD_SLOTS.release()
    if record and compare_digest(candidate, digest):
        with _PROOF_LOCK:
            if len(_VERIFIED) >= 512:
                _VERIFIED.pop(next(iter(_VERIFIED)))
            _VERIFIED[key] = (record["salt"], digest, proof)
        return Account(username, record["role"])
    return None


def save_account(path, username, role, password):
    """Create or update an account record with a fresh scrypt salt under the publication lock."""
    username = _username(username)
    if role not in ROLES:
        raise ValueError("Invalid role")
    if not 12 <= len(password) <= 256:
        raise ValueError("Use a password with 12–256 characters")
    salt = secrets.token_bytes(16)
    record = {"role": role, "salt": salt.hex(), "digest": _password_digest(password, salt)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with publication_lock(path.parent):
        records = {}
        if path.exists():
            records = dict(_accounts(path))
        records[username] = record
        atomic_json(path, records)


def internal_session_id(session_id):
    """Prefix session_id with the current account's isolation prefix when authenticated."""
    account = current_account.get()
    if account is None or session_id is None:
        return session_id
    return account.session_prefix + session_id


def public_session_id(session_id):
    """Strip the current account's internal prefix from session_id when authenticated."""
    account = current_account.get()
    if account is not None:
        return session_id.removeprefix(account.session_prefix)
    return session_id


def main():
    """CLI entrypoint to create or reset a workspace account password."""
    parser = argparse.ArgumentParser(description="Create or reset a workspace account.")
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--username", required=True)
    parser.add_argument("--role", choices=sorted(ROLES), required=True)
    args = parser.parse_args()
    password = getpass("Password: ")
    if password != getpass("Repeat password: "):
        parser.error("Passwords differ")
    try:
        save_account(args.file, args.username, args.role, password)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print("Account saved.")


if __name__ == "__main__":
    main()
