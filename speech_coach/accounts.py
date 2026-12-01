"""Accounts, plans, daily limits and Paddle billing for Better Yapper.

Everything is stored in one SQLite file (data/app.db), so there is no extra service to pay for.
Passwords are hashed with scrypt. Logins are kept in a signed cookie (HMAC with a secret key
stored in data/secret.key, created on first run).
"""

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from pathlib import Path

DATA = Path(__file__).parent / "data"
DATA.mkdir(exist_ok=True)
DB = DATA / "app.db"
COOKIE = "by_session"
SESSION_DAYS = 60

# Plan limits. Pro is unlimited.
FREE_TRIES_PER_DAY = 5      # scored practice attempts
FREE_TALKS_PER_DAY = 2      # new YouTube links analysed

PRO_STATUSES = {"active", "trialing", "past_due"}  # past_due: Paddle is still retrying the card


def _secret() -> bytes:
    f = DATA / "secret.key"
    if not f.exists():
        f.write_text(secrets.token_hex(32))
        f.chmod(0o600)
    return f.read_text().strip().encode()


def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    con.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            pw_hash TEXT NOT NULL,
            created REAL NOT NULL,
            plan TEXT NOT NULL DEFAULT 'free',
            paddle_customer_id TEXT,
            paddle_subscription_id TEXT,
            subscription_status TEXT,
            renews_at TEXT
        );
        CREATE TABLE IF NOT EXISTS usage (
            user_id INTEGER NOT NULL,
            day TEXT NOT NULL,
            kind TEXT NOT NULL,
            count INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (user_id, day, kind)
        );
        CREATE TABLE IF NOT EXISTS paddle_events (
            id TEXT PRIMARY KEY,
            received REAL NOT NULL,
            type TEXT,
            body TEXT
        );
    """)
    return con


# ---------------------------------------------------------------- passwords and sessions

def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 14, r=8, p=1)
    return f"scrypt${salt.hex()}${h.hex()}"


def check_password(pw: str, stored: str) -> bool:
    try:
        _, salt, h = stored.split("$")
        got = hashlib.scrypt(pw.encode(), salt=bytes.fromhex(salt), n=2 ** 14, r=8, p=1)
        return hmac.compare_digest(got.hex(), h)
    except Exception:
        return False


def make_token(user_id: int) -> str:
    exp = int(time.time()) + SESSION_DAYS * 86400
    body = f"{user_id}.{exp}"
    sig = hmac.new(_secret(), body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def read_token(token: str | None) -> int | None:
    if not token:
        return None
    try:
        uid, exp, sig = token.split(".")
        good = hmac.new(_secret(), f"{uid}.{exp}".encode(), hashlib.sha256).hexdigest()
        if hmac.compare_digest(sig, good) and int(exp) > time.time():
            return int(uid)
    except Exception:
        pass
    return None


# ---------------------------------------------------------------- users

def create_user(email: str, pw: str) -> dict:
    email = email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1] or len(email) > 200:
        raise ValueError("Please enter a real email address.")
    if len(pw) < 8:
        raise ValueError("Use at least 8 characters for your password.")
    with db() as con:
        try:
            cur = con.execute("INSERT INTO users (email, pw_hash, created) VALUES (?, ?, ?)",
                              (email, hash_password(pw), time.time()))
        except sqlite3.IntegrityError:
            raise ValueError("That email already has an account. Log in instead.")
        new_id = cur.lastrowid
    return get_user(new_id)  # after the insert is committed


def login(email: str, pw: str) -> dict:
    with db() as con:
        row = con.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
    if not row or not check_password(pw, row["pw_hash"]):
        raise ValueError("Wrong email or password.")
    return dict(row)


def get_user(user_id: int | None) -> dict | None:
    if not user_id:
        return None
    with db() as con:
        row = con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


def is_pro(user: dict | None) -> bool:
    return bool(user) and user["plan"] == "pro"


# ---------------------------------------------------------------- daily limits

def _today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


def used_today(user_id: int, kind: str) -> int:
    with db() as con:
        row = con.execute("SELECT count FROM usage WHERE user_id=? AND day=? AND kind=?",
                          (user_id, _today(), kind)).fetchone()
    return row["count"] if row else 0


def add_usage(user_id: int, kind: str) -> None:
    with db() as con:
        con.execute("""INSERT INTO usage (user_id, day, kind, count) VALUES (?, ?, ?, 1)
                       ON CONFLICT(user_id, day, kind) DO UPDATE SET count = count + 1""",
                    (user_id, _today(), kind))


def remove_usage(user_id: int, kind: str) -> None:
    """Give a use back, for example when a new talk failed to load."""
    with db() as con:
        con.execute("UPDATE usage SET count = MAX(0, count - 1) WHERE user_id=? AND day=? AND kind=?",
                    (user_id, _today(), kind))


def limit_for(user: dict, kind: str) -> int | None:
    if is_pro(user):
        return None
    return {"tries": FREE_TRIES_PER_DAY, "talks": FREE_TALKS_PER_DAY}[kind]


def public_user(user: dict | None) -> dict | None:
    if not user:
        return None
    out = {"id": user["id"], "email": user["email"], "plan": user["plan"], "status": user["subscription_status"],
           "renews_at": user["renews_at"], "usage": {}}
    for kind in ("tries", "talks"):
        out["usage"][kind] = {"used": used_today(user["id"], kind), "limit": limit_for(user, kind)}
    return out


# ---------------------------------------------------------------- Paddle billing

def paddle_config() -> dict:
    """Settings the browser needs to open Paddle checkout. Empty when Paddle is not set up yet."""
    token = os.environ.get("PADDLE_CLIENT_TOKEN", "")
    return {
        "enabled": bool(token and os.environ.get("PADDLE_PRICE_MONTHLY")),
        "environment": os.environ.get("PADDLE_ENV", "sandbox"),
        "token": token,
        "price_monthly": os.environ.get("PADDLE_PRICE_MONTHLY", ""),
        "price_yearly": os.environ.get("PADDLE_PRICE_YEARLY", ""),
    }


def verify_paddle_signature(raw: bytes, header: str | None, max_age: int = 300) -> bool:
    """Paddle-Signature header looks like 'ts=1671552777;h1=<hex>'. h1 = HMAC-SHA256(secret, f"{ts}:{raw body}")."""
    secret = os.environ.get("PADDLE_WEBHOOK_SECRET", "")
    if not secret or not header:
        return False
    parts = dict(p.split("=", 1) for p in header.split(";") if "=" in p)
    ts, h1 = parts.get("ts"), parts.get("h1")
    if not ts or not h1 or abs(time.time() - int(ts)) > max_age:
        return False
    good = hmac.new(secret.encode(), f"{ts}:".encode() + raw, hashlib.sha256).hexdigest()
    return hmac.compare_digest(good, h1)


def apply_paddle_event(event: dict) -> str:
    """Update a user's plan from a Paddle subscription webhook. Returns what happened, for the log."""
    with db() as con:
        if con.execute("SELECT 1 FROM paddle_events WHERE id = ?", (event.get("event_id"),)).fetchone():
            return "duplicate"
        con.execute("INSERT INTO paddle_events (id, received, type, body) VALUES (?, ?, ?, ?)",
                    (event.get("event_id"), time.time(), event.get("event_type"), json.dumps(event)))
    etype = event.get("event_type", "")
    if not etype.startswith("subscription."):
        return "ignored"
    sub = event.get("data") or {}
    uid = (sub.get("custom_data") or {}).get("user_id")
    with db() as con:
        user = None
        if uid:
            user = con.execute("SELECT * FROM users WHERE id = ?", (int(uid),)).fetchone()
        if not user and sub.get("id"):
            user = con.execute("SELECT * FROM users WHERE paddle_subscription_id = ?", (sub["id"],)).fetchone()
        if not user:
            return "no matching user"
        status = sub.get("status", "")
        plan = "pro" if status in PRO_STATUSES else "free"
        con.execute("""UPDATE users SET plan=?, subscription_status=?, paddle_subscription_id=?,
                       paddle_customer_id=?, renews_at=? WHERE id=?""",
                    (plan, status, sub.get("id"), sub.get("customer_id"), sub.get("next_billed_at"), user["id"]))
    return f"user {user['id']} -> {plan} ({status})"
