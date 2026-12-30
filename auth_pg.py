# STRATA - Dashboard Account System
# Copyright (c) 2026 A Generation Forwordz Foundation
# Licensed under PolyForm Noncommercial 1.0.0 - see LICENSE file
#
# Handles password hashing, session tokens, and seed phrase recovery
# for the web dashboard. Uses ONLY Python standard library - no extra
# pip packages, no RAM impact on the Pi.
#
# AI clients (Claude Code, Codex, bots) still use the API key.
# This auth layer is specifically for human users on the dashboard.

import hashlib
import hmac
import os
import secrets
import psycopg2
import psycopg2.extras
from datetime import datetime, timedelta

# PostgreSQL connection via shared pool

# PBKDF2 config - 480K iterations balances security vs Pi CPU speed.
# On a Pi 4B this takes ~0.3s per hash which is fine for login but
# prevents brute-force attacks (attacker gets ~3 guesses/sec on Pi hardware).
PBKDF2_ITERATIONS = 480_000
SALT_LENGTH = 32
SESSION_TOKEN_BYTES = 32  # 256-bit random tokens

# 256 simple English words for seed phrase generation.
# 12 random picks from 256 words = 96 bits of entropy (2^96 possible phrases).
# That's ~79 billion billion billion combinations - effectively unguessable.
# Words chosen to be: common, easy to spell, unambiguous, 4-7 letters each.
SEED_WORDS = [
    "acorn", "alarm", "album", "alder", "alert", "alive", "alley", "amber",
    "ample", "angel", "ankle", "anvil", "apple", "arena", "armor", "arrow",
    "atlas", "awake", "badge", "bagel", "baker", "basil", "basin", "batch",
    "beach", "beard", "bench", "berry", "birch", "blade", "blank", "blaze",
    "blend", "bloom", "board", "bonus", "booth", "bound", "brace", "brain",
    "brave", "bread", "brick", "bride", "brief", "brisk", "broad", "brook",
    "brush", "build", "bunch", "cabin", "cable", "camel", "candy", "cargo",
    "cedar", "chain", "chalk", "charm", "chase", "chess", "chief", "cider",
    "civic", "claim", "clamp", "clash", "clasp", "clean", "clerk", "cliff",
    "climb", "clock", "cloth", "cloud", "coach", "coral", "couch", "cover",
    "craft", "crane", "crash", "cream", "crisp", "cross", "crowd", "crush",
    "curve", "cycle", "daily", "dance", "delta", "depot", "diary", "diver",
    "donor", "draft", "drain", "drawn", "drift", "drill", "drums", "dwell",
    "eagle", "earth", "easel", "elbow", "elder", "ember", "entry", "equal",
    "evade", "extra", "fable", "faith", "feast", "fence", "fiber", "field",
    "flame", "flask", "flock", "flood", "flora", "fluid", "flute", "focal",
    "forge", "forum", "found", "frame", "fresh", "frost", "fruit", "gable",
    "gauge", "giant", "given", "gland", "glass", "gleam", "globe", "glove",
    "grace", "grain", "grand", "grant", "grape", "grasp", "grind", "grove",
    "guard", "guide", "haven", "hazel", "heart", "hedge", "heron", "hinge",
    "honey", "hover", "humor", "ideal", "index", "inner", "input", "ivory",
    "jewel", "joint", "judge", "juice", "kayak", "known", "label", "latch",
    "layer", "lemon", "level", "light", "lilac", "linen", "lodge", "lunar",
    "lunch", "maple", "march", "marsh", "mason", "medal", "merge", "metal",
    "minor", "model", "moist", "mound", "mural", "nerve", "noble", "north",
    "noted", "novel", "ocean", "olive", "onset", "opera", "orbit", "organ",
    "otter", "outer", "oxide", "paint", "panel", "paper", "patch", "pearl",
    "pedal", "penny", "phase", "piano", "pilot", "pitch", "pixel", "place",
    "plank", "plant", "plaza", "plumb", "polar", "pouch", "power", "press",
    "price", "pride", "prism", "probe", "prong", "pulse", "quail", "quest",
    "radar", "raven", "realm", "ridge", "rival", "robin", "royal", "ruler",
    "salad", "scale", "scout", "shaft", "shell", "shore", "sigma", "silk",
]


class _PGConnWrapper:
    """Wrapper that adds .execute() to psycopg2 connections.
    psycopg2 connections dont have .execute() — only cursors do.
    This wrapper creates a cursor behind the scenes so auth.py code
    works without rewriting every function body."""
    def __init__(self, conn):
        self._conn = conn
        self._cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    def execute(self, sql, params=None):
        if params:
            self._cur.execute(sql, params)
        else:
            self._cur.execute(sql)
        return self._cur
    def commit(self):
        self._conn.commit()
    def rollback(self):
        self._conn.rollback()
    def close(self):
        self._cur.close()
        self._conn.close()
    def cursor(self):
        return self._conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

def _get_db():
    """Get a PostgreSQL connection for auth operations.
    Uses the same env vars as db_pg.py for consistency."""
    conn = psycopg2.connect(
        host=os.environ.get("STRATA_PG_HOST", "localhost"),
        port=int(os.environ.get("STRATA_PG_PORT", "5432")),
        dbname=os.environ.get("STRATA_PG_DB", "strata_db"),
        user=os.environ.get("STRATA_PG_USER", "strata"),
        password=os.environ.get("STRATA_PG_PASSWORD", ""),
    )
    return _PGConnWrapper(conn)


def init_auth_tables():
    """Verify auth tables exist in PostgreSQL.
    Schema created by strata_pg_schema.sql."""
    conn = _get_db()
    try:
        cur = conn.cursor()
        # Add columns that the base schema might be missing
        migrations = [
            "ALTER TABLE users ADD COLUMN IF NOT EXISTS device_name TEXT DEFAULT ''",
            "ALTER TABLE users ADD COLUMN IF NOT EXISTS seed_hash TEXT",
            # Older tables required a username that setup never fills in, which stopped the first login.
            # Make it optional and keep the column and its data. Fails harmlessly where it doesn't exist.
            "ALTER TABLE users ALTER COLUMN username DROP NOT NULL",
            "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS id SERIAL",
            "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS device_name TEXT DEFAULT ''",
            "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS remember_days INTEGER DEFAULT 30",
            "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS last_used TIMESTAMPTZ",
            "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS name_changed_at TIMESTAMPTZ",
            "ALTER TABLE login_history ADD COLUMN IF NOT EXISTS device_name TEXT DEFAULT ''",
            "ALTER TABLE login_history ADD COLUMN IF NOT EXISTS user_agent TEXT DEFAULT ''",
            "ALTER TABLE login_history ADD COLUMN IF NOT EXISTS user_id INTEGER",
            "ALTER TABLE login_history ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ DEFAULT NOW()",
            "CREATE INDEX IF NOT EXISTS idx_sessions_token ON sessions(token)",
            "CREATE INDEX IF NOT EXISTS idx_login_history_created ON login_history(created_at)",
        ]
        for stmt in migrations:
            # One commit per step, so a step that fails can't undo the ones before it
            try:
                cur.execute(stmt)
                conn.commit()
            except Exception:
                conn.rollback()
        cur.close()
        print("[auth] Auth tables verified")
    finally:
        conn.close()



# ============================================================
# PASSWORD HASHING - PBKDF2-SHA256 (built into Python)
# ============================================================
# No bcrypt, no argon2, no pip install needed. PBKDF2 with 480K
# iterations is OWASP-recommended and runs fine on Pi hardware.

def hash_password(password):
    """Hash a password using PBKDF2-SHA256 with random salt.
    Returns 'salt_hex:key_hex' string for storage."""
    salt = os.urandom(SALT_LENGTH)
    key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return salt.hex() + ":" + key.hex()


def verify_password(password, stored_hash):
    """Verify a password against a stored PBKDF2 hash.
    Uses constant-time comparison to prevent timing attacks."""
    try:
        salt_hex, key_hex = stored_hash.split(":")
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(key_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
        return hmac.compare_digest(actual, expected)
    except (ValueError, AttributeError):
        return False


# ============================================================
# SEED PHRASE - 12-word recovery key (like a Bitcoin wallet)
# ============================================================
# Generated once during setup, shown to the user ONCE, never stored
# in plaintext. Only the hash is kept. If user forgets their password,
# entering the 12 words correctly resets it.

def generate_seed_phrase():
    """Generate a 12-word recovery phrase from 256 curated words.
    96 bits of entropy - effectively unguessable by brute force."""
    return " ".join(secrets.choice(SEED_WORDS) for _ in range(12))


# ============================================================
# ACCOUNT MANAGEMENT
# ============================================================

def is_setup_complete():
    """Check if the initial account has been created."""
    conn = _get_db()
    try:
        count = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()["cnt"]
        return count > 0
    except psycopg2.OperationalError:
        # Table might not exist yet on very first run
        return False
    finally:
        conn.close()


def setup_account(password, device_name=""):
    """Create the owner account. Only works once (single-user system).

    Returns (seed_phrase, None) on success, or (None, error_message) on failure.
    The seed phrase is shown to the user ONCE - we only store its hash.
    """
    if is_setup_complete():
        return None, "Account already exists. Use login instead."

    seed_phrase = generate_seed_phrase()
    password_hash = hash_password(password)
    seed_hash = hash_password(seed_phrase)

    conn = _get_db()
    try:
        conn.execute(
            "INSERT INTO users (password_hash, device_name, seed_hash) VALUES (%s, %s, %s)",
            (password_hash, device_name[:100], seed_hash),
        )
        conn.commit()
        return seed_phrase, None
    except Exception as e:
        return None, str(e)
    finally:
        conn.close()


def login(password):
    """Authenticate with password. Returns user dict or None."""
    conn = _get_db()
    try:
        row = conn.execute("SELECT * FROM users ORDER BY id LIMIT 1").fetchone()
        if not row:
            return None
        if verify_password(password, row["password_hash"]):
            # Update last login timestamp
            conn.execute(
                "UPDATE users SET last_login = %s WHERE id = %s",
                (datetime.now().isoformat(), row["id"]),
            )
            conn.commit()
            return dict(row)
        return None
    finally:
        conn.close()


def change_password(old_password, new_password):
    """Change password. Requires the current password to authorize.
    Returns (True, None) on success, (False, error_message) on failure."""
    conn = _get_db()
    try:
        row = conn.execute("SELECT * FROM users ORDER BY id LIMIT 1").fetchone()
        if not row:
            return False, "No account found."
        if not verify_password(old_password, row["password_hash"]):
            return False, "Current password is incorrect."
        new_hash = hash_password(new_password)
        conn.execute("UPDATE users SET password_hash = %s WHERE id = %s", (new_hash, row["id"]))
        conn.commit()
        return True, None
    finally:
        conn.close()


def recover_with_seed(seed_phrase, new_password):
    """Reset password using the 12-word recovery phrase.
    Invalidates ALL existing sessions for security (password was lost/compromised).
    Returns (True, None) on success, (False, error_message) on failure."""
    conn = _get_db()
    try:
        row = conn.execute("SELECT * FROM users ORDER BY id LIMIT 1").fetchone()
        if not row:
            return False, "No account found."
        if not verify_password(seed_phrase.strip().lower(), row["seed_hash"]):
            return False, "Recovery phrase is incorrect. Check spelling and word order."
        new_hash = hash_password(new_password)
        conn.execute("UPDATE users SET password_hash = %s WHERE id = %s", (new_hash, row["id"]))
        # Kill all sessions - if the password was lost, any existing sessions
        # might be from an attacker. Clean slate.
        conn.execute("DELETE FROM sessions WHERE user_id = %s", (row["id"],))
        conn.commit()
        return True, None
    finally:
        conn.close()


# ============================================================
# SESSION MANAGEMENT
# ============================================================
# Sessions are random 256-bit tokens stored in the database.
# Each device gets its own session. The dashboard sends the token
# with every API request in the Authorization: Bearer header.

def create_session(user_id, device_name="", days=30):
    """Create a new session token for a device.
    Returns the token string (stored in browser localStorage)."""
    token = secrets.token_urlsafe(SESSION_TOKEN_BYTES)
    expires = (datetime.now() + timedelta(days=days)).isoformat()

    conn = _get_db()
    try:
        conn.execute(
            "INSERT INTO sessions (user_id, token, device_name, remember_days, expires_at) VALUES (%s, %s, %s, %s, %s)",
            (user_id, token, device_name[:100], days, expires),
        )
        # Housekeeping: remove expired sessions so the table doesn't grow forever
        conn.execute("DELETE FROM sessions WHERE expires_at < %s", (datetime.now().isoformat(),))
        conn.commit()
        return token
    finally:
        conn.close()


def validate_session(token):
    """Check if a session token is valid and not expired.
    Updates last_used timestamp on each check (tracks device activity).
    Returns session dict or None."""
    if not token:
        return None
    conn = _get_db()
    try:
        row = conn.execute(
            """SELECT s.id, s.user_id, s.device_name, s.expires_at, s.created_at, s.remember_days
               FROM sessions s
               WHERE s.token = %s AND s.expires_at > %s""",
            (token, datetime.now().isoformat()),
        ).fetchone()
        if row:
            conn.execute(
                "UPDATE sessions SET last_used = %s WHERE id = %s",
                (datetime.now().isoformat(), row["id"]),
            )
            conn.commit()
            return dict(row)
        return None
    finally:
        conn.close()


def delete_session(token):
    """Delete a specific session (logout)."""
    conn = _get_db()
    try:
        conn.execute("DELETE FROM sessions WHERE token = %s", (token,))
        conn.commit()
    finally:
        conn.close()


def get_active_sessions():
    """List all active (non-expired) sessions with their IDs.
    Used by settings page to show connected devices + revoke buttons."""
    conn = _get_db()
    try:
        rows = conn.execute(
            """SELECT id, device_name, created_at, last_used, expires_at, remember_days
               FROM sessions
               WHERE expires_at > %s
               ORDER BY last_used DESC""",
            (datetime.now().isoformat(),),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def is_device_name_taken(device_name, exclude_session_token=None):
    """Check if a device name is already used by an active session.
    Optionally exclude a specific session (so a device can 'keep' its own name).
    Case-insensitive comparison - 'My-Laptop' and 'my-laptop' are the same."""
    if not device_name or not device_name.strip():
        return False  # blank names are always allowed (they show as "Unknown")
    conn = _get_db()
    try:
        if exclude_session_token:
            row = conn.execute(
                """SELECT COUNT(*) FROM sessions
                   WHERE LOWER(device_name) = LOWER(%s) AND token != %s AND expires_at > %s""",
                (device_name.strip(), exclude_session_token, datetime.now().isoformat()),
            ).fetchone()
        else:
            row = conn.execute(
                """SELECT COUNT(*) FROM sessions
                   WHERE LOWER(device_name) = LOWER(%s) AND expires_at > %s""",
                (device_name.strip(), datetime.now().isoformat()),
            ).fetchone()
        return row["count"] > 0
    finally:
        conn.close()


def refresh_session_by_device(device_name, user_id, days=30):
    """Refresh an existing session for a device name.
    If someone logs in with the correct password and a device name that
    already exists, we replace the old session with a fresh one instead
    of rejecting them. This is the expected behavior — same user, same
    device label, new token. Returns the new token string."""
    conn = _get_db()
    try:
        # Delete the old session(s) with this device name
        conn.execute(
            "DELETE FROM sessions WHERE LOWER(device_name) = LOWER(%s) AND expires_at > %s",
            (device_name.strip(), datetime.now().isoformat()),
        )
        conn.commit()
    finally:
        conn.close()
    # Create a fresh session with the same device name
    return create_session(user_id, device_name, days=days)


# ============================================================
# LOGIN HISTORY — Every login gets recorded (success or fail)
# ============================================================
# The account owner can see who accessed their dashboard, from
# what device, at what time. Even if they didn't post anything.

def record_login(user_id, device_name="", ip_address="", user_agent="", success=True):
    """Record a login attempt in the history table.
    Called on every login — successful or failed."""
    conn = _get_db()
    try:
        conn.execute(
            """INSERT INTO login_history (user_id, device_name, ip_address, user_agent, success)
               VALUES (%s, %s, %s, %s, %s)""",
            (user_id, device_name[:100], ip_address[:45], user_agent[:500], bool(success)),
        )
        # Keep history from growing forever — cap at 500 entries
        conn.execute("""
            DELETE FROM login_history WHERE id NOT IN (
                SELECT id FROM login_history ORDER BY created_at DESC LIMIT 500
            )
        """)
        conn.commit()
    finally:
        conn.close()


def get_login_history(limit=50):
    """Get recent login history. Returns list of dicts with
    device_name, ip_address, user_agent, success, created_at."""
    conn = _get_db()
    try:
        rows = conn.execute(
            """SELECT device_name, ip_address, user_agent, success, created_at
               FROM login_history
               ORDER BY created_at DESC
               LIMIT %s""",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def revoke_session(session_id):
    """Revoke (delete) a session by its database ID.
    Admin uses this to kick devices off the dashboard."""
    conn = _get_db()
    try:
        # Make sure the session exists before deleting
        row = conn.execute("SELECT id FROM sessions WHERE id = %s", (session_id,)).fetchone()
        if not row:
            return False, "Session not found."
        conn.execute("DELETE FROM sessions WHERE id = %s", (session_id,))
        conn.commit()
        return True, None
    finally:
        conn.close()


def parse_user_agent(ua_string):
    """Extract a friendly device label from a User-Agent string.
    'Mozilla/5.0 (Windows NT 10.0...) Chrome/120...' → 'Chrome on Windows'
    No pip packages needed — just simple string matching."""
    if not ua_string:
        return "Unknown"
    ua = ua_string.lower()

    # Detect browser
    browser = "Browser"
    if "edg/" in ua or "edge/" in ua:
        browser = "Edge"
    elif "chrome/" in ua and "safari/" in ua:
        browser = "Chrome"
    elif "firefox/" in ua:
        browser = "Firefox"
    elif "safari/" in ua:
        browser = "Safari"
    elif "opera" in ua or "opr/" in ua:
        browser = "Opera"

    # Detect OS
    os_name = "Unknown"
    if "windows" in ua:
        os_name = "Windows"
    elif "iphone" in ua:
        os_name = "iPhone"
    elif "ipad" in ua:
        os_name = "iPad"
    elif "mac os" in ua or "macos" in ua:
        os_name = "Mac"
    elif "android" in ua:
        os_name = "Android"
    elif "linux" in ua:
        os_name = "Linux"
    elif "chromeos" in ua or "cros" in ua:
        os_name = "ChromeOS"

    return f"{browser} on {os_name}"


def rename_session_device(token, new_name):
    """Rename the device for a specific session.
    Stores the rename timestamp so we can enforce a 10-day cooldown.
    Returns (True, None) on success, (False, error) on failure."""
    if not token:
        return False, "No session."
    conn = _get_db()
    try:
        row = conn.execute(
            "SELECT id, device_name, name_changed_at FROM sessions WHERE token = %s AND expires_at > %s",
            (token, datetime.now().isoformat()),
        ).fetchone()
        if not row:
            return False, "Session not found."

        # Enforce 10-day cooldown between renames
        changed_at = row["name_changed_at"] if "name_changed_at" in row.keys() else None
        if changed_at:
            last_change = datetime.fromisoformat(changed_at)
            cooldown_end = last_change + timedelta(days=10)
            if datetime.now() < cooldown_end:
                days_left = (cooldown_end - datetime.now()).days + 1
                return False, f"Device name can only be changed every 10 days. Try again in {days_left} day{'s' if days_left != 1 else ''}."

        # Check uniqueness
        if new_name.strip() and is_device_name_taken(new_name, exclude_session_token=token):
            return False, f"Device name '{new_name}' is already in use."

        conn.execute(
            "UPDATE sessions SET device_name = %s, name_changed_at = %s WHERE id = %s",
            (new_name.strip()[:100], datetime.now().isoformat(), row["id"]),
        )
        conn.commit()
        return True, None
    finally:
        conn.close()


def update_device_name(user_id, device_name):
    """Update the default device name for the account."""
    conn = _get_db()
    try:
        conn.execute(
            "UPDATE users SET device_name = %s WHERE id = %s",
            (device_name[:100], user_id),
        )
        conn.commit()
    finally:
        conn.close()
