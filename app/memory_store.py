"""Zero-GPU local SQLite WAL + FTS5 persistent memory store.

Stores typed, bi-temporal, soft-superseded memory items with:
- Hard secret/PII denylist at write time
- Partial unique index enforcing a single active value per (kind, scope, slot_key)
- FTS5 index that excludes raw values for personal/restricted rows
- Associative memory_links (alias, co_used, supersedes, prereq)
- Bounded memory_events audit log (latest 500 rows)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
import re
import sqlite3
import threading
import time
from typing import Iterable, Sequence
from uuid import uuid4

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "runs" / "memory" / "aakashdive_memory.db"

VALID_KINDS = frozenset({
    "profile_field",
    "preference",
    "app_quirk",
    "workflow_recipe",
    "correction",
})
VALID_SENSITIVITIES = frozenset({"public", "personal", "restricted"})
VALID_CONFIRM_POLICIES = frozenset({"auto_hint", "confirm_before_fill", "never_autofill"})
VALID_SOURCES = frozenset({"explicit_user", "correction", "verified_form", "verified_cua", "imported"})
VALID_STATUSES = frozenset({"active", "superseded", "retracted", "expired"})
VALID_RELATIONS = frozenset({"alias", "co_used", "supersedes", "prereq"})

AUTHORITY: dict[str, int] = {
    "explicit_user": 4,
    "correction": 3,
    "verified_form": 2,
    "verified_cua": 1,
    "imported": 1,
}

MAX_VALUE_LEN = 512
MAX_SUMMARY_LEN = 160
MAX_TAGS_LEN = 320
MAX_EVENTS = 500
MAX_REJECTIONS_BEFORE_RETRACT = 3

# Secret/credential slot-name denylist (never allow storing credentials or financial secrets).
_SECRET_SLOT_RE = re.compile(
    r"(?:^|[._\s/-])(?:"
    r"password|passwd|pwd|passphrase|passcode|"
    r"otp|one[ _-]?time[ _-]?(?:pass(?:word|code)?|code)|2fa|mfa|totp|"
    r"cvv|cvc|ccv|csc|security[ _-]?code|"
    r"ssn|social[ _-]?security|"
    r"api[ _-]?key|apikey|secret(?:[ _-]?key)?|auth[ _-]?token|access[ _-]?token|"
    r"refresh[ _-]?token|bearer(?:[ _-]?token)?|private[ _-]?key|session[ _-]?id|"
    r"credit[ _-]?card|debit[ _-]?card|card[ _-]?number|cc[ _-]?num(?:ber)?|"
    r"bank[ _-]?account|account[ _-]?number|routing[ _-]?number|iban|swift|"
    r"aadhaar|aadhar|pan(?:[ _-]?card|[ _-]?number)?|passport|"
    r"atm[ _-]?pin|login[ _-]?pin|security[ _-]?pin|pin[ _-]?(?:auth|number)"
    r")(?:$|[._\s/-])",
    re.I,
)
_EXACT_SECRET_PIN_RE = re.compile(r"(?:^|[._])pin$", re.I)
_RISKY_PROFILE_SLOT_RE = re.compile(
    r"\b(?:pay|payment|purchase|buy|transfer|delete|remove|sign[ _-]?out|submit|install)\b",
    re.I,
)

# Secret value patterns.
_SECRET_VALUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_key", re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{16,}\b")),
    ("api_key", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("api_key", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    ("api_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("api_key", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{16,}\b")),
    ("api_key", re.compile(r"\bpk_(?:live|test)_[0-9A-Za-z]{16,}\b")),
    ("bearer_token", re.compile(r"\bbearer\s+[A-Za-z0-9._~+/-]{16,}=*", re.I)),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("ssn", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
    ("otp", re.compile(r"\b(?:otp|verification code|2fa code|one-time code)\s*[:=#-]?\s*\d{4,8}\b", re.I)),
    ("password", re.compile(r"\b(?:password|passwd|pwd)\s*[:=]\s*\S+", re.I)),
)
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    alt = False
    for ch in reversed(digits):
        n = ord(ch) - 48
        if alt:
            n *= 2
            if n > 9:
                n -= 9
        total += n
        alt = not alt
    return total % 10 == 0


def check_secret(
    slot_key: str,
    value: str,
    *,
    kind: str = "",
    is_password: bool = False,
) -> str | None:
    """Return a rejection reason if (slot_key, value) resembles a secret, else None."""
    if is_password:
        return "password_control"
    key = (slot_key or "").strip()
    val = (value or "").strip()
    if _SECRET_SLOT_RE.search(key) or _EXACT_SECRET_PIN_RE.search(key):
        return "secret_slot"
    if kind == "profile_field" and _RISKY_PROFILE_SLOT_RE.search(key.replace(".", " ")):
        return "risky_profile_slot"
    for reason, pattern in _SECRET_VALUE_PATTERNS:
        if pattern.search(val):
            return reason
    for match in _CARD_CANDIDATE_RE.finditer(val):
        digits = re.sub(r"[ -]", "", match.group(0))
        if _luhn_valid(digits):
            return "credit_card"
    return None


def _norm_value(value: str) -> str:
    return " ".join((value or "").casefold().split())


def _norm_scope(scope: str) -> str:
    cleaned = " ".join((scope or "global").strip().casefold().split())
    if cleaned in ("", "global"):
        return "global"
    prefix, sep, rest = cleaned.partition(":")
    if not sep:
        return f"section:{prefix}"
    rest = re.sub(r"\s+", "_", rest.strip())
    return f"{prefix}:{rest}" if rest else "global"


def _norm_slot(slot_key: str) -> str:
    cleaned = (slot_key or "").strip().casefold()
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"[^a-z0-9._:/-]+", "", cleaned)
    return cleaned.strip("._")


def _safe_fts_summary(kind: str, slot_key: str, summary: str, sensitivity: str) -> str:
    """Never index raw values for personal/restricted rows in FTS5."""
    if sensitivity in ("personal", "restricted"):
        return f"{kind} {slot_key.replace('.', ' ').replace('_', ' ')}".strip()
    return summary


def _default_summary(kind: str, slot_key: str, value: str, sensitivity: str) -> str:
    if sensitivity in ("personal", "restricted"):
        text = f"{slot_key} (saved)"
    elif kind == "preference":
        text = f"{slot_key}={value}"
    else:
        text = value
    return text[:MAX_SUMMARY_LEN]


@dataclass(frozen=True)
class MemoryItem:
    id: str
    kind: str
    scope: str
    slot_key: str
    value: str = field(repr=False)
    summary: str
    tags: str
    sensitivity: str
    confirm_policy: str
    source: str
    confidence: float
    use_count: int
    success_count: int
    reject_count: int
    status: str
    superseded_by: str | None
    created_at: float
    updated_at: float
    last_used_at: float
    expires_at: float | None


@dataclass(frozen=True)
class MemoryLink:
    src_id: str
    dst_id: str
    relation: str
    weight: float
    updated_at: float


@dataclass(frozen=True)
class UpsertResult:
    action: str  # 'inserted' | 'reinforced' | 'superseded' | 'conflict_ignored' | 'rejected'
    item: MemoryItem | None = None
    superseded_id: str | None = None
    reason: str = ""


_ITEM_COLS = (
    "id, kind, scope, slot_key, value, summary, tags, sensitivity, confirm_policy, "
    "source, confidence, use_count, success_count, reject_count, status, superseded_by, "
    "created_at, updated_at, last_used_at, expires_at"
)


def _row_to_item(row: sqlite3.Row) -> MemoryItem:
    return MemoryItem(
        id=row["id"],
        kind=row["kind"],
        scope=row["scope"],
        slot_key=row["slot_key"],
        value=row["value"],
        summary=row["summary"],
        tags=row["tags"],
        sensitivity=row["sensitivity"],
        confirm_policy=row["confirm_policy"],
        source=row["source"],
        confidence=float(row["confidence"]),
        use_count=int(row["use_count"]),
        success_count=int(row["success_count"]),
        reject_count=int(row["reject_count"]),
        status=row["status"],
        superseded_by=row["superseded_by"],
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
        last_used_at=float(row["last_used_at"]),
        expires_at=None if row["expires_at"] is None else float(row["expires_at"]),
    )


class MemoryStore:
    """Thread-safe SQLite WAL + FTS5 persistent memory store (CPU-only)."""

    def __init__(self, db_path: Path | str | None = None, *, clock=time.time):
        self._clock = clock
        self._lock = threading.RLock()
        self._version = 0
        self._memory_db = False
        if db_path is None:
            self.db_path: Path | str = DEFAULT_DB_PATH
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        elif str(db_path) == ":memory:":
            self.db_path = ":memory:"
            self._memory_db = True
        else:
            path = Path(db_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = path

        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            if not self._memory_db:
                cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA busy_timeout=5000")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_items (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL CHECK(kind IN (
                        'profile_field','preference','app_quirk','workflow_recipe','correction'
                    )),
                    scope TEXT NOT NULL,
                    slot_key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    tags TEXT NOT NULL,
                    sensitivity TEXT NOT NULL CHECK(sensitivity IN ('public','personal','restricted')),
                    confirm_policy TEXT NOT NULL CHECK(confirm_policy IN (
                        'auto_hint','confirm_before_fill','never_autofill'
                    )),
                    source TEXT NOT NULL CHECK(source IN (
                        'explicit_user','correction','verified_form','verified_cua','imported'
                    )),
                    confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
                    use_count INTEGER NOT NULL DEFAULT 0,
                    success_count INTEGER NOT NULL DEFAULT 0,
                    reject_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL CHECK(status IN ('active','superseded','retracted','expired')),
                    superseded_by TEXT NULL REFERENCES memory_items(id),
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    last_used_at REAL NOT NULL,
                    expires_at REAL NULL
                )
                """
            )
            cur.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_active_slot
                ON memory_items(kind, scope, slot_key)
                WHERE status = 'active'
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_status_scope ON memory_items(status, scope)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_status_kind ON memory_items(status, kind)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_status_slot ON memory_items(status, slot_key)"
            )
            cur.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                    item_id UNINDEXED,
                    slot_key,
                    summary,
                    tags,
                    scope,
                    tokenize='porter unicode61 remove_diacritics 2'
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_links (
                    src_id TEXT NOT NULL REFERENCES memory_items(id) ON DELETE CASCADE,
                    dst_id TEXT NOT NULL REFERENCES memory_items(id) ON DELETE CASCADE,
                    relation TEXT NOT NULL CHECK(relation IN ('alias','co_used','supersedes','prereq')),
                    weight REAL NOT NULL DEFAULT 1.0,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (src_id, dst_id, relation)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    turn_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    item_id TEXT NULL,
                    detail TEXT NOT NULL
                )
                """
            )

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def _bump_version(self) -> None:
        self._version += 1

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _log_event(self, cur: sqlite3.Cursor, action: str, item_id: str | None, detail: str, turn_id: str = "") -> None:
        now = float(self._clock())
        cur.execute(
            "INSERT INTO memory_events(ts, turn_id, action, item_id, detail) VALUES (?, ?, ?, ?, ?)",
            (now, turn_id[:64], action[:40], item_id, detail[:240]),
        )
        cur.execute(
            "DELETE FROM memory_events WHERE seq NOT IN ("
            "  SELECT seq FROM memory_events ORDER BY seq DESC LIMIT ?"
            ")",
            (MAX_EVENTS,),
        )

    def _fts_upsert(self, cur: sqlite3.Cursor, item_id: str, kind: str, slot_key: str,
                    summary: str, tags: str, scope: str, sensitivity: str) -> None:
        cur.execute("DELETE FROM memory_fts WHERE item_id = ?", (item_id,))
        safe_summary = _safe_fts_summary(kind, slot_key, summary, sensitivity)
        cur.execute(
            "INSERT INTO memory_fts(item_id, slot_key, summary, tags, scope) VALUES (?, ?, ?, ?, ?)",
            (item_id, slot_key.replace(".", " ").replace("_", " "), safe_summary, tags, scope.replace(":", " ")),
        )

    def _fts_delete(self, cur: sqlite3.Cursor, item_id: str) -> None:
        cur.execute("DELETE FROM memory_fts WHERE item_id = ?", (item_id,))

    def upsert(
        self,
        *,
        kind: str,
        scope: str,
        slot_key: str,
        value: str,
        source: str,
        confidence: float = 0.8,
        summary: str = "",
        tags: str | Sequence[str] = "",
        sensitivity: str | None = None,
        confirm_policy: str | None = None,
        expires_at: float | None = None,
        is_password: bool = False,
        turn_id: str = "",
    ) -> UpsertResult:
        """Atomically insert, reinforce, soft-supersede, or reject a memory item."""
        if kind not in VALID_KINDS:
            return UpsertResult("rejected", reason=f"invalid_kind:{kind}")
        if source not in VALID_SOURCES:
            return UpsertResult("rejected", reason=f"untrusted_source:{source}")
        if source == "verified_cua" and kind in ("profile_field", "preference"):
            return UpsertResult("rejected", reason="cua_cannot_write_user_fact")

        norm_scope = _norm_scope(scope)
        norm_slot = _norm_slot(slot_key)
        clean_value = str(value or "").strip()
        if not norm_slot or not clean_value:
            return UpsertResult("rejected", reason="empty_slot_or_value")
        if len(clean_value) > MAX_VALUE_LEN:
            return UpsertResult("rejected", reason="value_too_long")

        # Hard secret/credential denylist (check value and caller-supplied summary).
        secret_reason = check_secret(norm_slot, clean_value, kind=kind, is_password=is_password)
        if not secret_reason and summary:
            secret_reason = check_secret(norm_slot, summary, kind=kind, is_password=is_password)
        if secret_reason:
            with self._lock:
                cur = self._conn.cursor()
                self._log_event(cur, "reject_secret", None, f"{norm_slot}:{secret_reason}", turn_id)
            return UpsertResult("rejected", reason=f"secret:{secret_reason}")

        eff_sensitivity = sensitivity or ("personal" if kind == "profile_field" else "public")
        if eff_sensitivity not in VALID_SENSITIVITIES:
            return UpsertResult("rejected", reason=f"invalid_sensitivity:{eff_sensitivity}")
        if eff_sensitivity == "restricted":
            return UpsertResult("rejected", reason="restricted_not_stored")

        eff_policy = confirm_policy or (
            "confirm_before_fill" if kind == "profile_field" else "auto_hint"
        )
        if eff_policy not in VALID_CONFIRM_POLICIES:
            return UpsertResult("rejected", reason=f"invalid_confirm_policy:{eff_policy}")
        if kind == "profile_field":
            eff_sensitivity = "personal"
            if eff_policy == "auto_hint":
                eff_policy = "confirm_before_fill"

        eff_conf = max(0.0, min(1.0, float(confidence)))
        if isinstance(tags, str):
            norm_tags = " ".join(tags.casefold().split())[:MAX_TAGS_LEN]
        else:
            norm_tags = " ".join(str(t).casefold().strip() for t in tags if str(t).strip())[:MAX_TAGS_LEN]
        eff_summary = (" ".join(summary.split()) if summary else _default_summary(
            kind, norm_slot, clean_value, eff_sensitivity
        ))[:MAX_SUMMARY_LEN]

        now = float(self._clock())
        new_auth = AUTHORITY[source]

        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                row = cur.execute(
                    f"SELECT {_ITEM_COLS} FROM memory_items "
                    "WHERE kind = ? AND scope = ? AND slot_key = ? AND status = 'active'",
                    (kind, norm_scope, norm_slot),
                ).fetchone()

                if row is not None:
                    existing = _row_to_item(row)
                    if _norm_value(existing.value) == _norm_value(clean_value):
                        merged_tags = " ".join(dict.fromkeys((existing.tags + " " + norm_tags).split()))[:MAX_TAGS_LEN]
                        new_conf = min(0.99, max(existing.confidence, eff_conf) + 0.02)
                        new_source = source if new_auth >= AUTHORITY[existing.source] else existing.source
                        cur.execute(
                            "UPDATE memory_items SET confidence = ?, success_count = success_count + 1, "
                            "tags = ?, source = ?, updated_at = ?, last_used_at = ?, "
                            "expires_at = COALESCE(?, expires_at) WHERE id = ?",
                            (new_conf, merged_tags, new_source, now, now, expires_at, existing.id),
                        )
                        self._fts_upsert(cur, existing.id, kind, norm_slot, existing.summary,
                                         merged_tags, norm_scope, existing.sensitivity)
                        self._log_event(cur, "reinforce", existing.id, f"{norm_scope}/{norm_slot}", turn_id)
                        self._bump_version()
                        updated = _row_to_item(cur.execute(
                            f"SELECT {_ITEM_COLS} FROM memory_items WHERE id = ?", (existing.id,)
                        ).fetchone())
                        cur.execute("COMMIT")
                        return UpsertResult("reinforced", item=updated)

                    old_auth = AUTHORITY[existing.source]
                    if new_auth < old_auth:
                        self._log_event(
                            cur,
                            "conflict_ignored",
                            existing.id,
                            f"{norm_scope}/{norm_slot}:{source}({new_auth})<{existing.source}({old_auth})",
                            turn_id,
                        )
                        cur.execute("COMMIT")
                        return UpsertResult(
                            "conflict_ignored",
                            item=existing,
                            reason=f"lower_authority:{new_auth}<{old_auth}",
                        )

                    # Atomic bi-temporal soft supersede.
                    # Mark old row superseded FIRST so the partial unique index on
                    # (kind, scope, slot_key) WHERE status = 'active' allows inserting new_id.
                    new_id = uuid4().hex
                    cur.execute(
                        "UPDATE memory_items SET status = 'superseded', updated_at = ? "
                        "WHERE id = ?",
                        (now, existing.id),
                    )
                    cur.execute(
                        """
                        INSERT INTO memory_items(
                            id, kind, scope, slot_key, value, summary, tags, sensitivity,
                            confirm_policy, source, confidence, use_count, success_count, reject_count,
                            status, superseded_by, created_at, updated_at, last_used_at, expires_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, 'active', NULL, ?, ?, ?, ?)
                        """,
                        (
                            new_id, kind, norm_scope, norm_slot, clean_value, eff_summary, norm_tags,
                            eff_sensitivity, eff_policy, source, eff_conf, now, now, now, expires_at,
                        ),
                    )
                    cur.execute(
                        "UPDATE memory_items SET superseded_by = ? WHERE id = ?",
                        (new_id, existing.id),
                    )
                    self._fts_delete(cur, existing.id)
                    self._fts_upsert(cur, new_id, kind, norm_slot, eff_summary,
                                     norm_tags, norm_scope, eff_sensitivity)
                    cur.execute(
                        "INSERT OR REPLACE INTO memory_links(src_id, dst_id, relation, weight, updated_at) "
                        "VALUES (?, ?, 'supersedes', 1.0, ?)",
                        (new_id, existing.id, now),
                    )
                    self._log_event(
                        cur, "supersede", new_id, f"{norm_scope}/{norm_slot}<-{existing.id[:8]}", turn_id
                    )
                    self._bump_version()
                    created = _row_to_item(cur.execute(
                        f"SELECT {_ITEM_COLS} FROM memory_items WHERE id = ?", (new_id,)
                    ).fetchone())
                    cur.execute("COMMIT")
                    return UpsertResult("superseded", item=created, superseded_id=existing.id)

                new_id = uuid4().hex
                cur.execute(
                    """
                    INSERT INTO memory_items(
                        id, kind, scope, slot_key, value, summary, tags, sensitivity,
                        confirm_policy, source, confidence, use_count, success_count, reject_count,
                        status, superseded_by, created_at, updated_at, last_used_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, 'active', NULL, ?, ?, ?, ?)
                    """,
                    (
                        new_id, kind, norm_scope, norm_slot, clean_value, eff_summary, norm_tags,
                        eff_sensitivity, eff_policy, source, eff_conf, now, now, now, expires_at,
                    ),
                )
                self._fts_upsert(cur, new_id, kind, norm_slot, eff_summary,
                                 norm_tags, norm_scope, eff_sensitivity)
                self._log_event(cur, "insert", new_id, f"{norm_scope}/{norm_slot} ({source})", turn_id)
                self._bump_version()
                created = _row_to_item(cur.execute(
                    f"SELECT {_ITEM_COLS} FROM memory_items WHERE id = ?", (new_id,)
                ).fetchone())
                cur.execute("COMMIT")
                return UpsertResult("inserted", item=created)
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def get(self, item_id: str) -> MemoryItem | None:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_ITEM_COLS} FROM memory_items WHERE id = ?", (item_id,)
            ).fetchone()
            return _row_to_item(row) if row else None

    def get_active(self, kind: str, scope: str, slot_key: str) -> MemoryItem | None:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_ITEM_COLS} FROM memory_items "
                "WHERE kind = ? AND scope = ? AND slot_key = ? AND status = 'active'",
                (kind, _norm_scope(scope), _norm_slot(slot_key)),
            ).fetchone()
            return _row_to_item(row) if row else None

    def list_active(
        self,
        *,
        kind: str | None = None,
        scope: str | None = None,
        scopes: Sequence[str] | None = None,
        include_personal: bool = True,
        limit: int = 500,
    ) -> list[MemoryItem]:
        clauses = ["status = 'active'"]
        params: list[object] = []
        now = float(self._clock())
        clauses.append("(expires_at IS NULL OR expires_at > ?)")
        params.append(now)
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if scope is not None:
            clauses.append("scope = ?")
            params.append(_norm_scope(scope))
        elif scopes:
            normed = [_norm_scope(s) for s in scopes]
            placeholders = ",".join("?" for _ in normed)
            clauses.append(f"scope IN ({placeholders})")
            params.extend(normed)
        if not include_personal:
            clauses.append("sensitivity = 'public'")
        params.append(max(1, int(limit)))
        sql = (
            f"SELECT {_ITEM_COLS} FROM memory_items "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY updated_at DESC LIMIT ?"
        )
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [_row_to_item(r) for r in rows]

    def fts_search(self, match_query: str, *, limit: int = 24) -> list[tuple[str, float]]:
        if not match_query:
            return []
        with self._lock:
            try:
                rows = self._conn.execute(
                    "SELECT item_id, bm25(memory_fts) AS score "
                    "FROM memory_fts WHERE memory_fts MATCH ? "
                    "ORDER BY score LIMIT ?",
                    (match_query, max(1, int(limit))),
                ).fetchall()
                return [(str(r["item_id"]), float(r["score"])) for r in rows]
            except sqlite3.OperationalError:
                return []

    def add_link(self, src_id: str, dst_id: str, relation: str, weight: float = 1.0) -> None:
        if relation not in VALID_RELATIONS or src_id == dst_id:
            return
        now = float(self._clock())
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    "INSERT INTO memory_links(src_id, dst_id, relation, weight, updated_at) "
                    "VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(src_id, dst_id, relation) DO UPDATE SET "
                    "weight = MIN(10.0, weight + excluded.weight), updated_at = excluded.updated_at",
                    (src_id, dst_id, relation, float(weight), now),
                )
            except sqlite3.IntegrityError:
                pass

    def get_links(
        self,
        item_ids: Iterable[str],
        *,
        relations: Sequence[str] = ("co_used", "alias", "prereq"),
    ) -> list[MemoryLink]:
        ids = [i for i in dict.fromkeys(item_ids) if i]
        rels = [r for r in relations if r in VALID_RELATIONS]
        if not ids or not rels:
            return []
        id_ph = ",".join("?" for _ in ids)
        rel_ph = ",".join("?" for _ in rels)
        sql = (
            "SELECT src_id, dst_id, relation, weight, updated_at FROM memory_links "
            f"WHERE (src_id IN ({id_ph}) OR dst_id IN ({id_ph})) AND relation IN ({rel_ph})"
        )
        with self._lock:
            rows = self._conn.execute(sql, (*ids, *ids, *rels)).fetchall()
            return [
                MemoryLink(
                    src_id=r["src_id"],
                    dst_id=r["dst_id"],
                    relation=r["relation"],
                    weight=float(r["weight"]),
                    updated_at=float(r["updated_at"]),
                )
                for r in rows
            ]

    def record_use(self, item_ids: Iterable[str], *, turn_id: str = "") -> None:
        ids = [i for i in dict.fromkeys(item_ids) if i]
        if not ids:
            return
        now = float(self._clock())
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                for item_id in ids:
                    cur.execute(
                        "UPDATE memory_items SET use_count = use_count + 1, last_used_at = ? "
                        "WHERE id = ? AND status = 'active'",
                        (now, item_id),
                    )
                self._log_event(cur, "use", ids[0], f"count={len(ids)}", turn_id)
                self._bump_version()
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def record_feedback(self, item_ids: Iterable[str], *, outcome: str, turn_id: str = "") -> list[str]:
        """Reinforce on 'success' or penalize/auto-retract on 'reject'. Returns retracted IDs."""
        if outcome not in ("success", "reject"):
            raise ValueError(f"Unsupported feedback outcome: {outcome}")
        ids = [i for i in dict.fromkeys(item_ids) if i]
        if not ids:
            return []
        now = float(self._clock())
        retracted: list[str] = []
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                for item_id in ids:
                    row = cur.execute(
                        "SELECT confidence, reject_count, status FROM memory_items WHERE id = ?",
                        (item_id,),
                    ).fetchone()
                    if row is None or row["status"] != "active":
                        continue
                    conf = float(row["confidence"])
                    if outcome == "success":
                        new_conf = min(0.99, conf + 0.05)
                        cur.execute(
                            "UPDATE memory_items SET success_count = success_count + 1, "
                            "confidence = ?, updated_at = ?, last_used_at = ? WHERE id = ?",
                            (new_conf, now, now, item_id),
                        )
                        self._log_event(cur, "feedback_success", item_id, f"conf={new_conf:.2f}", turn_id)
                    else:
                        new_reject = int(row["reject_count"]) + 1
                        new_conf = max(0.10, conf - 0.20)
                        if new_reject >= MAX_REJECTIONS_BEFORE_RETRACT:
                            cur.execute(
                                "UPDATE memory_items SET reject_count = ?, confidence = ?, "
                                "status = 'retracted', updated_at = ? WHERE id = ?",
                                (new_reject, new_conf, now, item_id),
                            )
                            self._fts_delete(cur, item_id)
                            retracted.append(item_id)
                            self._log_event(cur, "auto_retract", item_id, f"reject_count={new_reject}", turn_id)
                        else:
                            cur.execute(
                                "UPDATE memory_items SET reject_count = ?, confidence = ?, "
                                "updated_at = ? WHERE id = ?",
                                (new_reject, new_conf, now, item_id),
                            )
                            self._log_event(cur, "feedback_reject", item_id, f"reject_count={new_reject}", turn_id)
                self._bump_version()
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise
        return retracted

    def retract(self, item_id: str, *, reason: str = "retracted", turn_id: str = "") -> bool:
        now = float(self._clock())
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                cur.execute(
                    "UPDATE memory_items SET status = 'retracted', updated_at = ? "
                    "WHERE id = ? AND status = 'active'",
                    (now, item_id),
                )
                changed = cur.rowcount > 0
                if changed:
                    self._fts_delete(cur, item_id)
                    self._log_event(cur, "retract", item_id, reason, turn_id)
                    self._bump_version()
                cur.execute("COMMIT")
                return changed
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def forget(
        self,
        slot_or_query: str = "",
        *,
        scope: str | None = None,
        kind: str | None = None,
        hard_delete: bool = False,
        turn_id: str = "",
    ) -> int:
        """Retract (or hard-delete) matching active memory items."""
        clauses = ["status = 'active'"] if not hard_delete else ["1 = 1"]
        params: list[object] = []
        if scope is not None:
            clauses.append("scope = ?")
            params.append(_norm_scope(scope))
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        needle = _norm_slot(slot_or_query)
        raw_needle = " ".join((slot_or_query or "").casefold().split())
        if raw_needle:
            clauses.append("(slot_key = ? OR slot_key LIKE ? OR LOWER(tags) LIKE ?)")
            params.extend([needle, f"%{needle}%", f"%{raw_needle}%"])

        if len(clauses) == 1 and not raw_needle:
            return 0  # Require forget_all() for unconditional wipe.

        now = float(self._clock())
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                rows = cur.execute(
                    f"SELECT id, slot_key FROM memory_items WHERE {' AND '.join(clauses)}",
                    params,
                ).fetchall()
                ids = [r["id"] for r in rows]
                for item_id in ids:
                    self._fts_delete(cur, item_id)
                    if hard_delete:
                        cur.execute("UPDATE memory_items SET superseded_by = NULL WHERE superseded_by = ?", (item_id,))
                        cur.execute("DELETE FROM memory_items WHERE id = ?", (item_id,))
                    else:
                        cur.execute(
                            "UPDATE memory_items SET status = 'retracted', updated_at = ? WHERE id = ?",
                            (now, item_id),
                        )
                if ids:
                    self._log_event(
                        cur,
                        "forget_hard" if hard_delete else "forget",
                        ids[0],
                        f"count={len(ids)} query={raw_needle or '*'} scope={scope or '*'}",
                        turn_id,
                    )
                    self._bump_version()
                cur.execute("COMMIT")
                return len(ids)
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def forget_all(self, *, hard_delete: bool = True, turn_id: str = "") -> int:
        now = float(self._clock())
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                count = int(cur.execute("SELECT COUNT(*) FROM memory_items").fetchone()[0])
                cur.execute("DELETE FROM memory_fts")
                if hard_delete:
                    cur.execute("DELETE FROM memory_links")
                    cur.execute("DELETE FROM memory_items")
                    cur.execute("INSERT INTO memory_fts(memory_fts) VALUES('optimize')")
                    cur.execute("INSERT INTO memory_fts(memory_fts) VALUES('rebuild')")
                else:
                    cur.execute(
                        "UPDATE memory_items SET status = 'retracted', updated_at = ? "
                        "WHERE status = 'active'",
                        (now,),
                    )
                self._log_event(cur, "forget_all", None, f"count={count} hard={hard_delete}", turn_id)
                self._bump_version()
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise
            if hard_delete:
                # VACUUM & WAL truncate must run outside any active transaction so
                # zero residual FTS5/PII tokens remain on disk or in -wal pages.
                cur.execute("VACUUM")
                if not self._memory_db:
                    cur.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            return count

    def expire_stale(self) -> int:
        now = float(self._clock())
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                rows = cur.execute(
                    "SELECT id FROM memory_items "
                    "WHERE status = 'active' AND expires_at IS NOT NULL AND expires_at <= ?",
                    (now,),
                ).fetchall()
                ids = [r["id"] for r in rows]
                for item_id in ids:
                    cur.execute(
                        "UPDATE memory_items SET status = 'expired', updated_at = ? WHERE id = ?",
                        (now, item_id),
                    )
                    self._fts_delete(cur, item_id)
                if ids:
                    self._log_event(cur, "expire", ids[0], f"count={len(ids)}", "")
                    self._bump_version()
                cur.execute("COMMIT")
                return len(ids)
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def events(self, *, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq, ts, turn_id, action, item_id, detail "
                "FROM memory_events ORDER BY seq DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(r) for r in rows]

    def export(self, *, include_inactive: bool = False, include_personal: bool = True) -> dict:
        clauses = []
        if not include_inactive:
            clauses.append("status = 'active'")
        if not include_personal:
            clauses.append("sensitivity = 'public'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_ITEM_COLS} FROM memory_items {where} ORDER BY updated_at DESC"
            ).fetchall()
            links = self._conn.execute(
                "SELECT src_id, dst_id, relation, weight, updated_at FROM memory_links"
            ).fetchall()
            items = []
            for r in rows:
                item = dict(r)
                items.append(item)
            return {
                "version": 1,
                "exported_at": float(self._clock()),
                "items": items,
                "links": [dict(link) for link in links],
            }

    def stats(self) -> dict:
        with self._lock:
            by_status = {
                r["status"]: int(r["n"])
                for r in self._conn.execute(
                    "SELECT status, COUNT(*) AS n FROM memory_items GROUP BY status"
                ).fetchall()
            }
            by_kind = {
                r["kind"]: int(r["n"])
                for r in self._conn.execute(
                    "SELECT kind, COUNT(*) AS n FROM memory_items WHERE status = 'active' GROUP BY kind"
                ).fetchall()
            }
            link_count = int(self._conn.execute("SELECT COUNT(*) FROM memory_links").fetchone()[0])
            event_count = int(self._conn.execute("SELECT COUNT(*) FROM memory_events").fetchone()[0])
            return {
                "active": by_status.get("active", 0),
                "superseded": by_status.get("superseded", 0),
                "retracted": by_status.get("retracted", 0),
                "expired": by_status.get("expired", 0),
                "by_kind": by_kind,
                "links": link_count,
                "events": event_count,
            }

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *args) -> None:
        self.close()
