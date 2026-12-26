"""Zero-GPU 3-stage hybrid CPU retriever for persistent memory.

Stages:
1. Structured scope/slot lookup + 1-hop associative memory_links (co_used/alias/prereq)
2. SQLite FTS5 BM25 lexical search (safe sanitized query)
3. Char-3gram Jaccard fuzzy fallback (handles ASR typos like 'brew'->'brave')

Optional CPU-only Embedder protocol can be fused via RRF (k=60) without touching GPU.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import re
import threading
import time
from typing import Protocol, Sequence

from app import live_forms
from app.memory_store import MemoryItem, MemoryStore

HALF_LIVES_DAYS: dict[str, float] = {
    "profile_field": 180.0,
    "preference": 90.0,
    "app_quirk": 60.0,
    "workflow_recipe": 45.0,
    "correction": 30.0,
}

DEFAULT_TOKEN_BUDGET = 160
CHARS_PER_TOKEN = 4
RRF_K = 60

_STOPWORDS = frozenset({
    "the", "a", "an", "to", "in", "on", "of", "for", "my", "is", "it", "this",
    "that", "with", "from", "and", "or", "at", "by", "me", "please", "can", "you",
    "do", "go", "be", "use", "set", "fill", "make", "get", "what", "where", "how",
})
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9'.-]{1,39}", re.I)
_HOST_RE = re.compile(r"\b([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.(?:com|org|net|io|ai|edu|gov|co|in|uk|dev|app))\b", re.I)
_SECTION_WORDS = ("shipping", "billing", "profile", "contact", "home", "work", "personal")


class Embedder(Protocol):
    """Optional CPU-only text embedder fused with RRF when supplied."""

    def embed(self, text: str) -> Sequence[float]: ...


@dataclass(frozen=True)
class ScoredMemory:
    item: MemoryItem
    score: float
    lex: float
    scope_match: float
    recency_freq: float
    reject_penalty: float
    redacted: bool = False


@dataclass(frozen=True)
class RetrievalResult:
    items: tuple[ScoredMemory, ...]
    lines: tuple[str, ...]
    formatted: str
    item_ids: tuple[str, ...]
    latency_ms: float
    redacted_count: int = 0


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()
    for raw in _TOKEN_RE.findall((text or "").casefold()):
        tok = raw.strip(".-'")
        if len(tok) < 2 or tok in _STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        tokens.append(tok)
    return tokens


def _char_trigrams(text: str) -> frozenset[str]:
    """Space-padded char 3-grams so short words/typos (e.g. brew/brave, chat/chart) overlap."""
    grams: set[str] = set()
    for tok in re.findall(r"[a-z0-9]+", (text or "").casefold()):
        if len(tok) < 2:
            continue
        padded = f" {tok} "
        for i in range(len(padded) - 2):
            grams.add(padded[i : i + 3])
    return frozenset(grams)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _sanitize_fts_query(tokens: Sequence[str]) -> str:
    safe: list[str] = []
    for tok in tokens[:16]:
        cleaned = re.sub(r"[^a-z0-9]+", "", tok.casefold())
        if len(cleaned) >= 2:
            safe.append(f'"{cleaned}"*')
    return " OR ".join(safe)


def _normalize_exe(app_exe: str) -> str:
    exe = (app_exe or "").strip().casefold()
    if "\\" in exe or "/" in exe:
        exe = exe.replace("\\", "/").rsplit("/", 1)[-1]
    return exe


def _extract_hosts(text: str) -> set[str]:
    return {m.group(1).casefold() for m in _HOST_RE.finditer(text or "")}


def _detect_field_keys(goal: str, ui_labels: Sequence[str]) -> set[str]:
    """Detect canonical live_forms field keys mentioned in goal or UI labels."""
    keys: set[str] = set()
    low_goal = (goal or "").casefold()
    candidates = set(live_forms.FIELDS) | set(live_forms.ALIASES)
    for cand in candidates:
        if cand in low_goal:
            keys.add(live_forms.label(cand))
    for lbl in ui_labels:
        canon = live_forms.label(lbl)
        if canon in live_forms.FIELDS:
            keys.add(canon)
    return keys


def _detect_sections(goal: str, ui_labels: Sequence[str]) -> set[str]:
    blob = ((goal or "") + " " + " ".join(ui_labels[:16])).casefold()
    return {sec for sec in _SECTION_WORDS if re.search(rf"\b{sec}\b", blob)}


def _format_item_entry(item: MemoryItem, *, allow_personal: bool) -> tuple[str, str, bool]:
    """Return (group_key, text, redacted)."""
    redacted = False
    is_personal = item.sensitivity in ("personal", "restricted")
    value = item.value
    if is_personal and not allow_personal:
        value = "<local_saved>"
        redacted = True

    if item.kind == "preference":
        return "pref", f"[pref] {item.slot_key}={value}", redacted
    if item.kind == "profile_field":
        return "field", f"{item.slot_key}={value}", redacted
    if item.kind == "app_quirk":
        prefix = item.scope.removeprefix("app:") if item.scope.startswith("app:") else item.scope
        return "quirk", f"[quirk] {prefix}: {item.summary}", redacted
    if item.kind == "workflow_recipe":
        return "recipe", f"[recipe] {item.summary}", redacted
    return "fix", f"[fix] {item.slot_key}={value}", redacted


def format_mem_block(
    scored: Sequence[ScoredMemory],
    *,
    allow_personal: bool = True,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
) -> tuple[tuple[str, ...], str, int]:
    """Format retrieved memories into a compact <=token_budget `Mem:` block."""
    if not scored or token_budget <= 0:
        return (), "", 0
    max_chars = max(32, token_budget * CHARS_PER_TOKEN)
    redacted_count = 0
    field_parts: list[str] = []
    other_lines: list[str] = []

    for entry in scored:
        group, text, is_redacted = _format_item_entry(entry.item, allow_personal=allow_personal)
        if is_redacted:
            redacted_count += 1
        if group == "field":
            field_parts.append(text)
        else:
            other_lines.append(text)

    candidate_lines: list[str] = []
    if field_parts:
        candidate_lines.append("[field:confirm] " + " | ".join(field_parts))
    candidate_lines.extend(other_lines)

    # Pack within char/token budget starting with header "Mem:\n".
    kept: list[str] = []
    used = len("Mem:")
    for line in candidate_lines:
        clean_line = " ".join(line.split())
        added = 1 + len(clean_line)
        if used + added <= max_chars:
            kept.append(clean_line)
            used += added
        elif not kept and max_chars > len("Mem:") + 16:
            avail = max_chars - used - 4
            kept.append(clean_line[:avail] + "...")
            break
    if not kept:
        return (), "", redacted_count
    return tuple(kept), "Mem:\n" + "\n".join(kept), redacted_count


class MemoryRetriever:
    """Fast, zero-GPU 3-stage hybrid CPU memory retriever."""

    def __init__(
        self,
        store: MemoryStore,
        *,
        embedder: Embedder | None = None,
        clock=time.time,
    ):
        self.store = store
        self.embedder = embedder
        self._clock = clock
        self._lock = threading.RLock()
        # Versioned in-memory snapshot + inverted char-3gram index (0 GPU, <3 ms p95 on 500 items).
        self._cache_version = -1
        self._cache_items: list[MemoryItem] = []
        self._cache_by_id: dict[str, MemoryItem] = {}
        self._cache_by_scope: dict[str, list[MemoryItem]] = {}
        self._cache_gram_lens: dict[str, int] = {}
        self._inv_trigrams: dict[str, list[str]] = {}
        self._trigram_cache: dict[str, tuple[float, frozenset[str]]] = {}
        self._embed_cache: dict[str, tuple[float, tuple[float, ...]]] = {}

    def _refresh_snapshot(self, now: float) -> None:
        with self._lock:
            ver = self.store.version
            if ver == self._cache_version:
                return
            items = [
                it for it in self.store.list_active(limit=500)
                if it.reject_count < 3 and it.sensitivity != "restricted"
            ]
            by_id: dict[str, MemoryItem] = {}
            by_scope: dict[str, list[MemoryItem]] = {}
            gram_lens: dict[str, int] = {}
            inv: dict[str, list[str]] = {}
            for it in items:
                by_id[it.id] = it
                by_scope.setdefault(it.scope, []).append(it)
                grams = self._item_trigrams(it)
                gram_lens[it.id] = len(grams)
                for g in grams:
                    inv.setdefault(g, []).append(it.id)
            self._cache_items = items
            self._cache_by_id = by_id
            self._cache_by_scope = by_scope
            self._cache_gram_lens = gram_lens
            self._inv_trigrams = inv
            self._cache_version = ver
            if len(self._trigram_cache) > max(64, len(by_id) * 2):
                self._trigram_cache = {k: v for k, v in self._trigram_cache.items() if k in by_id}

    def _item_trigrams(self, item: MemoryItem) -> frozenset[str]:
        cached = self._trigram_cache.get(item.id)
        if cached is not None and cached[0] == item.updated_at:
            return cached[1]
        # Avoid indexing raw personal values in fuzzy cache too.
        key_text = f"{item.slot_key.replace('.', ' ').replace('_', ' ')} {item.tags}"
        if item.sensitivity == "public":
            key_text += f" {item.summary}"
        grams = _char_trigrams(key_text)
        self._trigram_cache[item.id] = (item.updated_at, grams)
        return grams

    def _item_embedding(self, item: MemoryItem) -> tuple[float, ...] | None:
        if self.embedder is None:
            return None
        cached = self._embed_cache.get(item.id)
        if cached is not None and cached[0] == item.updated_at:
            return cached[1]
        text = f"{item.slot_key} {item.tags}" if item.sensitivity != "public" else f"{item.slot_key} {item.summary} {item.tags}"
        vec = tuple(float(v) for v in self.embedder.embed(text))
        self._embed_cache[item.id] = (item.updated_at, vec)
        return vec

    def retrieve(
        self,
        goal: str,
        *,
        app_exe: str = "",
        window_title: str = "",
        ui_labels: Sequence[str] = (),
        max_items: int = 6,
        token_budget: int = DEFAULT_TOKEN_BUDGET,
        allow_personal: bool = True,
        kinds: Sequence[str] | None = None,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        now = float(self._clock())
        with self._lock:
            self._refresh_snapshot(now)
            cache_items = self._cache_items
            cache_by_id = self._cache_by_id
            cache_by_scope = self._cache_by_scope
            cache_gram_lens = self._cache_gram_lens
            inv_trigrams = self._inv_trigrams
            trigram_cache = self._trigram_cache
        has_expired = any(it.expires_at is not None and it.expires_at <= now for it in cache_items)
        if kinds or has_expired:
            allowed_kinds = set(kinds) if kinds else None
            active_items = [
                it for it in cache_items
                if (allowed_kinds is None or it.kind in allowed_kinds)
                and (it.expires_at is None or it.expires_at > now)
            ]
            by_id = {it.id: it for it in active_items}
        else:
            active_items = cache_items
            by_id = cache_by_id
        if not active_items:
            return RetrievalResult((), (), "", (), (time.perf_counter() - t0) * 1000.0, 0)

        exe = _normalize_exe(app_exe)
        hosts = _extract_hosts(f"{goal} {window_title}")
        target_scopes: set[str] = set()
        if exe:
            target_scopes.add(f"app:{exe}")
        for host in hosts:
            target_scopes.add(f"site:{host}")
        sections = _detect_sections(goal, ui_labels)
        for sec in sections:
            target_scopes.add(f"section:{sec}")
        detected_fields = _detect_field_keys(goal, ui_labels)

        # Stage 1: Structured scope/slot match + 1-hop associative links.
        scope_scores: dict[str, float] = {}
        seed_ids: list[str] = []
        for sc in target_scopes:
            for it in cache_by_scope.get(sc, ()):
                if it.id in by_id:
                    scope_scores[it.id] = 1.0
                    seed_ids.append(it.id)
        if detected_fields:
            for it in active_items:
                slot_leaf = it.slot_key.rsplit(".", 1)[-1].replace("_", " ")
                if slot_leaf in detected_fields:
                    if scope_scores.get(it.id, 0.0) < 0.95:
                        scope_scores[it.id] = 0.95
                        if it.id not in seed_ids:
                            seed_ids.append(it.id)
        for it in cache_by_scope.get("global", ()):
            if it.id in by_id and it.id not in scope_scores:
                scope_scores[it.id] = 0.25

        # 1-hop co_used / alias / prereq boost from strong structured seeds.
        link_boost: dict[str, float] = {}
        if seed_ids:
            seed_set = set(seed_ids)
            for link in self.store.get_links(seed_ids, relations=("co_used", "alias", "prereq")):
                other = link.dst_id if link.src_id in seed_set else link.src_id
                if other in by_id and other not in seed_set:
                    link_boost[other] = max(link_boost.get(other, 0.0), 0.70)

        # Stage 2: FTS5 BM25 lexical search.
        query_blob = " ".join([goal or "", window_title or "", " ".join(ui_labels[:12])])
        query_tokens = _tokenize(query_blob)
        fts_query = _sanitize_fts_query(query_tokens)
        bm25_scores: dict[str, float] = {}
        if fts_query:
            for item_id, raw_bm25 in self.store.fts_search(fts_query, limit=32):
                if item_id in by_id:
                    bm25_scores[item_id] = 1.0 / (1.0 + abs(raw_bm25))

        # Stage 3: Inverted char-3gram Jaccard fuzzy fallback (ASR typo tolerance).
        query_grams = _char_trigrams(" ".join(query_tokens))
        fuzzy_scores: dict[str, float] = {}
        if query_grams:
            hit_counts: dict[str, int] = {}
            for g in query_grams:
                posting = inv_trigrams.get(g)
                if posting:
                    for item_id in posting:
                        hit_counts[item_id] = hit_counts.get(item_id, 0) + 1
            qlen = len(query_grams)
            # Only run detailed per-token Jaccard on top overlap candidates (keeps p95 < 3 ms on 500+ items).
            top_fuzzy = heapq.nlargest(
                32,
                ((inter, item_id) for item_id, inter in hit_counts.items() if inter >= 2 and item_id in by_id),
            )
            per_token_grams = [_char_trigrams(t) for t in query_tokens if len(t) >= 3]
            for inter, item_id in top_fuzzy:
                ilen = cache_gram_lens.get(item_id, 0)
                if ilen == 0:
                    continue
                sim = inter / (qlen + ilen - inter)
                if sim < 0.30 and per_token_grams:
                    ig = trigram_cache.get(item_id, (0.0, frozenset()))[1]
                    for tg in per_token_grams:
                        t_inter = len(tg & ig)
                        if t_inter:
                            t_jacc = t_inter / (len(tg) + ilen - t_inter)
                            t_hit = t_inter / len(tg)
                            if t_jacc > sim:
                                sim = t_jacc
                            if t_hit >= 0.34 and 0.85 * t_hit > sim:
                                sim = 0.85 * t_hit
                if sim >= 0.16:
                    fuzzy_scores[item_id] = min(1.0, sim)

        # Optional Stage 4: CPU-only embedder RRF fusion.
        embed_scores: dict[str, float] = {}
        if self.embedder is not None and (goal or window_title):
            qvec = self.embedder.embed(query_blob)
            ranked = []
            for it in active_items:
                ivec = self._item_embedding(it)
                if ivec is not None:
                    ranked.append((_cosine(qvec, ivec), it.id))
            ranked.sort(reverse=True)
            for rank, (cos_val, item_id) in enumerate(ranked[:20], 1):
                if cos_val > 0.0:
                    embed_scores[item_id] = (RRF_K + 1.0) / (RRF_K + rank)

        # Composite ranking over candidates that have at least one signal.
        candidate_ids = (
            set(seed_ids)
            | set(link_boost)
            | set(bm25_scores)
            | set(fuzzy_scores)
            | set(embed_scores)
        )
        # If query matched an app/site scope strongly, include all active items in that scope.
        scored: list[ScoredMemory] = []
        for item_id in candidate_ids:
            it = by_id.get(item_id)
            if it is None:
                continue
            lex = max(
                bm25_scores.get(item_id, 0.0),
                fuzzy_scores.get(item_id, 0.0),
                embed_scores.get(item_id, 0.0),
            )
            sc = max(scope_scores.get(item_id, 0.0), link_boost.get(item_id, 0.0))
            # Skip weak noise that has neither lexical nor real scope/link relevance.
            if lex < 0.16 and sc < 0.65:
                continue
            age_days = max(0.0, (now - it.last_used_at) / 86400.0)
            half_life = HALF_LIVES_DAYS.get(it.kind, 60.0)
            recency = 2.0 ** (-age_days / half_life)
            freq = math.log(1.0 + max(0, it.use_count)) / math.log(51.0)
            recency_freq = 0.6 * recency + 0.4 * min(1.0, freq)
            reject_penalty = max(0.2, 1.0 - 0.25 * max(0, it.reject_count))
            total = (
                0.45 * lex
                + 0.25 * sc
                + 0.15 * it.confidence
                + 0.15 * recency_freq
            ) * reject_penalty
            redacted = (it.sensitivity in ("personal", "restricted")) and (not allow_personal)
            scored.append(
                ScoredMemory(
                    item=it,
                    score=total,
                    lex=lex,
                    scope_match=sc,
                    recency_freq=recency_freq,
                    reject_penalty=reject_penalty,
                    redacted=redacted,
                )
            )

        scored.sort(key=lambda s: (s.score, s.item.confidence, s.item.updated_at), reverse=True)
        top = tuple(scored[: max(1, int(max_items))])
        lines, formatted, redacted_count = format_mem_block(
            top,
            allow_personal=allow_personal,
            token_budget=token_budget,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RetrievalResult(
            items=top,
            lines=lines,
            formatted=formatted,
            item_ids=tuple(s.item.id for s in top),
            latency_ms=elapsed_ms,
            redacted_count=redacted_count,
        )

    def lookup_profile_fields(
        self,
        keys: Sequence[str],
        *,
        section: str = "",
    ) -> dict[str, MemoryItem]:
        """Look up active personal profile_field items for live_forms 'from memory'.

        Never falls back across distinct named sections (e.g. billing -> shipping).
        """
        wanted = [live_forms.label(k) for k in keys]
        norm_sec = "_".join((section or "").casefold().split())
        now = float(self._clock())
        items = self.store.list_active(kind="profile_field", limit=200)
        found: dict[str, MemoryItem] = {}
        for key in wanted:
            preferred_scopes = []
            if norm_sec:
                preferred_scopes.append(f"section:{norm_sec}")
            preferred_scopes.extend(["section:profile", "global"])
            candidates = [
                it for it in items
                if it.reject_count < 3
                and it.scope in preferred_scopes
                and it.confirm_policy != "never_autofill"
                and it.sensitivity != "restricted"
                and (it.expires_at is None or it.expires_at > now)
                and (
                    it.slot_key == key
                    or it.slot_key.endswith("." + key.replace(" ", "_"))
                    or it.slot_key.replace("_", " ").rsplit(".", 1)[-1] == key
                )
            ]
            if not candidates:
                continue
            candidates.sort(
                key=lambda it: (
                    preferred_scopes.index(it.scope),
                    -it.confidence,
                    -it.updated_at,
                )
            )
            found[key] = candidates[0]
        return found
