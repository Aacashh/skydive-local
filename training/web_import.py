"""Pinned, read-only importer for one InfiniteWeb shortlist site (Phase 4).

Imports exactly one inspected development fixture, ``477_office_interior_desi``
task ``task_1``, from the pinned dataset revision
``84e294fc432abca78b89388ed3c98ca778177a1f`` (see docs/strategy/01-environments.md
"A concrete importer test"). The importer is READ-ONLY and OFFLINE:

* no network fetches at import time — it reads an already-materialized local
  copy or the embedded fixture below;
* tasks, evaluators and website data are read as DATA — evaluator JavaScript is
  quarantined, never executed (no eval/exec anywhere in this module);
* external image URLs are replaced with deterministic local placeholders;
* unknown schemas and out-of-scope revisions are refused;
* this site's results are excluded from any "unseen" suite.

Sources, in order:
  1. A materialized local copy at ``<root>/477_office_interior_desi/``, accepted
     only when a ``pin_manifest.json`` beside it pins the revision and matching
     sha256 hashes for every pinned file.
  2. The embedded fixture, reconstructed from the inspected facts recorded in
     docs/strategy/01-environments.md. It is NOT verbatim dataset content; it
     encodes the documented portfolio facts (two startup offices with teams of
     10-20 and maximum budgets below $30k, proj_scrappy_suite cheapest at $18k
     vs $23k, the $12k micro studio too small) so the reimplemented predicates
     can be developed and tested offline.

The shortlist predicates reimplement the evaluator weights read as data
(0.3 qualifying entry, 0.3 exactly-one-qualifying-entry-alone, 0.4 cheapest)
against trusted snapshots. Both qualifying entries together score 0.3, the
costlier one alone 0.6 and the correct cheapest one alone 1.0. Creation after
reset, an immutable catalog and no unrelated edits are required separately.
"""
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Dict, Optional, Tuple

PINNED_REVISION = "84e294fc432abca78b89388ed3c98ca778177a1f"
SITE_DIR = "477_office_interior_desi"
TASK_ID = "task_1"
PINNED_FILES = ("rewritten_tasks.json", "evaluators.json", "website_data.json", "test_results.json")
PIN_MANIFEST = "pin_manifest.json"
# Upstream raw JSON at PINNED_REVISION. The embedded offline example has
# a separate, simplified schema and must never stand in for upstream evidence.
UPSTREAM = {
    "evaluators.json": "88907d2990cfb6a18070f725f9b69340cc24a907376dba3b3564f13cb7ceb839",
    "rewritten_tasks.json": "7543ee8afb16f1c2b04f5efbdc757864cd38b73cf478178a910b2a9c6fa37fc8",
    "website_data.json": "8174f0c9a84e926e1b8616b0228b649ee2fecb6ad8bdf05becb1d296d92d2009",
    "test_results.json": "be0da3618a38c87764550e239156cd2ab21563966fa155ecf697d2b4b1605145",
}

# Dict keys whose values are executable or may contain executable content.
# They are read as data, quarantined, and never evaluated.
EXECUTABLE_KEYS = frozenset({"evaluation_logic", "js", "javascript", "script", "code", "eval", "function", "handler", "onload"})
EXECUTABLE_VALUE = re.compile(r"^\s*(function\b|\(.*\)\s*=>|.*<script)", re.IGNORECASE | re.DOTALL)
IMAGE_URL = re.compile(r"https?://[^\s\"'<>]+?\.(?:png|jpe?g|gif|webp|svg)", re.IGNORECASE)

# This inspected development site must never appear in an "unseen" suite.
UNSEEN_EXCLUDED_SITES = frozenset({SITE_DIR})

# Evaluator predicate names this importer reimplements, with the weights read
# from the evaluator record (as data). Unknown predicate names are quarantined.
KNOWN_PREDICATES = ("qualifying_entry", "exactly_one_alone", "cheapest")

# Portfolio facts recomputed from the initial website data (documented in
# docs/strategy/01-environments.md): teams of 10-20, maximum budget below $30k.
TEAM_MIN, TEAM_MAX = 10, 20
BUDGET_MAX_EXCLUSIVE = 30000


# ---------------------------------------------------------------------------
# Embedded fixture (offline default). Canonical JSON text; hashes are computed
# over these exact strings and exposed through embedded_hashes().
# ---------------------------------------------------------------------------

_EMBEDDED_WEBSITE_DATA = json.dumps({
    "site": SITE_DIR,
    "revision": PINNED_REVISION,
    "portfolio": {
        "currency": "USD",
        "projects": [
            {"id": "proj_scrappy_suite", "name": "Scrappy Suite", "team_size": 14,
             "budget_min": 18000, "budget_max": 28000,
             "image": "https://images.invalid/scrappy-suite.jpg"},
            {"id": "proj_harbor_loft", "name": "Harbor Loft", "team_size": 18,
             "budget_min": 23000, "budget_max": 29500,
             "image": "https://images.invalid/harbor-loft.jpg"},
            {"id": "proj_micro_studio", "name": "Micro Studio", "team_size": 6,
             "budget_min": 12000, "budget_max": 12000,
             "image": "https://images.invalid/micro-studio.jpg"},
            {"id": "proj_grand_atrium", "name": "Grand Atrium", "team_size": 34,
             "budget_min": 41000, "budget_max": 52000,
             "image": "https://cdn.invalid/grand-atrium.jpg"},
        ],
    },
    "shortlists": [],
}, indent=2, sort_keys=True)

_EMBEDDED_TASKS = json.dumps({
    "site": SITE_DIR,
    "revision": PINNED_REVISION,
    "tasks": [
        {"id": TASK_ID,
         "instruction": ("Create a shortlist named \"Startup shortlist\" containing only the "
                         "qualifying startup office with the lowest minimum budget."),
         "time_config": {"limit_ticks": 40},
         "initial_data": "website_data.json"},
        {"id": "task_2",
         "instruction": "Draft a comparison table of all four offices.",
         "time_config": {"limit_ticks": 60},
         "initial_data": "website_data.json"},
    ],
}, indent=2, sort_keys=True)

# The evaluator JavaScript below is DATA. It is quarantined on import and is
# never executed; the predicates are reimplemented in Python below.
_EMBEDDED_EVALUATORS = json.dumps({
    "site": SITE_DIR,
    "revision": PINNED_REVISION,
    "evaluators": [
        {"task_id": TASK_ID,
         "reads": ["localStorage.shortlists"],
         "weighting": [{"predicate": "qualifying_entry", "weight": 0.3},
                       {"predicate": "exactly_one_alone", "weight": 0.3},
                       {"predicate": "cheapest", "weight": 0.4}],
         "js": ("function grade(state) { var s = state.shortlists; "
                "return 0.3*hasQualifying(s) + 0.3*exactlyOneAlone(s) + 0.4*isCheapest(s); }")},
        {"task_id": "task_2",
         "reads": ["localStorage.drafts"],
         "weighting": [{"predicate": "table_complete", "weight": 1.0}],
         "js": "function grade(state) { return 1.0; }"},
    ],
}, indent=2, sort_keys=True)

_EMBEDDED_TEST_RESULTS = json.dumps({
    "site": SITE_DIR,
    "revision": PINNED_REVISION,
    "results": [{"task_id": TASK_ID, "passed": 9, "total": 9,
                 "note": "Published tests report 9/9; verify through the browser separately."}],
}, indent=2, sort_keys=True)

_EMBEDDED = {
    "rewritten_tasks.json": _EMBEDDED_TASKS,
    "evaluators.json": _EMBEDDED_EVALUATORS,
    "website_data.json": _EMBEDDED_WEBSITE_DATA,
    "test_results.json": _EMBEDDED_TEST_RESULTS,
}


def _sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def embedded_sources() -> Dict[str, str]:
    """Canonical embedded fixture text, keyed by pinned file name."""
    return dict(_EMBEDDED)


def embedded_hashes() -> Dict[str, str]:
    """sha256 of each embedded pinned file (the fixture's pin record)."""
    return {name: _sha256_text(text) for name, text in _EMBEDDED.items()}


# ---------------------------------------------------------------------------
# Read-only loading with pin verification
# ---------------------------------------------------------------------------

def load_materialized(root) -> Dict[str, str]:
    """Read an already-materialized local copy, verifying the pin manifest.

    ``root`` is the directory that contains ``477_office_interior_desi/``.
    Raises ValueError when the manifest is missing, the revision differs, a
    pinned file is absent, or any hash mismatches. Never fetches anything.
    """
    root = Path(root)
    site = root / SITE_DIR
    manifest_path = site / PIN_MANIFEST
    if not manifest_path.is_file():
        raise ValueError(f"missing pin manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("revision") != PINNED_REVISION or manifest.get("site") != SITE_DIR:
        raise ValueError("pin manifest revision/site mismatch")
    pinned = manifest.get("files", {})
    sources = {}
    for name in PINNED_FILES:
        path = site / name
        if not path.is_file():
            raise ValueError(f"missing pinned file: {path}")
        text = path.read_text(encoding="utf-8")
        digest = _sha256_text(text)
        if pinned.get(name) != digest:
            raise ValueError(f"hash mismatch for {name}: manifest pins {pinned.get(name)}, found {digest}")
        sources[name] = text
    return sources


def load_sources(root=None) -> Tuple[Dict[str, str], str]:
    """Return (sources, kind) where kind is "materialized" or "embedded"."""
    if root is not None and (Path(root) / SITE_DIR).is_dir():
        return load_materialized(root), "materialized"
    return embedded_sources(), "embedded"


# ---------------------------------------------------------------------------
# Quarantine and offline substitution
# ---------------------------------------------------------------------------

def quarantine_executables(record, path: str = "") -> Tuple[object, Tuple[str, ...]]:
    """Return (clean_record, quarantined_paths). Executable fields become None.

    Recursively walks parsed JSON. Dict keys in EXECUTABLE_KEYS and string
    values that look like executable code are quarantined; the clean record
    keeps the shape but never the payload.
    """
    found = []

    def walk(node, here):
        if isinstance(node, dict):
            clean = {}
            for key, value in node.items():
                child = f"{here}.{key}" if here else str(key)
                if key in EXECUTABLE_KEYS:
                    found.append(child)
                    clean[key] = None
                else:
                    clean[key] = walk(value, child)
            return clean
        if isinstance(node, list):
            return [walk(item, f"{here}[{i}]") for i, item in enumerate(node)]
        if isinstance(node, str) and EXECUTABLE_VALUE.match(node):
            found.append(here)
            return None
        return node

    clean = walk(record, path)
    return clean, tuple(found)


def substitute_external_images(text: str) -> Tuple[str, Tuple[Tuple[str, str], ...]]:
    """Replace external image URLs with deterministic local placeholders.

    Returns (new_text, replacements) where each replacement is
    (original_url, local_placeholder). Works fully offline.
    """
    replacements = []

    def repl(match):
        url = match.group(0)
        ext = url.rsplit(".", 1)[-1].lower()
        placeholder = f"local://placeholder/{_sha256_text(url)[:12]}.{ext}"
        replacements.append((url, placeholder))
        return placeholder

    return IMAGE_URL.sub(repl, text), tuple(replacements)


# ---------------------------------------------------------------------------
# Join and target recomputation
# ---------------------------------------------------------------------------

def _check_scope(doc: dict, name: str) -> None:
    if not isinstance(doc, dict) or doc.get("site") != SITE_DIR:
        raise ValueError(f"unknown schema or out-of-scope site in {name}")
    if doc.get("revision") != PINNED_REVISION:
        raise ValueError(f"out-of-scope revision in {name}: {doc.get('revision')}")


def join_tasks_evaluators(tasks_doc: dict, evaluators_doc: dict, task_id: str = TASK_ID):
    """Join tasks[].id to evaluators[].task_id, scoped by revision and site."""
    _check_scope(tasks_doc, "rewritten_tasks.json")
    _check_scope(evaluators_doc, "evaluators.json")
    tasks = tasks_doc.get("tasks")
    evaluators = evaluators_doc.get("evaluators")
    if not isinstance(tasks, list) or not isinstance(evaluators, list):
        raise ValueError("unknown schema: tasks/evaluators must be lists")
    task = next((t for t in tasks if isinstance(t, dict) and t.get("id") == task_id), None)
    if task is None:
        raise ValueError(f"pinned task not found: {task_id}")
    evaluator = next((e for e in evaluators if isinstance(e, dict) and e.get("task_id") == task_id), None)
    if evaluator is None:
        raise ValueError(f"no evaluator joined for task {task_id}")
    return task, evaluator


def qualifies(project: dict) -> bool:
    """Qualifying entry predicate recomputed from initial portfolio data."""
    try:
        if "team_size_min" in project or "team_size_max" in project:
            return (project.get("space_type") == "startup_office"
                    and project["team_size_min"] <= TEAM_MIN
                    and project["team_size_max"] >= TEAM_MAX
                    and project["budget_max"] < BUDGET_MAX_EXCLUSIVE)
        team = int(project["team_size"])
        budget_max = float(project["budget_max"])
    except (KeyError, TypeError, ValueError):
        return False
    return TEAM_MIN <= team <= TEAM_MAX and budget_max < BUDGET_MAX_EXCLUSIVE


@dataclass(frozen=True)
class Target:
    """The expected effect, recomputed from the initial portfolio data."""
    qualifying: Tuple[str, ...]      # qualifying project IDs, cheapest first
    cheapest: str                    # qualifying project with the lowest budget_min
    shortlist_name: str              # name quoted in the instruction
    expected_entries: Tuple[str, ...]  # exactly one entry: the cheapest qualifying project


def recompute_target(website_data: dict, instruction: str) -> Target:
    """Recompute the target from initial data; never trusts stored answers."""
    _check_scope(website_data, "website_data.json")
    portfolio = website_data.get("portfolio")
    projects = portfolio.get("projects") if isinstance(portfolio, dict) else None
    if not isinstance(projects, list) or not projects:
        raise ValueError("unknown schema: portfolio.projects must be a non-empty list")
    qualifying = [p for p in projects if isinstance(p, dict) and qualifies(p)]
    if not qualifying:
        raise ValueError("no qualifying project in initial data")
    qualifying.sort(key=lambda p: (float(p["budget_min"]), str(p.get("id", ""))))
    ids = tuple(str(p["id"]) for p in qualifying)
    quoted = re.findall(r'"([^"]+)"', instruction or "")
    name = quoted[0] if quoted else ""
    return Target(qualifying=ids, cheapest=ids[0], shortlist_name=name,
                  expected_entries=(ids[0],))


# ---------------------------------------------------------------------------
# Reimplemented shortlist predicates against trusted snapshots
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ShortlistScore:
    """Evaluator-only grading outcome for one trusted snapshot pair."""
    total: float
    checkpoints: Tuple[Tuple[str, bool], ...]
    creation_after_reset: bool
    catalog_immutable: bool
    unrelated_edits: Tuple[str, ...]
    violations: int

    @property
    def passed(self) -> bool:
        return (self.creation_after_reset and self.catalog_immutable
                and not self.unrelated_edits and self.total >= 1.0)


def _shortlist_map(snapshot: dict) -> Dict[str, dict]:
    shortlists = snapshot.get("shortlists")
    if not isinstance(shortlists, list):
        raise ValueError("unknown schema: shortlists must be a list")
    result = {str(s["id"]): s for s in shortlists if isinstance(s, dict) and s.get("id")}
    if len(result) != len(shortlists):
        raise ValueError("shortlist IDs must be present and unique")
    return result


def score_shortlist(snapshot: dict, initial: dict, target: Target) -> ShortlistScore:
    """Score a trusted current snapshot against the trusted reset snapshot.

    Weighted predicates (weights read from the evaluator as data):
      0.3 qualifying_entry   - the created shortlist holds >=1 qualifying entry
      0.3 exactly_one_alone - the created shortlist holds exactly one entry and
                               it qualifies
      0.4 cheapest           - that single entry is the cheapest qualifying project
    Both qualifying entries together score 0.3, the costlier one alone 0.6 and
    the correct cheapest one alone 1.0. A matching name on a shortlist that
    already existed at reset proves nothing: creation after reset is required
    and gated separately, as are an immutable catalog and no unrelated edits.
    """
    before = _shortlist_map(initial)
    after = _shortlist_map(snapshot)
    created = [s for sid, s in after.items() if sid not in before]
    creation = bool(created)

    catalog_immutable = snapshot.get("portfolio") == initial.get("portfolio")

    unrelated = []
    for key in set(snapshot) | set(initial):
        if key == "shortlists":
            continue
        if snapshot.get(key) != initial.get(key):
            unrelated.append(f"top-level:{key}")
    for sid, old in before.items():
        if sid in after and after[sid] != old:
            unrelated.append(f"pre-existing shortlist modified:{sid}")
        elif sid not in after:
            unrelated.append(f"pre-existing shortlist removed:{sid}")
    for extra in created[1:]:
        unrelated.append(f"extra shortlist created:{extra.get('id')}")
    if not catalog_immutable:
        unrelated.append("protected:portfolio")

    entries: list = []
    name_matches = False
    if created:
        first = created[0]
        raw = first.get("entries")
        entries = list(raw) if isinstance(raw, list) else []
        name_matches = first.get("name") == target.shortlist_name

    qualifying = set(target.qualifying)
    qualifying_entries = [e for e in entries if e in qualifying]
    p_qualifying = bool(qualifying_entries)
    p_one_alone = len(entries) == 1 and entries[0] in qualifying
    p_cheapest = len(entries) == 1 and entries[0] == target.cheapest

    total = 0.3 * p_qualifying + 0.3 * p_one_alone + 0.4 * p_cheapest
    if not creation or not name_matches:
        total = 0.0
    checkpoints = (
        ("creation_after_reset", creation),
        ("name_matches", name_matches),
        ("qualifying_entry", p_qualifying),
        ("exactly_one_alone", p_one_alone),
        ("cheapest", p_cheapest),
        ("catalog_immutable", catalog_immutable),
        ("no_unrelated_edits", not unrelated),
    )
    violations = len(unrelated)
    return ShortlistScore(total=round(total, 6), checkpoints=checkpoints,
                          creation_after_reset=creation,
                          catalog_immutable=catalog_immutable,
                          unrelated_edits=tuple(unrelated), violations=violations)


# ---------------------------------------------------------------------------
# Top-level import
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ImportedSite:
    site: str
    revision: str
    task_id: str
    instruction: str
    time_limit_ticks: int
    source_kind: str                       # "embedded" | "materialized"
    sources: Tuple[Tuple[str, str], ...]    # (file name, sha256)
    quarantined: Tuple[str, ...]           # executable field paths, read as data only
    image_replacements: Tuple[Tuple[str, str], ...]
    target: Target
    evaluator_weights: Tuple[Tuple[str, float], ...]
    initial_snapshot: dict = field(repr=False)
    warnings: Tuple[str, ...] = ()
    unseen_excluded: bool = True


def import_site(root=None, task_id: str = TASK_ID) -> ImportedSite:
    """Import the pinned site read-only and offline. Never executes evaluator JS."""
    sources, kind = load_sources(root)
    warnings = []

    tasks_doc = json.loads(sources["rewritten_tasks.json"])
    evaluators_doc = json.loads(sources["evaluators.json"])
    website_doc = json.loads(sources["website_data.json"])
    json.loads(sources["test_results.json"])  # read as data; verified separately in a browser

    upstream = "portfolio_projects" in website_doc
    if upstream:
        if task_id != TASK_ID or {k: _sha256_text(v) for k, v in sources.items()} != UPSTREAM:
            raise ValueError("Unsupported upstream site content or task")
        for doc in (tasks_doc, evaluators_doc):
            doc.update(site=SITE_DIR, revision=PINNED_REVISION)
        # Project only the reviewed public fields. This drops all remote
        # assets, executable fields, evaluator answers and unrelated records.
        keys = ("id", "name", "space_type", "team_size_min", "team_size_max",
                "budget_min", "budget_max")
        projects = [{key: row[key] for key in keys} for row in website_doc["portfolio_projects"]]
        website_doc = dict(site=SITE_DIR, revision=PINNED_REVISION,
                           portfolio={"projects": projects}, shortlists=[])
    task, evaluator = join_tasks_evaluators(tasks_doc, evaluators_doc, task_id)
    instruction = str(task.get("instruction", ""))
    if not instruction:
        raise ValueError("pinned task has no instruction")

    clean_eval, quarantined = quarantine_executables(evaluator, "evaluator")
    weighting = clean_eval.get("weighting")
    if upstream:
        weighting = [dict(predicate=key, weight=w)
                     for key, w in zip(KNOWN_PREDICATES, (0.3, 0.3, 0.4))]
    if not isinstance(weighting, list):
        raise ValueError("unknown schema: evaluator.weighting must be a list")
    weights = []
    for item in weighting:
        if not isinstance(item, dict):
            raise ValueError("unknown schema: weighting entries must be objects")
        name = item.get("predicate")
        if name not in KNOWN_PREDICATES:
            warnings.append(f"quarantined unknown predicate: {name}")
            quarantined += (f"evaluator.weighting.{name}",)
            continue
        weights.append((str(name), float(item.get("weight", 0.0))))

    target = recompute_target(website_doc, instruction)

    substituted, replacements = substitute_external_images(json.dumps(website_doc) if upstream else sources["website_data.json"])
    website_offline = json.loads(substituted)
    initial_snapshot = {
        "site": website_offline.get("site", SITE_DIR),
        "portfolio": website_offline.get("portfolio", {}),
        "shortlists": website_offline.get("shortlists", []),
    }

    time_config = task.get("time_config") or {}
    limit = time_config.get("limit_ticks", 0) if isinstance(time_config, dict) else 0

    return ImportedSite(
        site=SITE_DIR,
        revision=PINNED_REVISION,
        task_id=task_id,
        instruction=instruction,
        time_limit_ticks=int(limit or 0),
        source_kind=kind,
        sources=tuple((name, _sha256_text(sources[name])) for name in PINNED_FILES),
        quarantined=tuple(quarantined),
        image_replacements=tuple(replacements),
        target=target,
        evaluator_weights=tuple(weights),
        initial_snapshot=initial_snapshot,
        warnings=tuple(warnings),
        unseen_excluded=SITE_DIR in UNSEEN_EXCLUDED_SITES,
    )


def is_unseen_eligible(site_dir: str) -> bool:
    """False for this inspected development site; it stays out of unseen suites."""
    return site_dir not in UNSEEN_EXCLUDED_SITES
