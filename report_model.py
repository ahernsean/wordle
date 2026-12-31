"""Presentation-neutral reports for ERD swarm state."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import base64
import collections
import datetime
import os
import re
import sqlite3
import time
from typing import Optional, Tuple

from cache_sqlite import ScoreCache, branch_reference
from erd_reduction import (
    ALL_GREEN_PATTERN_TEXT,
    reduce_candidate_erd,
    response_group_is_solved,
)
from pattern_matrix import PatternMatrix
from erd_queue import (
    DISK_STOP_FRACTION,
    DISK_WARN_FRACTION,
    ERDQueue,
    QUEUE_REPORT_BRANCH_STATUSES,
    WORKER_LIVENESS_SECONDS,
    best_first_rank,
    derive_telemetry_path,
    disk_stats,
    read_only_database_uri,
)
from runtime_paths import (
    DEFAULT_ANSWER_LIST_PATH,
    DEFAULT_CACHE_PATH,
    DEFAULT_CANDIDATE_LIST_PATH,
    DEFAULT_QUEUE_PATH,
    DEFAULT_TELEMETRY_PATH,
)
from wordle_engine import (
    ERD_ALL, GAME_GUESSES, ResponseCache, erd_display_numerator, load_word_list,
)
from wordle_ui import fmt_pattern, parse_pattern


SCHEMA_VERSION = 5
WORKER_STALE_SECONDS = 20
DEFAULT_TREE_PAGE_SIZE = 10
# A tree page groups sibling nodes by the guess word on their spine, and a page
# cursor names one of those groups.  A node with no spine has no word to group
# by and carries a synthetic id instead, which sorts ahead of every worded
# group, so the two kinds of key do not order against each other as plain
# strings.  The shape is stated here, beside the code that emits it, because
# report_server validates incoming cursors against it.
TREE_CURSOR_PATTERN = re.compile(r"[a-z]{5}|unknown:\d+:([0-9a-f]+)")
BRANCH_ETA_WINDOW_SECONDS = 10 * 60
BRANCH_ETA_ROUGH_SAMPLE_SECONDS = 3 * 60
BRANCH_ETA_STABLE_SAMPLE_SECONDS = 10 * 60
BRANCH_ETA_SPEEDUP = {1: 1.0, 2: 1.64, 3: 1.97, 4: 1.97}
# A worker that leaves a branch still counts toward the word estimate for a
# tenth of the time it held the branch, and never for more than a minute.
WORKER_DEPARTURE_GRACE_FRACTION = 0.1
WORKER_DEPARTURE_GRACE_MAX_SECONDS = 60
OVERVIEW_COMPLETION_DISPLAY_SECONDS = 5

RichSpineStep = Tuple[Optional[int], Optional[str], Optional[str], str]


def _open_report_queue(sources):
    """Open the initialized queue for report reads without schema writes."""
    return ERDQueue(
        sources.queue_path,
        telemetry_path=sources.telemetry_path,
        initialize_schema=False,
    )


def disk_fill_rate(samples, now):
    """Return the fitted bytes-per-second filesystem fill rate."""
    fresh_samples = [sample for sample in samples if now - sample[0] <= 900]
    if len(fresh_samples) < 2:
        return None
    first_timestamp = fresh_samples[0][0]
    elapsed_seconds = [sample[0] - first_timestamp for sample in fresh_samples]
    available_bytes = [sample[1] for sample in fresh_samples]
    sample_count = len(fresh_samples)
    mean_seconds = sum(elapsed_seconds) / sample_count
    mean_available_bytes = sum(available_bytes) / sample_count
    seconds_variance = sum(
        (value - mean_seconds) ** 2 for value in elapsed_seconds
    )
    if seconds_variance == 0:
        return None
    covariance = sum(
        (seconds - mean_seconds) * (available - mean_available_bytes)
        for seconds, available in zip(elapsed_seconds, available_bytes)
    )
    return -(covariance / seconds_variance)


@dataclass(frozen=True)
class SpineStep:
    word: str
    pattern: str


@dataclass(frozen=True)
class ReportBranchTarget:
    kind: str
    steps: tuple[SpineStep, ...]
    trailing_word: str | None
    branch_reference: str | None
    input_text: str

    @classmethod
    def root(cls) -> "ReportBranchTarget":
        return cls("root", (), None, None, "")


@dataclass(frozen=True)
class ResolvedBranch:
    answer_words: tuple[str, ...]
    branch_key: bytes
    steps: tuple[SpineStep, ...]
    trailing_word: str | None = None


@dataclass(frozen=True)
class ReportFilters:
    branch_statuses: tuple[str, ...] = ()
    branch_worker_statuses: tuple[str, ...] = ()
    minimum_answer_count: int | None = None
    maximum_answer_count: int | None = None
    budget: int | None = None
    priority: int | None = None
    sort: str | None = None
    limit: int | None = None
    finalization_cursor_direction: str | None = None
    finalization_cursor_recorded_at: int | None = None
    finalization_cursor_id: int | None = None
    group_by: str | None = None
    opener_states: tuple[str, ...] = ()
    opener_offset: int | None = None
    branch_row_offset: int | None = None
    # A grouped opener list pages each group on its own: (group label,
    # offset into that group).  A group not named starts at its first word.
    group_offsets: tuple[tuple[str, int], ...] = ()


BRANCH_STATUSES = ("unqueued", "queued", "evaluating", "finalizing", "done")
BRANCH_WORKER_STATUSES = ("active", "waiting")
# The overview answers "what is the swarm doing right now", so it opens on the
# two stages a branch is worked in and on the ones a worker holds.  Both stages
# carry a worker status, which is what keeps the two filters independent here:
# neither can select a branch the other has nothing to say about.
OVERVIEW_BRANCH_STATUSES = ("evaluating", "finalizing")
OVERVIEW_BRANCH_WORKER_STATUSES = ("active",)
# An opener's lifecycle is its own: it is queued until a worker picks one
# of its requests up, and complete only once every request behind it is.  These
# are deliberately not the branch statuses, which describe a single branch.
OPENER_STATES = ("queued", "active", "complete")
# The list of every opener opens on the work still owed, a page at a time: a
# sweep finishes thousands of openers, and their ERDs are the leaderboard's.
# The browser client carries the same defaults.
OPENER_LIST_DEFAULT_STATES = ("active", "queued")
OPENER_LIST_PAGE_SIZE = 100
GROUP_BY_STRATEGIES = (
    "none", "status", "answer_count", "cache_state", "worker_presence", "priority",
)
OPENER_GROUP_BY_STRATEGIES = (
    "none", "state", "worker_presence", "queue_position", "completed",
    "elapsed", "worker_time", "requested",
)
OPENER_SORT_FIELDS = (
    "default", "age", "word", "priority", "branches", "open", "done", "workers",
    "completed", "erd", "requested", "elapsed", "worker_time",
)
# Sorts that only an opener report can serve, so another report asking for one
# is rejected rather than quietly sorted some other way.
OPENER_ONLY_SORT_FIELDS = (
    "word", "branches", "open", "done", "completed", "erd", "requested",
    "elapsed", "worker_time",
)
_OPENER_STATE_GROUP_ORDER = {"active": 0, "queued": 1, "complete": 2}
_STATUS_GROUP_ORDER = {status: index for index, status in enumerate(BRANCH_STATUSES)}
_ANSWER_COUNT_GROUP_BOUNDARIES = ((1, "1"), (9, "2–9"), (29, "10–29"), (99, "30–99"))
_CACHE_STATE_GROUP_ORDER = {"missing": 0, "loss": 1, "exact": 2, "not_applicable": 3}
_CACHE_STATE_GROUP_LABEL = {
    "missing": "missing", "loss": "loss", "exact": "exact", "not_applicable": "trivial",
}


def parse_branch_filter(value, filter_name, allowed_values):
    """Parse one comma-separated branch filter, with ``all`` meaning no filter."""
    values = tuple(part.strip().lower() for part in value.split(","))
    if not values or any(not part for part in values):
        raise ValueError(f"{filter_name} requires comma-separated values")
    if "all" in values:
        if len(values) != 1:
            raise ValueError(
                f"{filter_name}=all cannot be combined with other values"
            )
        return ()
    unknown_values = [part for part in values if part not in allowed_values]
    if unknown_values:
        raise ValueError(
            f"unknown {filter_name} value: {unknown_values[0]}"
        )
    if len(set(values)) != len(values):
        raise ValueError(f"{filter_name} contains a duplicate value")
    return values


def is_overview_request(report_kind, branch_target_kind, tree) -> bool:
    """Whether a request selects the root overview, which both clients open on."""
    return report_kind == "auto" and branch_target_kind == "root" and not tree


def applied_branch_filters(filters: "ReportFilters") -> "ReportFilters":
    """Drop a worker-status filter that the status filter leaves inapplicable.

    Worker presence distinguishes only evaluating and finalizing branches, so
    a status filter selecting neither leaves no row the worker filter could
    narrow: every branch it selects carries no worker status at all.  Applied
    anyway it would match nothing, which reads as "no such branches" rather
    than "that question does not apply here".
    """
    if not filters.branch_worker_statuses or not filters.branch_statuses:
        return filters
    if set(filters.branch_statuses) & {"evaluating", "finalizing"}:
        return filters
    return replace(filters, branch_worker_statuses=())


def branch_status_and_worker_status(
    pending_status, active_status, worker_count, cache_state=None,
):
    """Derive a branch's lifecycle stage and, when a worker could currently
    be on it, whether one is."""
    if pending_status == "done" or cache_state in (
        "exact", "loss", "not_applicable",
    ):
        return "done", None
    if active_status == "finalized":
        status = "finalizing"
    elif active_status == "open" or pending_status == "in_progress":
        status = "evaluating"
    elif pending_status == "pending":
        return "queued", None
    else:
        return "unqueued", None
    return status, ("active" if worker_count else "waiting")


@dataclass(frozen=True)
class ReportRequest:
    report_kind: str = "auto"
    branch_target: ReportBranchTarget = field(default_factory=ReportBranchTarget.root)
    include_claims: bool = False
    include_answers: bool = False
    tree: bool = False
    filters: ReportFilters = field(default_factory=ReportFilters)
    worker_id: str | None = None
    hotspot_field: str | None = None
    epoch: int | None = None
    tree_parent: str = ""
    tree_cursor: str | None = None
    since_seconds: int | None = None
    sample_size: int | None = None
    inherited_cost: bool = False


def validate_report_request(request: ReportRequest) -> None:
    """Reject report options that have no meaning for the selected report."""
    report_kind = request.report_kind
    branch_target_kind = request.branch_target.kind
    if request.tree and report_kind in ("cache", "hotspots", "leaderboard", "openers"):
        raise ValueError(f"--tree cannot be used with --{report_kind}")
    if (request.tree_parent or request.tree_cursor) and not request.tree:
        raise ValueError("tree_parent and tree_cursor require tree")
    # Only word progress attributes inherited work, so only it can price it.
    # Accepting the flag elsewhere would answer a question the report does not
    # ask, and answer it silently.
    if request.inherited_cost and report_kind != "word_progress":
        raise ValueError("--inherited-cost requires a word progress report")
    if request.include_claims and (
        request.tree
        or report_kind != "auto"
        or branch_target_kind not in ("branch", "branch_reference")
    ):
        raise ValueError("--claims requires a singular branch target")
    if request.include_answers and (
        request.tree
        or report_kind in ("queue", "workers", "leaderboard", "openers",
                           "work_distribution")
        or (report_kind == "auto" and branch_target_kind == "root")
    ):
        raise ValueError(
            "--answers requires a word or branch report without --tree"
        )
    if (
        report_kind == "auto"
        and branch_target_kind == "word"
        and request.filters.sort is not None
        and request.filters.sort not in ("default", "size", "workers", "priority")
    ):
        raise ValueError(
            "--sort for word reports must be default, size, workers, or priority"
        )
    # Refused rather than substituted: a word progress report reads its sort
    # through a dispatch table, and quietly falling back would render a
    # successful report in an order nobody asked for.
    if (
        report_kind == "word_progress"
        and request.filters.sort is not None
        and request.filters.sort not in WORD_PROGRESS_SORT_FIELDS
    ):
        raise ValueError(
            "--sort for word progress reports must be "
            + " or ".join(WORD_PROGRESS_SORT_FIELDS)
        )
    if request.filters.group_by is not None and report_kind == "openers":
        if request.filters.group_by not in OPENER_GROUP_BY_STRATEGIES:
            raise ValueError(
                "group_by for opener reports must be one of "
                + ", ".join(OPENER_GROUP_BY_STRATEGIES)
            )
    elif request.filters.group_by is not None and (
        report_kind != "auto"
        or branch_target_kind != "word"
        or request.filters.group_by not in GROUP_BY_STRATEGIES
    ):
        raise ValueError(
            "group_by requires a word or opener report and must be one of "
            + ", ".join(GROUP_BY_STRATEGIES)
        )
    if request.filters.opener_states and report_kind != "openers":
        raise ValueError("opener_state requires an opener report")
    grouped = request.filters.group_by not in (None, "none")
    if request.filters.group_offsets and (
            report_kind != "openers" or not grouped):
        raise ValueError("group_offset requires a grouped opener report")
    if request.filters.opener_offset is not None and grouped and (
            report_kind == "openers"):
        raise ValueError(
            "opener_offset pages an ungrouped opener list; a grouped one "
            "pages each group with group_offset")
    for name in ("opener_offset", "branch_row_offset"):
        offset = getattr(request.filters, name)
        if offset is None:
            continue
        if report_kind != "openers":
            raise ValueError(f"{name} requires an opener report")
        if offset < 0:
            raise ValueError(f"{name} cannot be negative")
    if request.filters.sort is not None:
        if report_kind == "openers":
            if request.filters.sort not in OPENER_SORT_FIELDS:
                raise ValueError(
                    "--sort for opener reports must be one of "
                    + ", ".join(OPENER_SORT_FIELDS)
                )
        elif request.filters.sort in OPENER_ONLY_SORT_FIELDS:
            raise ValueError(
                f"--sort {request.filters.sort} requires an opener report"
            )
    # A word report derives its response groups from the answer list, so it
    # can show a branch that holds no queue row at all.  Every other report
    # reads its branches from the queue tables, where such a branch has
    # nothing to be selected from.
    if "unqueued" in request.filters.branch_statuses and not (
        report_kind == "auto"
        and branch_target_kind == "word"
        and not request.tree
    ):
        raise ValueError("branch status unqueued requires a word report")
    historical_hotspot = request.hotspot_field in (
        "evaluated-candidates", "bulk-completed-candidates",
        "one-level-erd-prunes", "two-level-erd-prunes",
        "cut-reuse",
    )
    if report_kind == "hotspots" and historical_hotspot and (
        request.filters.branch_statuses or request.filters.branch_worker_statuses
    ):
        raise ValueError("historical hotspots cannot use branch filters")
    if request.worker_id is not None and report_kind != "workers":
        raise ValueError("worker requires a workers report")
    if report_kind == "work_distribution":
        if request.tree:
            raise ValueError("--tree cannot be used with --work-distribution")
        # The bands describe a whole sampled population, and every share is a
        # share of it.  An answer-count range narrows that population to a size
        # region and is applied to the sample, so the shares stay shares of
        # what the report shows.  A single branch is not a population: it would
        # leave one band at 100% and every percentage naming a total the report
        # no longer describes.
        if branch_target_kind != "root":
            raise ValueError("--work-distribution cannot take a branch target")
        # Refused rather than ignored.  A filter the report accepts but never
        # applies makes the printed population and shares contradict what was
        # asked for, and does it silently.
        # Presence, not truthiness: 0 is a real requested priority and would
        # otherwise be accepted and then ignored.  The status tuples and the
        # sort string are genuinely absent when empty.
        unsupported = [
            name for name, present in (
                ("--branch-status", bool(request.filters.branch_statuses)),
                ("--branch-worker-status",
                 bool(request.filters.branch_worker_statuses)),
                ("--priority", request.filters.priority is not None),
                ("--sort", bool(request.filters.sort)),
                ("--limit", request.filters.limit is not None),
                ("--sample-size", request.sample_size is not None),
                # A page of a listing, asked of a report that returns one row
                # per band and never paginates.
                ("finalization_cursor",
                 request.filters.finalization_cursor_direction is not None),
            ) if present
        ]
        if unsupported:
            raise ValueError(
                "--work-distribution cannot use "
                + ", ".join(unsupported)
                + ": it aggregates the whole epoch rather than ranking or "
                  "sampling branches"
            )
        # Budget is the one filter the claim rows cannot answer: they carry
        # answer count but no budget, and joining one in from the live branch
        # table would silently drop every branch that has already finished.
        if request.filters.budget is not None:
            raise ValueError(
                "--work-distribution cannot use --budget: budget is not "
                "recorded per claim"
            )
    if report_kind == "word_progress":
        if request.tree:
            raise ValueError("--tree cannot be used with --word-progress")
        # Any spine ending in a word works: the rollup scopes telemetry by
        # spine prefix, and a deeper spine is simply a longer prefix.  A target
        # that does not end in a word has no response groups to report.
        if branch_target_kind != "word":
            raise ValueError("--word-progress requires a target ending in a word")
    if report_kind == "openers" and branch_target_kind not in ("root", "word"):
        raise ValueError(
            "--openers accepts only a trailing word or no branch target"
        )


@dataclass(frozen=True)
class ReportOpeners:
    queue_path: str
    cache_path: str
    answer_list_path: str
    candidate_list_path: str
    telemetry_path: str | None = None

    @classmethod
    def defaults(cls) -> "ReportOpeners":
        return cls(
            queue_path=DEFAULT_QUEUE_PATH,
            cache_path=DEFAULT_CACHE_PATH,
            answer_list_path=DEFAULT_ANSWER_LIST_PATH,
            candidate_list_path=DEFAULT_CANDIDATE_LIST_PATH,
            telemetry_path=DEFAULT_TELEMETRY_PATH,
        )


def parse_report_branch_target(parts: list[str] | str | None) -> ReportBranchTarget:
    if parts is None:
        input_text = ""
    elif isinstance(parts, str):
        input_text = parts.strip()
    else:
        input_text = " ".join(parts).strip()
    if not input_text:
        return ReportBranchTarget.root()
    tokens = input_text.split()
    if len(tokens) == 1 and tokens[0].startswith("@"):
        digest_prefix = tokens[0][1:]
        if not re.fullmatch(r"[0-9a-fA-F]{4,40}", digest_prefix):
            raise ValueError(
                f"invalid token {tokens[0]!r}: expected @ followed by 4-40 hexadecimal characters"
            )
        return ReportBranchTarget(
            "branch_reference", (), None, digest_prefix.lower(), input_text
        )

    normalized_words = []
    normalized_patterns = []
    for index, token in enumerate(tokens):
        if index % 2 == 0:
            if not re.fullmatch(r"[A-Za-z]{5}", token):
                raise ValueError(
                    f"invalid token {token!r}: expected a five-letter word"
                )
            normalized_words.append(token.lower())
        else:
            try:
                normalized_patterns.append(fmt_pattern(parse_pattern(token)))
            except ValueError as error:
                raise ValueError(
                    f"invalid token {token!r}: expected a five-character response pattern"
                ) from error

    step_count = len(normalized_patterns)
    steps = tuple(
        SpineStep(normalized_words[index], normalized_patterns[index])
        for index in range(step_count)
    )
    if len(normalized_words) == step_count + 1:
        return ReportBranchTarget(
            "word", steps, normalized_words[-1], None, input_text
        )
    if len(normalized_words) == step_count:
        return ReportBranchTarget("branch", steps, None, None, input_text)
    raise ValueError(
        f"invalid branch target {input_text!r}: expected alternating word and response pattern"
    )


def resolve_branch_target(
    branch_target: ReportBranchTarget, all_answers
) -> ResolvedBranch:
    if branch_target.kind == "branch_reference":
        raise ValueError("a branch reference requires queue resolution")
    branch_words = list(all_answers)
    response_cache = ResponseCache(list(all_answers), score_cache=None)
    for step in branch_target.steps:
        groups = response_cache.group_words(step.word, branch_words)
        branch_words = groups.get(parse_pattern(step.pattern), [])
    branch_key = ScoreCache.encode_subset(branch_words)
    return ResolvedBranch(
        tuple(branch_words), branch_key, branch_target.steps, branch_target.trailing_word
    )


def resolve_branch_reference(queue, digest_prefix, cache=None) -> dict:
    matches = [] if queue is None else queue.branch_rows_for_reference_prefix(digest_prefix)
    cache_matches = [] if cache is None else cache.branch_keys_for_reference_prefix(
        digest_prefix
    )
    queue_keys = {bytes(row["branch_key"]) for row in matches}
    cache_only_keys = [key for key in cache_matches if key not in queue_keys]
    if not matches and not cache_only_keys:
        raise ValueError(f"No queued or cached @{digest_prefix} branch found")
    if len(matches) + len(cache_only_keys) > 1:
        candidates = [
            {"branch_reference": branch_reference(bytes(row["branch_key"])),
             "branch_key": bytes(row["branch_key"]), "spine": queue.row_spine_text(row)} for row in matches
        ]
        candidates.extend({"branch_reference": branch_reference(key), "branch_key": key, "spine": None}
                          for key in cache_only_keys)
        error = ValueError(f"branch reference @{digest_prefix} is ambiguous")
        error.candidates = candidates
        raise error
    if matches:
        return matches[0]
    return {"branch_key": cache_only_keys[0], "spine": None}


def collect_ambiguous_branch_reference_report(sources, request, error):
    answer_set = _decorative_answer_set(sources)
    candidates = []
    for candidate in error.candidates:
        answer_words = sorted(_decode_branch_key(candidate["branch_key"]))
        candidates.append({
            "branch_reference": candidate["branch_reference"],
            "spine": [
                _step_payload(step, answer_set)
                for step in _spine_steps(candidate["spine"])
            ],
            "answer_count": len(answer_words),
            "answer_preview": answer_words[:3],
        })
    report = _semantic_report("branch_reference_matches", sources,
                              request.branch_target, int(time.time()), {
                                  "branch_reference": request.branch_target.branch_reference,
                                  "candidates": candidates,
                              }, request)
    report["sources"]["queue"]["ok"] = True
    report["sources"]["cache"]["ok"] = True
    return report


def parse_rich_spine(path: str | None) -> list[RichSpineStep]:
    """Parse legacy and depth-tagged rich worker descent paths."""
    if not path:
        return []
    result = []
    for token in path.split("→"):
        guess_depth = None
        if token and token[0].isdigit():
            colon_position = token.index(":")
            guess_depth = int(token[:colon_position])
            token = token[colon_position + 1:]
        if "/" in token:
            guess_pattern, answer_count_text = token.rsplit("/", 1)
            if ":" in guess_pattern:
                word, pattern = guess_pattern.split(":", 1)
            else:
                word, pattern = None, guess_pattern
            result.append((guess_depth, word, pattern, answer_count_text))
        elif token:
            result.append((guess_depth, None, None, token))
    return result


def normalize_worker_descent(
    parsed_path: list[RichSpineStep], answer_set: set[str]
) -> list[dict]:
    return [
        {
            "guess_depth": guess_depth,
            "word": word.lower() if word is not None else None,
            "pattern": pattern,
            "answer_count_text": answer_count_text,
            "word_is_answer": bool(word and word.lower() in answer_set),
        }
        for guess_depth, word, pattern, answer_count_text in parsed_path
    ]


def _row_value(row, key, default=None):
    if row is None:
        return default
    try:
        if hasattr(row, "keys") and key not in row.keys():
            return default
        value = row[key]
    except (KeyError, IndexError, TypeError):
        return default
    return default if value is None else value


def _normalized_pattern(pattern):
    if pattern is None:
        return None
    if isinstance(pattern, int):
        return fmt_pattern(pattern)
    return str(pattern).lower()


def _normalized_branch_spine(row, answer_set):
    stored_spine = _row_value(row, "spine")
    if stored_spine:
        tokens = stored_spine.split()
        return [
            {
                "word": tokens[index].lower(),
                "pattern": _normalized_pattern(tokens[index + 1]),
                "word_is_answer": tokens[index].lower() in answer_set,
            }
            for index in range(0, len(tokens) - 1, 2)
        ]
    opener = _row_value(row, "opener")
    opener_pattern = _row_value(row, "opener_pattern")
    if opener and opener_pattern is not None:
        normalized_word = opener.lower()
        return [{
            "word": normalized_word,
            "pattern": _normalized_pattern(opener_pattern),
            "word_is_answer": normalized_word in answer_set,
        }]
    return []


def _normalize_branch(
    row, branch_status, branch_worker_status, progress, worker_count, answer_set,
):
    branch_key = bytes(row["branch_key"])
    spine = _normalized_branch_spine(row, answer_set)
    best_guess = _row_value(row, "best_guess")
    opener = _row_value(row, "opener")
    return {
        "branch_reference": branch_reference(branch_key),
        "branch_key_hex": branch_key.hex(),
        "branch_status": branch_status,
        "branch_worker_status": branch_worker_status,
        "raw_status": row["status"],
        "answer_count": row["n_words"],
        "candidate_count": row["n_candidates"],
        "completed_candidate_count": progress["completed_candidate_count"],
        "bulk_completed_candidate_count": progress[
            "bulk_completed_candidate_count"
        ],
        "one_level_erd_pruned_candidate_count": progress.get(
            "one_level_erd_pruned_candidate_count",
            progress["bulk_completed_candidate_count"],
        ),
        "two_level_erd_pruned_candidate_count": progress.get(
            "two_level_erd_pruned_candidate_count", 0
        ),
        "priority": row["priority"],
        "is_cooperative": not bool(_row_value(row, "is_user_queued", False)),
        "opener": opener.lower() if opener else None,
        "opener_pattern": _normalized_pattern(_row_value(row, "opener_pattern")),
        "best_guess": best_guess.lower() if best_guess else None,
        "best_guess_is_answer": _is_answer(best_guess, answer_set),
        "best_erd": _row_value(row, "best_erd"),
        "best_max_remaining_depth": _row_value(row, "best_max_depth"),
        "budget": _row_value(row, "budget"),
        "guess_depth": len(spine),
        "spine": spine,
        "worker_count": worker_count,
        "created_at": _row_value(row, "created_at"),
        "search_node_count": _row_value(row, "nodes_spent", 0),
        "ceiling": _row_value(row, "ceiling"),
    }


def _normalize_recent_finalized_branch(row, answer_set):
    """Build the short-lived Overview card from durable finalization telemetry."""
    one_level_erd_pruned_candidate_count = _row_value(
        row, "one_level_erd_pruned_candidates",
        _row_value(row, "bulk_done_candidates", 0),
    )
    two_level_erd_pruned_candidate_count = _row_value(
        row, "two_level_erd_pruned_candidates", 0,
    )
    branch = _normalize_branch({
        "branch_key": row["branch_key"],
        "status": "done",
        "n_words": row["n_words"],
        "n_candidates": None,
        "priority": 0,
        "best_guess": _row_value(row, "best_guess"),
        "best_erd": _row_value(row, "best_erd"),
        "budget": _row_value(row, "budget"),
        "spine": _row_value(row, "spine"),
        "created_at": _row_value(row, "created_at"),
        "nodes_spent": _row_value(row, "nodes_spent", 0),
        "ceiling": _row_value(row, "ceiling"),
    }, "done", None, {
        "completed_candidate_count": (
            _row_value(row, "n_claims", 0)
            + one_level_erd_pruned_candidate_count
            + two_level_erd_pruned_candidate_count
        ),
        "bulk_completed_candidate_count": (
            one_level_erd_pruned_candidate_count
            + two_level_erd_pruned_candidate_count
        ),
        "one_level_erd_pruned_candidate_count": (
            one_level_erd_pruned_candidate_count
        ),
        "two_level_erd_pruned_candidate_count": (
            two_level_erd_pruned_candidate_count
        ),
    }, 0, answer_set)
    branch["finalized_at"] = row["finalized_at"]
    branch["recently_completed"] = True
    return branch


def _worker_number(worker_id):
    return worker_id.rsplit("-", 1)[-1]


#: Read from /proc to tell a live worker from a recycled pid.  The swarm is
#: Linux-only, and the report runs on the same machine as the workers it
#: describes, so the process table is available and authoritative.
_WORKER_COMMAND_MARKER = "erd_search.py"


def _worker_process_is_running(pid):
    """True when `pid` is a live swarm process on this machine.

    A heartbeat says when a worker last *reported*, which is not the same as
    whether it is running.  The node counter that drives the heartbeat lives
    inside `_BranchWorker._heartbeat`, so a worker spending a long time inside
    one kernel call reports nothing for the whole of it: observed live at
    122.4M nodes and 0/s with the process at 74% CPU and a heartbeat 1,402
    seconds old, against a 30-second liveness window.  Calling that worker dead
    asserts something the process table contradicts.

    The command line is checked as well as the pid, because pid numbers are
    reused and a recycled number would otherwise resurrect a worker that is
    genuinely gone.  Anything unreadable answers False, which leaves the
    heartbeat as the only evidence -- the behaviour from before this check
    existed.
    """
    if not pid:
        return False
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as command_file:
            return _WORKER_COMMAND_MARKER.encode() in command_file.read()
    except (OSError, ValueError, TypeError):
        return False


def encode_candidate_bitmap(indexes, candidate_count):
    """Pack completed candidate positions into a base64 little-endian bitset.

    The sweep strip needs to know which candidates a branch has finished, and
    a branch carries up to the whole vocabulary of them.  Sent as a list of
    positions that is tens of thousands of numbers -- 91,643 bytes for one
    production branch, and the overview draws one strip per active branch on a
    page the client polls every two seconds.

    A bitset is one bit per candidate whatever the pattern: 2,478 base64 bytes
    for a 14,855-candidate branch, against 6,890 to 91,643 for the same
    branches as positions.  Run-length encoding was measured first and rejected
    on the same data: it is smaller on a contiguous sweep and barely smaller on
    a fragmented one (64.7% of the raw list at worst), and a swarm of six
    workers claiming scattered ranges produces exactly the fragmented case.
    The bitset has no worst case to avoid.

    Returns None when there is nothing to draw, so a branch with no candidate
    count carries no field rather than an empty one.
    """
    if not candidate_count or candidate_count < 1:
        return None
    bits = bytearray((candidate_count + 7) // 8)
    for index in indexes or ():
        if index is None or not 0 <= index < candidate_count:
            continue
        bits[index >> 3] |= 1 << (index & 7)
    return base64.b64encode(bytes(bits)).decode("ascii")


def decode_candidate_bitmap(bitmap, candidate_count):
    """Positions set in a bitmap `encode_candidate_bitmap` produced.

    The renderers count completions per cell at their own resolutions -- the
    browser draws up to 50 cells, the terminal between 10 and 40 -- so the wire
    format keeps every position rather than a histogram either of them would
    have to resample.
    """
    if not bitmap or not candidate_count:
        return []
    try:
        bits = base64.b64decode(bitmap, validate=True)
    except (ValueError, TypeError):
        return []
    return [
        index for index in range(min(candidate_count, len(bits) * 8))
        if bits[index >> 3] & (1 << (index & 7))
    ]


def _worker_is_live(row, generated_at):
    """A fresh heartbeat proves liveness; a stale one does not disprove it,
    so the process table is consulted before a worker is called dead."""
    return (generated_at - row["updated_at"] <= WORKER_LIVENESS_SECONDS
            or _worker_process_is_running(row["pid"]))


def _normalize_worker(row, generated_at, answer_set):
    branch_key_value = _row_value(row, "current_branch_key")
    branch_key = bytes(branch_key_value) if branch_key_value is not None else None
    worker_id = row["worker_id"]
    current_candidate = _row_value(row, "cur_candidate")
    best_guess = _row_value(row, "best_guess")
    return {
        "worker_id": worker_id,
        "worker_number": _worker_number(worker_id),
        "pid": row["pid"],
        "answer_count": _row_value(row, "n_words"),
        "updated_at": row["updated_at"],
        "is_live": _worker_is_live(row, generated_at),
        "heartbeat_age_seconds": max(0, generated_at - row["updated_at"]),
        "branch_reference": branch_reference(branch_key) if branch_key else None,
        "branch_key_hex": branch_key.hex() if branch_key else None,
        "branch_context": _normalized_branch_spine(row, answer_set),
        # True while the worker's branch still has an active row; False once it
        # has been finalized and removed, which lags the heartbeat by up to one
        # interval and leaves the worker naming a branch no report will list.
        "on_active_branch": bool(_row_value(row, "on_active_branch", 1)),
        "candidate_index": _row_value(row, "claim_idx"),
        "claim_started_at": _row_value(row, "claim_started_at"),
        "completed_claim_count": _row_value(row, "claims_done", 0),
        "current_candidate": current_candidate.lower() if current_candidate else None,
        "current_candidate_is_answer": bool(
            current_candidate and current_candidate.lower() in answer_set
        ),
        "current_max_guess_depth": _row_value(row, "cur_max_depth"),
        "current_node_count": _row_value(row, "cur_nodes"),
        "help_recursion_depth": _row_value(row, "cur_help_depth", 0),
        "nodes_per_second": _row_value(row, "node_rate"),
        "descent": normalize_worker_descent(
            parse_rich_spine(_row_value(row, "cur_path")), answer_set
        ),
        "cache_hit_count": _row_value(row, "cache_hits", 0),
        "cache_miss_count": _row_value(row, "cache_misses", 0),
        # Hint-artifact accounting, kept apart from the cache counts above: a
        # hint is an ordering suggestion, never a cache hit.  None throughout
        # on a run with no hint artifact.  The first four count lookups from
        # both hint sites; the inline pair is the separate same-population
        # count a win rate may be taken from (see erd_queue's
        # worker_heartbeat schema).
        "hint_lookup_count": _row_value(row, "hint_lookups"),
        "hint_hit_count": _row_value(row, "hint_hits"),
        "hint_accepted_count": _row_value(row, "hint_accepted"),
        "hint_rejected_count": _row_value(row, "hint_rejected"),
        "hint_inline_placement_count": _row_value(row, "hint_inline_placements"),
        "hint_inline_win_count": _row_value(row, "hint_inline_wins"),
        "solved_evaluation_count": _row_value(row, "n_ok", 0),
        "erd_cutoff_evaluation_count": _row_value(row, "n_cutoff", 0),
        "remaining_depth_pruned_evaluation_count": _row_value(row, "n_pruned", 0),
        "best_guess": best_guess.lower() if best_guess else None,
        "best_guess_is_answer": bool(
            best_guess and best_guess.lower() in answer_set
        ),
        "best_erd": _row_value(row, "best_erd"),
        "bound_erd": _row_value(row, "bound_erd"),
        "opener_work_id": _row_value(row, "opener_work_id"),
        "scheduling_role": _row_value(row, "scheduling_role"),
        "scheduling_role_reason": scheduling_role_reason(
            _row_value(row, "scheduling_role")
        ),
    }


def scheduling_role_reason(scheduling_role):
    """Human-readable explanation of why a worker is running the branch it is
    on, for the given persisted scheduling role (see erd_queue.SCHEDULING_ROLE_*).

    None (no role recorded, e.g. an idle worker between claims) reports
    unattributed rather than guessing.
    """
    return {
        "preferred": "serving its preferred opener work",
        "fallback": "serving fallback work: no preferred opener had a "
                    "claimable bundle at the last claim boundary",
        "direct": "direct branch work with no live opener-work ownership",
    }.get(scheduling_role, "unattributed")


def worker_state(worker, generated_at, branch_status):
    """The one worker-state classification, shared by every report and both
    clients.

    Computed in the model and stored on each worker so the browser card and
    the terminal render the same label from the same precedence rather than
    each re-deriving it.  branch_status is the status of the worker's current
    branch, or None when it has none listed.  A worker silent past
    WORKER_STALE_SECONDS reads as stale regardless of its branch: the order
    below is the single source of truth for how these conditions rank.
    """
    if not worker["is_live"]:
        return "dead"
    if generated_at - worker["updated_at"] > WORKER_STALE_SECONDS:
        return "stale"
    if worker["branch_key_hex"] is None:
        return "idle"
    if not worker["on_active_branch"]:
        return "transitioning"
    if branch_status == "finalizing":
        return "finalizing"
    # Holding a branch but naming no candidate: between candidates on a
    # coordination wait (all siblings' claims taken, or awaiting a rival's
    # finalize), not evaluating.
    if not worker["current_candidate"]:
        return "coordinating"
    return "working"


def _branch_ownership(branch_workers, all_workers, normalized_claims, branch_key_hex):
    """Summarize who still owns this branch's unfinished work.

    live_workers are current branch heartbeats. claim_holders_off_branch are
    live workers that still own unfinished claims on this branch while their
    current heartbeat names some other branch.
    """
    unfinished_claim_counts = {}
    for claim in normalized_claims:
        if claim["state"] != "in_flight" or not claim["worker_id"]:
            continue
        worker_id = claim["worker_id"]
        unfinished_claim_counts[worker_id] = (
            unfinished_claim_counts.get(worker_id, 0) + 1
        )
    live_workers = [worker for worker in branch_workers if worker["is_live"]]
    live_workers.sort(key=_worker_sort_key)
    off_branch_holders = []
    worker_by_id = {worker["worker_id"]: worker for worker in all_workers}
    for worker_id, in_flight_claim_count in unfinished_claim_counts.items():
        worker = worker_by_id.get(worker_id)
        if worker is None or not worker["is_live"]:
            continue
        if worker["branch_key_hex"] == branch_key_hex:
            continue
        off_branch_holder = dict(worker)
        off_branch_holder["in_flight_claim_count"] = in_flight_claim_count
        off_branch_holders.append(off_branch_holder)
    off_branch_holders.sort(key=_worker_sort_key)
    return {
        "live_workers": live_workers,
        "claim_holders_off_branch": off_branch_holders,
    }


def _worker_sort_key(worker):
    worker_number = worker["worker_number"]
    if worker_number.isdigit():
        return (0, int(worker_number), worker["worker_id"])
    return (1, worker["worker_id"])


def _empty_data():
    return {
        "disk": {
            "total_bytes": None,
            "used_bytes": None,
            "available_bytes": None,
            "used_fraction": None,
            "queue_wal_bytes": None,
            "fill_rate_bytes_per_second": None,
            "warning_fraction": DISK_WARN_FRACTION,
            "stop_fraction": DISK_STOP_FRACTION,
        },
        "queue_counts": {
            "pending_branch_count": 0,
            "evaluating_user_branch_count": 0,
            "evaluating_cooperative_branch_count": 0,
            "finalizing_branch_count": 0,
            "done_branch_count": 0,
        },
        "cache_summary": {
            "exact_branch_count": 0,
            "recent_exact_branch_count": 0,
            "loss_branch_count": 0,
        },
        "worker_totals": {
            "cache_hit_count": 0,
            "cache_miss_count": 0,
            "solved_evaluation_count": 0,
            "erd_cutoff_evaluation_count": 0,
            "remaining_depth_pruned_evaluation_count": 0,
            # Hint-artifact totals.  Deliberately alongside, not folded into,
            # the cache counts: a hint reorders candidates and is never a
            # cache hit.  All zero on a run with no hint artifact, which is
            # how a display knows not to show a hint section at all.
            "hint_lookup_count": 0,
            "hint_hit_count": 0,
            "hint_accepted_count": 0,
            "hint_rejected_count": 0,
            "hint_inline_placement_count": 0,
            "hint_inline_win_count": 0,
        },
        "branches": [],
        "matched_branch_count": 0,
        "recently_completed_branches": [],
        "workers": [],
    }


def _queue_overview(sources, generated_at, answer_set, report):
    queue = None
    try:
        queue = _open_report_queue(sources)
        report["sources"]["telemetry"]["ok"] = True
        counts = queue.counts_by_status()
        heartbeats = list(queue.heartbeats_with_branch())
        filters = report.get("filters") or {}
        queue_result = queue.report_queue_rows(
            filters=filters,
            limit=filters.get("limit") or DEFAULT_OVERVIEW_BRANCH_LIMIT,
            generated_at=generated_at,
            facet_statuses=OVERVIEW_BRANCH_STATUSES,
        )
        active_branch_keys = [
            bytes(row["branch_key"])
            for row in queue_result["rows"]
            if row["branch_worker_status"] == "active"
        ]
        completed_candidate_indexes = queue.completed_candidate_indexes_by_branch(
            active_branch_keys
        )
        normalized_rows = []
        for row in queue_result["rows"]:
            branch_values = {
                "branch_key": row["branch_key"],
                "status": row["raw_status"],
                "n_words": row["answer_count"],
                "n_candidates": row["candidate_count"],
                "priority": row["priority"],
                "opener": row["opener"],
                "opener_pattern": row["opener_pattern"],
                "best_guess": row["best_guess"],
                "best_erd": row["best_erd"],
                "best_max_depth": row["best_max_remaining_depth"],
                "budget": row["budget"],
                "spine": row["spine"],
                "created_at": row["created_at"],
                "nodes_spent": row["search_node_count"],
                "ceiling": row["ceiling"],
                "is_user_queued": not row["is_cooperative"],
            }
            progress = {
                "completed_candidate_count": row[
                    "completed_candidate_count"
                ],
                "bulk_completed_candidate_count": row[
                    "bulk_completed_candidate_count"
                ],
                "one_level_erd_pruned_candidate_count": row[
                    "one_level_erd_pruned_candidate_count"
                ],
                "two_level_erd_pruned_candidate_count": row[
                    "two_level_erd_pruned_candidate_count"
                ],
            }
            normalized = _normalize_branch(
                branch_values,
                row["branch_status"],
                row["branch_worker_status"],
                progress,
                row["worker_count"],
                answer_set,
            )
            # Active branches carry their done claim indexes so overview
            # displays can draw the candidate sweep. Other statuses have no
            # live claim rows.
            if normalized["branch_worker_status"] == "active":
                normalized["completed_candidate_bitmap"] = encode_candidate_bitmap(
                    completed_candidate_indexes[bytes(row["branch_key"])],
                    normalized.get("candidate_count"),
                )
            normalized_rows.append(normalized)

        workers = [
            _normalize_worker(row, generated_at, answer_set) for row in heartbeats
        ]
        workers.sort(key=_worker_sort_key)
        status_by_key = {
            branch["branch_key_hex"]: branch["branch_status"]
            for branch in normalized_rows
        }
        for worker in workers:
            worker["state"] = worker_state(
                worker, generated_at, status_by_key.get(worker["branch_key_hex"])
            )
        worker_total_keys = tuple(report["data"]["worker_totals"])
        worker_totals = {
            # A worker with no hint artifact reports None rather than 0, so the
            # per-worker fact stays "not measured"; the fleet total is a count
            # and treats those as contributing nothing.
            key: sum(worker[key] or 0 for worker in workers if worker["is_live"])
            for key in worker_total_keys
        }
        epoch_metadata = queue.epoch_metadata()
        filesystem = disk_stats(sources.queue_path)
        report["data"]["disk"] = {
            "total_bytes": filesystem["total_bytes"],
            "used_bytes": filesystem["used_bytes"],
            "available_bytes": filesystem["avail_bytes"],
            "used_fraction": filesystem["used_fraction"],
            "queue_wal_bytes": queue.wal_size_bytes(),
            "fill_rate_bytes_per_second": disk_fill_rate(
                queue.disk_samples(), generated_at
            ),
            "warning_fraction": DISK_WARN_FRACTION,
            "stop_fraction": DISK_STOP_FRACTION,
        }

        phase_counts = queue.overview_phase_counts()
        report["data"]["queue_counts"] = {
            "pending_branch_count": counts.get("pending", 0),
            **phase_counts,
            "done_branch_count": counts.get("done", 0),
        }
        report["data"]["worker_totals"] = worker_totals
        report["data"]["branches"] = normalized_rows
        report["data"]["matched_branch_count"] = queue_result["matched_rows"]
        report["data"]["facet_counts"] = queue_result["facet_counts"]
        # Completions explain a departure from the view, so they are sent to
        # any overview still showing the branches a worker is on.
        worker_statuses = filters.get("branch_worker_statuses") or ()
        if not worker_statuses or "active" in worker_statuses:
            report["data"]["recently_completed_branches"] = [
                _normalize_recent_finalized_branch(row, answer_set)
                for row in queue.recent_finalized_branches(
                    generated_at - OVERVIEW_COMPLETION_DISPLAY_SECONDS
                )
            ]
        report["data"]["workers"] = workers
        report["sources"]["queue"].update({
            "ok": True,
            "epoch": _row_value(epoch_metadata, "epoch"),
            "label": _row_value(epoch_metadata, "label"),
            "git_sha": _row_value(epoch_metadata, "git_sha"),
        })
    except (sqlite3.Error, OSError) as error:
        message = str(error)
        report["sources"]["queue"]["error"] = message
        if queue is None:
            report["sources"]["telemetry"]["error"] = message
    finally:
        if queue is not None:
            queue.close()


#: How long a running count of the cache's results is carried before it is
#: recounted from nothing.  Counting on sees only inserts, so this bounds how
#: long a repair or migration that deletes results can leave a total high.
RESULT_TOTALS_RECOUNT_SECONDS = 120

# The last result totals and exact-result distribution per cache file, and
# when each was counted from nothing.  A server process polls the same cache
# every two seconds, and a full count walks every stored result; counting on
# reads only the new ones.
_result_totals_by_cache_path = {}
_exact_distribution_by_cache_path = {}


def _counted_on(carried_by_cache_path, count, sources, generated_at):
    """count(previous), carried per cache file and recounted on schedule."""
    carried = carried_by_cache_path.get(sources.cache_path)
    previous = None
    if (carried is not None
            and generated_at - carried[1] <= RESULT_TOTALS_RECOUNT_SECONDS):
        previous = carried[0]
    counted = count(previous)
    counted_at = (
        generated_at if counted["counted_from_nothing"] else carried[1])
    carried_by_cache_path[sources.cache_path] = (counted, counted_at)
    return counted


def _erd_result_totals(cache, sources, generated_at):
    """The cache's ERD result totals, counted on from the last ones taken."""
    return _counted_on(
        _result_totals_by_cache_path,
        lambda previous: cache.erd_result_totals(ERD_ALL, previous),
        sources, generated_at)


def _exact_result_distribution(cache, sources, generated_at):
    """The cache's exact results by reuse axes, counted on like the totals."""
    return _counted_on(
        _exact_distribution_by_cache_path,
        lambda previous: cache.exact_result_distribution(ERD_ALL, previous),
        sources, generated_at)


def _cache_overview(sources, generated_at, answer_words, report):
    cache = None
    try:
        cache = _open_report_cache(sources, answer_words)
        report["data"]["cache_summary"] = cache.erd_report_summary(
            ERD_ALL, generated_at - 300,
            _erd_result_totals(cache, sources, generated_at),
        )
        report["sources"]["cache"]["ok"] = True
    except (sqlite3.Error, OSError) as error:
        report["sources"]["cache"]["error"] = str(error)
    finally:
        if cache is not None:
            cache.close()


def _branch_target_payload(branch_target):
    return {
        "kind": branch_target.kind,
        "steps": [
            {"word": step.word, "pattern": step.pattern}
            for step in branch_target.steps
        ],
        "trailing_word": branch_target.trailing_word,
        "branch_reference": branch_target.branch_reference,
        "input_text": branch_target.input_text,
    }


def _filters_payload(filters):
    return {
        "branch_statuses": list(filters.branch_statuses),
        "branch_worker_statuses": list(filters.branch_worker_statuses),
        "minimum_answer_count": filters.minimum_answer_count,
        "maximum_answer_count": filters.maximum_answer_count,
        "budget": filters.budget,
        "priority": filters.priority,
        "sort": filters.sort,
        "limit": filters.limit,
    }


def _report_envelope(
    report_kind, sources, generated_at, data, branch_target=None, request=None
):
    return {
        "schema_version": SCHEMA_VERSION,
        "report_kind": report_kind,
        "generated_at": generated_at,
        "branch_target": _branch_target_payload(branch_target) if branch_target is not None else None,
        "filters": _filters_payload(request.filters) if request else {},
        "tree": request.tree if request else False,
        "sources": {
            "queue": {
                "path": sources.queue_path,
                "ok": False,
                "error": None,
                "epoch": None,
                "label": None,
                "git_sha": None,
            },
            "telemetry": {
                "path": (
                    sources.telemetry_path
                    if sources.telemetry_path is not None
                    else derive_telemetry_path(sources.queue_path)
                ),
                "ok": False,
                "error": None,
            },
            "cache": {"path": sources.cache_path, "ok": False, "error": None},
        },
        "data": data,
    }


def _semantic_report(
    report_kind, sources, branch_target, generated_at, data, request=None
):
    return _report_envelope(
        report_kind, sources, generated_at, data, branch_target, request
    )


def _is_answer(word, answer_set):
    return bool(word and word.lower() in answer_set)


def _decorative_answer_set(sources):
    """Answer set for word_is_answer decoration, empty if unreadable.

    Queue/tree/hotspot reports are fully meaningful without an answer list --
    it only decorates words with '*'. A missing or unreadable answer list
    here must cost the decoration, not the report: it is not a queue or
    cache failure and must never be attributed to either source.
    """
    try:
        return set(load_word_list(sources.answer_list_path))
    except OSError:
        return frozenset()


def _step_payload(step, answer_set):
    return {
        "word": step.word,
        "pattern": step.pattern,
        "word_is_answer": _is_answer(step.word, answer_set),
    }


def _resolved_branch_payload(resolved, answer_set):
    return {
        "branch_reference": branch_reference(resolved.branch_key),
        "branch_key_hex": resolved.branch_key.hex(),
        "spine": [_step_payload(step, answer_set) for step in resolved.steps],
        "guess_depth": len(resolved.steps),
        "answer_count": len(resolved.answer_words),
    }


def _with_best_guess_is_answer(cache_state, answer_set):
    """Add best_guess_is_answer to a row that carries a best_guess field.

    ScoreCache and the queue's hotspot rows have no answer-set knowledge of
    their own, so callers that hold one attach this flag themselves rather
    than teaching those layers about answer sets. Rows with no best_guess
    field (most hotspot populations) are returned unchanged rather than
    gaining an always-False flag that never meant anything for them.
    """
    if not cache_state or "best_guess" not in cache_state:
        return cache_state
    return {
        **cache_state,
        "best_guess_is_answer": _is_answer(cache_state.get("best_guess"), answer_set),
    }


def _open_report_cache(sources, answer_words):
    """Open the score cache for a report: read-only, always.

    A report reads.  What needs computing and persisting is computed upstream
    by the swarm, so the connection refuses every write rather than relying on
    each report to abstain.
    """
    return ScoreCache(
        sources.cache_path, answer_words, checkpoint_on_close=False,
        read_only=True)


def _mark_queue_opener_ok(report):
    report["sources"]["queue"]["ok"] = True
    report["sources"]["telemetry"]["ok"] = True


def _mark_queue_opener_error(report, error):
    message = str(error)
    report["sources"]["queue"]["error"] = message
    report["sources"]["telemetry"]["error"] = message


# Every Wordle word is exactly five ASCII characters, which is the same
# invariant `ScoreCache.encode_subset` slices branch keys on.  It lets the
# ranking carry its words as one string instead of a list of them.
WORD_WIDTH = 5

# Report fields that hold an ERD on the lattice of the branch their row
# describes.  An exact ERD is a mean of integer line lengths, so it is
# numerator/answer_count for an integer count of guesses across the branch.  A
# bound is the ceiling the solver derived, padded by `_CEIL_EPS` above the
# lattice point it stands for, or an incumbent that is itself exact.
EXACT_ERD_FIELDS = ("erd", "best_erd")
ERD_BOUND_FIELDS = ("ceiling", "bound_erd", "available_bound", "wanted_ceiling")


def erd_lattice_numerator(value, answer_count, *, ceiling=False):
    """The exact numerator of `value` over `answer_count`, or None.

    None when the value is not finite, the count is unusable, or the value does
    not sit on the lattice.  An off-lattice value is never snapped.  `ceiling`
    admits the solver's ceiling padding and returns the lattice numerator
    beneath it.

    What None *means* is the caller's to decide, because it differs by the
    quantity asked about.  An exact ERD is a mean of integer line lengths and
    is on its branch's lattice by construction, so None there is a defect.  A
    derived ceiling can legitimately sit between lattice points, so None there
    is ordinary and the decimal stands alone.
    """
    if (value is None or isinstance(answer_count, bool)
            or not isinstance(answer_count, int) or answer_count <= 0):
        return None
    return erd_display_numerator(value, answer_count, ceiling=ceiling)


def attach_erd_fractions(row, answer_count):
    """Set `<field>_numerator` and `<field>_denominator` beside every ERD field
    `row` carries, over `answer_count`, the branch the values describe.

    The fraction is unreduced: the denominator names the branch's population
    and the numerator the guesses spent across it, so 54/18 never becomes 3/1.
    Both are None for a value off the lattice or with no usable count, and the
    decimal then stands alone.
    """
    for field in EXACT_ERD_FIELDS + ERD_BOUND_FIELDS:
        if field not in row:
            continue
        numerator = erd_lattice_numerator(
            row[field], answer_count, ceiling=field in ERD_BOUND_FIELDS)
        row[f"{field}_numerator"] = numerator
        row[f"{field}_denominator"] = None if numerator is None else answer_count
    return row


def _attach_report_erd_fractions(report):
    """Attach ERD fractions to every row in `report` that names its own
    branch's `answer_count`.

    A row carrying `answer_count` describes one branch, and its ERD fields are
    that branch's: a branch's incumbent and ceiling, a worker's current branch,
    a response group, a finalization, a cut-reuse miss.  A payload whose branch
    count lives elsewhere attaches its own fractions where it is built.
    """
    stack = [report]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if "answer_count" in item:
                attach_erd_fractions(item, item["answer_count"])
            stack.extend(
                value for value in item.values()
                if isinstance(value, (dict, list)))
        elif isinstance(item, list):
            stack.extend(
                value for value in item if isinstance(value, (dict, list)))


def _response_group_key(row: dict, group_by: str) -> tuple:
    """Map a response-group row to (sort_key, label) for the given strategy."""
    if group_by == "status":
        status = row["branch_status"]
        return (_STATUS_GROUP_ORDER[status], status)
    if group_by == "answer_count":
        for upper, label in _ANSWER_COUNT_GROUP_BOUNDARIES:
            if row["answer_count"] <= upper:
                return (upper, label)
        return (float("inf"), "100+")
    if group_by == "cache_state":
        cache_state = row["cache_state"]
        return (
            _CACHE_STATE_GROUP_ORDER[cache_state],
            _CACHE_STATE_GROUP_LABEL[cache_state],
        )
    if group_by == "worker_presence":
        has_worker = bool(row["worker_count"])
        return (0 if has_worker else 1, "has worker" if has_worker else "no worker")
    if group_by == "priority":
        priority = row["priority"]
        if priority is None:
            return (float("inf"), "no priority")
        return (-priority, f"priority {priority}")
    return (0, "all")


def _response_group_rollup(rows: list) -> dict:
    """Roll response-group rows up into the same breakdown used for one group
    or the grand total, so the two are always consistent with each other."""
    return {
        "answer_count": sum(row["answer_count"] for row in rows),
        "branch_count": len(rows),
        "trivial_count": sum(row["cache_state"] == "not_applicable" for row in rows),
        "exact_count": sum(row["cache_state"] == "exact" for row in rows),
        "loss_count": sum(row["cache_state"] == "loss" for row in rows),
        "missing_count": sum(row["cache_state"] == "missing" for row in rows),
    }


def _grouped_response_groups(rows: list, group_by: str) -> list:
    """Bucket rows by `group_by`, each with its own rollup, ordered by strategy."""
    grouped: dict[tuple, dict] = {}
    for row in rows:
        key, label = _response_group_key(row, group_by)
        group = grouped.setdefault(key, {"label": label, "rows": []})
        group["rows"].append(row)
    groups = []
    for key in sorted(grouped):
        group = grouped[key]
        groups.append({
            "label": group["label"],
            "rollup": _response_group_rollup(group["rows"]),
            "rows": group["rows"],
        })
    return groups


# Keyed on the vocabulary, holding one entry per branch measured.  The best
# split available on a branch never changes while the word lists do not, and a
# word report is polled every couple of seconds, so measuring it once per branch
# is the difference between a free number and 1.5s of NumPy per poll at the root.
_branch_maximum_group_count_memo = None
_BRANCH_MAXIMUM_MEMO_LIMIT = 256


def _maximum_response_group_count(sources, all_answers, branch_words,
                                  branch_key, cache):
    """The most response groups any candidate splits this branch into.

    The scale the breakdown graph is drawn against: this word's group count
    against the best split available where it is played.  At the root that is
    the vocabulary's widest split; deeper it falls with the branch, and a
    branch of five answers cannot be split more than five ways -- so the same
    measurement answers at every guess_depth, where one global constant would
    make every deep branch look hopeless.

    Returns None when the pattern matrix is not already on disk.  Building one
    walks the whole vocabulary and takes minutes, which is not a cost a report
    request may pay; the graph simply scales to the word's own group count.
    """
    global _branch_maximum_group_count_memo
    if not branch_words:
        return None
    memo_key = (
        sources.answer_list_path, os.path.getmtime(sources.answer_list_path),
        sources.candidate_list_path,
        os.path.getmtime(sources.candidate_list_path),
    )
    if (_branch_maximum_group_count_memo is None
            or _branch_maximum_group_count_memo[0] != memo_key):
        _branch_maximum_group_count_memo = (memo_key, {})
    measured = _branch_maximum_group_count_memo[1]
    if branch_key in measured:
        return measured[branch_key]
    all_candidates = load_word_list(sources.candidate_list_path)
    matrix = PatternMatrix.load_if_built(
        sources.cache_path, all_candidates, all_answers, cache
    )
    if matrix is None:
        return None
    branch_indices = matrix.answer_indices_or_none(branch_words)
    if branch_indices is None:
        return None
    counts = matrix.counts_for_all_candidates(branch_indices)
    maximum = int((counts > 0).sum(axis=1).max())
    if len(measured) >= _BRANCH_MAXIMUM_MEMO_LIMIT:
        measured.clear()
    measured[branch_key] = maximum
    return maximum


def _passes_answer_budget_priority_filters(row, filters, budget):
    """Whether a row at this budget passes every branch filter but status."""
    return (
        (filters.minimum_answer_count is None
         or row["answer_count"] >= filters.minimum_answer_count)
        and (filters.maximum_answer_count is None
             or row["answer_count"] <= filters.maximum_answer_count)
        and (filters.budget is None or filters.budget == budget)
        and (filters.priority is None or row["priority"] == filters.priority)
    )


def _passes_status_filters(row, filters):
    """Whether a row passes both status filters."""
    return (
        (not filters.branch_statuses
         or row["branch_status"] in filters.branch_statuses)
        and (not filters.branch_worker_statuses
             or row["branch_worker_status"] in filters.branch_worker_statuses)
    )


def _status_facet_counts(rows, filters, offered_statuses):
    """Count rows for each status filter's values, each under the other.

    A facet's counts read what checking its box would select, so each is
    taken with every filter applied but its own: a status's count honors the
    worker filter, and a worker status's count honors the status filter.
    """
    status_facet = dict.fromkeys(offered_statuses, 0)
    worker_status_facet = dict.fromkeys(BRANCH_WORKER_STATUSES, 0)
    for row in rows:
        status = row["branch_status"]
        worker_status = row["branch_worker_status"]
        if (status in status_facet and (
                not filters.branch_worker_statuses
                or worker_status in filters.branch_worker_statuses)):
            status_facet[status] += 1
        if (worker_status in worker_status_facet and (
                not filters.branch_statuses
                or status in filters.branch_statuses)):
            worker_status_facet[worker_status] += 1
    return {"branch_status": status_facet,
            "branch_worker_status": worker_status_facet}


def collect_word_report(sources: ReportOpeners, request: ReportRequest) -> dict:
    generated_at = int(time.time())
    all_answers = load_word_list(sources.answer_list_path)
    answer_set = set(all_answers)
    resolved = resolve_branch_target(request.branch_target, all_answers)
    word = resolved.trailing_word
    if word is None:
        raise ValueError("word report requires a branch target ending in a word")
    response_cache = ResponseCache(all_answers, score_cache=None)
    groups = response_cache.group_words(word, list(resolved.answer_words))
    group_rows = []
    branch_keys = []
    for pattern_code, answer_words in sorted(groups.items()):
        if not answer_words:
            continue
        branch_key = ScoreCache.encode_subset(answer_words)
        branch_keys.append(branch_key)
        group_rows.append({
            "pattern": fmt_pattern(pattern_code),
            "answer_count": len(answer_words),
            "branch_reference": branch_reference(branch_key),
            "branch_key_hex": branch_key.hex(),
            "branch_key": branch_key,
            "answer_words": list(answer_words),
        })
    data = {
        "word": word,
        "word_is_answer": word in answer_set,
        "context": _resolved_branch_payload(resolved, answer_set),
        "response_group_counts": {},
        "response_groups": [],
    }
    report = _semantic_report(
        "word", sources, request.branch_target, generated_at, data, request
    )

    pending_rows = {}
    active_rows = {}
    worker_counts = {}
    queue = None
    try:
        queue = _open_report_queue(sources)
        pending_rows = queue.status_by_branch_keys(branch_keys)
        active_rows = queue.active_branches_by_keys(branch_keys)
        worker_counts = queue.worker_counts_by_branch(WORKER_LIVENESS_SECONDS)
        _mark_queue_opener_ok(report)
    except (sqlite3.Error, OSError) as error:
        _mark_queue_opener_error(report, error)
    finally:
        if queue is not None:
            queue.close()

    group_budget = GAME_GUESSES - len(resolved.steps) - 1
    # A queue row is this group's own only at the group's budget.  The same
    # answer set reached by a spine of another length can be open or queued at
    # another budget, and a result solved there need not be reusable here, so
    # neither the row nor the workers on it describe this group.  An open
    # branch with a NULL budget is admitted, as the claim transaction admits
    # it.  A queued row has no budget of its own: it is an opener's response
    # group, one guess below the root.
    for branch_key in [
        branch_key for branch_key, row in active_rows.items()
        if row["budget"] is not None and row["budget"] != group_budget
    ]:
        del active_rows[branch_key]
        worker_counts.pop(branch_key, None)
    if group_budget != GAME_GUESSES - 1:
        pending_rows = {}
    cache_states = {
        branch_key: ScoreCache.report_branch_state_without_rows(
            branch_key, group_budget
        )
        for branch_key in branch_keys
    }
    cache = None
    erd_summary = None
    try:
        cache = _open_report_cache(sources, all_answers)
        cache_states = cache.report_branch_states(
            branch_keys, ERD_ALL, group_budget
        )
        # Reduced here, from the branch states just read at this branch's own
        # budget — the word report can sit at any spine, so `group_budget`
        # follows the spine rather than assuming the root's.
        erd_summary = reduce_candidate_erd(
            [
                {
                    "pattern": row["pattern"],
                    "answer_count": row["answer_count"],
                    "best_erd": cache_states[row["branch_key"]]["best_erd"],
                    "max_remaining_depth":
                        cache_states[row["branch_key"]]["max_remaining_depth"],
                    "cache_state": cache_states[row["branch_key"]]["cache_state"],
                }
                for row in group_rows
            ],
            group_budget,
        )
        # The scale for the breakdown graph, measured where the word is played.
        maximum_response_group_count = _maximum_response_group_count(
            sources, all_answers, list(resolved.answer_words),
            resolved.branch_key, cache,
        )
        if maximum_response_group_count is not None:
            data["maximum_response_group_count"] = maximum_response_group_count
        report["sources"]["cache"]["ok"] = True
    except (sqlite3.Error, OSError) as error:
        report["sources"]["cache"]["error"] = str(error)
    finally:
        if cache is not None:
            cache.close()

    for group_row in group_rows:
        branch_key = group_row.pop("branch_key")
        answer_words = group_row.pop("answer_words")
        pending_row = pending_rows.get(branch_key)
        active_row = active_rows.get(branch_key)
        cache_state = cache_states[branch_key]
        worker_count = worker_counts.get(branch_key, 0)
        branch_status, branch_worker_status = branch_status_and_worker_status(
            _row_value(pending_row, "status"),
            _row_value(active_row, "status"),
            worker_count,
            cache_state["cache_state"],
        )
        group_row.update({
            "branch_status": branch_status,
            "branch_worker_status": branch_worker_status,
            "priority": _row_value(
                active_row, "effective_priority",
                _row_value(pending_row, "priority"),
            ),
            "worker_count": worker_count,
            "cache_state": cache_state["cache_state"],
            "best_guess": cache_state["best_guess"],
            "best_guess_is_answer": bool(
                cache_state["best_guess"]
                and cache_state["best_guess"].lower() in answer_set
            ),
            "best_erd": cache_state["best_erd"],
            "max_remaining_depth": cache_state["max_remaining_depth"],
            "updated_at": cache_state["updated_at"],
        })
        # The swarm's best so far on a group it is still solving: a candidate
        # becomes it only once fully evaluated, so its own response groups
        # are solved, but a better candidate can still replace it.
        live_best_guess = (
            _row_value(active_row, "best_guess")
            if _row_value(active_row, "status") == "open" else None
        )
        group_row.update({
            "live_best_guess": live_best_guess.lower() if live_best_guess else None,
            "live_best_guess_is_answer": _is_answer(live_best_guess, answer_set),
            "live_best_erd": (
                _row_value(active_row, "best_erd") if live_best_guess else None
            ),
        })
        if request.include_answers:
            group_row["answer_words"] = answer_words
        data["response_groups"].append(group_row)

    response_groups = data["response_groups"]
    all_response_groups = list(response_groups)
    filters = request.filters
    response_groups = [
        row for row in response_groups
        if _passes_answer_budget_priority_filters(row, filters, group_budget)
    ]
    data["facet_counts"] = _status_facet_counts(
        response_groups, filters, BRANCH_STATUSES)
    if filters.branch_statuses:
        response_groups = [
            row for row in response_groups
            if row["branch_status"] in filters.branch_statuses
        ]
    if filters.branch_worker_statuses:
        response_groups = [
            row for row in response_groups
            if row["branch_worker_status"] in filters.branch_worker_statuses
        ]
    if filters.sort == "size":
        response_groups.sort(key=lambda row: (-row["answer_count"], row["pattern"]))
    elif filters.sort == "workers":
        response_groups.sort(key=lambda row: (-row["worker_count"], row["pattern"]))
    elif filters.sort == "priority":
        response_groups.sort(key=lambda row: (-(row["priority"] or 0), row["pattern"]))
    matched_response_groups = list(response_groups)
    data["response_group_summary"] = _response_group_rollup(matched_response_groups)
    displayed_response_groups = (
        matched_response_groups[:filters.limit]
        if filters.limit is not None else matched_response_groups
    )
    if filters.group_by and filters.group_by != "none":
        data["response_group_groups"] = _grouped_response_groups(
            displayed_response_groups, filters.group_by
        )
    data["response_group_counts"] = {
        "response_group_count": len(all_response_groups),
        "trivial_response_group_count": sum(
            row["answer_count"] < 2 for row in all_response_groups
        ),
        "queued_response_group_count": sum(
            row["branch_status"] != "unqueued" for row in all_response_groups
        ),
        "active_response_group_count": sum(
            row["branch_worker_status"] == "active"
            for row in all_response_groups
        ),
        "exact_response_group_count": sum(
            row["cache_state"] == "exact" for row in all_response_groups
        ),
        "loss_response_group_count": sum(
            row["cache_state"] == "loss" for row in all_response_groups
        ),
        "missing_response_group_count": sum(
            row["cache_state"] == "missing" for row in all_response_groups
        ),
    }
    data["erd_summary"] = attach_erd_fractions(
        erd_summary if erd_summary is not None
        else reduce_candidate_erd(all_response_groups, group_budget),
        len(resolved.answer_words),
    )
    data["total_rows"] = len(all_response_groups)
    data["matched_rows"] = len(matched_response_groups)
    data["response_groups"] = displayed_response_groups
    # The word's whole decomposition, largest group first, in the shape the
    # leaderboard's graph reads.  Filters and the row limit narrow the rows
    # listed below the graph, never the decomposition the graph draws.
    data["response_group_breakdown"] = [
        {
            "pattern": row["pattern"],
            "answer_count": row["answer_count"],
            "solved": response_group_is_solved(row, group_budget),
            "work_state": breakdown_work_state(row, group_budget),
        }
        for row in sorted(
            all_response_groups,
            key=lambda row: (-row["answer_count"], row["pattern"]),
        )
    ]
    return report


def _branch_worker_presence(heartbeat_rows, generated_at):
    """Live workers on each branch, and the workers that recently left one.

    A heartbeat names only the branch its worker is on now, so a worker that
    goes to help another branch stops counting toward the one it left at its
    next heartbeat.  It is not making progress there, but it usually comes
    back, and dropping the branch at once makes the estimate flicker with
    every departure.  So a live worker still counts toward the branch it left
    for `WORKER_DEPARTURE_GRACE_FRACTION` of the time it held it, up to
    `WORKER_DEPARTURE_GRACE_MAX_SECONDS`.

    Returns a Counter of live workers by branch key, and for each branch the
    departure times of the workers still within their grace.
    """
    live_worker_counts = collections.Counter()
    departed_workers = collections.defaultdict(list)
    for row in heartbeat_rows:
        if not _worker_is_live(row, generated_at):
            continue
        current = _row_value(row, "current_branch_key")
        current = bytes(current) if current is not None else None
        if current is not None:
            live_worker_counts[current] += 1
        previous = _row_value(row, "previous_branch_key")
        started_at = _row_value(row, "previous_branch_started_at")
        left_at = _row_value(row, "previous_branch_left_at")
        if previous is None or started_at is None or left_at is None:
            continue
        previous = bytes(previous)
        if previous == current:
            continue
        grace_seconds = min(
            WORKER_DEPARTURE_GRACE_FRACTION * max(0, left_at - started_at),
            WORKER_DEPARTURE_GRACE_MAX_SECONDS)
        if generated_at - left_at <= grace_seconds:
            departed_workers[previous].append(left_at)
    return live_worker_counts, departed_workers


def _word_progress_estimate(active_branches):
    """When the branches open under a word will finish, at current staffing.

    Each open branch is priced by its own candidate ETA (`_candidate_eta`),
    which charges prune checks and full evaluations separately from that
    branch's recent sample and scales them to the workers on it now.  A rate
    pooled across branches cannot do that: a newly opened small branch
    completes most of its candidates by pruning within moments, so it inflates
    the pooled rate while the remainder sits on large branches evaluating one
    candidate at a time.  Pooling also loses every branch that finalizes during
    the sample, whose completions leave with it while its time stays.

    The open branches are worked concurrently, so they are finished when the
    longest is, and that is the estimate.  It is provisional when any branch it
    rests on has only a rough sample.  It is not a completion time for the
    word: response groups still waiting, and branches not yet published beneath
    the open ones, have no sample to price them by.

    A branch with candidates left but no estimate either has no worker on it
    or has not yet sampled both kinds of work; each kind is counted so the
    report can say what the estimate leaves out, and how long the furthest
    along of the sampling branches has sampled so far.  A branch with every
    candidate done is waiting on its sub-branches or its finalize and adds no
    remaining candidate work of its own.  The four counts partition the open
    branches.  Returns None when no open branch has candidates left.
    """
    estimated = []
    learning_branch_count = learning_remaining = 0
    unworked_branch_count = unworked_remaining = 0
    candidates_done_branch_count = 0
    learning_sample_seconds = None
    for branch in active_branches:
        branch_remaining = max(0, branch["candidate_count"]
                                  - branch["done_candidate_count"])
        if not branch_remaining:
            candidates_done_branch_count += 1
            continue
        eta = branch["eta"]
        if eta is not None and eta["state"] in ("ready", "rough"):
            estimated.append(branch)
        elif branch["worker_count"]:
            learning_branch_count += 1
            learning_remaining += branch_remaining
            if eta is not None:
                learning_sample_seconds = max(
                    learning_sample_seconds or 0,
                    eta["sample_duration_seconds"])
        else:
            unworked_branch_count += 1
            unworked_remaining += branch_remaining
    if not (estimated or learning_branch_count or unworked_branch_count):
        return None
    longest = max(estimated, key=lambda branch: branch["eta"]["estimated_seconds"],
                  default=None)
    # Why the estimate is provisional, so a reader can see what will firm it
    # up: a rough branch's sample is short of the stable length, its worker
    # count changed within the sample window, or the sample's worker counts
    # were not recorded.  The shortest sample is the last to firm up.
    rough = [branch["eta"] for branch in estimated
             if branch["eta"]["state"] == "rough"]
    short_samples = [eta["sample_duration_seconds"] for eta in rough
                     if eta.get("sample_duration_seconds", 0)
                     < BRANCH_ETA_STABLE_SAMPLE_SECONDS]
    return {
        "estimated_seconds": (
            longest["eta"]["estimated_seconds"] if longest else None),
        "provisional": bool(rough),
        "provisional_sample_seconds": min(short_samples, default=None),
        "stable_sample_seconds": BRANCH_ETA_STABLE_SAMPLE_SECONDS,
        "provisional_worker_count_changed": any(
            eta.get("worker_count_changed") for eta in rough),
        "provisional_worker_count_unknown": any(
            not eta.get("worker_count_sample_complete", True) for eta in rough),
        "sample_window_seconds": BRANCH_ETA_WINDOW_SECONDS,
        "estimated_branch_count": len(estimated),
        "estimated_remaining_candidate_count": sum(
            branch["candidate_count"] - branch["done_candidate_count"]
            for branch in estimated),
        "longest_branch": None if longest is None else {
            "spine": longest["spine"],
            "spine_steps": longest.get("spine_steps", []),
            "answer_count": longest["answer_count"],
            "remaining_candidate_count": (
                longest["candidate_count"] - longest["done_candidate_count"]),
            "live_worker_count": longest["live_worker_count"],
            "worker_count": longest["worker_count"],
            "unworked_seconds": longest["unworked_seconds"],
        },
        "open_branch_count": len(active_branches),
        "learning_branch_count": learning_branch_count,
        "learning_remaining_candidate_count": learning_remaining,
        "learning_sample_seconds": learning_sample_seconds,
        "required_sample_seconds": BRANCH_ETA_ROUGH_SAMPLE_SECONDS,
        "unworked_branch_count": unworked_branch_count,
        "unworked_remaining_candidate_count": unworked_remaining,
        "candidates_done_branch_count": candidates_done_branch_count,
    }


# Lifecycle order: a group waits, is worked, and ends solved or proven lost.
BREAKDOWN_WORK_STATES = ("finished", "working", "queued", "unqueued")


def breakdown_work_state(row, group_budget):
    """Where a word report's response group stands in the swarm's work.

    `finished` means no work is left: the group is solved, proven lost, or
    small enough that playing the survivor settles it either way.  The cache
    decides that, as it does for the ERD line.  Otherwise the queue decides: an
    open branch is `working` whether or not a worker is on it this instant,
    because workers move between claims faster than the client polls.  A group
    nobody has queued is `unqueued`, which includes a branch the queue records
    as done whose result the cache does not hold at this budget.
    """
    if (response_group_is_solved(row, group_budget)
            or row["cache_state"] == "loss" or row["answer_count"] < 2):
        return "finished"
    if row["branch_status"] in ("evaluating", "finalizing"):
        return "working"
    if row["branch_status"] == "queued":
        return "queued"
    return "unqueued"


WORD_PROGRESS_GROUP_STATES = ("waiting", "working", "solved", "loss")


def _word_progress_group_state(row, cache_state, group_budget):
    """Where a response group sits in the work, from the cache's view.

    `solved` and `loss` both mean there is no more work to do here -- one
    because the group has a proven line, the other because it is proven
    unsolvable within the remaining budget.  Collapsing them would report a
    dead end as progress, so they stay apart.

    A group of fewer than two answers needs no search: the guess either was the
    answer, or one more guess plays the survivor -- and that guess needs a
    budget to spend, so with none left the survivor is a proven loss.  This
    mirrors `reduce_candidate_erd`, which the ERD line above the table reads.

    Queue state decides only the two remaining cases.  The cache is the
    authority on whether work is finished, because a group can be solved with
    no branch open and no recorded finalization.
    """
    if cache_state is not None:
        if (cache_state["best_erd"] is not None
                and cache_state["max_remaining_depth"] is not None):
            return "solved"
        if cache_state["cache_state"] == "loss":
            return "loss"
    if row["answer_count"] < 2:
        solved_by_guess = row["pattern"] == ALL_GREEN_PATTERN_TEXT
        return "solved" if solved_by_guess or group_budget >= 1 else "loss"
    return "working" if row["started"] else "waiting"


WORD_PROGRESS_GROUP_PROVENANCES = (
    "worked", "inherited", "trivial", "unattributed", "none",
)

# The table shows one word per group, and "solved" is the least informative
# thing to say about a group another opener solved or one that was never
# searched.  State and provenance stay separate facts -- the cache's verdict
# and who reached the branch first -- and this is the single column derived
# from them, so the terminal and the web client cannot disagree about it.
WORD_PROGRESS_DISPLAY_STATES = (
    "waiting", "working", "solved", "inherited", "trivial", "loss",
)


def _word_progress_display_state(state, provenance):
    """The one word the table shows for a response group.

    A proven loss outranks its provenance: a dead end matters more than how it
    was reached, and a one-answer group with no budget left is a loss rather
    than a triviality.  `unattributed` reads as plain `solved` -- it is solved,
    and naming a payer nobody recorded would be an invention.
    """
    if state != "solved":
        return state
    if provenance in ("inherited", "trivial"):
        return provenance
    return "solved"

# What a group cost and what this opener spent on it are different questions
# once another opener has paid for part of the tree, so each gets an ordering
# rather than one standing in for both.  Both names say whose nodes they
# count: "nodes" alone would not distinguish them.
WORD_PROGRESS_SORT_FIELDS = ("tree_nodes", "own_nodes")
WORD_PROGRESS_DEFAULT_SORT = "tree_nodes"
_WORD_PROGRESS_SORT_KEYS = {
    # The tree's cost, whoever paid: what the group was worth solving.
    "tree_nodes": lambda row: (
        -(row["search_node_count"] + row["inherited_search_node_count"]),
        -row["answer_count"], row["pattern"]),
    # This opener's own measured work: what its request cost.  Every inherited
    # group ties at zero here and falls to the answer-count tie-break.
    "own_nodes": lambda row: (
        -row["search_node_count"], -row["answer_count"], row["pattern"]),
}


def _word_progress_group_provenance(row, state, finalizing_spine, opener):
    """Who paid for a response group, which `state` cannot say.

    `state` reads the cache and answers whether a group is finished.  A group
    can be finished because this opener's swarm solved it, or because some
    other opener reached the same branch first and this one read the
    certificate — the cache keys results by the answer set alone, so nothing
    in it records which.  The two are the same fact to a solver and opposite
    facts to anyone asking what an opener cost.

    Selection is by spine, never by timestamp: a repair or a reverification
    rewrites `updated_at`, and comparing it against the request time would
    silently reclassify a group that had not moved.  A branch reached twice
    from the same opener still reads `worked`, because attribution names the
    opener rather than the path.
    """
    if row["started"]:
        return "worked", None
    if row["answer_count"] < 2:
        # One answer left is played, not searched, so there was never work to
        # attribute.  Reporting it as inherited would credit an opener that
        # did nothing.
        return "trivial", None
    if state not in ("solved", "loss"):
        return "none", None
    if finalizing_spine is None:
        # Solved with no finalization on record anywhere: an imported cache,
        # or telemetry aged out.  Naming no payer is the honest answer.
        return "unattributed", None
    payer = finalizing_spine.split()[0]
    if payer.lower() == opener.lower():
        return "worked", None
    return "inherited", payer


def collect_word_progress_report(sources: ReportOpeners,
                                 request: ReportRequest) -> dict:
    """Work totals and a completion estimate for one opener.

    Separate from the word report because the telemetry rollup behind it is a
    seconds-scale scan: the word report stays instant and a client fetches
    this alongside it.
    """
    generated_at = int(time.time())
    all_answers = load_word_list(sources.answer_list_path)
    answer_set = set(all_answers)
    resolved = resolve_branch_target(request.branch_target, all_answers)
    word = resolved.trailing_word
    if word is None:
        raise ValueError(
            "word progress report requires a branch target ending in a word")
    # Spines record words uppercase and patterns as written, so the prefix is
    # built rather than upper-cased whole: upper-casing would corrupt the y in
    # a pattern.
    spine_prefix = " ".join(
        [part for step in resolved.steps
         for part in (step.word.upper(), _normalized_pattern(step.pattern))]
        + [word.upper()]
    )
    group_budget = GAME_GUESSES - len(resolved.steps) - 1
    response_cache = ResponseCache(all_answers, score_cache=None)
    groups = response_cache.group_words(word, list(resolved.answer_words))
    group_answer_words = {fmt_pattern(pattern_code): answer_words
                          for pattern_code, answer_words in groups.items()
                          if answer_words}
    answer_counts = {pattern: len(answer_words)
                     for pattern, answer_words in group_answer_words.items()}
    # No branch context here: a word target's branch_key_hex encodes the whole
    # answer subset, which is tens of kilobytes the panel never reads.  Request
    # detail likewise stays in the opener report; only the earliest request
    # time is carried, in totals.
    data = {
        "word": word,
        "word_is_answer": word in answer_set,
        "spine_prefix": spine_prefix,
        "response_groups": [],
        "totals": {},
        "estimate": None,
        "work_started_at": None,
        "work_latest_at": None,
        "epoch": request.epoch,
    }
    report = _semantic_report(
        "word_progress", sources, request.branch_target, generated_at, data,
        request
    )
    branch_keys_by_pattern = {
        pattern: ScoreCache.encode_subset(answer_words)
        for pattern, answer_words in group_answer_words.items()
    }
    queue = None
    try:
        queue = _open_report_queue(sources)
        active_epoch = queue.epoch
        progress = queue.report_word_progress(
            spine_prefix, request.epoch, now=generated_at)
        heartbeat_rows = queue.heartbeats_with_branch()
        eta_samples = [
            queue.branch_candidate_eta_sample(
                branch["branch_key"], BRANCH_ETA_WINDOW_SECONDS, generated_at)
            for branch in progress["active_branches"]
        ]
        # Work under a deeper spine is still requested under its opener, so the
        # request time is the opener's however deep the target sits.
        requests = queue.opener_work_requests_for_word(
            resolved.steps[0].word if resolved.steps else word)
        finalizing_spines = queue.first_finalizing_spines(
            list(branch_keys_by_pattern.values()))
        # A spine under another opener is the whole inherited set: a group
        # this opener worked names its own spine, and one with no work
        # anywhere names none.  Neither needs the cache to be recognized, so
        # the rollup runs while the queue is still open.
        foreign_spines = sorted({
            spine for spine in finalizing_spines.values()
            if spine.split()[0].lower() != word.lower()
        })
        subtree_rollups = (
            queue.roll_up_spine_subtrees(foreign_spines, request.epoch)
            if request.inherited_cost else {})
        _mark_queue_opener_ok(report)
    except (sqlite3.Error, OSError) as error:
        _mark_queue_opener_error(report, error)
        return report
    finally:
        if queue is not None:
            queue.close()
    cache = None
    cache_states = {}
    try:
        cache = _open_report_cache(sources, all_answers)
        cache_states = cache.report_branch_states(
            list(branch_keys_by_pattern.values()), ERD_ALL, group_budget)
        if (not progress["groups"] and not resolved.steps
                and request.epoch is None):
            for pattern, summary in cache.opener_response_group_summary_map(
                    word, ERD_ALL).items():
                progress["groups"][pattern] = {
                    "branch_count": summary["branch_count"],
                    "open_branch_count": 0,
                    "search_node_count": summary["search_node_count"],
                    "wall_time_millis": summary["worker_time_millis"],
                    "first_created_at": summary["first_created_at"],
                    "last_finalized_at": summary["last_finalized_at"],
                    "telemetry_epochs": [int(epoch) for epoch in
                                         summary["telemetry_epochs"].split(",")
                                         if epoch],
                    "elapsed_time_millis": (
                        (summary["last_finalized_at"] - summary["first_created_at"]) * 1000
                        if summary["first_created_at"] is not None
                        and summary["last_finalized_at"] is not None else None),
                }
        report["sources"]["cache"]["ok"] = True
    except (sqlite3.Error, OSError) as error:
        report["sources"]["cache"]["error"] = str(error)
    finally:
        if cache is not None:
            cache.close()

    worked = progress["groups"]
    rows = []
    for pattern, answer_count in sorted(answer_counts.items()):
        totals = worked.get(pattern)
        # A group is started once any branch has opened on it, finalized or
        # not; the rollup carries open branches for exactly this reason.
        row = {
            "pattern": pattern,
            "answer_count": answer_count,
            "started": totals is not None,
            "branch_count": totals["branch_count"] if totals else 0,
            "open_branch_count": totals["open_branch_count"] if totals else 0,
            "search_node_count": totals["search_node_count"] if totals else 0,
            "wall_time_millis": totals["wall_time_millis"] if totals else 0,
            "elapsed_time_millis": totals["elapsed_time_millis"] if totals else None,
            "first_created_at": totals["first_created_at"] if totals else None,
            "last_finalized_at": (totals["last_finalized_at"]
                                  if totals else None),
            "telemetry_epochs": totals["telemetry_epochs"] if totals else [],
        }
        row["state"] = _word_progress_group_state(
            row, cache_states.get(branch_keys_by_pattern[pattern]),
            group_budget)
        finalizing_spine = finalizing_spines.get(
            branch_keys_by_pattern[pattern])
        row["provenance"], row["paid_by"] = _word_progress_group_provenance(
            row, row["state"], finalizing_spine, word)
        # The spine that finalized the branch, which is where the work
        # actually happened: a branch is solved once and read from cache
        # afterwards, so its finalize row is the only record there is.
        #
        # A spine of one guess is itself the proof that the branch is that
        # opener's response group -- the row was written at that node -- so
        # the pair names the branch and colours the tiles.  A deeper spine
        # means no single guess of that opener isolates this answer set, and
        # the opener stands alone: QAJAQ reaches {sheet, skeet, sweet} only
        # after two more guesses, and its own first response holds nineteen
        # hundred answers.
        payer_steps = (_spine_steps(finalizing_spine)
                       if row["provenance"] == "inherited" else ())
        row["paid_by_spine"] = [_step_payload(step, answer_set)
                                for step in payer_steps]
        row["paid_by_guess_depth"] = len(payer_steps)
        row["paid_by_pattern"] = (
            payer_steps[0].pattern if len(payer_steps) == 1 else None)
        row["paid_by_is_answer"] = (
            row["paid_by"].lower() in answer_set if row["paid_by"] else False)
        row["display_state"] = _word_progress_display_state(
            row["state"], row["provenance"])
        rollup = (subtree_rollups.get(finalizing_spine)
                  if row["provenance"] == "inherited" else None)
        row["inherited_cost_known"] = rollup is not None
        row["inherited_branch_count"] = rollup["branch_count"] if rollup else 0
        row["inherited_search_node_count"] = (
            rollup["search_node_count"] if rollup else 0)
        row["inherited_wall_time_millis"] = rollup["wall_time_millis"] if rollup else 0
        row["inherited_telemetry_epochs"] = (
            rollup["telemetry_epochs"] if rollup else [])
        row["inherited_elapsed_time_millis"] = (
            (rollup["last_finalized_at"] - rollup["first_created_at"]) * 1000
            if rollup and rollup["first_created_at"] is not None
            and rollup["last_finalized_at"] is not None else None)
        # A group is worked or inherited, never both: an inherited group has
        # no work of this opener's to report, so the cost cells are empty
        # rather than occupied.  Filling them with the payer's figures
        # therefore displaces nothing, and `paid_by` says whose they are.
        # Derived here so the terminal and the web client cannot disagree
        # about which number belongs in a cell.
        inherited = row["provenance"] == "inherited"
        row["shown_cost_is_inherited"] = inherited
        row["shown_cost_known"] = (
            row["inherited_cost_known"] if inherited else row["started"])
        row["shown_branch_count"] = (
            row["inherited_branch_count"] if inherited else row["branch_count"])
        row["shown_search_node_count"] = (
            row["inherited_search_node_count"] if inherited
            else row["search_node_count"])
        row["shown_wall_time_millis"] = (
            row["inherited_wall_time_millis"] if inherited else row["wall_time_millis"])
        row["shown_elapsed_time_millis"] = (
            row["inherited_elapsed_time_millis"] if inherited
            else row["elapsed_time_millis"])
        rows.append(row)
    # Default to the tree's cost.  Ranking on this opener's own nodes sinks
    # every inherited group to the bottom on zero, which hides exactly the
    # groups the attribution exists to surface -- but that ranking is the
    # right one for "what did my request cost", so it stays available.  With
    # no rollup requested the two orders coincide.
    rows.sort(key=_WORD_PROGRESS_SORT_KEYS[
        request.filters.sort or WORD_PROGRESS_DEFAULT_SORT])
    # Two totals, deliberately: `node_total` is this opener's own measured
    # work and is what the totals report, while the share is a fraction of
    # what the table shows, so it still sums to one across the visible rows
    # once an inherited group's cost is displayed in them.  Folding the
    # inherited nodes into `node_total` would make the reported total mean
    # neither quantity.  With nothing inherited the two coincide.
    node_total = sum(row["search_node_count"] for row in rows)
    shown_node_total = sum(row["shown_search_node_count"] for row in rows)
    for row in rows:
        row["search_node_share"] = (
            row["shown_search_node_count"] / shown_node_total
            if shown_node_total else 0.0)
    data["response_groups"] = rows
    data["epoch"] = active_epoch
    # Every epoch whose records a total is built from, so an inherited
    # group's figures name the epoch they were recorded in as well.
    data["telemetry_epochs"] = sorted({
        epoch for row in rows
        for epoch in (*row["telemetry_epochs"],
                      *row["inherited_telemetry_epochs"])
    })
    data["selected_telemetry_epoch"] = progress["epoch"]
    data["work_started_at"] = min(
        (row["first_created_at"] for row in rows
         if row["first_created_at"] is not None), default=None)
    data["work_latest_at"] = max(
        (row["last_finalized_at"] for row in rows
         if row["last_finalized_at"] is not None), default=None)
    word_is_complete = (
        progress["open_branch_count"] == 0
        and all(row["state"] in ("solved", "loss") for row in rows)
    )
    data["completed_at"] = data["work_latest_at"] if word_is_complete else None
    if word_is_complete and not resolved.steps:
        data["completed_at"] = max(
            (entry["completed_at"] for entry in requests
             if entry["completed_at"] is not None),
            default=data["completed_at"],
        )
    live_worker_counts, departed_workers = _branch_worker_presence(
        heartbeat_rows, generated_at)
    active_branches = []
    for branch, eta_sample in zip(progress["active_branches"], eta_samples):
        live_worker_count = live_worker_counts[branch["branch_key"]]
        departures = departed_workers.get(branch["branch_key"], [])
        worker_count = live_worker_count + len(departures)
        active_branches.append({
            "spine": branch["spine"],
            "spine_steps": _normalized_branch_spine(branch, answer_set),
            "answer_count": branch["answer_count"],
            "candidate_count": branch["candidate_count"],
            "done_candidate_count": branch["done_candidate_count"],
            "created_at": branch["created_at"],
            "live_worker_count": live_worker_count,
            "departed_worker_count": len(departures),
            "worker_count": worker_count,
            # How long the branch has had no worker, while a departed worker
            # still counts toward it: the time since the last one left.
            "unworked_seconds": (
                generated_at - max(departures)
                if departures and not live_worker_count else None),
            "eta": _candidate_eta(
                {"candidate_count": branch["candidate_count"],
                 "completed_candidate_count": branch["done_candidate_count"]},
                eta_sample, worker_count, generated_at),
        })
    data["estimate"] = _word_progress_estimate(active_branches)
    data["active_branches"] = active_branches
    # A request time later than the work it asked for is not a request time.
    # Rebuilding the queue's opener_work rows stamps every one of them with the
    # rebuild's own clock, discarding whatever the original request time was,
    # while the branches themselves keep their true creation times.  Reporting
    # the stamp would place the request after the work it requested, so it is
    # dropped and the report shows only when work began.
    earliest_request = min((entry["requested_at"] for entry in requests),
                           default=None)
    if (earliest_request is not None
            and progress["work_started_at"] is not None
            and earliest_request > progress["work_started_at"]):
        earliest_request = None
    data["totals"] = {
        "response_group_count": len(rows),
        "started_response_group_count": sum(row["started"] for row in rows),
        "answer_count": sum(row["answer_count"] for row in rows),
        "state_counts": collections.Counter(row["state"] for row in rows),
        "branch_count": sum(row["branch_count"] for row in rows),
        "search_node_count": node_total,
        "wall_time_millis": sum(row["wall_time_millis"] for row in rows),
        "open_branch_count": progress["open_branch_count"],
        "counted_branch_count": progress["counted_branch_count"],
        "requested_at": earliest_request,
        "provenance_counts": collections.Counter(
            row["provenance"] for row in rows),
        "display_state_counts": collections.Counter(
            row["display_state"] for row in rows),
        # Measured work and inherited work are separate sums, never added into
        # `search_node_count`: that figure is what this opener's own request
        # cost, and the reports read it as such.  Their total is the tree's
        # cost, which is a third quantity.
        "inherited_cost_known": request.inherited_cost,
        "inherited_branch_count": sum(
            row["inherited_branch_count"] for row in rows),
        "inherited_search_node_count": sum(
            row["inherited_search_node_count"] for row in rows),
        "inherited_wall_time_millis": sum(
            row["inherited_wall_time_millis"] for row in rows),
    }
    return report


def _spine_steps(spine):
    """The guesses a spine records, as (word, pattern) steps.

    Tokens pair up as word then pattern; a trailing unpaired token records no
    guess and is dropped, so a spine of one token yields no steps at all.
    """
    tokens = (spine or "").split()
    return tuple(
        SpineStep(tokens[index].lower(), _normalized_pattern(tokens[index + 1]))
        for index in range(0, len(tokens) - 1, 2)
    )


def _steps_from_queue_row(row):
    if row.get("spine"):
        return _spine_steps(row["spine"])
    opener = row.get("opener")
    opener_pattern = row.get("opener_pattern")
    if opener and opener_pattern is not None:
        return (SpineStep(opener.lower(), _normalized_pattern(opener_pattern)),)
    return ()


def _decode_branch_key(branch_key):
    return tuple(
        branch_key[index:index + 5].decode()
        for index in range(0, len(branch_key), 5)
    )


def _summarize_claims(normalized_claims):
    """Aggregate per-candidate claims into a bounded provenance summary.

    A branch can hold tens of thousands of claims, so the human reports show
    this summary rather than a row per candidate.  Counts and per-worker
    contributions are the useful signal; the raw list stays available only to
    programmatic consumers via include_claims.
    """
    done_count = evaluated_count = provenance_unknown_count = 0
    one_level_erd_pruned_count = two_level_erd_pruned_count = 0
    in_flight_count = 0
    done_by_worker = {}
    for claim in normalized_claims:
        if claim["state"] != "done":
            in_flight_count += 1
            continue
        done_count += 1
        kind = claim["completion_kind"]
        if kind == "evaluated":
            evaluated_count += 1
        elif kind == "one_level_erd_pruned":
            one_level_erd_pruned_count += 1
        elif kind == "two_level_erd_pruned":
            two_level_erd_pruned_count += 1
        else:
            provenance_unknown_count += 1
        worker_id = claim["worker_id"]
        if worker_id:
            done_by_worker[worker_id] = done_by_worker.get(worker_id, 0) + 1
    worker_contributions = sorted(
        (
            {"worker_id": worker_id, "done_count": count}
            for worker_id, count in done_by_worker.items()
        ),
        key=lambda item: (
            (0, int(_worker_number(item["worker_id"])), item["worker_id"])
            if _worker_number(item["worker_id"]).isdigit()
            else (1, item["worker_id"])
        ),
    )
    return {
        "total_claim_count": len(normalized_claims),
        "done_count": done_count,
        "in_flight_count": in_flight_count,
        "evaluated_count": evaluated_count,
        "one_level_erd_pruned_count": one_level_erd_pruned_count,
        "two_level_erd_pruned_count": two_level_erd_pruned_count,
        "provenance_unknown_count": provenance_unknown_count,
        "worker_contributions": worker_contributions,
    }


def _candidate_eta(queue_payload, eta_sample, live_worker_count, now):
    """Estimate active-branch wall time from recent post-bound worker time."""
    if (queue_payload is None or live_worker_count <= 0
            or eta_sample is None or eta_sample["window_started_at"] is None):
        return None
    sample_started_at = eta_sample["window_started_at"]
    sample_duration_seconds = max(0, now - sample_started_at)
    inspected = eta_sample["inspected_candidate_count"]
    pruned = eta_sample["pruned_candidate_count"]
    evaluated = eta_sample["evaluated_candidate_count"]
    inspection_time_millis = eta_sample["inspection_worker_time_millis"]
    evaluation_time_millis = eta_sample["evaluation_worker_time_millis"]
    inspection_worker_count_known = not eta_sample.get(
        "inspection_unknown_worker_count", 0)
    evaluation_worker_count_known = not eta_sample.get(
        "evaluation_unknown_worker_count", 0)
    worker_count_sample_complete = (
        inspection_worker_count_known and evaluation_worker_count_known)
    observed_work_units = inspected + evaluated
    result = {
        "state": "learning",
        "sample_duration_seconds": sample_duration_seconds,
        "observed_work_units": observed_work_units,
    }
    if sample_duration_seconds < BRANCH_ETA_ROUGH_SAMPLE_SECONDS:
        return result
    remaining = max(0, queue_payload["candidate_count"]
                    - queue_payload["completed_candidate_count"])
    if remaining == 0:
        return None
    if inspected:
        if inspection_time_millis <= 0:
            return result
        surviving_fraction = max(0, inspected - pruned) / inspected
        remaining_inspections = remaining
        expected_full_evaluations = remaining * surviving_fraction
        inspection_worker_seconds = (
            remaining_inspections * inspection_time_millis / inspected / 1000
        )
        if expected_full_evaluations:
            if evaluated == 0 or evaluation_time_millis <= 0:
                return result
            evaluation_worker_seconds = (
                expected_full_evaluations * evaluation_time_millis / evaluated / 1000
            )
        else:
            evaluation_worker_seconds = 0
    else:
        if evaluated == 0 or evaluation_time_millis <= 0:
            return result
        remaining_inspections = 0
        expected_full_evaluations = remaining
        inspection_worker_seconds = 0
        evaluation_worker_seconds = (
            remaining * evaluation_time_millis / evaluated / 1000
        )
    def speedup(worker_count):
        return BRANCH_ETA_SPEEDUP.get(
            max(1, worker_count), BRANCH_ETA_SPEEDUP[max(BRANCH_ETA_SPEEDUP)])

    # Worker time measured with n workers on the branch is n / speedup(n)
    # times the one-worker cost of the same work, so each part of a sample is
    # deflated at the worker count it was measured under, not at the sample's
    # mean count: the speedup curve is not linear between those counts.
    def one_worker_fraction(time_millis_by_worker_count, count_known):
        total_time_millis = sum(time_millis_by_worker_count.values())
        if not count_known or total_time_millis <= 0:
            return speedup(live_worker_count) / live_worker_count
        return sum(
            time_millis * speedup(worker_count) / worker_count
            for worker_count, time_millis in time_millis_by_worker_count.items()
        ) / total_time_millis

    inspection_time_by_worker_count = eta_sample.get(
        "inspection_worker_time_millis_by_worker_count") or {}
    evaluation_time_by_worker_count = eta_sample.get(
        "evaluation_worker_time_millis_by_worker_count") or {}
    estimated_seconds = (
        inspection_worker_seconds * one_worker_fraction(
            inspection_time_by_worker_count, inspection_worker_count_known)
        + evaluation_worker_seconds * one_worker_fraction(
            evaluation_time_by_worker_count, evaluation_worker_count_known)
    ) / speedup(live_worker_count)
    sampled_time_by_worker_count = {}
    for time_by_worker_count in (
            inspection_time_by_worker_count, evaluation_time_by_worker_count):
        for worker_count, time_millis in time_by_worker_count.items():
            sampled_time_by_worker_count[worker_count] = (
                sampled_time_by_worker_count.get(worker_count, 0) + time_millis)
    worker_count_changed = worker_count_sample_complete and any(
        worker_count != live_worker_count
        for worker_count in sampled_time_by_worker_count)
    sampled_time_millis = sum(sampled_time_by_worker_count.values())
    sample_worker_count = (
        sum(worker_count * time_millis
            for worker_count, time_millis in sampled_time_by_worker_count.items())
        / sampled_time_millis
        if worker_count_sample_complete and sampled_time_millis > 0
        else live_worker_count
    )
    result.update({
        "state": (
            "ready" if (sample_duration_seconds >= BRANCH_ETA_STABLE_SAMPLE_SECONDS
                         and worker_count_sample_complete
                         and not worker_count_changed)
            else "rough"
        ),
        "estimated_seconds": estimated_seconds,
        "remaining_inspection_count": remaining_inspections,
        "expected_full_evaluation_count": round(expected_full_evaluations),
        "sample_worker_count": sample_worker_count,
        "current_worker_count": live_worker_count,
        "worker_count_changed": worker_count_changed,
        "worker_count_sample_complete": worker_count_sample_complete,
    })
    return result


def _normalize_claim(row, republish_count):
    claimed_by = _row_value(row, "claimed_by")
    done = bool(row["done"])
    one_level_erd_pruned = claimed_by in (
        "bulk-elimination", "one-level-erd-prune")
    two_level_erd_pruned = claimed_by == "two-level-erd-prune"
    sound_worker = bool(claimed_by and re.fullmatch(r"worker-[0-9]+", claimed_by))
    if done and one_level_erd_pruned:
        completion_kind = "one_level_erd_pruned"
    elif done and two_level_erd_pruned:
        completion_kind = "two_level_erd_pruned"
    elif done and sound_worker:
        completion_kind = "evaluated"
    else:
        completion_kind = None
    return {
        "candidate_index": row["idx"],
        "state": "done" if done else "in_flight",
        "completion_kind": completion_kind,
        "worker_id": claimed_by if sound_worker else None,
        "bundle_id": _row_value(row, "bundle_id"),
        "claimed_at": _row_value(row, "claimed_at"),
        "done_at": _row_value(row, "done_at"),
        "republish_count": republish_count,
        # 1-based rank in the branch's best-first candidate order, recorded
        # only for a claim the packer handed out.
        "best_first_rank": best_first_rank(
            _row_value(row, "best_first_position")),
    }


def _attach_worker_bundle_progress(workers, normalized_claims):
    """Record each worker's position within the bundle it currently holds.

    A bundle's candidates are claimed together, and on the two-level ERD
    prune path they are completed together in one write, so the branch's
    completed-candidate count stands still for a whole bundle while the
    worker walks it.  This position moves at heartbeat cadence instead.

    `reported_position` is 1-based over the bundle's best-first order, which
    is the order the packer hands the candidates out in and therefore the
    order the worker inspects them.  It is None when the worker's latest
    heartbeat names a candidate outside the bundle, which is what a bundle
    boundary looks like: the previous bundle's completion and the next
    bundle's claim both land before the worker heartbeats again.
    """
    members_by_bundle = {}
    for claim in normalized_claims:
        if claim["bundle_id"] is not None:
            members_by_bundle.setdefault(claim["bundle_id"], []).append(claim)
    # A worker's unfinished claims name the bundle it is on now.  Done claims
    # cannot: the two-level prune path clears bundle_id as it completes them.
    current_bundle_by_worker = {}
    for claim in normalized_claims:
        if (claim["state"] != "done" and claim["bundle_id"] is not None
                and claim["worker_id"] is not None):
            current_bundle_by_worker[claim["worker_id"]] = claim["bundle_id"]
    for worker in workers:
        bundle_id = current_bundle_by_worker.get(worker["worker_id"])
        if bundle_id is None:
            worker["bundle_progress"] = None
            continue
        members = sorted(
            members_by_bundle[bundle_id],
            key=lambda claim: (
                claim["best_first_rank"] is None,
                claim["best_first_rank"],
                claim["candidate_index"],
            ),
        )
        candidate_indexes = [claim["candidate_index"] for claim in members]
        candidate_index = worker["candidate_index"]
        worker["bundle_progress"] = {
            "bundle_id": bundle_id,
            "candidate_count": len(members),
            "completed_candidate_count": sum(
                claim["state"] == "done" for claim in members
            ),
            "reported_position": (
                candidate_indexes.index(candidate_index) + 1
                if candidate_index in candidate_indexes else None
            ),
        }


def _attach_worker_work_positions(workers, normalized_claims):
    """Place each worker's marker on a candidate this same report calls unfinished.

    The heartbeat names the candidate a worker was about to inspect and is
    written at most HB_SECONDS ago; the completed set is written the instant
    a candidate finishes.  Rendering the two together draws a worker onto
    ground the same payload reports as done.  Preferring an unfinished claim
    the worker still holds keeps both halves of the picture on one clock: a
    `working` position has `done = 0` in this payload, so it cannot fall
    inside a fully completed cell.

    It is also the more accurate position.  In the evaluation phase a worker
    completes one candidate at a time, so once its heartbeat candidate is
    done, its lowest-ranked unfinished claim is where the work has moved to.
    In the prune phase nothing completes until the bundle commits, so the
    heartbeat candidate is itself still unfinished and is used unchanged.

    A worker between bundles holds no unfinished claim at all.  Its last
    heartbeat is then the only position there is, reported as
    `last_reported` so a renderer can draw it as an area rather than a point
    instead of asserting a precision it does not have.
    """
    unfinished_by_worker = {}
    for claim in normalized_claims:
        if claim["state"] == "done" or claim["worker_id"] is None:
            continue
        unfinished_by_worker.setdefault(claim["worker_id"], []).append(claim)
    for claims in unfinished_by_worker.values():
        claims.sort(key=lambda claim: (
            claim["best_first_rank"] is None,
            claim["best_first_rank"],
            claim["candidate_index"],
        ))
    for worker in workers:
        reported_index = worker["candidate_index"]
        unfinished = unfinished_by_worker.get(worker["worker_id"], ())
        held_indexes = {claim["candidate_index"] for claim in unfinished}
        if reported_index is not None and reported_index in held_indexes:
            position = {"candidate_index": reported_index, "state": "working"}
        elif unfinished:
            position = {
                "candidate_index": unfinished[0]["candidate_index"],
                "state": "working",
            }
        elif reported_index is not None:
            position = {
                "candidate_index": reported_index, "state": "last_reported",
            }
        else:
            position = None
        worker["work_position"] = position


def collect_branch_report(sources: ReportOpeners, request: ReportRequest) -> dict:
    generated_at = int(time.time())
    all_answers = load_word_list(sources.answer_list_path)
    answer_set = set(all_answers)
    queue = None
    pending_row = None
    active_row = None
    heartbeat_rows = []
    all_heartbeat_rows = []
    claim_rows = []
    republish_rows = []
    branch_telemetry = {
        "bundle_summary": None,
        "recent_finalizations": [],
        "finalization_total_count": 0,
        "cut_reuse_misses": [],
    }
    candidate_eta_sample = None
    queue_error = None
    referenced_row = None
    cache = None
    cache_error = None
    try:
        cache = _open_report_cache(sources, all_answers)
    except (sqlite3.Error, OSError) as error:
        cache_error = error
    try:
        queue = _open_report_queue(sources)
        if request.branch_target.kind == "branch_reference":
            referenced_row = resolve_branch_reference(
                queue, request.branch_target.branch_reference, cache
            )
            branch_key = bytes(referenced_row["branch_key"])
            resolved = ResolvedBranch(
                _decode_branch_key(branch_key), branch_key,
                _steps_from_queue_row(referenced_row), None,
            )
        else:
            resolved = resolve_branch_target(request.branch_target, all_answers)
            branch_key = resolved.branch_key
        pending_row = queue.get_pending_branch(branch_key)
        active_row = queue.get_active_branch(branch_key)
        all_heartbeat_rows = queue.heartbeats_with_branch()
        heartbeat_rows = [
            row for row in all_heartbeat_rows
            if row["current_branch_key"] is not None
            and bytes(row["current_branch_key"]) == branch_key
        ]
        claim_rows = list(queue.claims_for_branch(branch_key))
        republish_rows = queue.candidate_republish_for_branch(branch_key)
        cursor_after = cursor_before = None
        if request.filters.finalization_cursor_direction == "after":
            cursor_after = (
                request.filters.finalization_cursor_recorded_at,
                request.filters.finalization_cursor_id,
            )
        elif request.filters.finalization_cursor_direction == "before":
            cursor_before = (
                request.filters.finalization_cursor_recorded_at,
                request.filters.finalization_cursor_id,
            )
        branch_telemetry = queue.report_branch_telemetry(
            branch_key, request.filters.limit or 10,
            after=cursor_after, before=cursor_before,
        )
        branch_telemetry["recent_finalizations"] = [
            {
                **row,
                "spine": [
                    _step_payload(step, answer_set)
                    for step in _spine_steps(row["spine"])
                ],
                "best_guess_is_answer": _is_answer(row["best_guess"], answer_set),
            }
            for row in branch_telemetry["recent_finalizations"]
        ]
        candidate_eta_sample = queue.branch_candidate_eta_sample(
            branch_key, BRANCH_ETA_WINDOW_SECONDS, generated_at)
    except (sqlite3.Error, OSError) as error:
        queue_error = error
        if request.branch_target.kind == "branch_reference":
            if cache is None:
                raise
            referenced_row = resolve_branch_reference(
                None, request.branch_target.branch_reference, cache
            )
            branch_key = bytes(referenced_row["branch_key"])
            resolved = ResolvedBranch(
                _decode_branch_key(branch_key), branch_key, (), None,
            )
        else:
            resolved = resolve_branch_target(request.branch_target, all_answers)
            branch_key = resolved.branch_key
    finally:
        if queue is not None:
            queue.close()

    budget = _row_value(active_row, "budget", GAME_GUESSES - len(resolved.steps))
    branch_payload = _resolved_branch_payload(resolved, answer_set)
    branch_payload["budget"] = budget
    if request.include_answers:
        branch_payload["answer_words"] = list(resolved.answer_words)
    workers = [
        _normalize_worker(row, generated_at, answer_set) for row in heartbeat_rows
    ]
    workers.sort(key=_worker_sort_key)
    live_worker_count = sum(worker["is_live"] for worker in workers)
    initial_cache_state = _with_best_guess_is_answer(
        ScoreCache.report_branch_state_without_rows(branch_key, budget), answer_set
    )
    branch_status, branch_worker_status = branch_status_and_worker_status(
        _row_value(pending_row, "status"),
        _row_value(active_row, "status"),
        live_worker_count,
        initial_cache_state["cache_state"],
    )
    branch_payload.update({
        "branch_status": branch_status,
        "branch_worker_status": branch_worker_status,
    })
    for worker in workers:
        worker["state"] = worker_state(worker, generated_at, branch_status)
    progress = {
        "completed_candidate_count": sum(bool(row["done"]) for row in claim_rows),
        "bulk_completed_candidate_count": _row_value(
            active_row, "bulk_done_candidates", 0
        ),
        "one_level_erd_pruned_candidate_count": _row_value(
            active_row, "one_level_erd_pruned_candidates", 0
        ),
        "two_level_erd_pruned_candidate_count": _row_value(
            active_row, "two_level_erd_pruned_candidates", 0
        ),
    }
    queue_payload = None
    if active_row is not None or pending_row is not None:
        queue_payload = {
            "branch_status": branch_status,
            "branch_worker_status": branch_worker_status,
            "pending_status": _row_value(pending_row, "status"),
            "active_status": _row_value(active_row, "status"),
            "priority": _row_value(
                active_row, "effective_priority",
                _row_value(pending_row, "priority"),
            ),
            "candidate_count": _row_value(active_row, "n_candidates"),
            "completed_candidate_count": progress["completed_candidate_count"],
            "bulk_completed_candidate_count": progress["bulk_completed_candidate_count"],
            "one_level_erd_pruned_candidate_count": progress[
                "one_level_erd_pruned_candidate_count"
            ],
            "two_level_erd_pruned_candidate_count": progress[
                "two_level_erd_pruned_candidate_count"
            ],
            "best_guess": _row_value(active_row, "best_guess"),
            "best_guess_is_answer": bool(
                _row_value(active_row, "best_guess")
                and str(_row_value(active_row, "best_guess")).lower() in answer_set
            ),
            "best_erd": _row_value(active_row, "best_erd"),
            "best_max_remaining_depth": _row_value(active_row, "best_max_depth"),
            "ceiling": _row_value(active_row, "ceiling"),
            "budget": _row_value(active_row, "budget"),
            "search_node_count": _row_value(active_row, "nodes_spent", 0),
            "pack_cursor": _row_value(active_row, "pack_cursor"),
            "tainted": bool(_row_value(active_row, "tainted", False)),
            "created_at": _row_value(active_row, "created_at"),
            "finalized_at": _row_value(active_row, "finalized_at"),
            "completed_at": _row_value(pending_row, "completed_at"),
        }
    candidate_eta = _candidate_eta(
        queue_payload, candidate_eta_sample, live_worker_count, generated_at)
    republish_by_index = {row["idx"]: row["count"] for row in republish_rows}
    normalized_claims = [
        _normalize_claim(row, republish_by_index.get(row["idx"], 0))
        for row in claim_rows
    ]
    _attach_worker_bundle_progress(workers, normalized_claims)
    _attach_worker_work_positions(workers, normalized_claims)
    all_workers = [
        _normalize_worker(row, generated_at, answer_set)
        for row in all_heartbeat_rows
    ]
    ownership = _branch_ownership(
        workers, all_workers, normalized_claims, branch_key.hex()
    )
    provenance_unknown = any(
        claim["state"] == "done" and claim["completion_kind"] is None
        for claim in normalized_claims
    )
    data = {
        "branch": branch_payload,
        "queue": queue_payload,
        "cache": initial_cache_state,
        "workers": workers,
        "republished_candidates": [
            {"candidate_index": row["idx"], "republish_count": row["count"]}
            for row in republish_rows
        ],
        "completed_candidate_bitmap": encode_candidate_bitmap(
            (row["idx"] for row in claim_rows if row["done"]),
            (queue_payload or {}).get("candidate_count"),
        ),
        "claims": normalized_claims if request.include_claims else None,
        "claim_summary": _summarize_claims(normalized_claims),
        "candidate_eta": candidate_eta,
        "branch_ownership": ownership,
        "provenance_unknown": provenance_unknown,
        **branch_telemetry,
    }
    report = _semantic_report(
        "branch", sources, request.branch_target, generated_at, data, request
    )
    if queue_error is None:
        _mark_queue_opener_ok(report)
    else:
        _mark_queue_opener_error(report, queue_error)

    try:
        if cache is None:
            raise cache_error
        data["cache"] = _with_best_guess_is_answer(
            cache.report_branch_state(branch_key, ERD_ALL, budget), answer_set
        )
        branch_status, branch_worker_status = branch_status_and_worker_status(
            _row_value(pending_row, "status"),
            _row_value(active_row, "status"),
            live_worker_count,
            data["cache"]["cache_state"],
        )
        data["branch"].update({
            "branch_status": branch_status,
            "branch_worker_status": branch_worker_status,
        })
        if data["queue"] is not None:
            data["queue"].update({
                "branch_status": branch_status,
                "branch_worker_status": branch_worker_status,
            })
        report["sources"]["cache"]["ok"] = True
    except (sqlite3.Error, OSError) as error:
        report["sources"]["cache"]["error"] = str(error)
    finally:
        if cache is not None:
            cache.close()
    # The incumbent, ceiling and cached result are the branch's own, and the
    # branch payload is the one that names its answer count.
    for payload in (data["queue"], data["cache"]):
        if payload is not None:
            attach_erd_fractions(payload, branch_payload["answer_count"])
    return report


def _branch_target_queue_scope(branch_target, queue=None):
    if branch_target.kind == "root":
        return {}, ""
    if branch_target.kind == "branch_reference":
        if queue is None:
            return {}, ""
        row = resolve_branch_reference(queue, branch_target.branch_reference)
        prefix = row.get("spine") or ""
        scope = {"branch_key": bytes(row["branch_key"])}
        if prefix:
            scope["spine_prefix"] = prefix
        return scope, prefix
    tokens = []
    for step in branch_target.steps:
        tokens.extend((step.word.upper(), step.pattern))
    if branch_target.kind == "word":
        tokens.append(branch_target.trailing_word.upper())
    prefix = " ".join(tokens)
    scope = {"spine_prefix": prefix}
    if branch_target.kind == "word" and not branch_target.steps:
        scope["opener"] = branch_target.trailing_word
    return scope, prefix


def _row_matches_branch_target(row, branch_target, prefix):
    if branch_target.kind == "root":
        return True
    spine = row.get("spine") or ""
    if branch_target.kind == "word":
        if spine:
            return spine.startswith(prefix + " ")
        return (
            len(branch_target.steps) == 0
            and (row.get("opener") or "").lower() == branch_target.trailing_word
        )
    if prefix and spine:
        return spine == prefix or spine.startswith(prefix + " ")
    if branch_target.kind == "branch_reference":
        return branch_reference(bytes(row["branch_key"])).startswith(
            branch_target.branch_reference
        )
    return False


#: The worker-status bucket for branches that have no worker dimension at all.
#: `branch_worker_status` is NULL for a branch that is done or unqueued, and a
#: None key cannot be ordered against the string keys beside it -- which makes
#: the whole report unserializable under `sort_keys`, not merely oddly named.
#: The spelling matches `cache_state`'s "not_applicable" for the same idea.
NO_WORKER_STATUS_BUCKET = "not_applicable"


#: Rows the queue report returns when the caller names no limit.  Every other
#: row-bearing report already defaults one; without it the queue returns every
#: branch it has ever registered -- 54,201 rows and a 68 MB payload on the
#: production queue, which the browser spends minutes fetching and rendering
#: before showing anything.  `matched_rows` still reports the full count, so
#: the view says how much it is not showing, and the row-limit control raises
#: it.
DEFAULT_QUEUE_ROW_LIMIT = 100
# The Overview's branches are the ones in flight, a few dozen at most, but its
# filters can ask for every branch the queue holds -- 607,750 at full depth,
# 805 MB of JSON -- so a request that names no limit still gets a page.
DEFAULT_OVERVIEW_BRANCH_LIMIT = 200


def _bucketed_collection_summary(summary):
    """Rebucket a queue summary's NULL worker status under a JSON-safe key.

    The queue counts by `branch_worker_status` in SQL, where a branch with no
    worker dimension at all counts under NULL.  A None key cannot be ordered
    against the string keys beside it, so the server's `sort_keys` encoding
    fails on the whole report rather than merely labelling one bucket oddly --
    and a queue holding any finished branch has such a branch.
    """
    by_worker_status = {}
    for worker_status, count in summary["branch_count_by_worker_status"].items():
        if worker_status is None:
            worker_status = NO_WORKER_STATUS_BUCKET
        by_worker_status[worker_status] = (
            by_worker_status.get(worker_status, 0) + count
        )
    return {
        "branch_count": summary["branch_count"],
        "branch_count_by_status": dict(summary["branch_count_by_status"]),
        "branch_count_by_worker_status": by_worker_status,
    }


def _scoped_queue_result(queue, request, apply_filters=True, limit=None,
                         branch_keys=None):
    """Return the queue's own result for this request's scope, and the prefix.

    The result carries a summary and a `matched_rows` count computed by SQL
    aggregates over every matched branch, so a caller that wants totals does
    not have to materialize the rows to count them.  `limit` therefore bounds
    only what is returned, never what is counted -- which is what lets a
    row-bearing report ask for a page without the server building the rest.
    `branch_keys`, when given, further restricts the match to those branches.
    """
    filters = request.filters if apply_filters else ReportFilters()
    unbounded_filters = replace(filters, limit=None)
    scope, prefix = _branch_target_queue_scope(request.branch_target, queue)
    query_filters = _filters_payload(unbounded_filters)
    query_filters.update(scope)
    if request.tree_parent:
        query_filters["spine_prefix"] = request.tree_parent
    if branch_keys is not None:
        query_filters["branch_keys"] = list(branch_keys)
    result = queue.report_queue_rows(query_filters, limit=limit)
    return result, prefix


def _scoped_queue_rows(queue, request, apply_filters=True):
    """Return every matched queue row, for a caller that needs the rows
    themselves -- a tree's topology -- rather than a page of them."""
    result, prefix = _scoped_queue_result(queue, request, apply_filters)
    return result["rows"], prefix


def collect_queue_report(sources: ReportOpeners, request: ReportRequest) -> dict:
    generated_at = int(time.time())
    answer_set = _decorative_answer_set(sources)
    data = {"summary": {}, "matched_rows": 0, "rows": []}
    report = _semantic_report(
        "queue", sources, request.branch_target, generated_at, data, request
    )
    queue = None
    try:
        queue = _open_report_queue(sources)
        limit = request.filters.limit or DEFAULT_QUEUE_ROW_LIMIT
        result, _prefix = _scoped_queue_result(queue, request, limit=limit)
        data["summary"] = _bucketed_collection_summary(result["summary"])
        data["facet_counts"] = result["facet_counts"]
        data["matched_rows"] = result["matched_rows"]
        data["rows"] = result["rows"]
        for row in data["rows"]:
            row["branch_reference"] = branch_reference(bytes(row.pop("branch_key")))
            row["spine"] = _normalized_branch_spine(row, answer_set)
            row["best_guess_is_answer"] = _is_answer(row.get("best_guess"), answer_set)
        _mark_queue_opener_ok(report)
    except (sqlite3.Error, OSError) as error:
        _mark_queue_opener_error(report, error)
    finally:
        if queue is not None:
            queue.close()
    return report


def _tree_node_id(steps):
    return "/".join(f"{step.word}:{step.pattern}" for step in steps)


def _spineless_tree_node_id(guess_depth, branch_key_hex):
    return f"unknown:{guess_depth}:{branch_key_hex}"


def _tree_group_sort_key(group_key):
    """Order a group key the way _tree_layout orders the groups themselves."""
    spineless = TREE_CURSOR_PATTERN.fullmatch(group_key)
    if spineless and spineless.group(1):
        return (0, spineless.group(1))
    return (1, group_key)


def _tree_node(node_id, parent_node_id, step, guess_depth, spine):
    return {
        "node_id": node_id,
        "parent_node_id": parent_node_id,
        "step": step,
        "branch_key_hex": None,
        "branch_reference": None,
        "branch_status": None,
        "branch_worker_status": None,
        "answer_count": None,
        "guess_depth": guess_depth,
        "worker_count": 0,
        "subtree_worker_count": 0,
        "child_count": 0,
        "priority": None,
        "completed_candidate_count": None,
        "candidate_count": None,
        "is_context": False,
        "spine": spine,
    }


def _tree_node_row(node, row):
    """Give a node the queue row of the branch it is."""
    node.update({
        "branch_key_hex": row["branch_key_hex"],
        "branch_reference": branch_reference(bytes(row["branch_key"])),
        "branch_status": row["branch_status"],
        "branch_worker_status": row["branch_worker_status"],
        "answer_count": row["answer_count"],
        "worker_count": row["worker_count"],
        "priority": row["priority"],
        "completed_candidate_count": row["completed_candidate_count"],
        "candidate_count": row["candidate_count"],
        "is_context": bool(row.get("is_context")),
    })


def _pathless_tree_nodes(rows):
    """The nodes of rows with no spine and no opener, keyed by id.

    Such a row has no word to place it by, so it stands under the root on a
    chain of synthetic nodes as long as its budget says its spine is.
    """
    nodes = {}
    for row in rows:
        guess_depth = (
            GAME_GUESSES - row["budget"] if row.get("budget") is not None else 1
        )
        parent_id = None
        for guess_depth_value in range(1, max(guess_depth, 1) + 1):
            node_id = _spineless_tree_node_id(
                guess_depth_value, row["branch_key_hex"])
            nodes.setdefault(node_id, _tree_node(
                node_id, parent_id, None, guess_depth_value, None))
            parent_id = node_id
        _tree_node_row(nodes[parent_id], row)
    child_counts = collections.Counter(
        node["parent_node_id"] for node in nodes.values()
        if node["parent_node_id"] is not None)
    for node in nodes.values():
        node["child_count"] = child_counts[node["node_id"]]
        node["has_children"] = node["child_count"] > 0
    for node in nodes.values():
        current_node = node
        while current_node is not None:
            current_node["subtree_worker_count"] += node["worker_count"]
            current_node = nodes.get(current_node["parent_node_id"])
    return nodes


def _tree_layout(queue, filters, request, prefix, answer_set):
    """One page of a tree node's children, grouped by their guess word.

    Only the page is built: the queue gives the distinct words below the
    node, which are bounded by the vocabulary, and then reduces the
    branches under the page's words to a row per child.
    """
    # A word alone is no whole step: its page is the root's, narrowed to the
    # word by the filters, so the word heads its own response patterns.
    parent_spine = request.tree_parent or prefix
    parent_steps = _spine_steps(parent_spine) if parent_spine else ()
    parent_id = _tree_node_id(parent_steps) if parent_steps else None
    parent_path = " ".join(
        f"{step.word} {step.pattern}" for step in parent_steps)
    has_rows, words, pathless_rows = queue.report_tree_child_words(
        filters, parent_path)
    if not has_rows:
        return {
            "root": _branch_target_payload(request.branch_target),
            "topology_source": "queue",
            "tree_available": False,
            "unavailable_reason": "no extant queue topology",
            "nodes": [],
        }
    pathless_nodes = _pathless_tree_nodes(pathless_rows)
    # A node with no word sorts ahead of every worded one, and each is a
    # group of its own.
    group_keys = [node["node_id"] for node in sorted(
        (node for node in pathless_nodes.values()
         if node["parent_node_id"] is None),
        key=lambda node: node["branch_key_hex"] or "")]
    group_keys.extend(words)
    total_group_count = len(group_keys)
    if request.tree_cursor is not None:
        cursor_sort_key = _tree_group_sort_key(request.tree_cursor)
        group_keys = [
            key for key in group_keys
            if _tree_group_sort_key(key) > cursor_sort_key
        ]
    page_size = request.filters.limit or DEFAULT_TREE_PAGE_SIZE
    page_keys = group_keys[:page_size]
    next_cursor = page_keys[-1] if len(group_keys) > page_size else None
    children = queue.report_tree_child_nodes(
        filters, parent_path,
        [key for key in page_keys if key not in pathless_nodes])
    nodes_by_word = collections.defaultdict(list)
    for child_path, child in children.items():
        steps = _spine_steps(child_path)
        node = _tree_node(
            _tree_node_id(steps), parent_id,
            _step_payload(steps[-1], answer_set), len(steps),
            " ".join(value for step in steps
                     for value in (step.word.upper(), step.pattern)))
        if child["row"] is not None:
            _tree_node_row(node, child["row"])
        node["subtree_worker_count"] = child["subtree_worker_count"]
        node["child_count"] = child["child_count"]
        node["has_children"] = child["child_count"] > 0
        nodes_by_word[steps[-1].word].append(node)
    page_nodes = []
    for key in page_keys:
        if key in pathless_nodes:
            page_nodes.append(pathless_nodes[key])
        else:
            page_nodes.extend(sorted(
                nodes_by_word[key],
                key=lambda node: (node["step"]["pattern"],
                                  node["branch_key_hex"] or "")))
    return {
        "root": _branch_target_payload(request.branch_target),
        "topology_source": "queue",
        "tree_available": True,
        "unavailable_reason": None,
        "nodes": page_nodes,
        "paging": {
            "parent_spine": parent_spine,
            "cursor": request.tree_cursor,
            "page_size": page_size,
            "returned_group_count": len(page_keys),
            "total_group_count": total_group_count,
            "next_cursor": next_cursor,
        },
    }


def _tree_filters(queue, request):
    """The queue filters a tree request selects its rows by, and its prefix."""
    scope, prefix = _branch_target_queue_scope(request.branch_target, queue)
    filters = _filters_payload(replace(request.filters, limit=None))
    filters.update(scope)
    if request.tree_parent:
        filters["spine_prefix"] = request.tree_parent
    # The Workers tree is the tree of the branches its workers are on.
    if request.worker_id is not None or request.report_kind == "workers":
        filters["branch_keys"] = [
            bytes(row["current_branch_key"])
            for row in queue.heartbeats_with_branch()
            if row["current_branch_key"] is not None
            and (
                request.worker_id is None
                or row["worker_id"] == request.worker_id
                or _worker_number(row["worker_id"]) == request.worker_id
            )
        ]
    return filters, prefix


def collect_tree_report(sources: ReportOpeners, request: ReportRequest) -> dict:
    generated_at = int(time.time())
    answer_set = _decorative_answer_set(sources)
    inferred_kind = request.report_kind
    if inferred_kind == "auto":
        inferred_kind = "queue" if request.branch_target.kind == "root" else request.branch_target.kind
        if inferred_kind == "branch_reference":
            inferred_kind = "branch"
    data = {
        "root": _branch_target_payload(request.branch_target),
        "topology_source": "queue",
        "tree_available": False,
        "unavailable_reason": "no extant queue topology",
        "nodes": [],
    }
    report = _semantic_report(
        inferred_kind, sources, request.branch_target, generated_at, data, request
    )
    queue = None
    try:
        queue = _open_report_queue(sources)
        # The words are read before the branches beneath them, so the two
        # reads must see one queue.
        queue.begin_read_snapshot()
        filters, prefix = _tree_filters(queue, request)
        data.update(_tree_layout(queue, filters, request, prefix, answer_set))
        data["facet_counts"] = queue.report_queue_facet_counts(
            filters, generated_at)
        _mark_queue_opener_ok(report)
    except (sqlite3.Error, OSError) as error:
        _mark_queue_opener_error(report, error)
    finally:
        if queue is not None:
            queue.close()
    return report


def collect_workers_report(sources: ReportOpeners, request: ReportRequest) -> dict:
    generated_at = int(time.time())
    all_answers = load_word_list(sources.answer_list_path)
    answer_set = set(all_answers)
    data = {"summary": {}, "matched_rows": 0, "rows": []}
    report = _semantic_report(
        "workers", sources, request.branch_target, generated_at, data, request
    )
    queue = None
    try:
        queue = _open_report_queue(sources)
        filters = request.filters
        filters_have_branch_scope = any((
            filters.branch_statuses,
            filters.branch_worker_statuses,
            filters.minimum_answer_count is not None,
            filters.maximum_answer_count is not None,
            filters.budget is not None,
            filters.priority is not None,
        ))
        workers = [
            _normalize_worker(row, generated_at, answer_set)
            for row in queue.heartbeats_with_branch()
        ]
        if request.worker_id is not None:
            workers = [
                worker for worker in workers
                if worker["worker_id"] == request.worker_id
                or worker["worker_number"] == request.worker_id
            ]
        # Only the workers' own branches are read, with both status filters
        # lifted: one row per branch says whether its workers are listed and
        # what each status checkbox would list, counted in workers.
        worker_branch_keys = sorted({
            bytes.fromhex(worker["branch_key_hex"]) for worker in workers
            if worker["branch_key_hex"] is not None
        })
        lifted_request = replace(request, filters=replace(
            filters, branch_statuses=(), branch_worker_statuses=()))
        branch_result, _prefix = _scoped_queue_result(
            queue, lifted_request, branch_keys=worker_branch_keys)
        branch_by_key = {
            row["branch_key_hex"]: row for row in branch_result["rows"]
        }
        worker_branches = [
            branch_by_key[worker["branch_key_hex"]] for worker in workers
            if worker["branch_key_hex"] in branch_by_key
        ]
        data["facet_counts"] = _status_facet_counts(
            worker_branches, filters, QUEUE_REPORT_BRANCH_STATUSES)
        if request.branch_target.kind != "root" or filters_have_branch_scope:
            workers = [
                worker for worker in workers
                if worker["branch_key_hex"] in branch_by_key
                and _passes_status_filters(
                    branch_by_key[worker["branch_key_hex"]], filters)
            ]
        status_by_key = {
            key: row["branch_status"] for key, row in branch_by_key.items()
        }
        by_state = {
            "working": 0,
            "coordinating": 0,
            "idle": 0,
            "transitioning": 0,
            "finalizing": 0,
            "stale": 0,
            "dead": 0,
        }
        for worker in workers:
            state = worker_state(
                worker, generated_at, status_by_key.get(worker["branch_key_hex"])
            )
            worker["state"] = state
            by_state[state] += 1
        workers.sort(key=_worker_sort_key)
        data["summary"] = {
            "worker_count": len(workers),
            "worker_count_by_state": by_state,
        }
        data["matched_rows"] = len(workers)
        limit = request.filters.limit
        data["rows"] = workers[:limit] if limit is not None else workers
        _mark_queue_opener_ok(report)
    except (sqlite3.Error, OSError) as error:
        _mark_queue_opener_error(report, error)
    finally:
        if queue is not None:
            queue.close()
    return report


def leaderboard_rows(data):
    """The ranking's columns read back as one dict per row, in rank order.

    The columnar payload is what crosses the wire; every consumer that wants
    rows goes through here so the encoding is stated once.  `erd` is
    reconstructed exactly from the numerator where there is one, and falls back
    to the decimal the producer carried for a value off the branch's lattice.

    Rank stays implicit in the order.  `first_rank` says what the order starts
    at, so a window cut out of the middle of the ranking -- the neighbours of
    one opener -- carries its real ranks through the same encoding as the
    ranking itself.  A payload without it is the ranking read from its top, so
    it starts at 1.
    """
    columns = data.get("columns")
    if columns is None:
        return list(data.get("rows") or [])
    width = columns.get("word_width", WORD_WIDTH)
    words = columns.get("words", "")
    numerators = columns.get("erd_numerator") or []
    denominator = columns.get("erd_denominator") or data.get("answer_count")
    depths = columns.get("max_remaining_depth") or []
    first_rank = columns.get("first_rank", 1)
    answer_bits = base64.b64decode(columns.get("word_is_answer_bitmap") or "")
    rows = []
    for index in range(len(words) // width):
        numerator = numerators[index] if index < len(numerators) else None
        erd = None if numerator is None else numerator / denominator
        rows.append({
            "word": words[index * width:(index + 1) * width],
            "rank": first_rank + index,
            "erd": erd,
            "erd_numerator": numerator,
            "erd_denominator": denominator,
            "max_remaining_depth": depths[index] if index < len(depths) else None,
            "word_is_answer": bool(
                index // 8 < len(answer_bits)
                and answer_bits[index // 8] & (1 << (index % 8))),
        })
    return rows


# How many openers either side of the looked-up one the standing carries.  The
# point of the window is context for one position, so it is sized to be read at
# a glance rather than scrolled; the ranking itself is the affordance for more.
LEADERBOARD_NEIGHBOUR_COUNT = 5


def _leaderboard_columns(ranked, answer_count, answer_set, first_rank=1):
    """The ranking as parallel arrays rather than one object per row.

    At the full candidate vocabulary a row-shaped ranking is mostly spelling:
    measured on the production report, JSON keys are 63% of a row once its
    response groups are gone, and `answer_count` is the same number in every
    one of them.  Columns drop the keys, hoist what is constant, and leave rank
    implicit in the order -- 0.29 MB against 1.75 MB at 14,855 openers, and
    56.16 MB against what the rows used to carry.

    `words` is a single string of fixed-width entries, so `words[5*i:5*i+5]` is
    row i.  `word_is_answer` is a base64 bitset, one bit per row in rank order,
    the same shape the sweep strip uses.

    `erd_numerator` carries the ERD exactly, and there is no decimal beside it.
    An opener's ERD is the mean line length over the answer list -- total
    guesses divided by the answer count -- so the numerator is a count of
    guesses and the value is on the lattice by construction, not by luck.  The
    integer is also five characters against the float's seventeen, so the exact
    form is the smaller one.

    A value that does not land on the lattice is therefore not a display case
    to fall back from; it means the reduction produced something an ERD cannot
    be, and every other value in the ranking is suspect with it.  This raises
    rather than quietly showing a decimal.

    `first_rank` is the rank of the first row, so the same encoding carries a
    window cut out of the middle of the ranking as well as the ranking from
    its top.
    """
    words = []
    erd_numerators = []
    max_remaining_depths = []
    answer_bits = bytearray((len(ranked) + 7) // 8)
    for index, (erd, max_remaining_depth, word) in enumerate(ranked):
        words.append(word)
        numerator = erd_lattice_numerator(erd, answer_count)
        if numerator is None:
            raise ValueError(
                f"opener {word!r} has ERD {erd!r}, which is not "
                f"{answer_count} answers' worth of whole guesses; an exact ERD "
                f"is a mean of integer line lengths and cannot be off this "
                f"lattice"
            )
        erd_numerators.append(numerator)
        max_remaining_depths.append(max_remaining_depth)
        if word in answer_set:
            answer_bits[index >> 3] |= 1 << (index & 7)
    return {
        "word_width": WORD_WIDTH,
        "words": "".join(words),
        "erd_denominator": answer_count,
        "erd_numerator": erd_numerators,
        "max_remaining_depth": max_remaining_depths,
        "first_rank": first_rank,
        "word_is_answer_bitmap": base64.b64encode(bytes(answer_bits)).decode(),
    }


def _opener_history(cache, word):
    """Each recorded completion of `word`, oldest first, with what changed.

    A change is the signed difference in total guesses from the completion
    before it, over the same answers: -5 is five fewer guesses summed across
    every answer's game, which says nothing about which games changed.  The
    first completion has nothing to differ from.
    """
    history = []
    previous = None
    for row in cache.opener_erd_history(ERD_ALL, word):
        history.append({
            "completed_at": row["completed_at"],
            "erd_numerator": row["total_guesses"],
            "erd_denominator": row["answer_count"],
            "max_remaining_depth": row["max_remaining_depth"],
            "telemetry_epochs": [
                int(epoch) for epoch in row["telemetry_epochs"].split(",")
                if epoch],
            "total_guesses_change": (
                None if previous is None
                else row["total_guesses"] - previous["total_guesses"]),
            "max_remaining_depth_change": (
                None if previous is None
                else row["max_remaining_depth"]
                - previous["max_remaining_depth"]),
        })
        previous = row
    return history


def _opener_standing(cache, word, stored, answer_count, answer_set):
    """One opener's place in the ranking, without building the ranking.

    The question is "where does TARSE stand", and the whole answer is four
    facts: its ERD, its rank, the share of the field it beats, and the
    openers either side of it.  All of it comes from `opener_erd_by_policy`,
    which holds one row per finished opener, so the answer is two counts and
    two bounded seeks.

    `stored` is the opener's stored (erd, max_remaining_depth), or None when
    it has none, which makes it `pending` and carries the size of the field it
    is not yet in.  A word the vocabulary does not hold is `absent`, and the
    caller answers that before asking here.  Neither is an error -- asking
    about an opener the sweep has not reached is an ordinary thing to do --
    and the two are kept apart because "no such word" and "still being solved"
    are different answers.
    """
    if stored is None:
        return {
            "word": word,
            "available": False,
            "state": "pending",
            "ranked_total": cache.ranked_opener_count(ERD_ALL),
            "history": _opener_history(cache, word),
        }
    erd, max_remaining_depth = stored
    numerator = erd_lattice_numerator(erd, answer_count)
    if numerator is None:
        raise ValueError(
            f"opener {word!r} has ERD {erd!r}, which is not {answer_count} "
            f"answers' worth of whole guesses; an exact ERD is a mean of "
            f"integer line lengths and cannot be off this lattice"
        )
    standing = cache.opener_standing(
        ERD_ALL, word, erd, max_remaining_depth, LEADERBOARD_NEIGHBOUR_COUNT)
    above, below = standing["above"], standing["below"]
    rank, ranked_total = standing["rank"], standing["ranked_total"]
    return {
        "word": word,
        "available": True,
        "state": "complete",
        "word_is_answer": word in answer_set,
        "erd_numerator": numerator,
        "erd_denominator": answer_count,
        "max_remaining_depth": max_remaining_depth,
        "rank": rank,
        "ranked_total": ranked_total,
        # The share of the ranked field this opener strictly beats, so it
        # reads as "better than N% of ranked openers" with no off-by-one to
        # interpret: the top opener beats everything but itself, and the last
        # beats nothing.
        "percentile": (ranked_total - rank) / ranked_total * 100,
        # The looked-up opener sits in its own window rather than beside it:
        # the rows either side of a gap would have to be numbered across the
        # gap, and the ranking's encoding leaves rank implicit in the order.
        # So the window is contiguous, and `position` is the index within it
        # that the question was about.
        "neighbourhood": _leaderboard_columns(
            [*above, (erd, max_remaining_depth, word), *below],
            answer_count, answer_set, first_rank=rank - len(above)),
        "position": len(above),
        "history": _opener_history(cache, word),
    }


def _one_opener_answer(cache, all_answers, all_candidates, word, answer_set):
    """Everything one named opener's own question needs, and nothing else.

    Two answers come out of one stored row.  `detail` is the opener's
    response-group breakdown, which is what an opened card in the ranking
    wants; `standing` is where the opener sits in the ranking, which is what
    a reader who named a word and holds no ranking at all wants.  The ranking
    itself is not read, so a reader who opened a few cards does not displace
    the ranking's own cache entry.

    A word the vocabulary does not hold, or one with no stored ERD, is
    answered rather than refused: asking about an opener the sweep has not
    reached is an ordinary thing for a client to do.
    """
    if word not in set(all_candidates):
        return {
            "detail": {"word": word, "available": False,
                       "response_groups": []},
            "standing": {"word": word, "available": False, "state": "absent"},
        }
    stored = cache.opener_erd(ERD_ALL, word)
    if stored is None:
        return {
            "detail": {"word": word, "available": False,
                       "response_groups": []},
            "standing": _opener_standing(
                cache, word, None, len(all_answers), answer_set),
        }
    groups = ResponseCache(all_answers, score_cache=cache).group_words(
        word, list(all_answers))
    return {
        "detail": _leaderboard_detail(word, [
            (fmt_pattern(code), len(words))
            for code, words in groups.items() if words
        ], answer_set),
        "standing": _opener_standing(
            cache, word, stored, len(all_answers), answer_set),
    }


def _leaderboard_detail(word, response_groups, answer_set):
    """One opener's response-group breakdown, for a card that was opened.

    `response_groups` is (pattern, answer_count) for each group.  Absent or
    unfinished openers return a detail that says so rather than an error:
    asking for a word the ranking does not hold is an ordinary thing for a
    client to do while the sweep is still running.
    """
    return {
        "word": word,
        "available": True,
        "word_is_answer": word in answer_set,
        "answer_count": sum(count for _, count in response_groups),
        "response_groups": [
            {"pattern": pattern, "answer_count": count}
            for pattern, count in sorted(
                response_groups, key=lambda group: group[1], reverse=True)
        ],
    }


def collect_leaderboard_report(sources: ReportOpeners, request: ReportRequest) -> dict:
    """Rank every finished opener by its own ERD.

    The ranking is an ordered read of the ERDs the swarm stored as it finished
    each opener, so the numbers agree with `view WORD`, which reduces the same
    groups.  Only openers whose ERD is stored are ranked; every other
    candidate is counted as pending.  Nothing is computed here and nothing is
    written: an opener's ERD is the swarm's to produce.
    """
    generated_at = int(time.time())
    all_answers = load_word_list(sources.answer_list_path)
    all_candidates = load_word_list(sources.candidate_list_path)
    answer_set = set(all_answers)
    data = {"response_pattern_count": 3 ** 5}
    report = _semantic_report(
        "leaderboard", sources, request.branch_target, generated_at, data, request
    )
    limit = request.filters.limit
    # A bare opener only: a deeper spine names a branch inside a tree, not a
    # row of this ranking.
    target = request.branch_target
    detail_word = (target.trailing_word
                   if target.kind == "word" and not target.steps else None)
    cache = None
    try:
        cache = _open_report_cache(sources, all_answers)
        if detail_word:
            # One opener's groups and its place in the ranking, and nothing
            # else: the response would otherwise send the columns back to a
            # client already holding them.
            data.update(_one_opener_answer(
                cache, all_answers, all_candidates, detail_word, answer_set))
            report["sources"]["cache"]["ok"] = True
            return report
        ranking = cache.opener_ranking(ERD_ALL, limit)
        ranked = ranking["rows"]
        complete_count = ranking["count"]
        maximum_response_group_count = ranking["maximum_response_group_count"]
        # Every opener partitions the whole answer list, so the count -- and
        # therefore the ERD denominator -- is one number for the ranking rather
        # than a copy per row.
        answer_count = len(all_answers)
        columns = _leaderboard_columns(ranked, answer_count, answer_set)
        if maximum_response_group_count is not None:
            data["maximum_response_group_count"] = maximum_response_group_count
        data["changed_opener_count"] = cache.changed_opener_history_count(
            ERD_ALL)
        data.update({
            "candidate_count": len(all_candidates),
            "counts": {
                "complete": complete_count,
                "pending": len(all_candidates) - complete_count,
            },
            "total_rows": complete_count,
            "matched_rows": complete_count,
            "answer_count": answer_count,
            "columns": columns,
        })
        report["sources"]["cache"]["ok"] = True
    except (sqlite3.Error, OSError) as error:
        report["sources"]["cache"]["error"] = str(error)
        data.update({
            "candidate_count": len(all_candidates),
            "counts": {"complete": 0, "pending": 0},
            "total_rows": 0,
            "matched_rows": 0,
            "rows": [],
        })
    finally:
        if cache is not None:
            cache.close()
    return report


def collect_cache_report(sources: ReportOpeners, request: ReportRequest) -> dict:
    generated_at = int(time.time())
    all_answers = load_word_list(sources.answer_list_path)
    answer_set = set(all_answers)
    data = {}
    report = _semantic_report(
        "cache", sources, request.branch_target, generated_at, data, request
    )
    queue = None
    try:
        queue = _open_report_queue(sources)
        _mark_queue_opener_ok(report)
    except (sqlite3.Error, OSError) as error:
        _mark_queue_opener_error(report, error)
    cache = None
    try:
        cache = _open_report_cache(sources, all_answers)
        branch_target = request.branch_target
        if branch_target.kind == "root":
            limit = request.filters.limit or 50
            # The summary and the distributions count the same results, so
            # they read one cache or could disagree by what landed between.
            with cache.read_snapshot():
                recent_rows = cache.report_recent_rows(
                    ERD_ALL, generated_at - 300, limit
                )
                data.update({
                    "summary": cache.erd_report_summary(
                        ERD_ALL, generated_at - 300,
                        _erd_result_totals(cache, sources, generated_at),
                    ),
                    "distributions": cache.report_cache_distributions(
                        ERD_ALL, _exact_result_distribution(
                            cache, sources, generated_at)),
                    "recent_rows": [
                        {
                            **_with_best_guess_is_answer(
                                {key: value for key, value in row.items() if key != "branch_key"},
                                answer_set,
                            ),
                            "branch_key_hex": row["branch_key"].hex(),
                            "branch_reference": branch_reference(row["branch_key"]),
                        }
                        for row in recent_rows
                    ],
                })
        elif branch_target.kind == "word":
            resolved = resolve_branch_target(branch_target, all_answers)
            groups = ResponseCache(all_answers, score_cache=None).group_words(
                branch_target.trailing_word, list(resolved.answer_words)
            )
            keys = [ScoreCache.encode_subset(words) for words in groups.values() if words]
            states = cache.report_branch_states(
                keys, ERD_ALL, GAME_GUESSES - len(branch_target.steps) - 1
            )
            rows = []
            for pattern_code, words in sorted(groups.items()):
                if not words:
                    continue
                key = ScoreCache.encode_subset(words)
                rows.append({
                    "pattern": fmt_pattern(pattern_code),
                    "answer_count": len(words),
                    "branch_key_hex": key.hex(),
                    "branch_reference": branch_reference(key),
                    **_with_best_guess_is_answer(states[key], answer_set),
                })
            data.update({"summary": {"response_group_count": len(rows)}, "rows": rows})
        else:
            if branch_target.kind == "branch_reference":
                if queue is None:
                    raise ValueError("queue unavailable for branch reference")
                referenced_row = resolve_branch_reference(
                    queue, branch_target.branch_reference
                )
                branch_key = bytes(referenced_row["branch_key"])
                steps = _steps_from_queue_row(referenced_row)
                budget = _row_value(
                    referenced_row, "budget", GAME_GUESSES - len(steps)
                )
            else:
                resolved = resolve_branch_target(branch_target, all_answers)
                branch_key = resolved.branch_key
                steps = resolved.steps
                budget = GAME_GUESSES - len(steps)
            data.update({
                "branch_key_hex": branch_key.hex(),
                "branch_reference": branch_reference(branch_key),
                "cache": attach_erd_fractions(
                    _with_best_guess_is_answer(
                        cache.report_branch_state(branch_key, ERD_ALL, budget),
                        answer_set,
                    ),
                    len(branch_key) // WORD_WIDTH,
                ),
            })
        report["sources"]["cache"]["ok"] = True
    except (sqlite3.Error, OSError) as error:
        report["sources"]["cache"]["error"] = str(error)
    finally:
        if cache is not None:
            cache.close()
        if queue is not None:
            queue.close()
    return report


def collect_hotspot_report(sources: ReportOpeners, request: ReportRequest) -> dict:
    generated_at = int(time.time())
    answer_set = _decorative_answer_set(sources)
    field = request.hotspot_field or "nodes"
    since_seconds = request.since_seconds or 3600
    sample_size = min(request.sample_size or 50_000, 1_000_000)
    limit = request.filters.limit or 10
    data = {
        "field": field,
        "population": None,
        "epoch": request.epoch,
        "since_seconds": since_seconds,
        "sample_size": sample_size,
        "sampled_row_count": 0,
        "sample_truncated": False,
        "rows": [],
    }
    report = _semantic_report(
        "hotspots", sources, request.branch_target, generated_at, data, request
    )
    queue = None
    try:
        queue = _open_report_queue(sources)
        epoch = queue.epoch if request.epoch is None else request.epoch
        current_fields = {"nodes", "age", "size", "workers", "priority", "slowest"}
        if field in current_fields:
            hotspot_filters = replace(
                request.filters, sort=field, limit=None
            )
            hotspot_request = replace(request, filters=hotspot_filters)
            scoped, _prefix = _scoped_queue_result(
                queue, hotspot_request, limit=limit
            )
            matched_rows = scoped["matched_rows"]
            result = {
                "population": "current_queue_branches",
                "epoch": epoch,
                "since": generated_at - since_seconds,
                "sample_size": None,
                "sampled_row_count": matched_rows,
                "sample_truncated": matched_rows > limit,
                "rows": scoped["rows"],
            }
            data["facet_counts"] = scoped["facet_counts"]
        else:
            scope, prefix = _branch_target_queue_scope(request.branch_target, queue)
            branch_key = scope.get("branch_key")
            if field == "cut-reuse" and request.branch_target.kind == "branch":
                branch_key = resolve_branch_target(
                    request.branch_target, sorted(answer_set)
                ).branch_key
            result = queue.report_hotspots(
                field, epoch, generated_at - since_seconds,
                sample_size, limit, prefix or None, branch_key,
            )
        normalized_rows = []
        for row in result["rows"]:
            normalized = _with_best_guess_is_answer(dict(row), answer_set)
            branch_key = normalized.pop("branch_key", None)
            if branch_key is not None:
                normalized["branch_key_hex"] = bytes(branch_key).hex()
                normalized["branch_reference"] = branch_reference(bytes(branch_key))
            normalized_rows.append(normalized)
        data.update({
            "population": result["population"],
            "epoch": result["epoch"],
            "window_started_at": result["since"],
            "sample_size": result["sample_size"],
            "sampled_row_count": result["sampled_row_count"],
            "sample_truncated": result["sample_truncated"],
            "rows": normalized_rows,
        })
        _mark_queue_opener_ok(report)
    except (sqlite3.Error, OSError) as error:
        _mark_queue_opener_error(report, error)
    finally:
        if queue is not None:
            queue.close()
    return report


# Upper bounds, in seconds of worker time, of every work-distribution band but
# the last.  Fixed rather than configurable: the bands are the vocabulary the
# over-promotion measurements are stated in, and a reader comparing two runs
# needs the same edges under both.
WORK_DISTRIBUTION_BAND_EDGE_SECONDS = (2, 30, 300, 3600)


_BAND_EDGE_UNITS = ((86400, "d"), (3600, "h"), (60, "m"), (1, "s"))


def _band_edge_parts(seconds):
    """A bound as a count of the largest unit that divides it exactly."""
    for unit_seconds, unit in _BAND_EDGE_UNITS:
        if seconds % unit_seconds == 0:
            return f"{seconds // unit_seconds:,}", unit
    return f"{seconds:,}", "s"


def _band_range_label(low, high):
    """``2-30s`` when both bounds share a unit, ``30s-5m`` when they do not."""
    low_count, low_unit = _band_edge_parts(low)
    high_count, high_unit = _band_edge_parts(high)
    if low_unit == high_unit:
        return f"{low_count}-{high_count}{high_unit}"
    return f"{low_count}{low_unit}-{high_count}{high_unit}"


def work_distribution_band_labels(edge_seconds=WORK_DISTRIBUTION_BAND_EDGE_SECONDS):
    """Band bounds, each in the largest unit that states it as a whole number."""
    labels = ["<=" + "".join(_band_edge_parts(edge_seconds[0]))]
    labels.extend(
        _band_range_label(low, high)
        for low, high in zip(edge_seconds, edge_seconds[1:])
    )
    labels.append(">" + "".join(_band_edge_parts(edge_seconds[-1])))
    return labels


def _work_distribution_band_rows(bands, edge_seconds):
    """Fill in every band and price each one against the sampled totals.

    Bands the sample never populated are carried as zeros rather than dropped:
    an absent band and an empty one are different findings, and a table that
    silently omits one leaves the reader to work out which they are looking at.
    """
    labels = work_distribution_band_labels(edge_seconds)
    by_index = {band["band_index"]: band for band in bands}
    totals = {
        key: sum(band[key] for band in bands)
        for key in ("branch_count", "claim_count", "search_node_count",
                    "coordination_time_millis", "worker_time_millis")
    }

    def share(value, total):
        return value / total if total else None

    rows = []
    for index, label in enumerate(labels):
        band = by_index.get(index, {})
        branch_count = band.get("branch_count", 0)
        search_node_count = band.get("search_node_count", 0)
        coordination_time_millis = band.get("coordination_time_millis", 0)
        node_share = share(search_node_count, totals["search_node_count"])
        coordination_share = share(
            coordination_time_millis, totals["coordination_time_millis"])
        rows.append({
            "band_index": index,
            "band_label": label,
            "branch_count": branch_count,
            "claim_count": band.get("claim_count", 0),
            "search_node_count": search_node_count,
            "coordination_time_millis": coordination_time_millis,
            "worker_time_millis": band.get("worker_time_millis", 0),
            "branch_share": share(branch_count, totals["branch_count"]),
            "claim_share": share(band.get("claim_count", 0),
                                 totals["claim_count"]),
            "search_node_share": node_share,
            "worker_time_share": share(band.get("worker_time_millis", 0),
                                       totals["worker_time_millis"]),
            "search_nodes_per_branch": (
                search_node_count / branch_count if branch_count else None),
            # A band that did no search has no work for its coordination to be
            # priced against, so the ratio is withheld rather than reported as
            # an infinity that would sort above every real imbalance.
            "coordination_share_per_work_share": (
                coordination_share / node_share
                if coordination_share is not None and node_share else None),
        })
    return rows, totals


def collect_work_distribution_report(
    sources: ReportOpeners, request: ReportRequest
) -> dict:
    """Band branches by worker time to show where work and coordination go.

    The hotspot report ranks the worst individual branches and returns the top
    of that ranking.  This one describes the whole population, which is the only
    way a table can show that most branches are trivial: the mass of them is
    never in a top-N list.

    The epoch is aggregated whole unless --since-seconds narrows it, because a
    branch is banded by its lifetime worker time and a recent-rows sample clips
    the long-lived branches hardest -- seating exactly the tarpits this report
    exists to surface in the cheapest bands.
    """
    generated_at = int(time.time())
    since_seconds = request.since_seconds
    edge_seconds = WORK_DISTRIBUTION_BAND_EDGE_SECONDS
    empty_rows, empty_totals = _work_distribution_band_rows([], edge_seconds)
    empty_population = {"branch_count": 0, "claim_count": 0,
                        "search_node_count": 0, "coordination_time_millis": 0,
                        "worker_time_millis": 0}
    data = {
        "population": None,
        "epoch": request.epoch,
        "minimum_answer_count": request.filters.minimum_answer_count,
        "maximum_answer_count": request.filters.maximum_answer_count,
        "since_seconds": since_seconds,
        "window_started_at": (
            None if since_seconds is None else generated_at - since_seconds),
        "band_edge_seconds": list(edge_seconds),
        "bands": empty_rows,
        "totals": empty_totals,
        "unmeasured": empty_population,
        "scan_seconds": None,
    }
    report = _semantic_report(
        "work_distribution", sources, request.branch_target, generated_at,
        data, request,
    )
    queue = None
    try:
        queue = _open_report_queue(sources)
        epoch = queue.epoch if request.epoch is None else request.epoch
        started = time.monotonic()
        result = queue.report_work_distribution(
            epoch,
            None if since_seconds is None else generated_at - since_seconds,
            [seconds * 1000 for seconds in edge_seconds],
            minimum_answer_count=request.filters.minimum_answer_count,
            maximum_answer_count=request.filters.maximum_answer_count,
        )
        scan_seconds = time.monotonic() - started
        rows, totals = _work_distribution_band_rows(result["bands"], edge_seconds)
        data.update({
            "population": result["population"],
            "epoch": result["epoch"],
            "window_started_at": result["since"],
            "bands": rows,
            "totals": totals,
            "unmeasured": result["unmeasured"],
            # The scan is linear in the epoch's finalized branches, so its cost
            # is a fact about the report worth showing rather than hiding.
            "scan_seconds": round(scan_seconds, 3),
        })
        _mark_queue_opener_ok(report)
    except (sqlite3.Error, OSError) as error:
        _mark_queue_opener_error(report, error)
    finally:
        if queue is not None:
            queue.close()
    return report



def _opener_summary_payload(row, rollup, timing, generated_at, answer_set):
    """One opener, with its requests and branches rolled up.

    This is the report's unit: a word that spawned a thousand branches is one
    row, not a thousand, and a word requested more than once is still one row.
    direct_branch_count and branch_count span every branch the word's requests
    have ever owned; the rollup counts only those still owned live, so a branch
    that finalized and released its ownership reads as done.

    direct_branch_count is the branches the word asked for outright — its own
    response groups.  A branch the search promoted under that word's ownership
    later counts only in branch_count, so the two are equal until promotion
    starts.
    """
    opener = _row_value(row, "opener")
    state = _merged_opener_state(row)
    completed_at = None
    elapsed_time_millis = worker_time_millis = None
    if state == "complete":
        completed_at = timing["completed_at"]
        if completed_at is None:
            completed_at = _row_value(row, "completed_at")
        elapsed_time_millis = timing["elapsed_time_millis"]
        worker_time_millis = timing["worker_time_millis"]
    elif state == "active":
        started_at = _row_value(row, "started_at")
        if started_at is not None:
            elapsed_time_millis = max(0, generated_at - started_at) * 1000
    payload = {
        "opener": opener.lower() if opener else None,
        "opener_is_answer": _is_answer(opener, answer_set),
        "requested_priority": row["requested_priority"],
        "requested_at": _row_value(row, "requested_at"),
        "started_at": _row_value(row, "started_at"),
        "completed_at": completed_at,
        "last_branch_finished_at": None,
        "request_count": row["request_count"] or 0,
        "state": state,
        "direct_branch_count": None,
        "direct_done_branch_count": None,
        "branch_count": None,
        "open_branch_count": None,
        "done_branch_count": None,
        "worker_count": rollup["worker_count"],
        "elapsed_time_millis": elapsed_time_millis,
        "worker_time_millis": worker_time_millis,
    }
    if row["branch_count"] is not None or state == "complete":
        _set_opener_branch_counts(payload, row, rollup["open_branch_count"])
    return payload


def _set_opener_branch_counts(payload, counts, open_branch_count):
    """Copy a word's branch counts into its payload.

    An unfinished word's counts come from its memberships and are taken only
    for the words that need them, so a payload left without them carries
    None in each rather than a zero that reads as a real count.
    """
    branch_count = counts["branch_count"] or 0
    open_branch_count = open_branch_count or 0
    payload.update({
        "last_branch_finished_at": _row_value(
            counts, "last_branch_finished_at"),
        "direct_branch_count": counts["direct_branch_count"] or 0,
        "direct_done_branch_count": counts["direct_done_branch_count"] or 0,
        "branch_count": branch_count,
        "open_branch_count": open_branch_count,
        "done_branch_count": max(0, branch_count - open_branch_count),
    })


def _count_opener_branches(queue, payloads):
    """Count the branches of the unfinished words among payloads lacking them.

    Each is counted from every membership it holds, so the cost follows the
    words asked about: a page of them, not the whole queue.
    """
    uncounted = [payload for payload in payloads
                 if payload["branch_count"] is None
                 and payload["state"] != "complete"]
    if not uncounted:
        return
    counts = {(opener or "").lower(): row for opener, row in
              queue.opener_branch_counts(
                  payload["opener"] for payload in uncounted).items()}
    for payload in uncounted:
        row = counts.get(payload["opener"])
        if row is not None:
            _set_opener_branch_counts(payload, row, row["open_branch_count"])


def _merged_opener_state(row):
    """The state of a word whose requests may disagree.

    A word is only complete once every one of its requests is, and reads as
    active while any request is being worked.
    """
    if not _row_value(row, "has_incomplete_request", 0):
        return "complete"
    return "active" if _row_value(row, "has_active_request", 0) else "queued"

def _opener_default_sort_key(row):
    """Each state in its own natural order, active words first.

    Active words by their latest finished branch, most recent first (by when
    they started, until one has finished); queued words by their place in
    line; finished words by when they finished, most recent first.
    """
    word = row["opener"] or ""
    if row["state"] == "active":
        return (0, -(row["last_branch_finished_at"] or row["started_at"] or 0),
                word)
    if row["state"] == "queued":
        return (1, row["queue_position"] or 0, word)
    return (2, -(row["completed_at"] or 0), word)


def _opener_erd_sort_key(row):
    summary = row.get("erd_summary")
    if not summary:
        return (3, float("inf"), row["opener"] or "")
    if summary["state"] == "complete":
        return (0, summary["erd"], row["opener"] or "")
    if summary["state"] == "pending":
        return (1, float("inf"), row["opener"] or "")
    return (2, float("inf"), row["opener"] or "")


_OPENER_SORT_KEYS = {
    "default": _opener_default_sort_key,
    "age": lambda row: (row["requested_at"] or float("inf"),
                        row["opener"] or ""),
    "word": lambda row: (row["opener"] or "",),
    "priority": lambda row: (-(row["requested_priority"] or 0),
                             row["opener"] or ""),
    "branches": lambda row: (-row["branch_count"], row["opener"] or ""),
    "open": lambda row: (-row["open_branch_count"], row["opener"] or ""),
    "done": lambda row: (-row["done_branch_count"], row["opener"] or ""),
    "workers": lambda row: (-row["worker_count"], row["opener"] or ""),
    "completed": lambda row: (-(row["completed_at"] or 0)
                               if row["completed_at"] is not None else float("inf"),
                               row["opener"] or ""),
    "requested": lambda row: (-(row["requested_at"] or 0)
                               if row["requested_at"] is not None else float("inf"),
                               row["opener"] or ""),
    "erd": _opener_erd_sort_key,
    "elapsed": lambda row: (-(row["elapsed_time_millis"] or 0)
                            if row["elapsed_time_millis"] is not None else float("inf"),
                            row["opener"] or ""),
    "worker_time": lambda row: (-(row["worker_time_millis"] or 0)
                                if row["worker_time_millis"] is not None else float("inf"),
                                row["opener"] or ""),
}


# Orders that read an unfinished word's branch counts, the ERD summary's
# progress among them, so every word in the order is counted first.
_OPENER_SORTS_BY_BRANCH_COUNTS = frozenset(("branches", "open", "done", "erd"))


def _sorted_openers(rows, sort):
    """Order collapsed opener rows by the requested opener-report field."""
    key = _OPENER_SORT_KEYS.get(sort or "default")
    return sorted(rows, key=key) if key is not None else rows


def _duration_group_key(duration_millis):
    """Bucket a non-negative duration into the Openers report's time ranges."""
    for index, (maximum_duration_millis, label) in enumerate((
        (60 * 60 * 1000, "[0, 1 hour)"),
        (24 * 60 * 60 * 1000, "[1 hour, 1 day)"),
        (7 * 24 * 60 * 60 * 1000, "[1 day, 1 week)"),
        (30 * 24 * 60 * 60 * 1000, "[1 week, 1 month)"),
    )):
        if duration_millis < maximum_duration_millis:
            return index, label
    return 4, "[1 month, ∞)"


def _completed_at_group_key(completed_at, generated_at):
    """Bucket a completion timestamp by its local calendar date."""
    if completed_at is None:
        return 5, "not completed"
    today = datetime.datetime.fromtimestamp(generated_at).date()
    completed_date = datetime.datetime.fromtimestamp(completed_at).date()
    if completed_date >= today:
        return 0, "today"
    week_start = today - datetime.timedelta(days=today.weekday())
    if completed_date >= week_start:
        return 1, "earlier this week"
    if completed_date.year == today.year and completed_date.month == today.month:
        return 2, "earlier this month"
    if completed_date.year == today.year:
        return 3, "earlier this year"
    return 4, "older"


def _opener_group_key(row, group_by, generated_at):
    """Map a collapsed opener row to (sort_key, label) for the strategy."""
    if group_by == "state":
        state = row["state"]
        return (_OPENER_STATE_GROUP_ORDER.get(state, 9), state)
    if group_by == "worker_presence":
        return ((0, "with workers") if row["worker_count"]
                else (1, "no workers"))
    if group_by == "completed":
        return _completed_at_group_key(row["completed_at"], generated_at)
    if group_by == "elapsed":
        return (_duration_group_key(row["elapsed_time_millis"])
                if row["elapsed_time_millis"] is not None else (5, "not completed"))
    if group_by == "worker_time":
        return (_duration_group_key(row["worker_time_millis"])
                if row["worker_time_millis"] is not None else (5, "not completed"))
    if group_by == "requested":
        return _duration_group_key(
            max(0, generated_at - row["requested_at"]) * 1000)
    return _queue_position_group_key(row)


_ACTIVE_QUEUE_POSITION_GROUP = (0, "active")
_COMPLETE_QUEUE_POSITION_GROUP = (99, "complete")


def _queue_position_group_key(row):
    """Active words, then queued words in bands ten times wider than the last.

    The next 10 words to be started, then the 11th to the 100th, and so on: a
    priority value says nothing on its own, since each batch is laid on its
    own ladder, but a word's place in line does.  Finished words have no place
    and close the list.
    """
    if row["state"] == "active":
        return _ACTIVE_QUEUE_POSITION_GROUP
    if row["state"] == "complete":
        return _COMPLETE_QUEUE_POSITION_GROUP
    # The band is the number of digits in position - 1: 1-10 is band 1,
    # 11-100 band 2, 101-1,000 band 3.
    band = len(str(row["queue_position"] - 1))
    if band == 1:
        return (band, "next 10")
    return (band, f"{10 ** (band - 1) + 1:,}–{10 ** band:,}")


def _assign_queue_positions(rows):
    """Number the queued words 1, 2, ... in the order they will be started.

    Highest priority first, as the swarm serves them; ties go to the earlier
    request, then to the word.  Active and finished words have no position.
    """
    queued = sorted(
        (row for row in rows if row["state"] == "queued"),
        key=lambda row: (-(row["requested_priority"] or 0),
                         row["requested_at"] or 0, row["opener"] or ""))
    for row in rows:
        row["queue_position"] = None
    for position, row in enumerate(queued, start=1):
        row["queue_position"] = position


def _grouped_openers(rows, group_by, branch_totals, generated_at, limit,
                     group_offsets=(), empty_keys=()):
    """Bucket the rows, each group paged on its own and rolled up whole.

    Each group shows `limit` of its words from its own offset, so paging one
    group leaves the others where they are.  Its rollup covers every matched
    word in it, so its header says how much work the whole group holds.
    `branch_totals` maps each group's label to its (all, open) branch counts,
    counted distinctly over its unfinished words for the same reason the
    report's own are: two words can own the same branch, and summing their
    per-word counts would count it once per word.  A key in `empty_keys`
    heads a group even when no word is in it.
    """
    rows_by_group = collections.defaultdict(list)
    for row in rows:
        rows_by_group[_opener_group_key(row, group_by, generated_at)].append(row)
    for key in empty_keys:
        rows_by_group.setdefault(key, [])
    offsets = dict(group_offsets)
    groups = []
    for key in sorted(rows_by_group):
        group_rows = rows_by_group[key]
        offset = offsets.get(key[1], 0)
        branch_count, open_branch_count = branch_totals.get(key[1], (0, 0))
        groups.append({
            "label": key[1],
            "offset": offset,
            "rows": (group_rows[offset:offset + limit] if limit is not None
                     else group_rows[offset:]),
            "rollup": {
                "opener_count": len(group_rows),
                "unfinished_opener_count": sum(
                    row["state"] != "complete" for row in group_rows),
                "active_opener_count": sum(
                    row["state"] == "active" for row in group_rows),
                "branch_count": branch_count,
                "open_branch_count": open_branch_count,
                "done_branch_count": max(0, branch_count - open_branch_count),
                "worker_count": sum(row["worker_count"] for row in group_rows),
            },
        })
    return groups


def _opener_erd_summaries(sources, rows, report, queue, cache, all_answers):
    """Each word's own ERD as the swarm stored it, or its progress toward one.

    A finished opener's ERD is stored by the worker that finished it, so this
    reads it.  An unfinished opener has no ERD yet.  Its progress counts each
    response group the queue took as solved once that branch is done, and
    each group it did not take by that group's own cache state: queue add
    leaves out groups already solved, but also groups its filters skipped,
    which are not.  Nothing here reduces an ERD.  A finished opener with no
    stored row (one `reconcile-opener-erds` has not reached) reports no
    summary.
    """
    summaries = {}
    if not rows:
        return summaries
    try:
        stored = cache.stored_opener_erds(ERD_ALL)
        unqueued = _opener_unqueued_groups(
            sources, queue, cache, all_answers,
            [row for row in rows
             if row["opener"] is not None and row["state"] != "complete"])
        for row in rows:
            word = row["opener"]
            if word is None:
                continue
            if row["state"] == "complete":
                if word not in stored:
                    continue
                erd, max_remaining_depth, response_group_count = stored[word]
                summaries[word] = attach_erd_fractions({
                    "state": "complete",
                    "erd": erd,
                    "max_remaining_depth": max_remaining_depth,
                    "resolved_group_count": response_group_count,
                    "infeasible_group_count": 0,
                    "response_group_count": response_group_count,
                }, len(all_answers))
                continue
            groups = unqueued[word]
            summaries[word] = {
                "state": "infeasible" if groups.infeasible_count else "pending",
                "erd": None,
                "max_remaining_depth": None,
                "resolved_group_count": min(
                    groups.response_group_count,
                    groups.solved_count + row["direct_done_branch_count"]),
                "infeasible_group_count": groups.infeasible_count,
                "response_group_count": groups.response_group_count,
                "erd_numerator": None,
                "erd_denominator": None,
            }
        report["sources"]["cache"]["ok"] = True
    except (sqlite3.Error, OSError) as error:
        report["sources"]["cache"]["error"] = str(error)
    return summaries


@dataclass
class _UnqueuedGroups:
    """A word's response groups that its queue requests did not take."""
    direct_branch_count: int
    response_group_count: int
    solved_count: int
    infeasible_count: int
    unsettled_keys: list


# A word's groups the queue did not take are fixed until it takes more, and a
# group found solved or unsolvable stays so, so each word is partitioned and
# looked up once and only its still-unsettled groups are looked up per poll.
_opener_unqueued_group_memo = None
_REPORT_BRANCH_STATE_BATCH_SIZE = 400


def _opener_unqueued_groups(sources, queue, cache, all_answers, rows):
    """{word: _UnqueuedGroups} for these unfinished opener rows."""
    global _opener_unqueued_group_memo
    memo_key = (sources.queue_path, sources.cache_path,
                sources.answer_list_path,
                os.path.getmtime(sources.answer_list_path))
    if (_opener_unqueued_group_memo is None
            or _opener_unqueued_group_memo[0] != memo_key):
        _opener_unqueued_group_memo = (memo_key, {})
    memo = _opener_unqueued_group_memo[1]
    stale = [row["opener"] for row in rows
             if row["opener"] not in memo
             or memo[row["opener"]].direct_branch_count
             != row["direct_branch_count"]]
    if stale:
        direct_keys = queue.opener_direct_branch_keys(stale)
        direct_counts = {row["opener"]: row["direct_branch_count"]
                         for row in rows}
        response_cache = ResponseCache(all_answers, score_cache=cache)
        for word in stale:
            groups = response_cache.group_words(word, all_answers)
            # A lone answer is solved by playing it; a word's budget after
            # its first guess always leaves that guess.
            unsettled_keys = [
                ScoreCache.encode_subset(words)
                for words in groups.values() if len(words) >= 2]
            unsettled_keys = [key for key in unsettled_keys
                              if key not in direct_keys.get(word, ())]
            memo[word] = _UnqueuedGroups(
                direct_branch_count=direct_counts[word],
                response_group_count=len(groups),
                solved_count=sum(
                    1 for words in groups.values()
                    if len(words) == 1
                    and ScoreCache.encode_subset(words)
                    not in direct_keys.get(word, ())),
                infeasible_count=0,
                unsettled_keys=unsettled_keys,
            )
    words = [row["opener"] for row in rows]
    unsettled = sorted({key for word in words
                        for key in memo[word].unsettled_keys})
    states = {}
    for start in range(0, len(unsettled), _REPORT_BRANCH_STATE_BATCH_SIZE):
        states.update(cache.report_branch_states(
            unsettled[start:start + _REPORT_BRANCH_STATE_BATCH_SIZE],
            ERD_ALL, GAME_GUESSES - 1))
    for word in words:
        groups = memo[word]
        still_unsettled = []
        for key in groups.unsettled_keys:
            cache_state = states[key]["cache_state"]
            if cache_state == "exact":
                groups.solved_count += 1
            elif cache_state == "loss":
                groups.infeasible_count += 1
            else:
                still_unsettled.append(key)
        groups.unsettled_keys = still_unsettled
    return {word: memo[word] for word in words}


def opener_completion_signal(sources):
    """A token that changes when an opener's tree finishes, and not otherwise.

    The leaderboard's answer is the set of openers whose whole tree is solved.
    That set grows when an opener's work completes — about every 27 minutes on
    the production swarm — against a client that asks every two seconds.  Two
    indexed counts over `opener_work` say whether it could have grown, for
    about a tenth of a millisecond.

    **The obvious signal does not work, and the reason is worth keeping.**  A
    watermark over branch results (`MAX(updated_at)`) is the conservative
    choice and is useless here: it covers every branch written at any depth,
    and those land every few seconds — measured at 189 changes in 180 seconds,
    a median of one per second, against a leaderboard answer that moves once
    per 1,650.  A signal that fires faster than the poll interval caches
    nothing.

    This signal is a hint, never an answer: the caller still rescreens every
    opener against the cache.  It is also not exhaustive — a repair or an
    import changes the cache without touching the queue — so a caller must
    pair it with a staleness bound.  Returns None when the queue cannot be
    read, which callers must treat as "assume changed".
    """
    try:
        connection = sqlite3.connect(
            read_only_database_uri(sources.queue_path), uri=True)
    except (sqlite3.Error, OSError):
        return None
    try:
        return tuple(connection.execute(
            "SELECT COUNT(*), MAX(opener_work_id) FROM opener_work "
            "WHERE state = 'complete'").fetchone())
    except sqlite3.Error:
        return None
    finally:
        connection.close()


def _opener_membership_payload(row, owner_count, answer_set):
    branch_key = bytes(row["branch_key"])
    parent_branch_key = _row_value(row, "parent_branch_key")
    opener = _row_value(row, "opener")
    worker_count = _row_value(row, "worker_count", 0)
    # cache_state is omitted (unlike the queue/word/branch reports): a shared
    # branch's cache freshness is answer-set-wide, not per-owner, and adding a
    # ScoreCache lookup per membership row here would duplicate what the
    # queue/branch reports already answer more precisely for one branch.
    branch_status, branch_worker_status = branch_status_and_worker_status(
        _row_value(row, "pending_status"), _row_value(row, "active_status"),
        worker_count,
    )
    return {
        "opener_work_id": row["opener_work_id"],
        "opener": opener.lower() if opener else None,
        "opener_is_answer": _is_answer(opener, answer_set),
        "requested_priority": row["requested_priority"],
        "opener_state": row["opener_state"],
        "branch_reference": branch_reference(branch_key),
        "branch_key_hex": branch_key.hex(),
        # wire key stays root_pattern; the browser client is outside this
        # rename's scope and still reads that name from the response.
        "root_pattern": _normalized_pattern(_row_value(row, "opener_pattern")),
        "parent_branch_reference": (
            branch_reference(bytes(parent_branch_key))
            if parent_branch_key is not None else None
        ),
        "branch_status": branch_status,
        "branch_worker_status": branch_worker_status,
        # The branch's own materialized priority: set_opener_work_priority
        # keeps it at MAX(owner_priority) across every live owner, so it can
        # exceed this row's own requested_priority on a shared branch — the
        # two are reported side by side rather than presenting one as if it
        # were the branch's only claim on scheduling.
        "branch_effective_priority": _row_value(row, "branch_priority"),
        "worker_count": worker_count,
        "owner_count": owner_count,
        "is_shared": owner_count > 1,
        "resolved_at": _row_value(row, "resolved_at"),
    }


# Branches per opener vary several-fold between openers, so one day's
# finishes (about a hundred openers) move the projection by weeks; three days'
# hold it to a few.
OPENER_ETA_WINDOW_DAYS = 3
_ONE_DAY_SECONDS = 24 * 60 * 60


def _opener_eta_seconds(unfinished, finished_in_window, window_days):
    """When the unfinished openers would all be done at the window's rate.

    A projection, not a forecast: openers differ in cost by orders of
    magnitude, so it moves with whichever ones the window happened to
    finish.  None when nothing finished in the window, which projects no
    end at all.
    """
    if not finished_in_window:
        return None
    return int(unfinished * window_days * _ONE_DAY_SECONDS
               / finished_in_window)


def collect_opener_report(sources: ReportOpeners, request: ReportRequest) -> dict:
    """Report every opener with its requests and branches rolled up —
    the reporting half of #200's operator surface.

    One word is one row: ten queued openers report ten rows, whatever the
    branch count underneath them, and a word requested more than once still
    reports one row.  Naming a word opens that word's branches, and only there
    is a branch with more than one live owner shown as one row per owning
    request, with the branch's own effective (materialized) priority reported
    alongside each owner's individually requested priority."""
    generated_at = int(time.time())
    data = {"summary": [], "total_opener_count": 0,
            "eta_window_days": OPENER_ETA_WINDOW_DAYS,
            "finished_in_eta_window_count": None,
            "unfinished_opener_count": None, "eta_seconds": None,
            "matched_opener_count": 0, "matched_branch_count": 0,
            "matched_open_branch_count": 0, "opener_offset": 0,
            "matched_rows": 0, "shared_branch_count": 0,
            "branch_row_offset": 0, "rows": []}
    report = _semantic_report(
        "openers", sources, request.branch_target, generated_at, data, request
    )
    answer_set = _decorative_answer_set(sources)
    queue = None
    timing_cache = None
    try:
        queue = _open_report_queue(sources)
        # The words are read before their branches are counted, so a word
        # the swarm finishes in between would have no counts at all.
        queue.begin_read_snapshot()
        opener = (
            request.branch_target.trailing_word
            if request.branch_target.kind == "word" else None
        )
        # As dicts, since each is read field by field for every word, and a
        # row's keys() builds a fresh list on every lookup.
        summary_rows = [dict(row) for row in queue.opener_rows()]
        # Over every opener, whatever the view, so the projection is the
        # same wherever it is read.
        data["unfinished_opener_count"] = sum(
            1 for row in summary_rows if row["has_incomplete_request"])
        data["finished_in_eta_window_count"] = queue.openers_finished_since(
            generated_at - OPENER_ETA_WINDOW_DAYS * _ONE_DAY_SECONDS)
        data["eta_seconds"] = _opener_eta_seconds(
            data["unfinished_opener_count"],
            data["finished_in_eta_window_count"], OPENER_ETA_WINDOW_DAYS)
        if opener is not None:
            summary_rows = [row for row in summary_rows
                            if (row["opener"] or "").lower() == opener]
        # Counted in the queue, not from membership rows: the whole queue
        # holds hundreds of thousands of them, and every word's totals are a
        # few numbers.
        worker_counts = {(word or "").lower(): count for word, count
                         in queue.opener_worker_counts().items()}
        all_answers = None
        try:
            all_answers = load_word_list(sources.answer_list_path)
            timing_cache = _open_report_cache(sources, all_answers)
            timings = timing_cache.completed_opener_summary_map(ERD_ALL)
        except (sqlite3.Error, OSError) as error:
            timings = {}
            report["sources"]["cache"]["error"] = str(error)
        collapsed = [
            _opener_summary_payload(
                row, {"open_branch_count": row["open_branch_count"] or 0,
                      "worker_count": worker_counts.get(
                          (_row_value(row, "opener") or "").lower(), 0)},
                timings.get(
                    (_row_value(row, "opener") or "").lower() or None,
                    {"completed_at": None, "elapsed_time_millis": None,
                     "worker_time_millis": None},
                ),
                generated_at, answer_set,
            )
            for row in summary_rows
        ]
        opener_sort = request.filters.sort or "default"
        _assign_queue_positions(collapsed)
        data["total_opener_count"] = len(collapsed)
        state_facet = dict.fromkeys(OPENER_STATES, 0)
        for row in collapsed:
            state_facet[row["state"]] += 1
        data["facet_counts"] = {"opener_state": state_facet}
        opener_states = request.filters.opener_states
        if opener_states:
            collapsed = [row for row in collapsed
                         if row["state"] in opener_states]
        # An unfinished word's branches are counted for the page, after the
        # order is settled, unless the order reads them: every word for an
        # order by its counts or its ERD summary, and the active words, which
        # the default order places by their latest finished branch.
        if opener_sort in _OPENER_SORTS_BY_BRANCH_COUNTS:
            _count_opener_branches(queue, collapsed)
        else:
            _count_opener_branches(
                queue, [row for row in collapsed if row["state"] == "active"])
        def attach_erd_summaries(rows):
            erd_summaries = (
                _opener_erd_summaries(
                    sources, rows, report, queue, timing_cache, all_answers,
                ) if timing_cache is not None else {}
            )
            for row in rows:
                row["erd_summary"] = erd_summaries.get(row["opener"])

        # Summarized for the words shown, unless the order itself is by ERD:
        # an unfinished word's summary looks up its response groups, which at
        # full-queue depth is seconds for words no page shows.
        if opener_sort == "erd":
            attach_erd_summaries(collapsed)
        collapsed = _sorted_openers(collapsed, opener_sort)
        group_by = request.filters.group_by
        grouped = group_by is not None and group_by != "none"
        data["matched_opener_count"] = len(collapsed)
        # Counted with each branch counted once: two words can own the same
        # branch, so summing their per-word counts double-counts precisely the
        # shared ownership this report exists to show.  Only words with
        # unfinished work are counted: a finished word's branches are history,
        # and counting every branch ever owned would grow with the whole sweep.
        # One read counts the whole and every group, since each needs its own
        # distinct count.
        branch_totals = queue.branch_counts_by_group({
            row["opener"]: (_opener_group_key(row, group_by, generated_at)[1]
                            if grouped else "")
            for row in collapsed
            if row["state"] != "complete" and row["opener"] is not None})
        (data["matched_branch_count"],
         data["matched_open_branch_count"]) = branch_totals[None]
        # limit is a page size and opener_offset is where that page starts, so
        # the words past the first page stay reachable rather than truncated
        # away.  An offset past the end yields an empty page, not the last one:
        # the count above is what tells the client how far it can page.  A
        # grouped list pages each group instead, and its summary is the
        # groups' pages in group order.
        offset = request.filters.opener_offset or 0
        limit = request.filters.limit
        data["opener_offset"] = offset
        if grouped:
            # Grouped by state, every state the filter selects (every state,
            # when it selects none) heads a group, empty or not; grouped by
            # queue position, so do the active and finished bands.
            selected_states = opener_states or tuple(_OPENER_STATE_GROUP_ORDER)
            empty_keys = ()
            if group_by == "state":
                empty_keys = [(_OPENER_STATE_GROUP_ORDER[state], state)
                              for state in selected_states]
            elif group_by == "queue_position":
                empty_keys = [key for state, key in (
                    ("active", _ACTIVE_QUEUE_POSITION_GROUP),
                    ("complete", _COMPLETE_QUEUE_POSITION_GROUP))
                    if state in selected_states]
            data["summary_groups"] = _grouped_openers(
                collapsed, group_by, branch_totals, generated_at, limit,
                group_offsets=request.filters.group_offsets,
                empty_keys=empty_keys)
            data["summary"] = [row for group in data["summary_groups"]
                               for row in group["rows"]]
        else:
            data["summary"] = (
                collapsed[offset:offset + limit] if limit is not None
                else collapsed[offset:]
            )
        _count_opener_branches(queue, data["summary"])
        if opener_sort != "erd":
            attach_erd_summaries(data["summary"])
        # Branch rows belong to one named word.  Emitting them for every word
        # would bury ten queued roots under the hundreds of branches they
        # spawned, which is the explosion this report exists to roll up.
        if opener is not None:
            membership_rows = queue.opener_membership_rows(opener=opener)
            # Owner counts are taken over every live membership of these
            # branches, so a branch shared with another word's request still
            # reports is_shared correctly.
            owner_counts = queue.live_owner_counts(
                {row["branch_id"] for row in membership_rows})
            payload_rows = [
                _opener_membership_payload(
                    row, owner_counts.get(row["branch_id"], 0), answer_set)
                for row in membership_rows
            ]
            data["matched_rows"] = len(payload_rows)
            # Counted over every matched row, like matched_rows itself: a shared
            # branch whose rows all fall past the row limit is still shared.
            data["shared_branch_count"] = len({
                row["branch_key_hex"] for row in payload_rows if row["is_shared"]
            })
            # The same page size pages the branch rows, so a named word's
            # hundreds of branches are reachable rather than truncated away.
            branch_row_limit = request.filters.limit
            branch_row_offset = request.filters.branch_row_offset or 0
            data["branch_row_offset"] = branch_row_offset
            data["rows"] = (
                payload_rows[branch_row_offset:branch_row_offset + branch_row_limit]
                if branch_row_limit is not None
                else payload_rows[branch_row_offset:]
            )
        _mark_queue_opener_ok(report)
    except (sqlite3.Error, OSError) as error:
        _mark_queue_opener_error(report, error)
    finally:
        if timing_cache is not None:
            timing_cache.close()
        if queue is not None:
            queue.close()
    return report


def collect_overview_report(
    sources: ReportOpeners,
    request: ReportRequest | None = None,
) -> dict:
    if request is not None and request.report_kind not in ("auto", "overview"):
        raise ValueError(f"unsupported report kind: {request.report_kind}")
    generated_at = int(time.time())
    report = _report_envelope(
        "overview", sources, generated_at, _empty_data(), request=request
    )
    try:
        answer_words = load_word_list(sources.answer_list_path)
        answer_set = set(answer_words)
    except OSError as error:
        message = str(error)
        report["sources"]["queue"]["error"] = message
        report["sources"]["cache"]["error"] = message
    else:
        _queue_overview(sources, generated_at, answer_set, report)
        _cache_overview(sources, generated_at, answer_words, report)
    return report


def collect_report(sources: ReportOpeners, request: ReportRequest) -> dict:
    report = _collect_report_of_kind(sources, request)
    _attach_report_erd_fractions(report)
    return report


def _collect_report_of_kind(sources: ReportOpeners, request: ReportRequest) -> dict:
    if request.tree:
        if request.report_kind == "cache":
            raise ValueError("tree layout is unavailable for cache reports")
        return collect_tree_report(sources, request)
    report_kind = request.report_kind
    if report_kind == "auto":
        report_kind = {
            "root": "overview",
            "word": "word",
            "branch": "branch",
            "branch_reference": "branch",
        }.get(request.branch_target.kind)
    if report_kind == "overview":
        return collect_overview_report(sources, request)
    if report_kind == "word":
        return collect_word_report(sources, request)
    if report_kind == "branch":
        return collect_branch_report(sources, request)
    if report_kind == "queue":
        return collect_queue_report(sources, request)
    if report_kind == "workers":
        return collect_workers_report(sources, request)
    if report_kind == "cache":
        return collect_cache_report(sources, request)
    if report_kind == "hotspots":
        return collect_hotspot_report(sources, request)
    if report_kind == "work_distribution":
        return collect_work_distribution_report(sources, request)
    if report_kind == "leaderboard":
        return collect_leaderboard_report(sources, request)
    if report_kind == "openers":
        return collect_opener_report(sources, request)
    if report_kind == "word_progress":
        return collect_word_progress_report(sources, request)
    raise ValueError(f"unsupported report kind: {request.report_kind}")
