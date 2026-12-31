#!/usr/bin/env python3
"""Read-only HTTP adapter for shared ERD swarm reports."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
import re
import sys
import time
from threading import Event, Lock
from urllib.parse import parse_qs, urlsplit

from report_model import (
    BRANCH_STATUSES,
    BRANCH_WORKER_STATUSES,
    OVERVIEW_BRANCH_STATUSES,
    OVERVIEW_BRANCH_WORKER_STATUSES,
    applied_branch_filters,
    is_overview_request,
    GROUP_BY_STRATEGIES,
    SCHEMA_VERSION,
    OPENER_GROUP_BY_STRATEGIES,
    opener_completion_signal,
    OPENER_SORT_FIELDS,
    OPENER_STATES,
    TREE_CURSOR_PATTERN,
    ReportFilters,
    ReportRequest,
    ReportOpeners,
    collect_ambiguous_branch_reference_report,
    collect_report,
    parse_branch_filter,
    parse_report_branch_target,
    validate_report_request,
)
from runtime_paths import DEFAULT_CACHE_PATH, DEFAULT_QUEUE_PATH, ensure_runtime_dir


FIXTURE_FILENAMES = (
    "overview.json",
    "word.json",
    "branch.json",
    "tree.json",
    "queue.json",
    "queue-tree.json",
    "workers.json",
    "workers-tree.json",
    "cache.json",
    "hotspots.json",
    "work_distribution.json",
    "leaderboard.json",
    "leaderboard-word.json",
    "word_progress.json",
    "word_progress-inherited.json",
    "openers.json",
    "openers-word.json",
)
BOOLEAN_PARAMETERS = {"tree", "claims", "answers", "inherited_cost"}
INTEGER_PARAMETERS = {
    "minimum_answer_count", "maximum_answer_count", "budget", "priority",
    "limit", "epoch", "since_seconds", "sample_size", "opener_offset",
    "branch_row_offset",
}
SCALAR_PARAMETERS = {
    "branch_target", "sort", "group_by", "by", "worker", "branch_status",
    "branch_worker_status", "opener_state", "finalization_cursor", "tree_parent",
    "tree_cursor",
    *BOOLEAN_PARAMETERS,
    *INTEGER_PARAMETERS,
}
FINALIZATION_CURSOR_PATTERN = re.compile(r"(after|before):(\d+):(\d+)")
# Repeated, one per group: "<offset>:<group label>".  A label can hold a
# comma or a space ("[0, 1 hour)"), so the offset leads and the label is the
# rest of the value.
REPEATED_PARAMETERS = {"group_offset"}
GROUP_OFFSET_PATTERN = re.compile(r"(\d+):(.+)", re.DOTALL)
ALLOWED_PARAMETERS = SCALAR_PARAMETERS | REPEATED_PARAMETERS
SORT_FIELDS = {
    "default", "age", "size", "workers", "priority", "nodes", "slowest",
    *OPENER_SORT_FIELDS,
}
HOTSPOT_FIELDS = {
    "nodes", "age", "size", "workers", "priority", "slowest",
    "evaluated-candidates", "bulk-completed-candidates",
    "one-level-erd-prunes", "two-level-erd-prunes", "cut-reuse",
}
class InvalidRequest(ValueError):
    pass


class InFlightReport:
    """One report collection shared by concurrent identical requests."""

    def __init__(self):
        self.completed = Event()
        self.body = None
        self.error = None
        # False when the build recorded an error on one of its sources, which
        # `collect_leaderboard_report` does instead of raising.
        self.intact = False


#: Report kinds served from the revalidating cache.  A kind belongs here only
#: if its answer is a function of what `opener_completion_signal` covers — the
#: set of openers whose tree is finished.  The queue-backed reports are
#: deliberately absent: their subject is what the swarm is doing right now, so
#: serving one a few seconds old would make a liveness dashboard report a
#: liveness it no longer has.
REVALIDATED_REPORT_KINDS = frozenset({"leaderboard"})

#: How long a cached report may be served while its signal stands still.  The
#: signal names openers whose queue work finished, so a change reaching the
#: cache by another route — a repair, a reverification, an import — is
#: invisible to it; this bounds how long such a change can go unnoticed.  It is
#: a backstop for the rare case, not the mechanism: an opener completing is
#: caught within one poll.
REPORT_CACHE_MAX_AGE_SECONDS = 120

#: How many distinct revalidated bodies to hold.  The cache key is the request,
#: and a request carries a user-controlled `limit`, so distinct `?limit=` values
#: would otherwise each pin a multi-megabyte body for the life of the process.
#: A handful covers the limits one session actually uses.
REPORT_CACHE_MAX_ENTRIES = 8


class ReportHTTPServer(ThreadingHTTPServer):
    """A reader who closes the page mid-response is routine, not an error."""

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


@dataclass(frozen=True)
class ServerConfiguration:
    sources: ReportOpeners
    client_path: str
    fixture_directory: str | None = None
    fixtures: dict[str, dict] | None = None


def _single_value(parameters, name, default=None):
    values = parameters.get(name)
    if values is None:
        return default
    if len(values) != 1:
        raise InvalidRequest(f"parameter {name!r} may not be repeated")
    return values[0]


def _boolean_value(parameters, name, default=False):
    value = _single_value(parameters, name)
    if value is None:
        return default
    normalized = value.lower()
    if normalized in ("1", "true"):
        return True
    if normalized in ("0", "false"):
        return False
    raise InvalidRequest(f"parameter {name!r} must be 1, 0, true, or false")


def _integer_value(parameters, name):
    value = _single_value(parameters, name)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError as error:
        raise InvalidRequest(f"parameter {name!r} must be an integer") from error


def parse_report_request(path, query):
    explicit_kind = {
        "/api/view": "auto",
        "/api/view/queue": "queue",
        "/api/view/workers": "workers",
        "/api/view/cache": "cache",
        "/api/view/hotspots": "hotspots",
        "/api/view/work-distribution": "work_distribution",
        "/api/view/leaderboard": "leaderboard",
        "/api/view/openers": "openers",
        "/api/view/word-progress": "word_progress",
    }.get(path)
    if explicit_kind is None:
        raise KeyError(path)
    parameters = parse_qs(query, keep_blank_values=True)
    unknown = sorted(set(parameters) - ALLOWED_PARAMETERS)
    if unknown:
        raise InvalidRequest(f"unknown parameter {unknown[0]!r}")
    for name in SCALAR_PARAMETERS:
        _single_value(parameters, name)

    try:
        branch_target = parse_report_branch_target(_single_value(parameters, "branch_target"))
    except ValueError as error:
        raise InvalidRequest(str(error)) from error
    tree = _boolean_value(parameters, "tree")
    include_claims = _boolean_value(parameters, "claims")
    include_answers = _boolean_value(parameters, "answers")
    inherited_cost = _boolean_value(parameters, "inherited_cost")
    tree_parent = _single_value(parameters, "tree_parent", "")
    tree_cursor = _single_value(parameters, "tree_cursor")
    if (tree_parent or tree_cursor) and not tree:
        raise InvalidRequest("tree_parent and tree_cursor require tree")
    if tree_parent:
        try:
            tree_parent_target = parse_report_branch_target(tree_parent)
        except ValueError as error:
            raise InvalidRequest(str(error)) from error
        if tree_parent_target.kind != "branch":
            raise InvalidRequest("tree_parent must be a complete spine")
        tree_parent = " ".join(
            value for step in tree_parent_target.steps
            for value in (step.word.upper(), step.pattern)
        )
    if tree_cursor is not None and not TREE_CURSOR_PATTERN.fullmatch(tree_cursor):
        raise InvalidRequest("tree_cursor must name a tree page group")
    branch_status_value = _single_value(parameters, "branch_status")
    branch_worker_status_value = _single_value(parameters, "branch_worker_status")
    opener_state_value = _single_value(parameters, "opener_state")
    try:
        overview = is_overview_request(explicit_kind, branch_target.kind, tree)
        branch_statuses = (
            parse_branch_filter(
                branch_status_value, "branch status", BRANCH_STATUSES
            )
            if branch_status_value is not None
            else (OVERVIEW_BRANCH_STATUSES if overview else ())
        )
        branch_worker_statuses = (
            parse_branch_filter(
                branch_worker_status_value, "branch worker status",
                BRANCH_WORKER_STATUSES,
            )
            if branch_worker_status_value is not None
            else (OVERVIEW_BRANCH_WORKER_STATUSES if overview else ())
        )
        opener_states = (
            parse_branch_filter(opener_state_value, "opener state", OPENER_STATES)
            if opener_state_value is not None else ()
        )
    except ValueError as error:
        raise InvalidRequest(str(error)) from error

    integer_values = {
        name: _integer_value(parameters, name) for name in INTEGER_PARAMETERS
    }
    minimum_answer_count = integer_values["minimum_answer_count"]
    maximum_answer_count = integer_values["maximum_answer_count"]
    limit = integer_values["limit"]
    since_seconds = integer_values["since_seconds"]
    sample_size = integer_values["sample_size"]
    if limit is not None and limit < 1:
        raise InvalidRequest("limit must be at least 1")
    finalization_cursor_value = _single_value(parameters, "finalization_cursor")
    finalization_cursor_direction = None
    finalization_cursor_recorded_at = None
    finalization_cursor_id = None
    if finalization_cursor_value:
        match = FINALIZATION_CURSOR_PATTERN.fullmatch(finalization_cursor_value)
        if not match:
            raise InvalidRequest(
                "finalization_cursor must be '(after|before):<recorded_at>:<id>'"
            )
        finalization_cursor_direction = match.group(1)
        finalization_cursor_recorded_at = int(match.group(2))
        finalization_cursor_id = int(match.group(3))
    if since_seconds is not None and since_seconds < 1:
        raise InvalidRequest("since_seconds must be at least 1")
    if sample_size is not None and sample_size < 1:
        raise InvalidRequest("sample_size must be at least 1")
    if (
        minimum_answer_count is not None
        and maximum_answer_count is not None
        and minimum_answer_count > maximum_answer_count
    ):
        raise InvalidRequest(
            "minimum_answer_count cannot exceed maximum_answer_count"
        )
    sort = _single_value(parameters, "sort")
    if sort is not None and sort not in SORT_FIELDS:
        raise InvalidRequest(f"invalid sort field {sort!r}")
    group_by = _single_value(parameters, "group_by")
    if group_by is not None and group_by not in (
        set(GROUP_BY_STRATEGIES) | set(OPENER_GROUP_BY_STRATEGIES)
    ):
        raise InvalidRequest(f"invalid group_by field {group_by!r}")

    hotspot_field = _single_value(parameters, "by")
    historical_options_present = any(
        integer_values[name] is not None
        for name in ("epoch", "since_seconds", "sample_size")
    )
    if hotspot_field and explicit_kind != "hotspots":
        raise InvalidRequest("by requires the hotspots endpoint")
    # Both telemetry-backed reports are bounded by epoch, window, and sample
    # size; only hotspots chooses a ranking field.
    if historical_options_present and explicit_kind not in (
        "hotspots", "work_distribution"
    ):
        raise InvalidRequest(
            "epoch, since_seconds, and sample_size require the hotspots or "
            "work-distribution endpoint"
        )
    # The work distribution aggregates the whole epoch rather than sampling it,
    # so a sample bound here would be accepted and then never applied.
    if sample_size is not None and explicit_kind == "work_distribution":
        raise InvalidRequest("sample_size requires the hotspots endpoint")
    if hotspot_field is not None and hotspot_field not in HOTSPOT_FIELDS:
        raise InvalidRequest(f"invalid hotspot field {hotspot_field!r}")
    hotspot_field = hotspot_field or ("nodes" if explicit_kind == "hotspots" else None)
    if tree and explicit_kind in ("cache", "hotspots", "leaderboard", "openers",
                                 "work_distribution"):
        raise InvalidRequest(f"tree cannot be used with {explicit_kind}")
    worker_id = _single_value(parameters, "worker")
    if worker_id is not None and explicit_kind != "workers":
        raise InvalidRequest("worker requires the workers endpoint")
    if include_claims and (
        explicit_kind != "auto"
        or branch_target.kind not in ("branch", "branch_reference")
    ):
        raise InvalidRequest("claims requires a singular branch target")
    if include_answers and (
        tree
        or explicit_kind in ("queue", "workers", "work_distribution")
        or (explicit_kind == "auto" and branch_target.kind == "root")
    ):
        raise InvalidRequest("answers requires a word or branch report without tree")
    if explicit_kind == "hotspots" and limit is None:
        limit = 10

    group_offsets = []
    for value in parameters.get("group_offset", ()):
        match = GROUP_OFFSET_PATTERN.fullmatch(value)
        if not match:
            raise InvalidRequest(
                "group_offset must be '<offset>:<group label>'")
        group_offsets.append((match.group(2), int(match.group(1))))
    filters = ReportFilters(
        group_offsets=tuple(group_offsets),
        branch_statuses=branch_statuses,
        branch_worker_statuses=branch_worker_statuses,
        minimum_answer_count=minimum_answer_count,
        maximum_answer_count=maximum_answer_count,
        budget=integer_values["budget"],
        priority=integer_values["priority"],
        sort=sort,
        group_by=group_by,
        opener_states=opener_states,
        opener_offset=integer_values["opener_offset"],
        branch_row_offset=integer_values["branch_row_offset"],
        limit=limit,
        finalization_cursor_direction=finalization_cursor_direction,
        finalization_cursor_recorded_at=finalization_cursor_recorded_at,
        finalization_cursor_id=finalization_cursor_id,
    )
    request = ReportRequest(
        report_kind=explicit_kind,
        branch_target=branch_target,
        include_claims=include_claims,
        include_answers=include_answers,
        tree=tree,
        filters=applied_branch_filters(filters),
        worker_id=worker_id,
        hotspot_field=hotspot_field,
        epoch=integer_values["epoch"],
        tree_parent=tree_parent,
        tree_cursor=tree_cursor,
        since_seconds=(since_seconds if explicit_kind == "work_distribution"
                       else (since_seconds or 3600)),
        sample_size=(None if explicit_kind == "work_distribution"
                     else min(sample_size or 50_000, 1_000_000)),
        inherited_cost=inherited_cost,
    )
    try:
        validate_report_request(request)
    except ValueError as error:
        raise InvalidRequest(str(error)) from error
    return request


# A report that fills itself in progressively answers one request cheaply and
# a second one with the expensive part added.  Both shapes are real responses
# the client renders, so each needs its own fixture, named by suffixing the
# stage.  Add a report here when it grows a second stage; the client half is
# `attachProgressiveStage`.
PROGRESSIVE_STAGE_FLAGS = {"word_progress": (("inherited_cost", "inherited"),)}


def progressive_stage_suffix(request):
    """The fixture-name suffix naming the enrichments a request asked for."""
    return "".join(
        f"-{suffix}"
        for attribute, suffix in PROGRESSIVE_STAGE_FLAGS.get(request.report_kind, ())
        if getattr(request, attribute, False)
    )


def fixture_name_for_request(path, request):
    if path == "/api/view":
        if request.tree:
            return "tree.json"
        return {
            "root": "overview.json",
            "word": "word.json",
            "branch": "branch.json",
            "branch_reference": "branch.json",
        }[request.branch_target.kind]
    kind = request.report_kind
    if request.tree:
        return f"{kind}-tree.json"
    # The opener report lists a request's branches only once that request is
    # named, so the two shapes need two fixtures.
    if kind == "openers" and request.branch_target.kind == "word":
        return "openers-word.json"
    # The leaderboard carries one opener's response groups only once that
    # opener is named, for the same reason and with the same split.
    if kind == "leaderboard" and request.branch_target.kind == "word":
        return "leaderboard-word.json"
    return f"{kind}{progressive_stage_suffix(request)}.json"


def load_fixtures(directory):
    fixtures = {}
    for filename in FIXTURE_FILENAMES:
        with open(os.path.join(directory, filename), encoding="utf-8") as fixture_file:
            report = json.load(fixture_file)
        if report.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"fixture {filename!r} has schema version "
                f"{report.get('schema_version')!r}, expected {SCHEMA_VERSION}"
            )
        fixtures[filename] = report
    return fixtures


def make_handler(configuration):
    in_flight_reports = {}
    in_flight_lock = Lock()
    cached_reports = {}
    cached_reports_lock = Lock()

    def encode_report(report):
        return json.dumps(report, sort_keys=True).encode("utf-8")

    def report_is_intact(report):
        """True when no source the report consulted reported an error.

        `collect_leaderboard_report` catches its own SQLite and OS errors and
        returns an ordinary report with an empty ranking and the error recorded
        on the source, so a degraded build is a normal-looking 200.  Caching
        one would pin an empty leaderboard for as long as the entry lives,
        where before it was rebuilt on the next poll.  A source that was simply
        not consulted carries `ok: false` with no error, which is not a
        failure.
        """
        return not any(
            source.get("error")
            for source in (report.get("sources") or {}).values()
            if isinstance(source, dict)
        )

    def names_one_opener(request):
        """Is this a request for one opener's detail rather than the ranking?

        Such a request builds in milliseconds and is keyed by the word, so it
        belongs outside the revalidated cache on both counts: there is nothing
        to save, and the cache holds eight entries against a whole vocabulary
        of words.  Letting a few opened cards in would evict the ranking the
        reader is polling, and the next poll would rebuild it.
        """
        target = request.branch_target
        return target.kind == "word" and not target.steps

    def body_validator(body):
        """An entity tag naming these exact bytes.

        Hashing the representation is what makes the tag answer the question a
        conditional request asks -- "is what I hold still current?" -- rather
        than the different question the cache asks itself, which is whether a
        rebuild is worth doing.  A rebuild that produces identical bytes then
        still revalidates for free, and one that produces different bytes
        cannot be mistaken for it.

        Paid once per build, never per poll: the tag is stored beside the body
        it names.
        """
        return f'"{hashlib.blake2b(body, digest_size=16).hexdigest()}"'

    def store_cached_body(request, token, started_at, body):
        """Record a body under the token its build read, aged from its start.

        `started_at` is when the build began, not when it finished: the entry's
        age is meant to say how stale its *content* is, and the content is as
        old as the read that produced it.  Timing from completion would let a
        slow build's entry outlive its own staleness bound.

        Entries are bounded because the request is the key and a request
        carries a user-controlled `limit`: every distinct `?limit=` value is a
        separate multi-megabyte body, and expiry alone only stops an entry
        being reused, never removes it.  Expired entries go first, and the
        oldest go after that if the cap is still exceeded.
        """
        now = time.time()
        with cached_reports_lock:
            cached_reports[request] = (
                token, started_at, body, body_validator(body))
            for stale in [
                key for key, entry in cached_reports.items()
                if now - entry[1] > REPORT_CACHE_MAX_AGE_SECONDS
            ]:
                del cached_reports[stale]
            while len(cached_reports) > REPORT_CACHE_MAX_ENTRIES:
                oldest = min(cached_reports, key=lambda key: cached_reports[key][1])
                del cached_reports[oldest]

    def cached_report_body(request):
        """Serve a revalidated report kind, rebuilding only when it could differ.

        Rebuilding the leaderboard means rescreening the whole opener
        vocabulary; the signal that says whether the answer could have moved is
        two indexed counts.  Asking the cheap question on every request and the
        expensive one only when the answer changes is the whole point: an
        opener completes about every 27 minutes against a client that polls
        every two seconds.

        The encoded body is cached with the report, because re-encoding a
        multi-megabyte ranking on every poll is its own cost once the build is
        gone.

        Returns the body and a validator naming that body, not the signal the
        rebuild decision was made on.  The two are not the same question: the
        signal says whether the answer *could* have moved, and it is
        deliberately not exhaustive -- a repair, a reverification or an import
        changes the cache while completing no queue work, which is what
        REPORT_CACHE_MAX_AGE_SECONDS exists to catch.  A validator taken from
        the signal would go on matching across exactly those rebuilds, so a
        client would be told nothing had changed while holding a ranking the
        server had already replaced -- and with the queue stopped, forever.
        """
        token = opener_completion_signal(configuration.sources)
        started_at = time.time()
        if token is not None:
            with cached_reports_lock:
                entry = cached_reports.get(request)
            if (entry is not None and entry[0] == token
                    and time.time() - entry[1] <= REPORT_CACHE_MAX_AGE_SECONDS):
                return entry[2], entry[3]
        body = collect_report_once(request, token, started_at)
        return body, body_validator(body)

    def collect_report_once(request, token, started_at):
        """Collect `request` once, however many callers are waiting on it.

        **Only the caller that builds files the result**, under the token it
        read before starting.  A waiter receives a body built by someone else,
        from a read of the cache that may predate the waiter's own token — so a
        waiter filing under its own token would record a body older than the
        state that token names, and every later poll matching that token would
        be served it.  That inverts the one guarantee the design rests on: a
        stale signal must cost freshness, never correctness.

        Filing under the builder's token is conservative in the safe
        direction.  If the signal moves mid-build, the entry is filed under the
        older token, the next request misses, and the report is rebuilt.
        """
        with in_flight_lock:
            in_flight = in_flight_reports.get(request)
            if in_flight is None:
                in_flight = InFlightReport()
                in_flight_reports[request] = in_flight
                is_builder = True
            else:
                is_builder = False
        if is_builder:
            try:
                report = collect_report(configuration.sources, request)
                # This kind is not rebuilt on the poll, so its data is as old
                # as the last time the signal moved -- up to
                # REPORT_CACHE_MAX_AGE_SECONDS, and in practice as old as the
                # last opener to finish.  The client says so on screen rather
                # than letting a two-second poll imply a freshness the report
                # does not have.
                report["revalidated"] = True
                in_flight.body = encode_report(report)
                in_flight.intact = report_is_intact(report)
                # Published before the waiters are released and before the
                # in-flight marker is dropped, so no arriving request can find
                # neither.  Releasing first leaves a window in which the build
                # is finished, the marker is gone and the entry is not yet
                # stored, and a request landing there starts a second build of
                # a report that is already in hand.
                if token is not None and in_flight.intact:
                    store_cached_body(
                        request, token, started_at, in_flight.body)
            except Exception as error:
                in_flight.error = error
            finally:
                in_flight.completed.set()
                with in_flight_lock:
                    in_flight_reports.pop(request, None)
        else:
            in_flight.completed.wait()
        if in_flight.error is not None:
            raise in_flight.error
        return in_flight.body

    class ReportHandler(BaseHTTPRequestHandler):
        def log_message(self, _format, *_args):
            return

        def _write(self, status, content_type, body, extra_headers=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            for name, value in (extra_headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _not_modified(self, entity_tag):
            """304 with no body: the client already holds this exact report.

            Content-Length is deliberately absent -- a 304 carries no body, and
            sending a length for one confuses caches about what to expect.
            """
            self.send_response(304)
            self.send_header("ETag", entity_tag)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def _json(self, status, value, extra_headers=None):
            body = json.dumps(value, sort_keys=True).encode("utf-8")
            self._write(
                status, "application/json; charset=utf-8", body, extra_headers
            )

        def _error(self, status, kind, message, extra_headers=None):
            self._json(
                status, {"error": {"kind": kind, "message": message}},
                extra_headers,
            )

        def do_GET(self):
            if len(self.path.encode("utf-8")) > 8192:
                self._error(400, "invalid_request", "request target is too long")
                return
            target = urlsplit(self.path)
            if target.path in ("/", "/index.html"):
                try:
                    with open(configuration.client_path, "rb") as client_file:
                        body = client_file.read()
                except OSError:
                    self._error(500, "server_error", "browser client unavailable")
                    return
                self._write(200, "text/html; charset=utf-8", body)
                return
            try:
                request = parse_report_request(target.path, target.query)
            except KeyError:
                self._error(404, "not_found", "route not found")
                return
            except InvalidRequest as error:
                self._error(400, "invalid_request", str(error))
                return
            extra_headers = None
            try:
                if configuration.fixtures is not None:
                    body = encode_report(configuration.fixtures[
                        fixture_name_for_request(target.path, request)
                    ])
                elif (request.report_kind in REVALIDATED_REPORT_KINDS
                      and not names_one_opener(request)):
                    body, entity_tag = cached_report_body(request)
                    # A client holding these exact bytes needs nothing sent at
                    # all.  A leaderboard's answer changes when an opener
                    # completes -- about every 27 minutes -- against a client
                    # polling every two seconds, so this is the ordinary case
                    # rather than an optimisation for a rare one.
                    if self.headers.get("If-None-Match") == entity_tag:
                        self._not_modified(entity_tag)
                        return
                    extra_headers = {"ETag": entity_tag}
                else:
                    body = encode_report(
                        collect_report(configuration.sources, request))
            except ValueError as error:
                if hasattr(error, "candidates"):
                    report = collect_ambiguous_branch_reference_report(
                        configuration.sources, request, error
                    )
                    self._json(200, report)
                    return
                status = 404 if (
                    "not found" in str(error).lower()
                    or str(error).startswith("No queued or cached @")
                ) else 400
                kind = "not_found" if status == 404 else "invalid_request"
                self._error(status, kind, str(error))
                return
            except Exception:
                print("report server: report collection failed", file=sys.stderr)
                self._error(500, "server_error", "report collection failed")
                return
            self._write(200, "application/json; charset=utf-8", body,
                        extra_headers)

        def _method_not_allowed(self):
            self._error(
                405, "method_not_allowed", "only GET is allowed", {"Allow": "GET"}
            )

        do_POST = _method_not_allowed
        do_PUT = _method_not_allowed
        do_DELETE = _method_not_allowed
        do_PATCH = _method_not_allowed

    return ReportHandler


def build_configuration(queue_path, cache_path, fixture_directory=None):
    defaults = ReportOpeners.defaults()
    sources = ReportOpeners(
        queue_path=queue_path,
        cache_path=cache_path,
        answer_list_path=defaults.answer_list_path,
        candidate_list_path=defaults.candidate_list_path,
        telemetry_path=(
            defaults.telemetry_path if queue_path == defaults.queue_path else None
        ),
    )
    client_path = os.path.join(os.path.dirname(__file__), "report_client.html")
    fixtures = load_fixtures(fixture_directory) if fixture_directory else None
    return ServerConfiguration(
        sources, client_path, fixture_directory, fixtures
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="127.0.0.1", metavar="ADDRESS")
    parser.add_argument("--port", type=int, default=8765, metavar="PORT")
    parser.add_argument("--queue-path", default=DEFAULT_QUEUE_PATH, metavar="PATH")
    parser.add_argument("--cache-path", default=DEFAULT_CACHE_PATH, metavar="PATH")
    parser.add_argument("--fixture-directory", metavar="PATH")
    args = parser.parse_args()
    ensure_runtime_dir()
    configuration = build_configuration(
        args.queue_path, args.cache_path, args.fixture_directory
    )
    try:
        server = ReportHTTPServer(
            (args.bind, args.port), make_handler(configuration)
        )
    except OSError as e:
        if e.errno == errno.EADDRINUSE:
            print(
                f"Cannot start: {args.bind}:{args.port} is already in use by "
                f"another process. Only one report server may run at a time; "
                f"find and stop it before retrying.",
                file=sys.stderr,
            )
            sys.exit(1)
        raise
    print(f"Serving ERD reports on http://{args.bind}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
