"""Tests for the shared ERD swarm report model."""

import json
import os
import sqlite3
import tempfile
import time
from types import SimpleNamespace
import unittest

from tests.queue_invariants import add_second_request
from tests.tree_queue import (
    reference_layout_of_queue,
    tree_layout,
    write_tree_rows,
)
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import Mock, patch

from cache_sqlite import ScoreCache
from pattern_matrix import PatternMatrix
from erd_queue import ERDQueue
import erd_queue
import erd_search
import report_model
from report_model import (
    attach_erd_fractions,
    leaderboard_rows,
    breakdown_work_state,
    LEADERBOARD_NEIGHBOUR_COUNT,
    encode_candidate_bitmap,
    decode_candidate_bitmap,
    _worker_process_is_running,
    _normalize_worker,
    DEFAULT_QUEUE_ROW_LIMIT,
    DEFAULT_OVERVIEW_BRANCH_LIMIT,
    opener_completion_signal,
    _bucketed_collection_summary,
    NO_WORKER_STATUS_BUCKET,
    ReportFilters,
    ReportRequest,
    ReportOpeners,
    WORKER_LIVENESS_SECONDS,
    WORK_DISTRIBUTION_BAND_EDGE_SECONDS,
    collect_work_distribution_report,
    work_distribution_band_labels,
    _candidate_eta,
    _opener_group_key,
    _grouped_response_groups,
    _response_group_key,
    _response_group_rollup,
    _word_progress_estimate,
    validate_report_request,
    branch_reference,
    collect_overview_report,
    collect_report,
    collect_opener_report,
    collect_workers_report,
    normalize_worker_descent,
    parse_rich_spine,
    parse_report_branch_target,
    resolve_branch_reference,
)
from erd_reduction import (
    reduce_candidate_erd,
    reduce_opener,
    response_group_is_solved,
)
from wordle_engine import (
    _CEIL_EPS, ERD_ALL, GAME_GUESSES, ResponseCache, load_word_list,
)
from tests.opener_erds import store_opener_erds
from wordle_ui import fmt_pattern, parse_pattern


ANSWERS = ["salet", "crane", "nurdy", "khaki"]


class ReportModelTest(unittest.TestCase):
    def test_disk_fill_rate_uses_fresh_samples_and_rejects_flat_time(self):
        self.assertIsNone(report_model.disk_fill_rate([(0, 100)], 0))
        self.assertIsNone(report_model.disk_fill_rate([(0, 100), (0, 90)], 0))
        self.assertEqual(
            report_model.disk_fill_rate([(0, 100), (10, 80), (-1000, 1)], 10),
            2.0,
        )

    def test_request_validation_rejects_invalid_operator_combinations(self):
        root = parse_report_branch_target(None)
        cases = (
            (ReportRequest(report_kind="cache", tree=True), "cannot be used"),
            (ReportRequest(tree_parent="RAISE -----"), "require tree"),
            (ReportRequest(worker_id="w1"), "workers report"),
            (ReportRequest(report_kind="word_progress", branch_target=root), "requires a target"),
        )
        for request, message in cases:
            with self.subTest(request=request):
                with self.assertRaisesRegex(ValueError, message):
                    validate_report_request(request)

    def test_rich_spine_and_row_helpers_preserve_legacy_shapes(self):
        self.assertEqual(parse_rich_spine(None), [])
        parsed = parse_rich_spine("2:RAISE:-----/4→-y---/2")
        self.assertEqual(parsed, [(2, "RAISE", "-----", "4"), (None, None, "-y---", "2")])
        normalized = normalize_worker_descent(parsed, {"raise"})
        self.assertTrue(normalized[0]["word_is_answer"])
        self.assertFalse(normalized[1]["word_is_answer"])
        self.assertEqual(report_model._row_value(None, "missing", "fallback"), "fallback")
        self.assertEqual(report_model._row_value({}, "missing", "fallback"), "fallback")

    def test_branch_target_parser_rejects_invalid_reference_and_word_tokens(self):
        for target, message in (
            ("@xyz", "expected @"),
            ("toolong", "five-letter word"),
            ("raise wrong", "response pattern"),
        ):
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, message):
                    parse_report_branch_target(target)

    def test_request_validation_rejects_filter_scope_mismatches(self):
        word = parse_report_branch_target("raise")
        branch = parse_report_branch_target("raise -----")
        cases = (
            (ReportRequest(filters=ReportFilters(opener_states=("queued",))), "opener_state"),
            (ReportRequest(filters=ReportFilters(opener_offset=0)), "opener_offset"),
            (ReportRequest(filters=ReportFilters(sort="word")), "requires an opener"),
            (ReportRequest(branch_target=branch, filters=ReportFilters(branch_statuses=("unqueued",))), "unqueued"),
            (ReportRequest(report_kind="openers", branch_target=branch), "accepts only"),
        )
        for request, message in cases:
            with self.subTest(request=request):
                with self.assertRaisesRegex(ValueError, message):
                    validate_report_request(request)

    def test_filter_and_lifecycle_helpers_cover_normalization_and_errors(self):
        self.assertEqual(report_model.parse_branch_filter(" queued , done ", "status", ("queued", "done")), ("queued", "done"))
        self.assertEqual(report_model.parse_branch_filter("all", "status", ("queued",)), ())
        for value, message in (("", "comma"), ("all,queued", "combined"), ("nope", "unknown"), ("queued,queued", "duplicate")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, message):
                    report_model.parse_branch_filter(value, "status", ("queued",))
        filters = ReportFilters(branch_statuses=("done",), branch_worker_statuses=("active",))
        self.assertEqual(report_model.applied_branch_filters(filters).branch_worker_statuses, ())
        active = report_model.applied_branch_filters(
            replace(filters, branch_statuses=("evaluating",)))
        self.assertEqual(active.branch_worker_statuses, ("active",))
        self.assertEqual(report_model.branch_status_and_worker_status("pending", None, 0), ("queued", None))
        self.assertEqual(report_model.branch_status_and_worker_status(None, "open", 1), ("evaluating", "active"))
        self.assertEqual(report_model._response_group_key({}, "none"), (0, "all"))
        self.assertEqual(report_model._word_progress_group_state(
            {"answer_count": 3, "started": False},
            {"best_erd": 2, "max_remaining_depth": 3, "cache_state": "exact"}, 2), "solved")
        self.assertEqual(report_model._word_progress_group_state(
            {"answer_count": 3, "started": False},
            {"best_erd": None, "max_remaining_depth": None, "cache_state": "loss"}, 2), "loss")
        self.assertEqual(report_model.branch_status_and_worker_status(None, "finalized", 0), ("finalizing", "waiting"))

    def test_display_state_folds_provenance_into_one_word_without_losing_a_loss(self):
        display = report_model._word_progress_display_state
        # A group solved by this opener's own search is just solved; the two
        # cases where "solved" says least are named instead.
        self.assertEqual(display("solved", "worked"), "solved")
        self.assertEqual(display("solved", "inherited"), "inherited")
        self.assertEqual(display("solved", "trivial"), "trivial")
        # Nothing was recorded, so no payer is invented -- it is solved.
        self.assertEqual(display("solved", "unattributed"), "solved")
        # A proven dead end outranks how it was reached.  A one-answer group
        # with no budget left is a loss, not a triviality.
        self.assertEqual(display("loss", "trivial"), "loss")
        self.assertEqual(display("loss", "inherited"), "loss")
        # In-flight states pass through untouched.
        self.assertEqual(display("working", "worked"), "working")
        self.assertEqual(display("waiting", "none"), "waiting")
        self.assertLessEqual(
            {display(state, provenance)
             for state in report_model.WORD_PROGRESS_GROUP_STATES
             for provenance in report_model.WORD_PROGRESS_GROUP_PROVENANCES},
            set(report_model.WORD_PROGRESS_DISPLAY_STATES))

    def test_group_provenance_separates_who_solved_a_branch_from_whether_it_is_solved(self):
        provenance = report_model._word_progress_group_provenance
        worked = {"answer_count": 40, "started": True}
        idle = {"answer_count": 40, "started": False}
        # Work of this opener's own is `worked` whatever the log says, and a
        # branch reached twice from the same opener stays `worked`: attribution
        # names the opener, not the path that got there.
        self.assertEqual(provenance(worked, "solved", "TARSE ----- BLAND", "sater"),
                         ("worked", None))
        self.assertEqual(provenance(idle, "solved", "SATER -y--- LUBES", "sater"),
                         ("worked", None))
        self.assertEqual(provenance(idle, "solved", "SATER", "SaTeR"),
                         ("worked", None))
        # Another opener's spine names the payer.
        self.assertEqual(provenance(idle, "solved", "TARSE -----", "sater"),
                         ("inherited", "TARSE"))
        self.assertEqual(provenance(idle, "loss", "TASER --y-y", "sater"),
                         ("inherited", "TASER"))
        # One answer is played, not searched, so there was never work to
        # attribute — crediting an opener would invent a payer.
        self.assertEqual(provenance({"answer_count": 1, "started": False},
                                    "solved", "TARSE -----", "sater"),
                         ("trivial", None))
        # Solved with no finalization on record names no payer rather than
        # guessing one, and an unsolved group is not inherited at all.
        self.assertEqual(provenance(idle, "solved", None, "sater"),
                         ("unattributed", None))
        self.assertEqual(provenance(idle, "waiting", None, "sater"),
                         ("none", None))
        self.assertEqual(provenance(idle, "working", "TARSE -----", "sater"),
                         ("none", None))

    def test_branch_reference_resolution_and_ambiguity_report(self):
        key = ScoreCache.encode_subset(["salet", "crane"])
        queue = Mock()
        queue.branch_rows_for_reference_prefix.return_value = []
        cache = Mock()
        cache.branch_keys_for_reference_prefix.return_value = []
        with self.assertRaisesRegex(ValueError, "No queued"):
            resolve_branch_reference(queue, "abcd", cache)
        cache.branch_keys_for_reference_prefix.return_value = [key, b"other"]
        with self.assertRaisesRegex(ValueError, "ambiguous") as raised:
            resolve_branch_reference(queue, "abcd", cache)
        self.assertEqual(len(raised.exception.candidates), 2)

        request = ReportRequest(branch_target=parse_report_branch_target("@abcd"))
        error = ValueError("ambiguous")
        error.candidates = [{"branch_reference": "abcd", "branch_key": key, "spine": None}]
        base = {"sources": {"queue": {}, "cache": {}}}
        with (
            patch("report_model._decorative_answer_set", return_value={"salet", "crane"}),
            patch("report_model._semantic_report", side_effect=lambda *_args: {
                **base, "data": _args[4],
            }),
        ):
            report = report_model.collect_ambiguous_branch_reference_report(
                self.sources, request, error)
        self.assertEqual(report["data"]["candidates"][0]["answer_count"], 2)
        self.assertTrue(report["sources"]["queue"]["ok"])

    def test_openers_filter_offsets_and_sort_validation(self):
        for filters, message in (
            (ReportFilters(opener_offset=-1), "cannot be negative"),
            (ReportFilters(branch_row_offset=-1), "cannot be negative"),
            (ReportFilters(sort="nope"), "must be one"),
            (ReportFilters(group_offsets=(("queued", 1),)),
             "requires a grouped opener report"),
            (ReportFilters(group_by="state", opener_offset=0),
             "pages each group with group_offset"),
        ):
            with self.subTest(filters=filters):
                with self.assertRaisesRegex(ValueError, message):
                    validate_report_request(ReportRequest(report_kind="openers", filters=filters))
        allowed = ReportFilters(opener_offset=0, branch_row_offset=0, sort="word")
        validate_report_request(ReportRequest(report_kind="openers", filters=allowed))
        validate_report_request(ReportRequest(
            report_kind="openers",
            filters=ReportFilters(group_by="state",
                                  group_offsets=(("queued", 1),))))
        with self.assertRaisesRegex(ValueError, "grouped opener report"):
            validate_report_request(ReportRequest(
                report_kind="queue",
                filters=ReportFilters(group_offsets=(("queued", 1),))))

    def test_tree_layout_handles_empty_legacy_and_paged_topology(self):
        request = ReportRequest(
            report_kind="queue", tree=True,
            filters=ReportFilters(limit=1),
        )
        self.assertFalse(tree_layout([], request)["tree_available"])
        legacy_key = ScoreCache.encode_subset(["salet"])
        rows = [
            {
                "branch_key": legacy_key, "branch_key_hex": legacy_key.hex(),
                "budget": 4, "branch_status": "evaluating",
                "branch_worker_status": "active", "answer_count": 1,
                "worker_count": 2, "priority": 4,
                "completed_candidate_count": 2, "candidate_count": 3,
            },
            {
                "branch_key": ScoreCache.encode_subset(["crane"]),
                "branch_key_hex": ScoreCache.encode_subset(["crane"]).hex(),
                "spine": "RAISE ----- CRANE y----", "branch_status": "queued",
                "branch_worker_status": None, "answer_count": 1,
                "worker_count": 0, "priority": 2,
                "completed_candidate_count": 0, "candidate_count": 3,
            },
        ]
        layout = tree_layout(rows, request, ANSWERS)
        self.assertTrue(layout["tree_available"])
        self.assertEqual(layout["paging"]["next_cursor"], "unknown:1:" + legacy_key.hex())
        self.assertEqual(layout["nodes"][0]["guess_depth"], 1)
        second_page = tree_layout(
            rows, replace(request, tree_cursor=layout["paging"]["next_cursor"]),
            ANSWERS)
        self.assertEqual(second_page["paging"]["returned_group_count"], 1)

    def _tree_row(self, spine, words):
        key = ScoreCache.encode_subset(words)
        return {
            "branch_key": key, "branch_key_hex": key.hex(), "spine": spine,
            "branch_status": "queued", "branch_worker_status": None,
            "answer_count": len(words), "worker_count": 0, "priority": 1,
            "completed_candidate_count": 0, "candidate_count": 3,
        }

    def test_tree_nodes_count_their_own_children(self):
        rows = [
            self._tree_row("RAISE ----- CRANE y----", ["crane"]),
            self._tree_row("RAISE ----- SLATE -y---", ["salet"]),
            self._tree_row("RAISE -g---", ["nurdy"]),
        ]
        layout = tree_layout(
            rows, ReportRequest(report_kind="queue", tree=True), ANSWERS)
        counts = {node["spine"]: (node["child_count"], node["has_children"])
                  for node in layout["nodes"]}
        self.assertEqual(counts, {"RAISE -----": (2, True),
                                  "RAISE -g---": (0, False)})

    def test_a_tree_page_reads_only_its_own_words_branches(self):
        # The whole queue's tree runs to hundreds of thousands of nodes; a
        # page is chosen from the words beneath its node, and only the
        # page's words have their branches reduced.
        letters = "abcdefghijklmnopqrstuvwxyz"
        words = [a + b + c + "ed" for a in letters for b in letters
                 for c in letters[:6]][:400]
        rows = [self._tree_row(f"{word.upper()} ----- CRANE y----",
                               [word, "crane"]) for word in words]
        reduced = []
        original = ERDQueue.report_tree_child_nodes

        def recording(queue, filters=None, parent_path="", words=(),
                      generated_at=None):
            reduced.append(sorted(words))
            return original(queue, filters, parent_path, words, generated_at)

        def unread(*_args, **_kwargs):
            raise AssertionError("a tree page read every queue row")

        with (
            patch.object(ERDQueue, "report_tree_child_nodes", recording),
            patch.object(ERDQueue, "report_queue_rows", unread),
        ):
            layout = tree_layout(
                rows, ReportRequest(report_kind="queue", tree=True,
                                    filters=ReportFilters(limit=3)), ANSWERS)
        self.assertEqual(reduced, [sorted(words)[:3]])
        self.assertEqual(layout["paging"]["total_group_count"], 400)
        self.assertEqual([node["step"]["word"] for node in layout["nodes"]],
                         sorted(words)[:3])

    def test_historical_hotspot_reports_normalize_branch_keys(self):
        branch_key = ScoreCache.encode_subset(["salet"])
        queue = Mock(epoch=9)
        queue.report_hotspots.return_value = {
            "population": "candidate_claims", "epoch": 9, "since": 4,
            "sample_size": 10, "sampled_row_count": 1, "sample_truncated": False,
            "rows": [{"branch_key": branch_key, "best_guess": "salet"}],
        }
        request = ReportRequest(report_kind="hotspots", hotspot_field="cut-reuse")
        with patch("report_model._open_report_queue", return_value=queue):
            hotspots = report_model.collect_hotspot_report(self.sources, request)
        self.assertEqual(hotspots["data"]["rows"][0]["branch_key_hex"], branch_key.hex())

    def test_workers_report_filters_normalized_worker_rows(self):
        queue = Mock()
        queue.report_queue_rows.return_value = {"rows": [{
            "branch_key_hex": "0a", "branch_status": "evaluating",
            "branch_worker_status": "active",
        }]}
        queue.heartbeats_with_branch.return_value = [{"worker_id": "worker-2"}]
        worker = {
            "worker_id": "worker-2", "worker_number": "2",
            "branch_key_hex": "0a", "is_live": True, "updated_at": 1,
        }
        request = ReportRequest(report_kind="workers", worker_id="2")
        with (
            patch("report_model._open_report_queue", return_value=queue),
            patch("report_model._normalize_worker", return_value=worker),
            patch("report_model.worker_state", return_value="working"),
            patch("report_model.load_word_list", return_value=ANSWERS),
        ):
            report = collect_workers_report(self.sources, request)
        self.assertEqual(report["data"]["summary"]["worker_count"], 1)
        self.assertEqual(report["data"]["rows"][0]["state"], "working")

    def test_cache_report_collects_recent_cache_rows_without_a_live_queue(self):
        branch_key = ScoreCache.encode_subset(["salet"])
        cache = Mock()
        cache.report_recent_rows.return_value = [{
            "branch_key": branch_key, "best_guess": "salet",
        }]
        cache.erd_result_totals.return_value = {"counted_from_nothing": True}
        cache.exact_result_distribution.return_value = {
            "counted_from_nothing": True}
        cache.read_snapshot.return_value = nullcontext()
        cache.erd_report_summary.return_value = {"exact_branch_count": 1}
        cache.report_cache_distributions.return_value = {"answer_count": []}
        with (
            patch("report_model._open_report_queue", side_effect=sqlite3.OperationalError("queue offline")),
            patch("report_model.ScoreCache", return_value=cache),
            patch("report_model.load_word_list", return_value=ANSWERS),
        ):
            report = report_model.collect_cache_report(
                self.sources, ReportRequest(report_kind="cache"))
        self.assertEqual(report["sources"]["queue"]["error"], "queue offline")
        self.assertTrue(report["sources"]["cache"]["ok"])
        self.assertEqual(report["data"]["recent_rows"][0]["branch_reference"], branch_reference(branch_key))
        cache.close.assert_called_once()

    def test_cache_report_keeps_a_queue_report_when_cache_open_fails(self):
        queue = Mock()
        with (
            patch("report_model._open_report_queue", return_value=queue),
            patch("report_model.ScoreCache", side_effect=sqlite3.OperationalError("cache offline")),
            patch("report_model.load_word_list", return_value=ANSWERS),
        ):
            report = report_model.collect_cache_report(
                self.sources, ReportRequest(report_kind="cache"))
        self.assertTrue(report["sources"]["queue"]["ok"])
        self.assertEqual(report["sources"]["cache"]["error"], "cache offline")
        queue.close.assert_called_once()

    def test_cache_word_report_lists_response_group_cache_states(self):
        report = report_model.collect_cache_report(
            self.sources, ReportRequest(
                report_kind="cache", branch_target=parse_report_branch_target("RAISE")))
        self.assertTrue(report["sources"]["cache"]["ok"])
        self.assertGreater(report["data"]["summary"]["response_group_count"], 0)
        self.assertIn("branch_reference", report["data"]["rows"][0])

    def test_cache_branch_report_uses_the_spine_budget(self):
        report = report_model.collect_cache_report(
            self.sources, ReportRequest(
                report_kind="cache", branch_target=parse_report_branch_target("RAISE -----")))
        self.assertIn("cache", report["data"])
        self.assertIn("branch_reference", report["data"])

    def test_branch_report_places_a_worker_inside_its_bundle(self):
        now = int(time.time())
        branch_key = ScoreCache.encode_subset(ANSWERS[:3])
        queue = self._open_queue()
        queue.create_branch(
            branch_key, 3, 10, priority=9, opener="SALET",
            opener_pattern=0, budget=4, spine="SALET -----",
        )
        branch_id = queue._intern_branch(branch_key)
        # Best-first order disagrees with candidate-index order here, so the
        # reported position pins which one the report walks.
        for candidate_index, position in ((7, 30), (2, 31), (5, 32)):
            queue._conn.execute(
                "INSERT INTO candidate_claims (branch_id, idx, claimed_by, "
                "claimed_at, done, bundle_id, best_first_position) "
                "VALUES (?, ?, 'worker-2', ?, 0, 'worker-2:42:1', ?)",
                (branch_id, candidate_index, now, position),
            )
        queue.heartbeat(
            "worker-2", pid=42, current_branch_key=branch_key, n_words=3,
            started_at=now, claims_done=0, claim_idx=2, claim_started_at=now,
        )
        queue.close()
        request = ReportRequest(
            report_kind="branch",
            branch_target=parse_report_branch_target(
                "@" + branch_reference(branch_key)),
        )
        with patch("report_model.time.time", return_value=now):
            report = report_model.collect_branch_report(self.sources, request)
        progress = report["data"]["workers"][0]["bundle_progress"]
        self.assertEqual(progress["reported_position"], 2)
        self.assertEqual(progress["candidate_count"], 3)
        self.assertEqual(progress["completed_candidate_count"], 0)

    def test_branch_report_collects_an_unqueued_spine_without_creating_work(self):
        request = ReportRequest(
            report_kind="branch", branch_target=parse_report_branch_target("RAISE -----"),
            include_answers=True,
        )
        report = report_model.collect_branch_report(self.sources, request)
        self.assertIn(report["data"]["branch"]["branch_status"], ("done", "unqueued"))
        self.assertIsNone(report["data"]["queue"])
        self.assertTrue(report["sources"]["queue"]["ok"])

    def test_branch_reference_report_falls_back_to_cache_when_queue_is_unavailable(self):
        branch_key = ScoreCache.encode_subset(["salet"])
        cache = Mock()
        cache.report_branch_state.return_value = {
            "cache_state": "exact", "best_guess": "salet",
            "best_erd": 1.0, "max_remaining_depth": 1,
        }
        cache_class = Mock(return_value=cache)
        cache_class.encode_subset = ScoreCache.encode_subset
        cache_class.report_branch_state_without_rows.return_value = {
            "cache_state": "missing", "best_guess": None,
            "best_erd": None, "max_remaining_depth": None,
        }
        referenced_row = {"branch_key": branch_key}
        request = ReportRequest(
            report_kind="branch",
            branch_target=parse_report_branch_target("@" + branch_reference(branch_key)),
        )
        with (
            patch("report_model.ScoreCache", cache_class),
            patch("report_model._open_report_queue", side_effect=sqlite3.OperationalError("offline")),
            patch("report_model.resolve_branch_reference", return_value=referenced_row),
        ):
            report = report_model.collect_branch_report(self.sources, request)
        self.assertEqual(report["sources"]["queue"]["error"], "offline")
        self.assertEqual(report["data"]["cache"]["cache_state"], "exact")

    def test_branch_report_preserves_queue_data_when_cache_read_fails(self):
        request = ReportRequest(
            report_kind="branch", branch_target=parse_report_branch_target("RAISE -----"),
        )
        cache = Mock()
        cache.report_branch_state.side_effect = sqlite3.OperationalError("cache offline")
        cache_class = Mock(return_value=cache)
        cache_class.encode_subset = ScoreCache.encode_subset
        cache_class.report_branch_state_without_rows.return_value = {
            "cache_state": "missing", "best_guess": None,
            "best_erd": None, "max_remaining_depth": None,
        }
        with patch("report_model.ScoreCache", cache_class):
            report = report_model.collect_branch_report(self.sources, request)
        self.assertTrue(report["sources"]["queue"]["ok"])
        self.assertEqual(report["sources"]["cache"]["error"], "cache offline")

    def test_word_progress_report_handles_an_opener_without_started_work(self):
        report = report_model.collect_word_progress_report(
            self.sources, ReportRequest(
                report_kind="word_progress",
                branch_target=parse_report_branch_target("RAISE")))
        self.assertEqual(report["data"]["word"], "raise")
        self.assertEqual(report["data"]["estimate"], None)

    def test_opener_report_never_writes_the_timing_it_finds_missing(self):
        queue = Mock()
        queue.opener_rows.return_value = [
            {"opener": "raise", "state": "done", "open_branch_count": 0,
             "has_incomplete_request": 0}]
        queue.opener_membership_rows.return_value = []
        queue.completed_opener_timing.return_value = {
            "completed_at": 20, "first_created_at": 10,
            "worker_time_millis": 4, "telemetry_epochs": "2,4",
        }
        queue.branch_counts_by_group.return_value = {None: (0, 0)}
        queue.opener_worker_counts.return_value = {}
        queue.openers_finished_since.return_value = 0
        timing_cache = Mock()
        timing_cache.completed_opener_summary_map.return_value = {}
        payload = {"opener": "raise", "state": "complete", "branch_count": 0,
                   "completed_at": 20, "requested_priority": 0}
        with (
            patch("report_model._open_report_queue", return_value=queue),
            patch("report_model.ScoreCache", return_value=timing_cache),
            patch("report_model.load_word_list", return_value=ANSWERS),
            patch("report_model._opener_summary_payload", return_value=payload),
            patch("report_model._opener_erd_summaries", return_value={}),
        ):
            report = collect_opener_report(self.sources, ReportRequest(report_kind="openers"))
        timing_cache.write_completed_opener_summary.assert_not_called()
        self.assertEqual(report["data"]["summary"], [payload])

    def test_response_group_scale_skips_empty_and_unbuilt_matrices(self):
        self.assertIsNone(report_model._maximum_response_group_count(
            self.sources, ANSWERS, [], b"key", None))
        with patch("report_model.PatternMatrix.load_if_built", return_value=None):
            self.assertIsNone(report_model._maximum_response_group_count(
               self.sources, ANSWERS, ANSWERS, b"other", None))

    def test_opener_summary_and_group_helpers_cover_active_and_empty_states(self):
        row = {"opener": "raise", "branch_count": 3,
               "requested_priority": 4, "request_count": 1,
               "direct_branch_count": 2, "direct_done_branch_count": 1,
               "has_incomplete_request": 1, "has_active_request": 1,
               "started_at": 10}
        payload = report_model._opener_summary_payload(
            row, {"open_branch_count": 2, "worker_count": 1},
            {"completed_at": None, "elapsed_time_millis": None, "worker_time_millis": None},
            20, set(ANSWERS))
        self.assertEqual(payload["state"], "active")
        self.assertEqual(payload["elapsed_time_millis"], 10_000)
        # "raise" is not in ANSWERS: a queued opener need not itself be a
        # possible answer, and the payload must say so rather than guess.
        self.assertFalse(payload["opener_is_answer"])
        answer_payload = report_model._opener_summary_payload(
            {**row, "opener": "salet"}, {"open_branch_count": 2, "worker_count": 1},
            {"completed_at": None, "elapsed_time_millis": None, "worker_time_millis": None},
            20, set(ANSWERS))
        self.assertTrue(answer_payload["opener_is_answer"])
        self.assertEqual(report_model._opener_erd_sort_key({"opener": "raise"})[0], 3)
        self.assertEqual(report_model._duration_group_key(31 * 24 * 60 * 60 * 1000)[1], "[1 month, ∞)")
        self.assertEqual(report_model._opener_group_key(
            {"worker_count": 0}, "worker_presence", 0), (1, "no workers"))
        self.assertEqual(report_model._completed_at_group_key(None, 0), (5, "not completed"))
        self.assertEqual(report_model._opener_group_key(
            {"elapsed_time_millis": None}, "elapsed", 0), (5, "not completed"))

    def test_opener_membership_payload_preserves_shared_branch_context(self):
        branch_key = ScoreCache.encode_subset(["salet"])
        parent_key = ScoreCache.encode_subset(["crane"])
        row = {
            "branch_id": 3, "branch_key": branch_key, "parent_branch_key": parent_key,
            "opener_work_id": 7, "opener": "raise", "requested_priority": 4,
            "opener_state": "active", "opener_pattern": 0,
            "pending_status": "in_progress", "active_status": "open", "worker_count": 2,
            "branch_effective_priority": 6,
        }
        payload = report_model._opener_membership_payload(row, 2, set(ANSWERS))
        self.assertTrue(payload["is_shared"])
        self.assertEqual(payload["parent_branch_reference"], branch_reference(parent_key))
        # "raise" is not in ANSWERS here, matching the summary payload's
        # opener_is_answer contract above.
        self.assertFalse(payload["opener_is_answer"])
        answer_payload = report_model._opener_membership_payload(
            {**row, "opener": "salet"}, 2, set(ANSWERS))
        self.assertTrue(answer_payload["opener_is_answer"])

    def test_queue_and_current_hotspot_reports_normalize_rows(self):
        branch_key = ScoreCache.encode_subset(["salet"])
        queue = Mock(epoch=12)
        queue.report_queue_rows.return_value = {
            "summary": {
                "branch_count": 1,
                "branch_count_by_status": {"evaluating": 1},
                "branch_count_by_worker_status": {"active": 1},
            },
            "facet_counts": {
                "branch_status": {"queued": 0, "evaluating": 1,
                                  "finalizing": 0, "done": 0},
                "branch_worker_status": {"active": 1, "waiting": 0},
            },
            "matched_rows": 1,
            "rows": [{
                "branch_key": branch_key, "branch_status": "evaluating",
                "branch_worker_status": "active", "spine": "RAISE -----",
                "best_guess": "salet",
            }],
        }
        with patch("report_model._open_report_queue", return_value=queue):
            queue_report = report_model.collect_queue_report(
                self.sources, ReportRequest(report_kind="queue"))
        row = queue_report["data"]["rows"][0]
        self.assertEqual(row["branch_reference"], branch_reference(branch_key))
        self.assertTrue(row["best_guess_is_answer"])

        queue = Mock(epoch=12)
        queue.report_queue_rows.return_value = {
            "summary": {
                "branch_count": 1,
                "branch_count_by_status": {"evaluating": 1},
                "branch_count_by_worker_status": {"active": 1},
            },
            "facet_counts": {
                "branch_status": {"queued": 0, "evaluating": 1,
                                  "finalizing": 0, "done": 0},
                "branch_worker_status": {"active": 1, "waiting": 0},
            },
            "matched_rows": 1,
            "rows": [{
                "branch_key": branch_key, "branch_key_hex": branch_key.hex(),
                "branch_status": "evaluating", "branch_worker_status": "active",
                "spine": "RAISE -----", "best_guess": "salet",
            }],
        }
        with patch("report_model._open_report_queue", return_value=queue):
            hotspots = report_model.collect_hotspot_report(
                self.sources, ReportRequest(report_kind="hotspots", hotspot_field="nodes"))
        self.assertEqual(hotspots["data"]["population"], "current_queue_branches")
        self.assertEqual(len(hotspots["data"]["rows"]), 1)

    def test_tree_report_limits_rows_to_the_selected_worker(self):
        rows = [self._tree_row("SALET -----", ["salet"]),
                self._tree_row("CRANE -----", ["crane"])]
        queue = self._open_queue()
        write_tree_rows(queue, rows)
        queue.heartbeat("worker-2", 2, rows[0]["branch_key"], 1,
                        int(time.time()), 0)
        queue.heartbeat("worker-3", 3, rows[1]["branch_key"], 1,
                        int(time.time()), 0)
        queue.close()
        request = ReportRequest(report_kind="queue", tree=True, worker_id="2")
        with patch("report_model._decorative_answer_set",
                   return_value=set(ANSWERS)):
            report = report_model.collect_tree_report(self.sources, request)
        self.assertEqual([node["spine"] for node in report["data"]["nodes"]],
                         ["SALET -----"])
        self.assertEqual(report["data"]["nodes"][0]["worker_count"], 1)

    def test_workers_tree_holds_only_the_branches_workers_are_on(self):
        rows = [self._tree_row("SALET -----", ["salet"]),
                self._tree_row("CRANE -----", ["crane"]),
                self._tree_row("RAISE -----", ["raise"])]
        queue = self._open_queue()
        write_tree_rows(queue, rows)
        queue.heartbeat("worker-2", 2, rows[0]["branch_key"], 1,
                        int(time.time()), 0)
        queue.heartbeat("worker-3", 3, rows[2]["branch_key"], 1,
                        int(time.time()), 0)
        queue.close()
        request = ReportRequest(report_kind="workers", tree=True)
        with patch("report_model._decorative_answer_set",
                   return_value=set(ANSWERS)):
            report = report_model.collect_tree_report(self.sources, request)
        self.assertEqual(
            sorted(node["spine"] for node in report["data"]["nodes"]),
            ["RAISE -----", "SALET -----"])

    def test_workers_tree_with_no_workers_is_empty(self):
        queue = self._open_queue()
        write_tree_rows(queue, [self._tree_row("SALET -----", ["salet"])])
        queue.close()
        with patch("report_model._decorative_answer_set",
                   return_value=set(ANSWERS)):
            report = report_model.collect_tree_report(
                self.sources, ReportRequest(report_kind="workers", tree=True))
        self.assertEqual(report["data"]["nodes"], [])

    def test_a_word_tree_is_headed_by_the_word_and_nests_below_it(self):
        rows = [self._tree_row("SALET -----", ["salet"]),
                self._tree_row("SALET ----y", ["nurdy", "khaki"]),
                self._tree_row("SALET ----y CRANE -----", ["khaki"]),
                self._tree_row("CRANE -----", ["crane"])]
        request = ReportRequest(
            tree=True, branch_target=parse_report_branch_target("SALET"))
        layout = tree_layout(rows, request, ANSWERS)
        self.assertEqual(
            [(node["spine"], node["has_children"]) for node in layout["nodes"]],
            [("SALET -----", False), ("SALET ----y", True)])
        self.assertEqual(layout["paging"]["total_group_count"], 1)
        below = tree_layout(
            rows, replace(request, tree_parent="SALET ----y"), ANSWERS)
        self.assertEqual([node["spine"] for node in below["nodes"]],
                         ["SALET ----y CRANE -----"])

    def test_branch_target_queue_scopes_and_row_matching_cover_each_target_kind(self):
        branch_key = ScoreCache.encode_subset(["salet"])
        queue = Mock()
        queue.branch_rows_for_reference_prefix.return_value = [{
            "branch_key": branch_key, "spine": "RAISE -----",
        }]
        reference_target = parse_report_branch_target("@" + branch_reference(branch_key))
        scope, prefix = report_model._branch_target_queue_scope(reference_target, queue)
        self.assertEqual(scope["branch_key"], branch_key)
        self.assertEqual(prefix, "RAISE -----")
        word_target = parse_report_branch_target("RAISE")
        scope, prefix = report_model._branch_target_queue_scope(word_target)
        self.assertEqual(scope["opener"], "raise")
        self.assertEqual(prefix, "RAISE")
        self.assertTrue(report_model._row_matches_branch_target(
            {"spine": "RAISE ----- CRANE y----"}, word_target, prefix))
        branch_target = parse_report_branch_target("RAISE -----")
        self.assertTrue(report_model._row_matches_branch_target(
            {"spine": "RAISE ----- CRANE y----"}, branch_target, "RAISE -----"))
        self.assertTrue(report_model._row_matches_branch_target(
            {"branch_key": branch_key}, reference_target, ""))

    def test_report_dispatches_each_explicit_collection_kind(self):
        request = ReportRequest(report_kind="queue")
        with patch("report_model.collect_queue_report", return_value={"kind": "queue"}):
            self.assertEqual(collect_report(self.sources, request), {"kind": "queue"})
        for kind, function_name in (
            ("workers", "collect_workers_report"), ("cache", "collect_cache_report"),
            ("hotspots", "collect_hotspot_report"),
            ("work_distribution", "collect_work_distribution_report"),
            ("leaderboard", "collect_leaderboard_report"), ("openers", "collect_opener_report"),
            ("word_progress", "collect_word_progress_report"),
        ):
            with self.subTest(kind=kind), patch("report_model." + function_name,
                                                return_value={"kind": kind}):
                self.assertEqual(collect_report(
                    self.sources, ReportRequest(report_kind=kind)), {"kind": kind})
        with self.assertRaisesRegex(ValueError, "tree layout"):
            collect_report(self.sources, ReportRequest(report_kind="cache", tree=True))
        with patch("report_model.collect_overview_report", return_value={"kind": "overview"}):
            self.assertEqual(collect_report(self.sources, ReportRequest()), {"kind": "overview"})
        with patch("report_model.collect_word_report", return_value={"kind": "word"}):
            self.assertEqual(collect_report(self.sources, ReportRequest(
                branch_target=parse_report_branch_target("RAISE"))), {"kind": "word"})

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        directory = self.temporary_directory.name
        self.queue_path = os.path.join(directory, "queue.sqlite3")
        self.telemetry_path = os.path.join(directory, "telemetry.sqlite3")
        self.cache_path = os.path.join(directory, "cache.sqlite3")
        self.answer_list_path = os.path.join(directory, "answers.txt")
        self.candidate_list_path = os.path.join(directory, "candidates.txt")
        with open(self.answer_list_path, "w") as answer_file:
            answer_file.write("\n".join(ANSWERS) + "\n")
        with open(self.candidate_list_path, "w") as candidate_file:
            candidate_file.write("\n".join(ANSWERS + ["raise"]) + "\n")
        self.sources = ReportOpeners(
            queue_path=self.queue_path,
            cache_path=self.cache_path,
            answer_list_path=self.answer_list_path,
            candidate_list_path=self.candidate_list_path,
            telemetry_path=self.telemetry_path,
        )
        self._open_queue().close()
        # A report opens the cache read-only and so never creates it; by the
        # time a report is served, the swarm has.
        ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False).close()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _open_queue(self):
        return ERDQueue(self.queue_path, telemetry_path=self.telemetry_path)

    def test_candidate_eta_estimates_prune_checks_and_full_evaluations(self):
        eta = _candidate_eta(
            {"candidate_count": 1_000, "completed_candidate_count": 400},
            {
                "best_updated_at": 900,
                "window_started_at": 900,
                "inspected_candidate_count": 200,
                "pruned_candidate_count": 150,
                "inspection_worker_time_millis": 20_000,
                "evaluated_candidate_count": 50,
                "evaluation_worker_time_millis": 50_000,
            },
            live_worker_count=2,
            now=1_600,
        )
        self.assertEqual(eta["state"], "ready")
        self.assertEqual(eta["remaining_inspection_count"], 600)
        self.assertEqual(eta["expected_full_evaluation_count"], 150)
        self.assertEqual(eta["estimated_seconds"], 105)

    def test_candidate_eta_withholds_an_estimate_it_cannot_support(self):
        base = {
            "best_updated_at": 900, "window_started_at": 900,
            "inspected_candidate_count": 200, "pruned_candidate_count": 150,
            "inspection_worker_time_millis": 20_000,
            "evaluated_candidate_count": 50,
            "evaluation_worker_time_millis": 50_000,
        }
        work = {"candidate_count": 1_000, "completed_candidate_count": 400}

        def eta(payload=None, **sample):
            return _candidate_eta(
                payload or work, {**base, **sample},
                live_worker_count=2, now=1_600,
            )

        # Nothing left to evaluate is not a slow estimate, it is no estimate.
        self.assertIsNone(
            eta({"candidate_count": 400, "completed_candidate_count": 400})
        )
        # A timing the sample never observed would divide by zero, so the
        # estimate is withheld instead.
        for sample in (
            {"inspection_worker_time_millis": 0},
            {"evaluated_candidate_count": 0},
            {"inspected_candidate_count": 0, "pruned_candidate_count": 0,
             "evaluated_candidate_count": 0},
        ):
            with self.subTest(sample=sample):
                self.assertNotEqual(eta(**sample)["state"], "ready")

    def test_candidate_eta_expects_no_evaluations_when_every_check_prunes(self):
        eta = _candidate_eta(
            {"candidate_count": 1_000, "completed_candidate_count": 400},
            {
                "best_updated_at": 900, "window_started_at": 900,
                "inspected_candidate_count": 200,
                "pruned_candidate_count": 200,
                "inspection_worker_time_millis": 20_000,
                "evaluated_candidate_count": 50,
                "evaluation_worker_time_millis": 50_000,
            },
            live_worker_count=2, now=1_600,
        )
        self.assertEqual(eta["expected_full_evaluation_count"], 0)
        self.assertEqual(eta["state"], "ready")

    def test_candidate_eta_learns_after_a_new_best_erd(self):
        eta = _candidate_eta(
            {"candidate_count": 1_000, "completed_candidate_count": 400},
            {
                "best_updated_at": 1_000,
                "window_started_at": 1_000,
                "inspected_candidate_count": 99,
                "pruned_candidate_count": 99,
                "inspection_worker_time_millis": 9_900,
                "evaluated_candidate_count": 0,
                "evaluation_worker_time_millis": 0,
            },
            live_worker_count=2,
            now=1_119,
        )
        self.assertEqual(eta["state"], "learning")

    def test_candidate_eta_estimates_without_a_best_erd(self):
        eta = _candidate_eta(
            {"candidate_count": 100, "completed_candidate_count": 10},
            {
                "best_updated_at": None,
                "window_started_at": 1_000,
                "inspected_candidate_count": 0,
                "pruned_candidate_count": 0,
                "inspection_worker_time_millis": 0,
                "evaluated_candidate_count": 10,
                "evaluation_worker_time_millis": 20_000,
            },
            live_worker_count=2,
            now=1_200,
        )
        self.assertEqual(eta["state"], "rough")
        self.assertEqual(eta["remaining_inspection_count"], 0)
        self.assertEqual(eta["expected_full_evaluation_count"], 90)
        self.assertEqual(eta["estimated_seconds"], 90)

    def test_candidate_eta_scales_a_rough_sample_to_new_workers(self):
        eta = _candidate_eta(
            {"candidate_count": 100, "completed_candidate_count": 0},
            {
                "best_updated_at": 1_000,
                "window_started_at": 1_000,
                "inspected_candidate_count": 0,
                "pruned_candidate_count": 0,
                "inspection_worker_time_millis": 0,
                "evaluated_candidate_count": 10,
                "evaluation_worker_time_millis": 24_000,
                "evaluation_worker_time_millis_by_worker_count": {1: 24_000},
            },
            live_worker_count=4,
            now=1_200,
        )
        self.assertEqual(eta["state"], "rough")
        self.assertAlmostEqual(eta["estimated_seconds"], 240 / 1.97)
        self.assertTrue(eta["worker_count_changed"])
        self.assertEqual(eta["sample_worker_count"], 1)

    def test_candidate_eta_deflates_a_mixed_sample_at_each_worker_count(self):
        # 70% of the evaluation time was measured alone and 30% beside a
        # second worker, which a mean of 1.3 workers would misprice: speedup
        # is 1.0 at one worker and 1.64 at two, so the paired time ran at
        # 0.82 of one worker's efficiency.
        eta = _candidate_eta(
            {"candidate_count": 100, "completed_candidate_count": 0},
            {
                "best_updated_at": 1_000,
                "window_started_at": 1_000,
                "inspected_candidate_count": 10,
                "pruned_candidate_count": 5,
                "inspection_worker_time_millis": 10_000,
                "inspection_worker_time_millis_by_worker_count": {1: 10_000},
                "evaluated_candidate_count": 10,
                "evaluation_worker_time_millis": 20_000,
                "evaluation_worker_time_millis_by_worker_count": {
                    1: 14_000, 2: 6_000},
            },
            live_worker_count=1,
            now=1_200,
        )
        self.assertEqual(eta["state"], "rough")
        self.assertTrue(eta["worker_count_changed"])
        self.assertAlmostEqual(eta["sample_worker_count"], 36_000 / 30_000)
        inspection_seconds = 100 * 10_000 / 10 / 1000
        evaluation_seconds = 50 * 20_000 / 10 / 1000
        self.assertAlmostEqual(
            eta["estimated_seconds"],
            inspection_seconds + evaluation_seconds * (0.7 + 0.3 * 1.64 / 2),
        )

    def test_candidate_eta_reports_a_steady_sample_count_exactly(self):
        eta = _candidate_eta(
            {"candidate_count": 100, "completed_candidate_count": 0},
            {
                "best_updated_at": 1_000,
                "window_started_at": 1_000,
                "inspected_candidate_count": 0,
                "pruned_candidate_count": 0,
                "inspection_worker_time_millis": 0,
                "evaluated_candidate_count": 10,
                "evaluation_worker_time_millis": 24_000,
                "evaluation_worker_time_millis_by_worker_count": {2: 24_000},
            },
            live_worker_count=2,
            now=1_700,
        )
        self.assertEqual(eta["state"], "ready")
        self.assertFalse(eta["worker_count_changed"])
        self.assertEqual(eta["sample_worker_count"], 2)
        self.assertAlmostEqual(eta["estimated_seconds"], 240 / 2)

    def test_candidate_eta_does_not_scale_legacy_global_worker_counts(self):
        eta = _candidate_eta(
            {"candidate_count": 100, "completed_candidate_count": 0},
            {
                "best_updated_at": None,
                "window_started_at": 1_000,
                "inspected_candidate_count": 0,
                "pruned_candidate_count": 0,
                "inspection_worker_time_millis": 0,
                "evaluated_candidate_count": 10,
                "evaluation_worker_time_millis": 24_000,
                "evaluation_unknown_worker_count": 10,
            },
            live_worker_count=2,
            now=1_700,
        )
        self.assertEqual(eta["state"], "rough")
        self.assertFalse(eta["worker_count_changed"])
        self.assertFalse(eta["worker_count_sample_complete"])

    @staticmethod
    def _group(pattern, answer_count, best_erd, max_remaining_depth,
               cache_state="exact"):
        return {
            "pattern": pattern,
            "answer_count": answer_count,
            "best_erd": best_erd,
            "max_remaining_depth": max_remaining_depth,
            "cache_state": cache_state,
        }

    def test_reduce_candidate_erd_reduces_solved_groups_with_the_candidate_guess(self):
        summary = reduce_candidate_erd([
            self._group("-----", 8, 2.1, 3),
            self._group("----g", 2, 1.5, 2),
            self._group("ggggg", 1, None, None),
        ], 5)
        # 1 (the candidate's own guess) + weighted mean of remaining depth; the
        # all-green group is the candidate itself, contributing zero.
        self.assertEqual(summary["state"], "complete")
        self.assertAlmostEqual(summary["erd"], 1.0 + (8 * 2.1 + 2 * 1.5) / 11)
        self.assertEqual(summary["max_remaining_depth"], 4)
        self.assertEqual(summary["resolved_group_count"], 3)
        self.assertEqual(summary["response_group_count"], 3)

    def test_reduce_candidate_erd_is_pending_while_a_group_is_unsolved(self):
        summary = reduce_candidate_erd([
            self._group("-----", 8, 2.1, 3),
            self._group("y----", 5, None, None, cache_state="missing"),
            self._group("ggggg", 1, None, None),
        ], 5)
        self.assertEqual(summary["state"], "pending")
        self.assertIsNone(summary["erd"])
        self.assertIsNone(summary["max_remaining_depth"])
        self.assertEqual(summary["resolved_group_count"], 2)
        self.assertEqual(summary["infeasible_group_count"], 0)
        self.assertEqual(summary["response_group_count"], 3)

    def test_reduce_candidate_erd_is_infeasible_when_a_group_is_a_proven_loss(self):
        summary = reduce_candidate_erd([
            self._group("-----", 8, 2.1, 3),
            self._group("yy---", 5, None, None, cache_state="loss"),
            self._group("-y---", 3, None, None, cache_state="missing"),
        ], 5)
        # A proven loss has no finite line: infeasible, not pending, and it
        # dominates a still-unsolved group.
        self.assertEqual(summary["state"], "infeasible")
        self.assertIsNone(summary["erd"])
        self.assertIsNone(summary["max_remaining_depth"])
        self.assertEqual(summary["infeasible_group_count"], 1)

    def test_reduce_candidate_erd_solves_a_lone_survivor_in_one_more_guess(self):
        summary = reduce_candidate_erd([self._group("----y", 1, None, None)], 5)
        self.assertEqual(summary["state"], "complete")
        self.assertEqual(summary["erd"], 2.0)
        self.assertEqual(summary["max_remaining_depth"], 2)

    def test_reduce_candidate_erd_treats_erd_without_worst_case_as_pending(self):
        # An ERD present but no proven worst-case line cannot complete the reduction;
        # it must not crash the max() and must not read as complete.
        summary = reduce_candidate_erd([self._group("-----", 8, 2.1, None)], 5)
        self.assertEqual(summary["state"], "pending")
        self.assertIsNone(summary["max_remaining_depth"])

    def test_reduce_candidate_erd_lone_survivor_is_infeasible_with_no_guess_left(self):
        # A lone survivor needs one guess to play; at group_budget 0 there is no
        # guess left, so it is a proven loss — matching evaluate_candidate's
        # budget floor, checked before its n == 1 shortcut.
        summary = reduce_candidate_erd([self._group("----y", 1, None, None)], 0)
        self.assertEqual(summary["state"], "infeasible")
        self.assertEqual(summary["infeasible_group_count"], 1)
        # The all-green group was already solved by the guess that reached it,
        # so it stays complete even with no budget.
        solved = reduce_candidate_erd([self._group("ggggg", 1, None, None)], 0)
        self.assertEqual(solved["state"], "complete")
        self.assertEqual(solved["erd"], 1.0)

    # SALET against the 4-word fixture list splits into its own all-green
    # group plus three lone survivors: 1 + (0+1+1+1)/4 = 1.75.
    _SALET_GROUPS = [
        {"pattern": "ggggg", "answer_count": 1, "best_erd": None,
         "max_remaining_depth": None, "cache_state": "exact"},
        {"pattern": "-----", "answer_count": 1, "best_erd": None,
         "max_remaining_depth": None, "cache_state": "exact"},
        {"pattern": "-----", "answer_count": 1, "best_erd": None,
         "max_remaining_depth": None, "cache_state": "exact"},
        {"pattern": "-----", "answer_count": 1, "best_erd": None,
         "max_remaining_depth": None, "cache_state": "exact"},
    ]

    def test_reduce_candidate_erd_reduces_the_groups_it_is_handed(self):
        summary = reduce_candidate_erd(self._SALET_GROUPS, 5)
        self.assertEqual(summary["state"], "complete")
        self.assertAlmostEqual(summary["erd"], 1.75)
        self.assertEqual(summary["resolved_group_count"], 4)
        self.assertEqual(summary["response_group_count"], 4)

    def test_reduce_candidate_erd_holds_no_state_between_calls(self):
        # The reduction is a pure function of the groups handed to it.  Reducing a
        # candidate complete and then reducing the same candidate again with one
        # group unresolved must report the second answer, not the first: that
        # is the whole difference between deriving the value and memoising it.
        # The changed group holds two answers, so its state genuinely turns on
        # a cached branch result rather than on playing a lone survivor.
        groups = [self._group("ggggg", 1, None, None),
                  self._group("-----", 2, 1.5, 2)]
        complete = reduce_candidate_erd(groups, 5)
        self.assertEqual(complete["state"], "complete")
        self.assertAlmostEqual(complete["erd"], 2.0)
        degraded = reduce_candidate_erd(
            [groups[0],
             self._group("-----", 2, None, None, cache_state="missing")],
            5,
        )
        self.assertEqual(degraded["state"], "pending")
        self.assertIsNone(degraded["erd"])
        self.assertEqual(degraded["resolved_group_count"], 1)
        self.assertEqual(degraded["response_group_count"], 2)

    def _store_opener_reductions(self, sources, answers):
        """Store each finished opener's ERD, as the swarm does at completion."""
        store_opener_erds(sources.cache_path, answers, sources.candidate_list_path)

    def _standing_sources(self):
        """Three openers that complete, and one that does not.

        CRANE and SLATE are answers, so each splits the pair into an all-green
        group and a lone survivor and reduces to 1.5; RAISE separates them into
        two lone survivors and reduces to 2.0.  HOWDY collides both answers into
        one group no branch result settles, so it stays pending.  CRANE and
        SLATE therefore tie on ERD and on worst-case line, which is the only
        shape that exercises the ranking's word-level tiebreak.
        """
        answers = ["crane", "slate"]
        return answers, self._leaderboard_sources(
            answers, ["crane", "slate", "raise", "howdy"])

    def _standing_for(self, sources, word):
        return collect_report(sources, ReportRequest(
            report_kind="leaderboard",
            branch_target=parse_report_branch_target(word),
        ))["data"]["standing"]

    def test_a_named_opener_carries_where_it_stands(self):
        # The lookup's whole point: naming one word answers where it stands
        # without the ranking being built, so the response holds no columns
        # for the vocabulary and the ERD arrives exactly.
        answers, sources = self._standing_sources()
        self._store_opener_reductions(sources, answers)
        data = collect_report(sources, ReportRequest(
            report_kind="leaderboard",
            branch_target=parse_report_branch_target("raise"),
        ))["data"]
        self.assertNotIn("columns", data)
        standing = data["standing"]
        self.assertEqual(standing["state"], "complete")
        self.assertEqual(standing["rank"], 3)
        self.assertEqual(standing["ranked_total"], 3)
        self.assertEqual(
            standing["erd_numerator"] / standing["erd_denominator"], 2.0)
        self.assertEqual(standing["erd_denominator"], len(answers))
        self.assertEqual(standing["percentile"], 0.0)

    def _record_history(self, sources, answers, opener, completions):
        cache = ScoreCache(sources.cache_path, answers, checkpoint_on_close=False)
        try:
            for completed_at, total_guesses, max_remaining_depth, epochs in (
                    completions):
                cache.record_opener_erd_history(
                    opener, ERD_ALL, completed_at, total_guesses, len(answers),
                    max_remaining_depth, 2, epochs)
        finally:
            cache.close()

    def test_a_standing_carries_each_completion_and_what_changed(self):
        answers, sources = self._standing_sources()
        self._store_opener_reductions(sources, answers)
        self._record_history(sources, answers, "raise",
                             [(200, 4, 2, (27,)), (100, 5, 3, (25, 26))])

        history = self._standing_for(sources, "raise")["history"]

        self.assertEqual(
            [(row["completed_at"], row["erd_numerator"],
              row["erd_denominator"], row["max_remaining_depth"],
              row["telemetry_epochs"]) for row in history],
            [(100, 5, 2, 3, [25, 26]), (200, 4, 2, 2, [27])])
        self.assertEqual([row["total_guesses_change"] for row in history],
                         [None, -1])
        self.assertEqual([row["max_remaining_depth_change"] for row in history],
                         [None, -1])

    def test_an_opener_not_yet_finished_again_still_shows_its_history(self):
        answers, sources = self._standing_sources()
        self._store_opener_reductions(sources, answers)
        self._record_history(sources, answers, "howdy", [(100, 6, 3, (26,))])

        standing = self._standing_for(sources, "howdy")

        self.assertEqual(standing["state"], "pending")
        self.assertEqual([row["erd_numerator"] for row in standing["history"]],
                         [6])

    def test_a_cache_from_before_the_history_still_ranks_and_answers(self):
        answers, sources = self._standing_sources()
        self._store_opener_reductions(sources, answers)
        connection = sqlite3.connect(sources.cache_path)
        connection.execute("DROP TABLE opener_erd_history")
        connection.commit()
        connection.close()

        data = collect_report(
            sources, ReportRequest(report_kind="leaderboard"))["data"]
        standing = self._standing_for(sources, "raise")

        self.assertEqual(data["counts"]["complete"], 3)
        self.assertEqual(data["changed_opener_count"], 0)
        self.assertEqual(standing["state"], "complete")
        self.assertEqual(standing["history"], [])

    def test_the_ranking_counts_openers_whose_completions_disagree(self):
        answers, sources = self._standing_sources()
        self._store_opener_reductions(sources, answers)
        self._record_history(sources, answers, "raise",
                             [(100, 5, 3, ()), (200, 4, 3, ())])
        self._record_history(sources, answers, "crane",
                             [(100, 3, 2, ()), (200, 3, 2, ())])

        data = collect_report(
            sources, ReportRequest(report_kind="leaderboard"))["data"]

        self.assertEqual(data["changed_opener_count"], 1)

    def test_a_standing_rank_is_the_position_the_ranking_puts_the_word_at(self):
        # Rank is counted in SQL over stored reductions while the ranking is sorted
        # in Python over freshly reduced ones.  Those are two orderings of the
        # same triple, and a lookup is only worth anything if they agree -- so
        # every ranked opener is looked up and checked against its own row.
        _answers, sources = self._standing_sources()
        self._store_opener_reductions(sources, _answers)
        data = collect_report(
            sources, ReportRequest(report_kind="leaderboard"))["data"]
        ranking = leaderboard_rows(data)
        self.assertEqual([row["word"] for row in ranking],
                         ["crane", "slate", "raise"])
        for row in ranking:
            standing = self._standing_for(sources, row["word"])
            self.assertEqual(standing["rank"], row["rank"], row["word"])
            self.assertEqual(standing["ranked_total"], len(ranking))
            self.assertEqual(standing["erd_numerator"], row["erd_numerator"])

    def test_a_standing_neighbourhood_carries_the_ranks_it_was_cut_from(self):
        # The window is a slice out of the middle of the ranking, and rank is
        # implicit in the order of the columns, so it has to say where its
        # order starts.  The looked-up opener is a row inside its own window
        # rather than a figure beside it, because numbering rows either side
        # of a gap across the gap is what `first_rank` alone cannot express.
        #
        # This fixture's window is the whole ranking, so it pins the position
        # and the marker but not the offset -- a reader numbering every window
        # from 1 still passes here.  The bounded-window test is what catches
        # that, because its window starts partway down.
        _answers, sources = self._standing_sources()
        self._store_opener_reductions(sources, _answers)
        for word, position in (("crane", 0), ("slate", 1), ("raise", 2)):
            standing = self._standing_for(sources, word)
            rows = leaderboard_rows({"columns": standing["neighbourhood"]})
            self.assertEqual([row["word"] for row in rows],
                             ["crane", "slate", "raise"], word)
            self.assertEqual([row["rank"] for row in rows], [1, 2, 3], word)
            self.assertEqual(standing["position"], position)
            self.assertEqual(rows[standing["position"]]["word"], word)
            self.assertEqual(rows[standing["position"]]["rank"],
                             standing["rank"])

    def test_a_standing_window_is_bounded_either_side_of_the_word(self):
        # The window exists so the answer stays small whatever the vocabulary
        # does, so it is capped on both sides rather than running to the top
        # of the ranking.
        answers = ["crane", "slate"]
        candidates = ["crane", "slate", "raise", "aisle", "ariel", "irate",
                      "retia", "terai", "arise", "serai", "easel", "aesir"]
        sources = self._leaderboard_sources(answers, candidates)
        self._store_opener_reductions(sources, answers)
        data = collect_report(
            sources, ReportRequest(report_kind="leaderboard"))["data"]
        ranking = leaderboard_rows(data)
        self.assertGreater(len(ranking), 2 * LEADERBOARD_NEIGHBOUR_COUNT + 1)
        last = ranking[-1]["word"]
        standing = self._standing_for(sources, last)
        rows = leaderboard_rows({"columns": standing["neighbourhood"]})
        self.assertEqual(len(rows), LEADERBOARD_NEIGHBOUR_COUNT + 1)
        self.assertEqual(standing["position"], LEADERBOARD_NEIGHBOUR_COUNT)
        self.assertEqual(rows[-1]["word"], last)
        self.assertEqual(rows[-1]["rank"], len(ranking))

    def test_a_standing_counts_its_rank_and_its_field_in_one_snapshot(self):
        """The four reads describe one field, so they read one version of it.

        A leaderboard build stores and deletes reductions against the same cache a
        detail request is served from.  Counted in separate autocommit
        statements, a rank taken over a larger field can be reported beside a
        total taken over a smaller one -- a place past the end of the ranking
        it claims to be in.
        """
        answers = ["crane", "slate"]
        candidates = ["crane", "slate", "raise", "aisle", "ariel", "irate",
                      "retia", "terai", "arise", "serai"]
        sources = self._leaderboard_sources(answers, candidates)
        self._store_opener_reductions(sources, answers)
        ranking = leaderboard_rows(collect_report(
            sources, ReportRequest(report_kind="leaderboard"))["data"])
        self.assertGreater(len(ranking), 4)
        last = ranking[-1]

        cache = ScoreCache(sources.cache_path, answers,
                           checkpoint_on_close=False)
        self.addCleanup(cache.close)
        writer = ScoreCache(sources.cache_path, answers,
                            checkpoint_on_close=False)
        self.addCleanup(writer.close)
        dropped = [row["word"] for row in ranking[:-1]][:3]

        class DeleteBeforeTheSecondCount:
            """Drop reductions between the rank count and the field count."""

            def __init__(self, connection, on_second_count):
                self._connection = connection
                self._on_second_count = on_second_count
                self._counts = 0

            def execute(self, statement, *arguments):
                if "COUNT(*)" in statement:
                    self._counts += 1
                    if self._counts == 2:
                        self._on_second_count()
                return self._connection.execute(statement, *arguments)

            def __getattr__(self, name):
                return getattr(self._connection, name)

        cache._conn = DeleteBeforeTheSecondCount(
            cache._conn, lambda: [writer.delete_opener_erd(word, ERD_ALL)
                                  for word in dropped])
        standing = cache.opener_standing(
            ERD_ALL, last["word"], last["erd"],
            last["max_remaining_depth"], LEADERBOARD_NEIGHBOUR_COUNT)
        self.assertEqual(standing["rank"], len(ranking))
        self.assertEqual(standing["ranked_total"], len(ranking))
        self.assertLessEqual(standing["rank"], standing["ranked_total"])
        # The snapshot held, so the window is still the tail of the ranking
        # the rank was counted in.
        window = ([word for _erd, _depth, word in standing["above"]]
                  + [last["word"]])
        self.assertEqual(
            window, [row["word"] for row in ranking[-len(window):]])

    def test_a_word_outside_the_vocabulary_is_absent_not_unfinished(self):
        # "No such candidate" and "still being solved" are different answers,
        # and a lookup that gave both the same one would have a reader waiting
        # for a sweep to reach a word it will never reach.
        _answers, sources = self._standing_sources()
        standing = self._standing_for(sources, "zzzzz")
        self.assertFalse(standing["available"])
        self.assertEqual(standing["state"], "absent")
        self.assertNotIn("ranked_total", standing)

    def test_an_unfinished_opener_names_its_state_and_the_field_it_is_not_in(self):
        # HOWDY is a real candidate whose tree is unfinished, which is the
        # ordinary case while a sweep runs.  It reports that it is pending
        # and how large the ranked field already is, so the answer is "not yet,
        # and here is how far along the sweep is" rather than a bare refusal.
        _answers, sources = self._standing_sources()
        self._store_opener_reductions(sources, _answers)
        standing = self._standing_for(sources, "howdy")
        self.assertFalse(standing["available"])
        self.assertEqual(standing["state"], "pending")
        self.assertEqual(standing["ranked_total"], 3)

    def test_a_standing_on_a_cache_with_no_finished_opener_reports_an_empty_field(self):
        # Before the swarm has finished any opener the field is empty, and a
        # candidate is pending in a ranked field of none.
        _answers, sources = self._standing_sources()
        standing = self._standing_for(sources, "raise")
        self.assertEqual(standing["state"], "pending")
        self.assertEqual(standing["ranked_total"], 0)

    def test_collect_word_report_populates_candidate_erd_summary(self):
        request = ReportRequest(
            branch_target=parse_report_branch_target("salet"),
        )
        report = collect_report(self.sources, request)
        summary = report["data"]["erd_summary"]
        self.assertEqual(set(summary), {
            "state", "erd", "max_remaining_depth", "resolved_group_count",
            "infeasible_group_count", "response_group_count",
            "erd_numerator", "erd_denominator",
        })
        self.assertIn(summary["state"], {"complete", "pending", "infeasible"})
        # The reduction walks every response group, not the filtered/limited view.
        self.assertEqual(
            summary["response_group_count"],
            report["data"]["response_group_counts"]["response_group_count"],
        )

    def test_collect_word_report_reduces_candidate_erd_below_the_root(self):
        # A one-step spine: SALET/-y--- leaves {khaki}, and CRANE is the
        # candidate reduced at guess_depth 1.  The reduction measures depth from this
        # branch, not from the root — CRANE splits {khaki} into a lone survivor,
        # so its ERD is 2.0 (play CRANE, then khaki), not the 3.0 a
        # depth-from-root reduction would give (SALET, CRANE, khaki).
        request = ReportRequest(
            branch_target=parse_report_branch_target("salet -y--- crane"),
        )
        report = collect_report(self.sources, request)
        context = report["data"]["context"]
        self.assertEqual(context["guess_depth"], 1)
        # The branch answer set is smaller than the full list.
        self.assertLess(context["answer_count"], len(ANSWERS))
        summary = report["data"]["erd_summary"]
        self.assertEqual(summary["state"], "complete")
        self.assertEqual(summary["erd"], 2.0)
        # Over this branch's own answers, not the root's.
        self.assertEqual(
            (summary["erd_numerator"], summary["erd_denominator"]),
            (2 * context["answer_count"], context["answer_count"]))
        self.assertLessEqual(summary["erd"], GAME_GUESSES - context["guess_depth"])
        self.assertEqual(
            summary["response_group_count"],
            report["data"]["response_group_counts"]["response_group_count"],
        )

    def test_word_report_states_each_erd_over_its_own_branch(self):
        # The word's ERD is over the branch it is played from -- the whole
        # answer list at the root -- and each response group's over that
        # group's own answers.  NURDY splits the four answers into itself,
        # one other singleton, and a pair, cached here at 3/2.
        pair = next(
            words for words in ResponseCache(ANSWERS, score_cache=None)
            .group_words("nurdy", ANSWERS).values() if len(words) == 2)
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        cache._conn.execute(
            "INSERT INTO branch_best_by_policy (branch_key, policy, "
            " answer_list_id, best_guess, best_score, max_depth, solve_budget, "
            " updated_at) VALUES (?, ?, ?, ?, 1.5, 2, NULL, ?)",
            (ScoreCache.encode_subset(pair), ERD_ALL, cache.answer_list_id,
             pair[0], int(time.time())))
        cache._conn.commit()
        cache.close()

        report = collect_report(self.sources, ReportRequest(
            branch_target=parse_report_branch_target("nurdy"),
        ))
        summary = report["data"]["erd_summary"]
        # One guess, then 0 + 1 + 3 more guesses across the four answers.
        self.assertEqual(
            (summary["state"], summary["erd"],
             summary["erd_numerator"], summary["erd_denominator"]),
            ("complete", 2.0, 8, 4))
        group = next(row for row in report["data"]["response_groups"]
                     if row["answer_count"] == 2)
        self.assertEqual(
            (group["best_erd"], group["best_erd_numerator"],
             group["best_erd_denominator"]), (1.5, 3, 2))

    def test_queue_and_branch_reports_carry_the_incumbent_and_ceiling_exactly(self):
        # A ceiling carries the solver's padding above its lattice point, and
        # the report names the point beneath it.
        branch_words = ANSWERS[1:]
        branch_key = ScoreCache.encode_subset(branch_words)
        queue = self._open_queue()
        queue.create_branch(branch_key, len(branch_words), 5, budget=4,
                            ceiling=7 / 3 + _CEIL_EPS)
        queue.update_branch_best(branch_key, "crane", 5 / 3, 2, budget=4)
        queue.close()

        overview = collect_report(self.sources, ReportRequest(
            report_kind="overview",
            filters=ReportFilters(branch_statuses=("evaluating", "queued", "done")),
        ))
        branch = collect_report(self.sources, ReportRequest(
            report_kind="branch",
            branch_target=parse_report_branch_target(
                "@" + branch_reference(branch_key)),
        ))

        exact = {
            "best_erd_numerator": 5, "best_erd_denominator": 3,
            "ceiling_numerator": 7, "ceiling_denominator": 3,
        }
        row = next(row for row in overview["data"]["branches"]
                   if row["branch_key_hex"] == branch_key.hex())
        self.assertEqual({key: row[key] for key in exact}, exact)
        self.assertEqual(
            {key: branch["data"]["queue"][key] for key in exact}, exact)

    def test_reports_live_owner_priority_for_stale_promoted_branch(self):
        response_groups = ResponseCache(ANSWERS).group_words("salet", ANSWERS)
        pattern, branch_words = next(iter(response_groups.items()))
        branch_key = ScoreCache.encode_subset(branch_words)
        queue = self._open_queue()
        queue.add_pending_many([
            (branch_key, len(branch_words), 9, "salet", pattern),
        ])
        claimed = queue.claim_next("worker-0")
        queue.create_branch(
            branch_key, len(branch_words), 5, priority=1_000_001,
            opener="salet", opener_pattern=pattern,
            opener_work_id=claimed["opener_work_id"],
        )
        queue.close()

        overview = collect_overview_report(self.sources)
        word = collect_report(self.sources, ReportRequest(
            branch_target=parse_report_branch_target("salet"),
        ))
        branch = collect_report(self.sources, ReportRequest(
            report_kind="branch",
            branch_target=parse_report_branch_target(
                "@" + branch_reference(branch_key)),
        ))

        self.assertEqual(overview["data"]["branches"][0]["priority"], 9)
        self.assertEqual(
            next(row for row in word["data"]["response_groups"]
                 if row["priority"] is not None)["priority"], 9)
        self.assertEqual(branch["data"]["queue"]["priority"], 9)

    def test_response_group_key_orders_status_by_lifecycle(self):
        order = [
            _response_group_key({"branch_status": status}, "status")[0]
            for status in ("unqueued", "queued", "evaluating", "finalizing", "done")
        ]
        self.assertEqual(order, sorted(order))

    def test_overview_pages_the_branches_a_filter_matches(self):
        # Asking for every status matches every branch the queue holds, which
        # at a whole sweep's depth is 607,750 branches and 805 MB of JSON.
        extra = 50
        queue = self._open_queue()
        queue.add_pending_many([
            (f"branch-{index}".encode(), 3, 9, "salet", 0)
            for index in range(DEFAULT_OVERVIEW_BRANCH_LIMIT + extra)
        ])
        queue.close()

        def branches(**filter_values):
            data = collect_overview_report(self.sources, ReportRequest(
                report_kind="overview", filters=ReportFilters(**filter_values),
            ))["data"]
            return len(data["branches"]), data["matched_branch_count"]

        total = DEFAULT_OVERVIEW_BRANCH_LIMIT + extra
        self.assertEqual(branches(), (DEFAULT_OVERVIEW_BRANCH_LIMIT, total))
        self.assertEqual(branches(limit=7), (7, total))
        self.assertEqual(branches(limit=total + 100), (total, total))

    def test_overview_includes_recent_finalization_after_active_row_is_gone(self):
        branch_key = ScoreCache.encode_subset(ANSWERS)
        now = 1_000
        queue = self._open_queue()
        with patch("erd_queue.time.time", return_value=now - 1):
            queue.add_branch_finalize_log(
                branch_key, "SALET -----", len(ANSWERS), 5,
                now - 20, now - 1, 123, 4, outcome="exact",
                best_guess="crane", best_erd=2.5,
            )
        queue.close()

        with patch("report_model.time.time", return_value=now):
            report = collect_overview_report(self.sources)

        self.assertEqual(report["data"]["branches"], [])
        completed = report["data"]["recently_completed_branches"]
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0]["branch_reference"], branch_reference(branch_key))
        self.assertEqual(completed[0]["branch_status"], "done")
        self.assertIsNone(completed[0]["branch_worker_status"])
        self.assertTrue(completed[0]["recently_completed"])
        self.assertEqual(completed[0]["finalized_at"], now - 1)

    def test_response_group_key_buckets_answer_count(self):
        labels = {
            answer_count: _response_group_key(
                {"answer_count": answer_count}, "answer_count"
            )[1]
            for answer_count in (1, 2, 9, 10, 29, 30, 99, 100, 500)
        }
        self.assertEqual(labels, {
            1: "1", 2: "2–9", 9: "2–9", 10: "10–29", 29: "10–29",
            30: "30–99", 99: "30–99", 100: "100+", 500: "100+",
        })

    def test_response_group_key_orders_cache_state_by_urgency(self):
        order = [
            _response_group_key({"cache_state": cache_state}, "cache_state")[0]
            for cache_state in ("missing", "loss", "exact", "not_applicable")
        ]
        self.assertEqual(order, sorted(order))
        self.assertEqual(
            _response_group_key({"cache_state": "not_applicable"}, "cache_state")[1],
            "trivial",
        )

    def test_response_group_key_splits_by_worker_presence(self):
        self.assertEqual(
            _response_group_key({"worker_count": 2}, "worker_presence"),
            (0, "has worker"),
        )
        self.assertEqual(
            _response_group_key({"worker_count": 0}, "worker_presence"),
            (1, "no worker"),
        )

    def test_response_group_key_orders_priority_high_first_with_unset_last(self):
        order = [
            _response_group_key({"priority": priority}, "priority")[0]
            for priority in (1, 0, None)
        ]
        self.assertEqual(order, sorted(order))
        self.assertEqual(
            _response_group_key({"priority": 1}, "priority")[1], "priority 1"
        )
        self.assertEqual(
            _response_group_key({"priority": None}, "priority")[1], "no priority"
        )

    def test_response_group_rollup_partitions_by_cache_state(self):
        rows = [
            {"answer_count": 1, "cache_state": "not_applicable"},
            {"answer_count": 1, "cache_state": "not_applicable"},
            {"answer_count": 5, "cache_state": "exact"},
            {"answer_count": 8, "cache_state": "loss"},
            {"answer_count": 12, "cache_state": "missing"},
        ]
        rollup = _response_group_rollup(rows)
        self.assertEqual(rollup, {
            "answer_count": 27, "branch_count": 5, "trivial_count": 2,
            "exact_count": 1, "loss_count": 1, "missing_count": 1,
        })
        # trivial/exact/loss/missing partition cache_state exhaustively.
        self.assertEqual(
            rollup["trivial_count"] + rollup["exact_count"]
            + rollup["loss_count"] + rollup["missing_count"],
            rollup["branch_count"],
        )

    def test_grouped_response_groups_orders_groups_and_sums_rollups(self):
        rows = [
            {"branch_status": "done", "answer_count": 3, "cache_state": "exact"},
            {"branch_status": "unqueued", "answer_count": 10, "cache_state": "missing"},
            {"branch_status": "evaluating", "answer_count": 1, "cache_state": "not_applicable"},
        ]
        groups = _grouped_response_groups(rows, "status")
        self.assertEqual(
            [group["label"] for group in groups], ["unqueued", "evaluating", "done"]
        )
        self.assertEqual(
            sum(group["rollup"]["answer_count"] for group in groups),
            sum(row["answer_count"] for row in rows),
        )

    def test_collect_word_report_computes_group_by_status(self):
        request = ReportRequest(
            branch_target=parse_report_branch_target("salet"),
            filters=ReportFilters(group_by="status"),
        )
        data = collect_report(self.sources, request)["data"]
        summary = data["response_group_summary"]
        self.assertEqual(
            summary["trivial_count"] + summary["exact_count"]
            + summary["loss_count"] + summary["missing_count"],
            summary["branch_count"],
        )
        groups = data["response_group_groups"]
        self.assertEqual(
            sum(group["rollup"]["branch_count"] for group in groups),
            summary["branch_count"],
        )
        self.assertEqual(
            sum(group["rollup"]["answer_count"] for group in groups),
            summary["answer_count"],
        )

    def test_word_and_word_progress_reports_need_a_target_ending_in_a_word(self):
        branch = parse_report_branch_target("salet -----")
        with self.assertRaisesRegex(ValueError, "ending in a word"):
            report_model.collect_word_report(
                self.sources, ReportRequest(branch_target=branch)
            )
        with self.assertRaisesRegex(ValueError, "ending in a word"):
            report_model.collect_word_progress_report(
                self.sources,
                ReportRequest(report_kind="word_progress", branch_target=branch),
            )

    def test_word_progress_report_degrades_when_a_store_is_unavailable(self):
        request = ReportRequest(
            report_kind="word_progress",
            branch_target=parse_report_branch_target("salet"),
        )
        with patch.object(report_model, "_open_report_queue",
                          side_effect=sqlite3.OperationalError("queue locked")):
            report = collect_report(self.sources, request)
        self.assertFalse(report["sources"]["queue"]["ok"])
        with patch.object(report_model, "ScoreCache",
                          side_effect=sqlite3.OperationalError("cache locked")):
            report = collect_report(self.sources, request)
        self.assertFalse(report["sources"]["cache"]["ok"])

    def test_a_word_progress_group_is_working_only_while_a_worker_holds_it(self):
        row = {"answer_count": 5, "pattern": "-y---", "started": 1}
        self.assertEqual(
            report_model._word_progress_group_state(row, None, 4), "working"
        )
        self.assertEqual(
            report_model._word_progress_group_state({**row, "started": 0},
                                                    None, 4),
            "waiting",
        )

    def test_parsing_helpers_cover_their_degenerate_inputs(self):
        # A trailing descent token carrying no answer count is kept as text.
        self.assertEqual(
            parse_rich_spine("RAISE:-----/4\u2192pending")[-1],
            (None, None, None, "pending"),
        )
        # A row that cannot be subscripted at all yields the default.
        self.assertEqual(
            report_model._row_value([], "missing", "fallback"), "fallback"
        )
        # A worker whose number is not a digit sorts after the numbered ones.
        self.assertEqual(
            report_model._worker_sort_key(
                {"worker_number": "x", "worker_id": "worker-x"}
            ),
            (1, "worker-x"),
        )

    def test_word_progress_is_not_a_tree_and_a_reference_needs_the_queue(self):
        with self.assertRaisesRegex(ValueError, "tree cannot be used"):
            validate_report_request(
                ReportRequest(report_kind="word_progress", tree=True)
            )
        with self.assertRaisesRegex(ValueError, "requires queue resolution"):
            report_model.resolve_branch_target(
                parse_report_branch_target("@abcdef12"), ANSWERS
            )

    def test_opener_sort_orders_complete_pending_infeasible_then_unknown(self):
        def rank(state, erd=None):
            summary = None if state is None else {"state": state, "erd": erd}
            return report_model._opener_erd_sort_key(
                {"opener": "salet", "erd_summary": summary}
            )[0]

        self.assertEqual(
            [rank("complete", 3.5), rank("pending"),
             rank("infeasible"), rank(None)],
            [0, 1, 2, 3],
        )

    def test_hotspot_reports_survive_queue_errors(self):
        requests = (
            ReportRequest(report_kind="hotspots", hotspot_field="nodes"),
        )
        for request in requests:
            with self.subTest(kind=request.report_kind,
                              target=request.branch_target.kind):
                self.assertTrue(
                    collect_report(self.sources, request)["sources"]["queue"]["ok"]
                )
        with patch.object(report_model, "_open_report_queue",
                          side_effect=sqlite3.OperationalError("queue locked")):
            report = collect_report(self.sources, requests[0])
        self.assertFalse(report["sources"]["queue"]["ok"])

    def test_tree_report_reads_a_reference_as_a_branch_and_survives_errors(self):
        request = ReportRequest(
            report_kind="auto", tree=True,
            branch_target=parse_report_branch_target("@abcdef12"),
        )
        with patch.object(report_model, "_open_report_queue",
                          side_effect=sqlite3.OperationalError("queue locked")):
            report = collect_report(self.sources, request)
        self.assertEqual(report["report_kind"], "branch")
        self.assertFalse(report["sources"]["queue"]["ok"])

    def test_workers_report_scopes_to_a_branch_and_survives_a_queue_error(self):
        request = ReportRequest(
            report_kind="workers",
            branch_target=parse_report_branch_target("salet -----"),
        )
        scoped = collect_report(self.sources, request)
        self.assertTrue(scoped["sources"]["queue"]["ok"])
        with patch.object(report_model, "_open_report_queue",
                          side_effect=sqlite3.OperationalError("queue locked")):
            report = collect_report(self.sources, request)
        self.assertFalse(report["sources"]["queue"]["ok"])

    def test_branch_target_scoping_and_row_matching_cover_each_kind(self):
        root = parse_report_branch_target("")
        reference = parse_report_branch_target("@abcdef12")
        word = parse_report_branch_target("salet")
        branch = parse_report_branch_target("salet -----")

        # A reference names a branch only the queue can resolve, so without one
        # it scopes nothing rather than guessing.
        self.assertEqual(
            report_model._branch_target_queue_scope(reference, None), ({}, "")
        )
        # A resolved reference whose row carries no spine scopes by key alone.
        with patch.object(
            report_model, "resolve_branch_reference",
            return_value={"branch_key": b"salet", "spine": None},
        ):
            scope, prefix = report_model._branch_target_queue_scope(
                reference, Mock()
            )
        self.assertEqual(prefix, "")
        self.assertNotIn("spine_prefix", scope)

        self.assertTrue(report_model._row_matches_branch_target({}, root, ""))
        self.assertTrue(report_model._row_matches_branch_target(
            {"spine": None, "opener": "SALET"}, word, "SALET"
        ))
        self.assertFalse(report_model._row_matches_branch_target(
            {"spine": None, "opener": "crane"}, word, "SALET"
        ))
        # A spine-scoped target cannot match a row that has no spine.
        self.assertFalse(report_model._row_matches_branch_target(
            {"spine": None}, branch, ""
        ))

    def test_queue_report_scopes_to_a_tree_parent_and_survives_a_queue_error(self):
        tree_request = ReportRequest(
            report_kind="queue", tree=True, tree_parent="SALET -----",
        )
        collect_report(self.sources, tree_request)
        flat_request = ReportRequest(report_kind="queue")
        collect_report(self.sources, flat_request)
        with patch.object(report_model, "_open_report_queue",
                          side_effect=sqlite3.OperationalError("queue locked")):
            for request in (tree_request, flat_request):
                with self.subTest(tree=request.tree):
                    report = collect_report(self.sources, request)
                    self.assertFalse(report["sources"]["queue"]["ok"])

    def test_branch_report_survives_a_cache_that_will_not_open(self):
        request = ReportRequest(
            branch_target=parse_report_branch_target("salet -----")
        )
        with patch.object(
            report_model, "ScoreCache",
            side_effect=sqlite3.OperationalError("cache locked"),
        ):
            report = collect_report(self.sources, request)
        self.assertFalse(report["sources"]["cache"]["ok"])

    def test_branch_report_pages_finalizations_in_both_directions(self):
        for direction in ("after", "before"):
            with self.subTest(direction=direction):
                request = ReportRequest(
                    branch_target=parse_report_branch_target("salet -----"),
                    filters=ReportFilters(
                        finalization_cursor_direction=direction,
                        finalization_cursor_recorded_at=1_700_000_000,
                        finalization_cursor_id=42,
                    ),
                )
                collect_report(self.sources, request)

    def test_a_branch_reference_needs_a_queue_or_a_cache_to_resolve(self):
        request = ReportRequest(
            branch_target=parse_report_branch_target("@abcdef12")
        )
        with (
            patch.object(report_model, "ScoreCache",
                         side_effect=sqlite3.OperationalError("cache locked")),
            patch.object(report_model, "_open_report_queue",
                         side_effect=sqlite3.OperationalError("queue locked")),
        ):
            with self.assertRaises(sqlite3.OperationalError):
                collect_report(self.sources, request)

    def test_a_branch_report_resolves_from_the_answer_list_without_a_queue(self):
        request = ReportRequest(
            branch_target=parse_report_branch_target("salet -----")
        )
        with patch.object(report_model, "_open_report_queue",
                          side_effect=sqlite3.OperationalError("queue locked")):
            report = collect_report(self.sources, request)
        self.assertFalse(report["sources"]["queue"]["ok"])

    def test_queue_backed_reports_carry_the_queue_facet_counts(self):
        queue = self._open_queue()
        queued_key = ScoreCache.encode_subset(["nurdy", "khaki"])
        done_key = ScoreCache.encode_subset(["salet", "khaki"])
        queue.add_pending_many([(queued_key, 2, 1, "crane", 0),
                                (done_key, 2, 1, "crane", 1)])
        queue.mark_done(done_key)
        queue.close()
        filters = ReportFilters(branch_statuses=("queued",))

        def facets(**request_values):
            return collect_report(self.sources, ReportRequest(
                filters=filters, **request_values))["data"]["facet_counts"]

        queue_facets = facets(report_kind="queue")
        # Checking "queued" leaves every other status's count in place.
        self.assertGreater(queue_facets["branch_status"]["queued"], 0)
        self.assertGreater(queue_facets["branch_status"]["done"], 0)
        self.assertEqual(facets(report_kind="queue", tree=True), queue_facets)
        self.assertEqual(facets(report_kind="hotspots"), queue_facets)
        overview = collect_report(self.sources, ReportRequest())["data"]
        self.assertEqual(set(overview["facet_counts"]["branch_status"]),
                         set(report_model.OVERVIEW_BRANCH_STATUSES))

    def test_workers_facets_count_the_workers_each_checkbox_lists(self):
        now = int(time.time())
        two_workers_key = ScoreCache.encode_subset(["nurdy", "khaki"])
        finalizing_key = ScoreCache.encode_subset(["salet", "khaki"])
        abandoned_key = ScoreCache.encode_subset(["crane", "khaki"])
        done_key = ScoreCache.encode_subset(["nurdy", "salet"])
        queue = self._open_queue()
        for key in (two_workers_key, finalizing_key, abandoned_key):
            queue.create_branch(key, 2, 1)
        queue.try_finalize_branch(finalizing_key)
        queue.add_pending_many([(done_key, 2, 1, "crane", 0)])
        queue.mark_done(done_key)
        for worker_id, key in (
                ("worker-1", two_workers_key), ("worker-2", two_workers_key),
                ("worker-3", finalizing_key), ("worker-4", abandoned_key),
                ("worker-5", done_key), ("worker-6", None)):
            queue.heartbeat(worker_id, 10, key, 2, now, 0)
        # A worker silent past liveness leaves its branch with no worker.
        queue._conn.execute(
            "UPDATE worker_heartbeat SET updated_at = ? "
            "WHERE worker_id IN ('worker-4', 'worker-5')",
            (now - WORKER_LIVENESS_SECONDS - 1,))
        queue.close()

        def workers_report(statuses=(), worker_statuses=()):
            with patch("report_model.time.time", return_value=now):
                return collect_report(self.sources, ReportRequest(
                    report_kind="workers", filters=ReportFilters(
                        branch_statuses=statuses,
                        branch_worker_statuses=worker_statuses)))["data"]

        self.assertEqual(workers_report()["matched_rows"], 6)
        # Counted in workers, not branches: two workers share one branch.
        self.assertEqual(workers_report()["facet_counts"], {
            "branch_status": {"queued": 0, "evaluating": 3,
                              "finalizing": 1, "done": 1},
            "branch_worker_status": {"active": 3, "waiting": 1},
        })
        for statuses, worker_statuses in (
                ((), ()), (("evaluating",), ()), ((), ("waiting",)),
                (("evaluating", "finalizing"), ("active",))):
            facets = workers_report(statuses, worker_statuses)["facet_counts"]
            for status, count in facets["branch_status"].items():
                with self.subTest(statuses=statuses,
                                  worker_statuses=worker_statuses, box=status):
                    self.assertEqual(count, workers_report(
                        (status,), worker_statuses)["matched_rows"])
            for worker_status, count in facets["branch_worker_status"].items():
                with self.subTest(statuses=statuses,
                                  worker_statuses=worker_statuses,
                                  box=worker_status):
                    self.assertEqual(count, workers_report(
                        statuses, (worker_status,))["matched_rows"])

    def test_status_facets_count_each_value_under_the_other_filter(self):
        pairs = [("unqueued", None), ("queued", None), ("evaluating", "active"),
                 ("evaluating", "waiting"), ("evaluating", "waiting"),
                 ("finalizing", "waiting"), ("done", None)]
        rows = [{"branch_status": status, "branch_worker_status": worker_status}
                for status, worker_status in pairs]

        def selected(statuses, worker_statuses):
            return sum(
                1 for row in rows
                if (not statuses or row["branch_status"] in statuses)
                and (not worker_statuses
                     or row["branch_worker_status"] in worker_statuses))

        for statuses, worker_statuses in (
                ((), ()), (("evaluating",), ()), ((), ("waiting",)),
                (("queued", "finalizing"), ("waiting",))):
            with self.subTest(statuses=statuses, worker_statuses=worker_statuses):
                facets = report_model._status_facet_counts(
                    rows, ReportFilters(
                        branch_statuses=statuses,
                        branch_worker_statuses=worker_statuses),
                    report_model.BRANCH_STATUSES)
                self.assertEqual(facets["branch_status"], {
                    status: selected((status,), worker_statuses)
                    for status in report_model.BRANCH_STATUSES})
                self.assertEqual(facets["branch_worker_status"], {
                    worker_status: selected(statuses, (worker_status,))
                    for worker_status in report_model.BRANCH_WORKER_STATUSES})

    def test_word_report_facets_count_what_checking_each_box_selects(self):
        target = parse_report_branch_target("salet")

        def data(**filter_values):
            return collect_report(self.sources, ReportRequest(
                branch_target=target, filters=ReportFilters(**filter_values),
            ))["data"]

        everything = data()["response_groups"]
        # The answer-count filter must narrow the counts it is applied to.
        self.assertLess(
            sum(data(minimum_answer_count=2)["facet_counts"][
                "branch_status"].values()),
            len(everything))
        for filter_values in ({}, {"branch_worker_statuses": ("waiting",)},
                              {"branch_statuses": ("evaluating",)},
                              {"maximum_answer_count": 1}):
            with self.subTest(filters=filter_values):
                facets = data(**filter_values)["facet_counts"]
                for status, count in facets["branch_status"].items():
                    self.assertEqual(count, len(data(**{
                        **filter_values, "branch_statuses": (status,),
                    })["response_groups"]), status)
                for worker_status, count in facets[
                        "branch_worker_status"].items():
                    self.assertEqual(count, len(data(**{
                        **filter_values,
                        "branch_worker_statuses": (worker_status,),
                    })["response_groups"]), worker_status)
        self.assertEqual(
            sum(data()["facet_counts"]["branch_status"].values()),
            len(everything))

    def test_word_report_filters_and_sorts_its_response_groups(self):
        target = parse_report_branch_target("salet")

        def groups(**filter_values):
            request = ReportRequest(
                branch_target=target, filters=ReportFilters(**filter_values)
            )
            return collect_report(
                self.sources, request
            )["data"]["response_groups"]

        everything = groups()
        self.assertTrue(everything)
        self.assertLessEqual(
            len(groups(branch_statuses=("evaluating",))), len(everything)
        )
        self.assertLessEqual(
            len(groups(branch_worker_statuses=("active",))), len(everything)
        )
        self.assertTrue(all(
            row["answer_count"] <= 1 for row in groups(maximum_answer_count=1)
        ))
        self.assertTrue(all(
            row["priority"] == 4 for row in groups(priority=4)
        ))
        # A budget other than the one these groups are solved at matches none.
        self.assertEqual(groups(budget=2), [])
        for sort, rank in (
            ("size", lambda row: -row["answer_count"]),
            ("workers", lambda row: -row["worker_count"]),
            ("priority", lambda row: -(row["priority"] or 0)),
        ):
            with self.subTest(sort=sort):
                ranks = [rank(row) for row in groups(sort=sort)]
                self.assertEqual(ranks, sorted(ranks))

    def test_word_report_includes_answer_words_on_request(self):
        request = ReportRequest(
            branch_target=parse_report_branch_target("salet"),
            include_answers=True,
        )
        groups = collect_report(self.sources, request)["data"]["response_groups"]
        self.assertTrue(any("answer_words" in row for row in groups))

    def test_collect_word_report_omits_groups_when_ungrouped(self):
        request = ReportRequest(branch_target=parse_report_branch_target("salet"))
        data = collect_report(self.sources, request)["data"]
        self.assertNotIn("response_group_groups", data)
        self.assertIn("response_group_summary", data)

    def test_response_group_summary_reflects_active_filters_not_all_groups(self):
        # The grand summary describes what's currently filtered to, like the
        # response_groups list itself — not every response group regardless of
        # filter (that invariant belongs to erd_summary, which must reduce every
        # group to compute one true word ERD).
        request = ReportRequest(
            branch_target=parse_report_branch_target("salet"),
            filters=ReportFilters(minimum_answer_count=0),
        )
        data = collect_report(self.sources, request)["data"]
        self.assertEqual(
            data["response_group_summary"]["branch_count"], data["matched_rows"]
        )

    def test_response_group_summary_ignores_display_limit(self):
        # A limit truncates what's shown, not what's summarized.
        request = ReportRequest(
            branch_target=parse_report_branch_target("salet"),
            filters=ReportFilters(limit=1),
        )
        data = collect_report(self.sources, request)["data"]
        self.assertGreaterEqual(
            data["response_group_summary"]["branch_count"],
            len(data["response_groups"]),
        )

    def _build_pattern_matrix(self):
        """Put this vocabulary's matrix on disk, as a swarm run would leave it."""
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        PatternMatrix.load_or_build(
            self.cache_path, ANSWERS + ["raise"], ANSWERS, cache)
        cache.close()

    def test_word_report_scale_is_the_best_split_available_on_its_branch(self):
        # Not one constant for the whole vocabulary: a branch of two answers
        # cannot be split more than two ways, and scaling it against the root's
        # best would draw every deep branch as a stub.
        self._build_pattern_matrix()
        response_cache = ResponseCache(ANSWERS, score_cache=None)
        best_at_root = max(
            len([words for words in response_cache.group_words(
                candidate, list(ANSWERS)).values() if words])
            for candidate in ANSWERS + ["raise"]
        )
        root = collect_report(self.sources, ReportRequest(
            branch_target=parse_report_branch_target("salet"),
        ))["data"]
        self.assertEqual(root["maximum_response_group_count"], best_at_root)

        # BEBOP splits these answers two ways, so its first branch holds two.
        deeper = collect_report(self.sources, ReportRequest(
            branch_target=parse_report_branch_target("bebop ----- salet"),
        ))["data"]
        self.assertEqual(deeper["context"]["answer_count"], 2)
        self.assertEqual(deeper["maximum_response_group_count"], 2)
        self.assertLess(
            deeper["maximum_response_group_count"],
            root["maximum_response_group_count"],
            "the scale must follow the branch, not the vocabulary",
        )

    def test_word_report_never_builds_a_pattern_matrix(self):
        # A cold build walks the whole vocabulary and takes minutes.  A report
        # answers without the scale instead of blocking on one.
        with patch.object(PatternMatrix, "build") as build:
            data = collect_report(self.sources, ReportRequest(
                branch_target=parse_report_branch_target("salet"),
            ))["data"]
        build.assert_not_called()
        self.assertNotIn("maximum_response_group_count", data)
        self.assertTrue(data["response_group_breakdown"],
                        "the graph is still drawn, just unscaled")

    def test_word_report_measures_each_branch_scale_once(self):
        # The root branch costs ~1.5s of NumPy to measure and the report is
        # polled every couple of seconds.
        self._build_pattern_matrix()
        request = ReportRequest(
            branch_target=parse_report_branch_target("salet"))
        first = collect_report(self.sources, request)["data"]
        with patch.object(
            PatternMatrix, "counts_for_all_candidates"
        ) as measured:
            second = collect_report(self.sources, request)["data"]
        measured.assert_not_called()
        self.assertEqual(second["maximum_response_group_count"],
                         first["maximum_response_group_count"])

    def test_response_group_breakdown_covers_every_group_largest_first(self):
        # AUDIO's groups arrive in pattern order as 1, 2, 1, so a breakdown
        # that merely echoed the row order would not lead with the largest.
        data = collect_report(self.sources, ReportRequest(
            branch_target=parse_report_branch_target("audio"),
        ))["data"]
        breakdown = data["response_group_breakdown"]
        self.assertEqual(len(breakdown), data["total_rows"])
        self.assertEqual(
            [set(entry) for entry in breakdown],
            [{"pattern", "answer_count", "solved", "work_state"}]
            * len(breakdown),
        )
        self.assertEqual(
            [entry["answer_count"] for entry in breakdown], [2, 1, 1]
        )
        self.assertEqual(
            [entry["pattern"] for entry in breakdown],
            ["y----", "-gy--", "y--y-"],
        )
        self.assertEqual(
            {(entry["pattern"], entry["answer_count"]) for entry in breakdown},
            {
                (row["pattern"], row["answer_count"])
                for row in data["response_groups"]
            },
        )

    def test_response_group_breakdown_marks_solved_groups(self):
        # BEBOP splits these answers into two groups of two, so caching one
        # branch leaves a matched pair: same size, one solved and one not.
        target = parse_report_branch_target("bebop")
        groups = collect_report(
            self.sources, ReportRequest(branch_target=target)
        )["data"]["response_groups"]
        cached, uncached = groups[0], groups[1]
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        cache.write(
            bytes.fromhex(cached["branch_key_hex"]), ERD_ALL, "salet", 1.5,
            max_depth=2, solve_budget=None,
        )
        cache.close()
        data = collect_report(
            self.sources, ReportRequest(branch_target=target)
        )["data"]
        solved = {
            entry["pattern"]: entry["solved"]
            for entry in data["response_group_breakdown"]
        }
        self.assertTrue(solved[cached["pattern"]])
        self.assertFalse(solved[uncached["pattern"]])
        self.assertEqual(
            sum(solved.values()), data["erd_summary"]["resolved_group_count"],
            "the outlined groups must be the groups the ERD line counts",
        )

    def test_response_group_breakdown_reports_where_each_group_stands(self):
        # BEBOP splits these answers into two groups of two, so neither is
        # settled by playing a survivor and only the queue and cache place them.
        target = parse_report_branch_target("bebop")
        first, second = collect_report(
            self.sources, ReportRequest(branch_target=target)
        )["data"]["response_groups"]
        first_key = bytes.fromhex(first["branch_key_hex"])
        second_key = bytes.fromhex(second["branch_key_hex"])

        def work_states():
            return {
                entry["pattern"]: entry["work_state"]
                for entry in collect_report(
                    self.sources, ReportRequest(branch_target=target)
                )["data"]["response_group_breakdown"]
            }

        self.assertEqual(work_states(), {first["pattern"]: "unqueued",
                                         second["pattern"]: "unqueued"})
        queue = self._open_queue()
        queue.add_pending_many([(first_key, 2, 9, "bebop", first["pattern"])])
        claimed = queue.claim_next("worker-0")
        self.assertEqual(claimed["branch_key"], first_key)
        queue.create_branch(
            first_key, 2, 5, priority=9, opener="bebop",
            opener_pattern=first["pattern"],
            opener_work_id=claimed["opener_work_id"],
        )
        queue.add_pending_many([(second_key, 2, 8, "bebop", second["pattern"])])
        queue.close()
        # No worker holds the open branch: open is working all the same.
        self.assertEqual(work_states(), {first["pattern"]: "working",
                                         second["pattern"]: "queued"})
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        cache.write(first_key, ERD_ALL, "salet", 1.5,
                    max_depth=2, solve_budget=None)
        cache.close()
        self.assertEqual(work_states(), {first["pattern"]: "finished",
                                         second["pattern"]: "queued"})

    def test_word_report_ignores_a_groups_answer_set_open_at_another_budget(self):
        # BEBOP is played from the root, so its groups sit at budget 5.  The
        # same answer set reached by a longer spine is open at budget 4, and
        # what that run solves need not be reusable here.
        target = parse_report_branch_target("bebop")
        first, second = collect_report(
            self.sources, ReportRequest(branch_target=target)
        )["data"]["response_groups"]
        first_key = bytes.fromhex(first["branch_key_hex"])
        second_key = bytes.fromhex(second["branch_key_hex"])
        now = int(time.time())

        def groups():
            data = collect_report(
                self.sources, ReportRequest(branch_target=target))["data"]
            work_states = {entry["pattern"]: entry["work_state"]
                           for entry in data["response_group_breakdown"]}
            return {row["pattern"]: (row["branch_status"], row["worker_count"],
                                     work_states[row["pattern"]])
                    for row in data["response_groups"]}

        queue = self._open_queue()
        queue.create_branch(first_key, 2, 5, budget=4)
        # A row with no recorded budget is admitted, as a claim admits it.
        queue.create_branch(second_key, 2, 5)
        queue.heartbeat("worker-1", 1, first_key, 2, now, 0)
        queue.close()
        self.assertEqual(groups(), {
            first["pattern"]: ("unqueued", 0, "unqueued"),
            second["pattern"]: ("evaluating", 0, "working"),
        })

        queue = self._open_queue()
        queue._conn.execute("DELETE FROM active_branches")
        queue.create_branch(first_key, 2, 5, budget=5)
        queue.close()
        self.assertEqual(groups()[first["pattern"]],
                         ("evaluating", 1, "working"))

    def test_word_report_carries_the_live_best_of_a_group_still_open(self):
        target = parse_report_branch_target("bebop")
        first, second = collect_report(
            self.sources, ReportRequest(branch_target=target)
        )["data"]["response_groups"]
        first_key = bytes.fromhex(first["branch_key_hex"])
        second_key = bytes.fromhex(second["branch_key_hex"])

        def live_bests():
            return {
                row["pattern"]: (row["live_best_guess"], row["live_best_erd"])
                for row in collect_report(
                    self.sources, ReportRequest(branch_target=target)
                )["data"]["response_groups"]
            }

        self.assertEqual(live_bests(), {first["pattern"]: (None, None),
                                        second["pattern"]: (None, None)})
        queue = self._open_queue()
        queue.create_branch(first_key, 2, 5, budget=5)
        queue.create_branch(second_key, 2, 5, budget=5)
        queue.update_branch_best(first_key, "CIGAR", 1.5, 2, budget=5)
        queue.update_branch_best(second_key, "REBUT", 1.5, 2, budget=5)
        self.assertTrue(queue.try_finalize_branch(second_key))
        queue.close()
        # A finalizing branch's best is the cache's to report, not the queue's.
        self.assertEqual(live_bests(), {first["pattern"]: ("cigar", 1.5),
                                        second["pattern"]: (None, None)})

    def test_word_report_ignores_a_queued_opener_group_at_another_budget(self):
        # TRACE's top-level group y-g-g (slate, plate, stale) is queued at the
        # budget one below the root.  The report at CRANE --g-g TRACE reaches
        # the same answer set one guess deeper, so what is queued there is not
        # work on this group.
        answers = ["crane", "slate", "trace", "grace", "brace", "place",
                   "plane", "plate", "stale", "spade"]
        directory = self.temporary_directory.name
        answer_path = os.path.join(directory, "deeper-answers.txt")
        with open(answer_path, "w") as answer_file:
            answer_file.write("\n".join(answers) + "\n")
        sources = replace(
            self.sources, answer_list_path=answer_path,
            candidate_list_path=answer_path)
        ScoreCache(self.cache_path, answers, checkpoint_on_close=False).close()
        pending_key = ScoreCache.encode_subset(["slate", "plate", "stale"])
        queue = self._open_queue()
        queue.add_pending_many([(pending_key, 3, 9, "trace", "y-g-g")])
        queue.close()

        def group(target):
            data = collect_report(sources, ReportRequest(
                branch_target=parse_report_branch_target(target)))["data"]
            return next(
                (row["branch_status"],
                 next(entry["work_state"]
                      for entry in data["response_group_breakdown"]
                      if entry["pattern"] == row["pattern"]),
                 row["priority"])
                for row in data["response_groups"]
                if bytes.fromhex(row["branch_key_hex"]) == pending_key)

        self.assertEqual(group("trace"), ("queued", "queued", 9))
        self.assertEqual(group("crane --g-g trace"),
                         ("unqueued", "unqueued", None))

    def test_breakdown_work_state_finishes_every_group_with_nothing_left_to_do(self):
        def row(**fields):
            return {"pattern": "-----", "answer_count": 9, "best_erd": None,
                    "max_remaining_depth": None, "cache_state": "missing",
                    "branch_status": "unqueued", **fields}

        # Solved, proven lost, and a lone survivor lost for want of a guess.
        self.assertEqual(breakdown_work_state(
            row(best_erd=2.0, max_remaining_depth=3), 5), "finished")
        self.assertEqual(breakdown_work_state(
            row(cache_state="loss", branch_status="done"), 5), "finished")
        self.assertEqual(breakdown_work_state(row(answer_count=1), 0),
                         "finished")
        self.assertEqual(breakdown_work_state(
            row(branch_status="finalizing"), 5), "working")
        self.assertEqual(breakdown_work_state(
            row(branch_status="evaluating"), 5), "working")
        # The queue calling a branch done does not finish a group the cache
        # holds no result for at this budget; nothing is queued to finish it.
        self.assertEqual(breakdown_work_state(row(branch_status="done"), 5),
                         "unqueued")

    def test_response_group_breakdown_solves_a_lone_survivor_only_with_budget(self):
        # A one-answer group is solved by playing the survivor, which costs a
        # guess -- so at the last guess it is a proven loss, not a solved group.
        data = collect_report(self.sources, ReportRequest(
            branch_target=parse_report_branch_target("audio"),
        ))["data"]
        solved = {
            entry["pattern"]: entry["solved"]
            for entry in data["response_group_breakdown"]
        }
        lone = [
            row for row in data["response_groups"] if row["answer_count"] == 1
        ]
        self.assertTrue(lone)
        self.assertTrue(all(solved[row["pattern"]] for row in lone))
        self.assertEqual(
            sum(solved.values()), data["erd_summary"]["resolved_group_count"]
        )
        self.assertFalse(response_group_is_solved(
            {"best_erd": None, "max_remaining_depth": None,
             "answer_count": 1, "pattern": "-----"},
            0,
        ))
        self.assertTrue(response_group_is_solved(
            {"best_erd": None, "max_remaining_depth": None,
             "answer_count": 1, "pattern": "ggggg"},
            0,
        ))

    def test_response_group_is_solved_requires_a_worst_case_line(self):
        # An ERD with no proven worst-case line cannot complete the reduction, so it
        # is not a solved group either.
        self.assertFalse(response_group_is_solved(
            {"best_erd": 2.0, "max_remaining_depth": None,
             "answer_count": 9, "pattern": "-----"},
            5,
        ))
        self.assertTrue(response_group_is_solved(
            {"best_erd": 2.0, "max_remaining_depth": 3,
             "answer_count": 9, "pattern": "-----"},
            5,
        ))

    def _solve_bebop_groups(self):
        """Give BEBOP's every response group an exact result, and report it.

        Returns (branch_keys, report data) with the word reading `complete` —
        the state every deletion regression below starts from.
        """
        target = parse_report_branch_target("bebop")
        groups = collect_report(
            self.sources, ReportRequest(branch_target=target)
        )["data"]["response_groups"]
        branch_keys = [
            bytes.fromhex(row["branch_key_hex"]) for row in groups
        ]
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        for branch_key in branch_keys:
            cache.write(branch_key, ERD_ALL, "salet", 1.5,
                        max_depth=2, solve_budget=None)
        cache.close()
        complete = collect_report(
            self.sources, ReportRequest(branch_target=target)
        )["data"]
        self.assertEqual(complete["erd_summary"]["state"], "complete")
        self.assertTrue(all(entry["solved"]
                            for entry in complete["response_group_breakdown"]))
        self.assertEqual(complete["erd_summary"]["resolved_group_count"], 2)
        return branch_keys, complete

    def _bebop_report(self):
        return collect_report(
            self.sources,
            ReportRequest(branch_target=parse_report_branch_target("bebop")),
        )["data"]

    def _assert_bebop_reads_pending(self, resolved_group_count):
        data = self._bebop_report()
        solved = [entry["solved"]
                  for entry in data["response_group_breakdown"]]
        self.assertEqual(data["erd_summary"]["state"], "pending")
        self.assertIsNone(data["erd_summary"]["erd"])
        self.assertIsNone(data["erd_summary"]["max_remaining_depth"])
        self.assertEqual(sum(solved), resolved_group_count)
        self.assertEqual(
            data["erd_summary"]["resolved_group_count"], resolved_group_count,
            "the ERD line and the outlined groups must count the same groups",
        )
        self.assertEqual(data["erd_summary"]["response_group_count"], 2,
                         "every group is still counted, resolved or not")
        return data

    def test_a_complete_candidate_goes_pending_when_one_child_is_deleted(self):
        """One deleted response group is enough to un-complete the word.

        This is the failure #288 describes, reduced to its smallest form: no
        caller announces the deletion, and nothing above the branch is
        invalidated.  A word reads `complete` only because its groups are read
        and reduced afresh, so deleting one of them shows up on the next report
        with no invalidation step in between to get right.
        """
        branch_keys, _ = self._solve_bebop_groups()
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        cache.delete(branch_keys[0], ERD_ALL)
        cache.close()
        self._assert_bebop_reads_pending(resolved_group_count=1)

    def test_a_word_goes_pending_after_a_spot_check_deletes_a_branch(self):
        # verify_erd_cache's reverification and wordle.py's "this root
        # contradicts its own cached subtree" both reach the report through a
        # bare ScoreCache.delete of a branch whose parents they cannot name.
        branch_keys, _ = self._solve_bebop_groups()
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        for branch_key in branch_keys:
            cache.delete(branch_key, ERD_ALL)
        cache.close()
        self._assert_bebop_reads_pending(resolved_group_count=0)

    def test_a_word_goes_pending_after_a_repair_withdraws_a_child(self):
        # verify_branch_depths repairs max_depth in place.  Raising a child's
        # worst case past the budget it is read at withdraws its reuse, so the
        # parent's reduction must lose that group -- the case a memo keyed on an
        # unchanged response-group count could not see at all.
        branch_keys, _ = self._solve_bebop_groups()
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        group_budget = GAME_GUESSES - 1
        self.assertTrue(cache.repair_max_depth(
            branch_keys[0], ERD_ALL, group_budget + 1, None))
        cache.close()
        self._assert_bebop_reads_pending(resolved_group_count=1)

    def test_a_word_goes_pending_after_the_recompute_path_deletes_its_groups(self):
        # The real recompute sequence, not a hand-made approximation of it.
        branch_keys, _ = self._solve_bebop_groups()
        queue = self._open_queue()
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        erd_search.invalidate_branches_for_recompute(queue, cache, branch_keys)
        cache.close()
        queue.close()
        self._assert_bebop_reads_pending(resolved_group_count=0)

    def test_a_word_reduces_a_childs_budget_specific_result_at_its_own_budget(self):
        """A child solved at exactly this budget completes the reduction; one solved
        at another budget is not available to it.

        Both facts can be stored for one branch, and only the scope the parent
        would actually reuse may be reduced -- `report_branch_states` picks it
        with the same rule `read_for_budget` applies.
        """
        target = parse_report_branch_target("bebop")
        groups = collect_report(
            self.sources, ReportRequest(branch_target=target)
        )["data"]["response_groups"]
        branch_keys = [
            bytes.fromhex(row["branch_key_hex"]) for row in groups
        ]
        group_budget = GAME_GUESSES - 1
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        # One child has only a result solved at the wrong budget ...
        cache.write(branch_keys[0], ERD_ALL, "salet", 1.5,
                    max_depth=2, solve_budget=group_budget - 1)
        cache.write(branch_keys[1], ERD_ALL, "salet", 1.5,
                    max_depth=2, solve_budget=None)
        cache.close()
        self._assert_bebop_reads_pending(resolved_group_count=1)

        # ... and completes the reduction once it holds one at this budget.
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        cache.write(branch_keys[0], ERD_ALL, "salet", 1.5,
                    max_depth=2, solve_budget=group_budget)
        cache.close()
        data = self._bebop_report()
        self.assertEqual(data["erd_summary"]["state"], "complete")
        self.assertEqual(data["erd_summary"]["resolved_group_count"], 2)

    def test_response_group_breakdown_ignores_filters_and_the_display_limit(self):
        # The graph draws the whole decomposition; narrowing the rows listed
        # beneath it must not redraw the picture of the word.
        target = parse_report_branch_target("audio")
        unfiltered = collect_report(
            self.sources, ReportRequest(branch_target=target)
        )["data"]["response_group_breakdown"]
        limited = collect_report(self.sources, ReportRequest(
            branch_target=target, filters=ReportFilters(limit=1),
        ))["data"]
        self.assertEqual(len(limited["response_groups"]), 1)
        self.assertEqual(limited["response_group_breakdown"], unfiltered)
        excluded = collect_report(self.sources, ReportRequest(
            branch_target=target, filters=ReportFilters(minimum_answer_count=3),
        ))["data"]
        self.assertEqual(excluded["response_groups"], [])
        self.assertEqual(excluded["response_group_breakdown"], unfiltered)

    def test_response_group_groups_respect_display_limit(self):
        # response_group_groups must be built from the same limited set as
        # the flat response_groups list — otherwise the card grid renders
        # more rows than "Shown N of M matched" claims (PR #231 review).
        request = ReportRequest(
            branch_target=parse_report_branch_target("salet"),
            filters=ReportFilters(group_by="status", limit=1),
        )
        data = collect_report(self.sources, request)["data"]
        total_grouped_rows = sum(
            len(group["rows"]) for group in data["response_group_groups"]
        )
        self.assertEqual(total_grouped_rows, len(data["response_groups"]))
        self.assertLessEqual(total_grouped_rows, 1)

    def _leaderboard_sources(self, answers, candidates):
        directory = self.temporary_directory.name
        answer_path = os.path.join(directory, "lb_answers.txt")
        candidate_path = os.path.join(directory, "lb_candidates.txt")
        with open(answer_path, "w") as answer_file:
            answer_file.write("\n".join(answers) + "\n")
        with open(candidate_path, "w") as candidate_file:
            candidate_file.write("\n".join(candidates) + "\n")
        return ReportOpeners(
            queue_path=self.queue_path,
            cache_path=self.cache_path,
            answer_list_path=answer_path,
            candidate_list_path=candidate_path,
            telemetry_path=self.telemetry_path,
        )

    def _signal_sources(self, queue_path):
        directory = self.temporary_directory.name
        return ReportOpeners(
            queue_path,
            os.path.join(directory, "signal_cache.sqlite3"),
            os.path.join(directory, "signal_answers.txt"),
            os.path.join(directory, "signal_candidates.txt"),
            os.path.join(directory, "signal_telemetry.sqlite3"),
        )

    def test_opener_completion_signal_counts_only_finished_opener_work(self):
        directory = self.temporary_directory.name
        queue_path = os.path.join(directory, "signal_queue.sqlite3")
        queue = ERDQueue(queue_path)
        queue._conn.execute(
            "INSERT INTO opener_work (opener, requested_priority, requested_at,"
            " state) VALUES ('crane', 10, 1, 'queued')")
        queue.close()
        sources = self._signal_sources(queue_path)
        self.assertEqual(opener_completion_signal(sources), (0, None))

        queue = ERDQueue(queue_path)
        queue._conn.execute(
            "INSERT INTO opener_work (opener, requested_priority, requested_at,"
            " state) VALUES ('slate', 10, 1, 'complete')")
        queue.close()
        self.assertEqual(opener_completion_signal(sources), (1, 2))

    def test_opener_completion_signal_is_none_when_the_queue_is_absent(self):
        # None is "nothing is known", which the caller must read as "assume
        # changed".  A missing queue must not read as "no opener has finished".
        sources = self._signal_sources(
            os.path.join(self.temporary_directory.name, "gone.sqlite3"))
        self.assertIsNone(opener_completion_signal(sources))

    def test_opener_completion_signal_is_none_when_the_queue_is_unreadable(self):
        # A file that is not a database reaches the query, not the connect, so
        # this covers the second failure arm rather than the first.
        directory = self.temporary_directory.name
        queue_path = os.path.join(directory, "not_a_database.sqlite3")
        with open(queue_path, "wb") as handle:
            handle.write(b"this is not a SQLite file")
        sources = self._signal_sources(queue_path)
        self.assertIsNone(opener_completion_signal(sources))

    def test_opener_completion_signal_survives_a_path_with_uri_syntax(self):
        # A path holding '?' or '#' is a valid filename and a URI delimiter, so
        # interpolating it truncates the path and opens a different database --
        # which returns None and silently disables revalidation.
        directory = os.path.join(self.temporary_directory.name, "odd?dir#name")
        os.makedirs(directory, exist_ok=True)
        queue_path = os.path.join(directory, "queue.sqlite3")
        queue = ERDQueue(queue_path)
        queue._conn.execute(
            "INSERT INTO opener_work (opener, requested_priority, requested_at,"
            " state) VALUES ('crane', 10, 1, 'complete')")
        queue.close()
        sources = self._signal_sources(queue_path)
        self.assertEqual(opener_completion_signal(sources), (1, 1))

    def test_a_stale_heartbeat_does_not_make_a_running_worker_dead(self):
        # The node counter that drives the heartbeat lives inside _heartbeat,
        # so a worker spending a long time in one kernel call reports nothing
        # for the whole of it.  Observed live at 122.4M nodes and 0/s with the
        # process at 74% CPU and a heartbeat 1,402s old against a 30s window.
        row = {"worker_id": "worker-0", "pid": 4242, "updated_at": 1_000,
               "current_branch_key": None, "cur_candidate": None,
               "best_guess": None, "n_words": None, "claim_idx": None,
               "claim_started_at": None, "claims_done": 0, "cur_max_depth": None,
               "cur_nodes": None, "cur_help_depth": 0, "node_rate": None}
        generated_at = 1_000 + WORKER_LIVENESS_SECONDS + 1_372
        with patch("report_model._worker_process_is_running", return_value=True):
            worker = _normalize_worker(row, generated_at, set())
        self.assertTrue(worker["is_live"])
        self.assertEqual(worker["heartbeat_age_seconds"],
                         WORKER_LIVENESS_SECONDS + 1_372)

        with patch("report_model._worker_process_is_running", return_value=False):
            gone = _normalize_worker(row, generated_at, set())
        self.assertFalse(gone["is_live"])

    def test_a_fresh_heartbeat_needs_no_process_lookup(self):
        # The heartbeat is the cheap evidence and it is sufficient on its own,
        # so the common case must not pay for a /proc read per worker.
        row = {"worker_id": "worker-1", "pid": 4242, "updated_at": 1_000,
               "current_branch_key": None, "cur_candidate": None,
               "best_guess": None, "n_words": None, "claim_idx": None,
               "claim_started_at": None, "claims_done": 0, "cur_max_depth": None,
               "cur_nodes": None, "cur_help_depth": 0, "node_rate": None}
        with patch("report_model._worker_process_is_running") as looked_up:
            worker = _normalize_worker(row, 1_001, set())
        self.assertTrue(worker["is_live"])
        looked_up.assert_not_called()

    def test_a_recycled_pid_does_not_resurrect_a_departed_worker(self):
        # This process is alive and is not a swarm worker, so a pid that has
        # been reused must not read as the worker that once held it.
        self.assertFalse(_worker_process_is_running(os.getpid()))
        self.assertFalse(_worker_process_is_running(None))
        # A pid that cannot exist, and one that is not a number at all.
        self.assertFalse(_worker_process_is_running(2 ** 31 - 1))
        self.assertFalse(_worker_process_is_running("not-a-pid"))

    def test_a_candidate_bitmap_round_trips_every_position(self):
        # The renderers count completions per cell at their own resolutions --
        # the browser draws up to 50 cells, the terminal 10 to 40 -- so the
        # wire format has to keep every position, not a histogram either of
        # them would then resample.
        for indexes, total in (
            ([], 10),
            ([0], 1),
            ([0, 7, 8, 9], 16),
            (list(range(0, 40)), 100),
            (list(range(0, 14_855, 3)), 14_855),
            ([14_854], 14_855),
        ):
            with self.subTest(total=total, count=len(indexes)):
                bitmap = encode_candidate_bitmap(indexes, total)
                self.assertEqual(
                    decode_candidate_bitmap(bitmap, total), list(indexes))

    def test_a_candidate_bitmap_is_one_size_whatever_the_sweep_looks_like(self):
        # This is the whole reason it is a bitset and not run-length pairs.
        # Six workers claim scattered ranges, so runs are short, and run-length
        # encoding measured 64.7% of the raw list on the worst live branch.
        # A bitset has no fragmented case to degrade into.
        total = 14_855
        contiguous = encode_candidate_bitmap(range(0, 7_000), total)
        scattered = encode_candidate_bitmap(range(0, 14_000, 2), total)
        self.assertEqual(len(contiguous), len(scattered))
        # And it is far smaller than the positions it replaces.
        as_positions = len(json.dumps(list(range(0, 14_000, 2))))
        self.assertLess(len(scattered) * 10, as_positions)

    def test_a_candidate_bitmap_ignores_positions_outside_the_vocabulary(self):
        # A claim index past the candidate count would otherwise write outside
        # the bitset and raise, taking the whole report with it.
        bitmap = encode_candidate_bitmap([0, 5, 99, -1, None], 8)
        self.assertEqual(decode_candidate_bitmap(bitmap, 8), [0, 5])

    def test_a_candidate_bitmap_is_absent_when_there_is_nothing_to_draw(self):
        self.assertIsNone(encode_candidate_bitmap([1, 2], 0))
        self.assertIsNone(encode_candidate_bitmap([1, 2], None))
        self.assertEqual(decode_candidate_bitmap(None, 10), [])
        self.assertEqual(decode_candidate_bitmap("", 10), [])

    def test_a_corrupt_candidate_bitmap_draws_nothing_rather_than_raising(self):
        # The strip is decoration on a progress card; a malformed value must
        # not take the report down with it.
        self.assertEqual(decode_candidate_bitmap("not base64!!", 10), [])

    def test_the_queue_report_limits_its_rows_when_the_caller_names_no_limit(self):
        # Without a default the queue returns every branch it has registered.
        # On the production queue that is 54,201 rows and 68 MB, which the
        # browser spends minutes fetching before it can draw anything --
        # the report never fails, it just never arrives.
        queue = self._open_queue()
        queue.add_pending_many([
            (ScoreCache.encode_subset(["crane", f"w{index:04d}x"]), 2, 9, "salet", 0)
            for index in range(DEFAULT_QUEUE_ROW_LIMIT + 5)
        ])
        queue.close()
        data = collect_report(self.sources, ReportRequest(
            report_kind="queue"))["data"]
        self.assertEqual(len(data["rows"]), DEFAULT_QUEUE_ROW_LIMIT)
        self.assertGreater(data["matched_rows"], DEFAULT_QUEUE_ROW_LIMIT)

    def test_an_explicit_queue_limit_still_wins(self):
        queue = self._open_queue()
        queue.add_pending_many([
            (ScoreCache.encode_subset(["crane", f"w{index:04d}x"]), 2, 9, "salet", 0)
            for index in range(20)
        ])
        queue.close()
        data = collect_report(self.sources, ReportRequest(
            report_kind="queue", filters=ReportFilters(limit=7)))["data"]
        self.assertEqual(len(data["rows"]), 7)
        self.assertEqual(data["matched_rows"], 20)

    def test_a_summary_of_branches_with_no_worker_status_stays_serializable(self):
        # The queue counts by branch_worker_status in SQL, where a done or
        # unqueued branch counts under NULL.  A None key cannot be ordered
        # against the string keys beside it, and the server encodes with
        # sort_keys, so one such branch made the whole queue report
        # unserializable rather than merely oddly labelled.
        summary = _bucketed_collection_summary({
            "branch_count": 3,
            "branch_count_by_status": {
                "evaluating": 1, "done": 1, "queued": 1,
            },
            "branch_count_by_worker_status": {
                "active": 1, None: 1, "waiting": 1,
            },
        })
        self.assertEqual(
            summary["branch_count_by_worker_status"],
            {"active": 1, NO_WORKER_STATUS_BUCKET: 1, "waiting": 1},
        )
        self.assertNotIn(None, summary["branch_count_by_worker_status"])
        self.assertEqual(summary["branch_count"], 3)
        json.dumps(summary, sort_keys=True)

    def test_a_queue_holding_a_finished_branch_encodes_with_sorted_keys(self):
        # The end-to-end shape of the bug above: the NULL bucket arrives from
        # SQL, so a report built over a real finished branch is where it bites.
        queue = self._open_queue()
        finished = ScoreCache.encode_subset(["crane", "slate"])
        queue.add_pending_many([(finished, 2, 9, "salet", 0)])
        queue.mark_done(finished)
        queue.close()
        report = collect_report(self.sources, ReportRequest(report_kind="queue"))
        buckets = report["data"]["summary"]["branch_count_by_worker_status"]
        self.assertIn(NO_WORKER_STATUS_BUCKET, buckets)
        json.dumps(report, sort_keys=True)

    def test_queue_totals_are_counted_without_materializing_the_rows(self):
        # A limit that only slices in Python cuts the payload and leaves the
        # server building every row it then discards.  Measured on the
        # production queue that is 54,204 rows and 2,736 ms against 487 ms.
        queue = self._open_queue()
        queue.add_pending_many([
            (ScoreCache.encode_subset(["crane", f"w{index:04d}x"]), 2, 9, "salet", 0)
            for index in range(30)
        ])
        queue.close()
        limits = []
        original = ERDQueue.report_queue_rows

        def record(self, filters=None, sort=None, limit=None, generated_at=None):
            limits.append(limit)
            return original(self, filters, sort, limit, generated_at)

        with patch.object(ERDQueue, "report_queue_rows", record):
            data = collect_report(self.sources, ReportRequest(
                report_kind="queue", filters=ReportFilters(limit=4)))["data"]
        self.assertEqual(limits, [4])
        self.assertEqual(len(data["rows"]), 4)
        self.assertEqual(data["matched_rows"], 30)
        self.assertEqual(data["summary"]["branch_count"], 30)

    def test_hotspot_totals_count_matches_rather_than_returned_rows(self):
        # The hotspot report asks SQL to sort the whole queue and keeps ten
        # rows.  sampled_row_count reports how many the sort ranked, so it must
        # come from the match count and not from the page that was returned.
        queue = self._open_queue()
        queue.add_pending_many([
            (ScoreCache.encode_subset(["crane", f"w{index:04d}x"]), 2, 9, "salet", 0)
            for index in range(15)
        ])
        queue.close()
        limits = []
        original = ERDQueue.report_queue_rows

        def record(self, filters=None, sort=None, limit=None, generated_at=None):
            limits.append(limit)
            return original(self, filters, sort, limit, generated_at)

        with patch.object(ERDQueue, "report_queue_rows", record):
            data = collect_report(self.sources, ReportRequest(
                report_kind="hotspots", hotspot_field="size",
                filters=ReportFilters(limit=3)))["data"]
        self.assertEqual(limits, [3])
        self.assertEqual(len(data["rows"]), 3)
        self.assertEqual(data["sampled_row_count"], 15)
        self.assertTrue(data["sample_truncated"])

    def test_leaderboard_ranks_complete_openers_by_erd(self):
        # With two answers, an opener that separates them into singletons is
        # complete with no cache reads at all: crane/slate are also answers
        # (all-green self group contributes 0 → ERD 1.5), raise is not
        # (two size-1 groups → ERD 2.0), and howdy shares no letters so both
        # answers collide in one unsolved group → pending.
        sources = self._leaderboard_sources(
            ["crane", "slate"], ["crane", "slate", "raise", "howdy"]
        )
        self._store_opener_reductions(sources, ["crane", "slate"])
        report = collect_report(sources, ReportRequest(report_kind="leaderboard"))
        self.assertEqual(report["report_kind"], "leaderboard")
        data = report["data"]
        self.assertEqual(data["candidate_count"], 4)
        self.assertEqual(
            data["counts"], {"complete": 3, "pending": 1}
        )
        rows = leaderboard_rows(data)
        self.assertEqual([row["word"] for row in rows],
                         ["crane", "slate", "raise"])
        self.assertEqual([row["rank"] for row in rows], [1, 2, 3])
        self.assertAlmostEqual(rows[0]["erd"], 1.5)
        self.assertAlmostEqual(rows[2]["erd"], 2.0)
        self.assertTrue(rows[0]["word_is_answer"])
        self.assertFalse(rows[2]["word_is_answer"])
        self.assertEqual(data["response_pattern_count"], 243)

        # The ERD is carried exactly, on the branch's own lattice: three
        # guesses over two answers is 3/2, not a float that happens to print
        # as 1.5.
        self.assertEqual(rows[0]["erd_numerator"], 3)
        self.assertEqual(rows[0]["erd_denominator"], 2)
        self.assertEqual(data["answer_count"], 2)

        # The ranking carries no response groups at all -- they are the whole
        # payload at vocabulary scale and arrive only for an opener that is
        # named.
        self.assertNotIn("rows", data)
        self.assertNotIn("detail", data)
        self.assertNotIn("response_groups", json.dumps(data))

    def test_an_off_lattice_erd_is_refused_rather_than_shown(self):
        """An exact ERD cannot be off its branch's lattice.

        It is total guesses over the answer count, so the numerator counts
        guesses and is an integer by construction.  A value that is not says
        the reduction produced something an ERD cannot be, and every other value in
        the ranking is suspect with it -- so this is a defect to surface, not a
        display case to fall back from.
        """
        with self.assertRaises(ValueError) as raised:
            report_model._leaderboard_columns(
                [(3.5 + 1e-3, 6, "crane")], 2, {"crane"})
        self.assertIn("crane", str(raised.exception))
        self.assertIn("whole guesses", str(raised.exception))

    def test_a_ranking_carries_no_decimal_beside_its_numerators(self):
        columns = report_model._leaderboard_columns(
            [(1.5, 3, "crane"), (2.0, 4, "slate")], 2, {"crane"})
        self.assertEqual(columns["erd_numerator"], [3, 4])
        self.assertNotIn("erd_decimal", columns)

    def test_leaderboard_carries_one_opener_s_groups_when_it_is_named(self):
        sources = self._leaderboard_sources(
            ["crane", "slate"], ["crane", "slate", "raise", "howdy"]
        )
        self._store_opener_reductions(sources, ["crane", "slate"])
        data = collect_report(sources, ReportRequest(
            report_kind="leaderboard",
            branch_target=parse_report_branch_target("crane")))["data"]
        detail = data["detail"]
        self.assertTrue(detail["available"])
        self.assertEqual(detail["word"], "crane")
        self.assertEqual(detail["answer_count"], 2)
        self.assertEqual([group["answer_count"]
                          for group in detail["response_groups"]], [1, 1])
        # The ranking does not come back with it: the client asking for a
        # card's groups is the client that already has the ranking.
        self.assertNotIn("columns", data)

    def test_a_named_opener_costs_no_ranking(self):
        """Opening a card reads one stored row, not the ranking.

        The ranking is what the card came from; reading it again to describe a
        single row sends the client columns it already holds.
        """
        sources = self._leaderboard_sources(
            ["crane", "slate"], ["crane", "slate", "raise", "howdy"]
        )
        self._store_opener_reductions(sources, ["crane", "slate"])

        with patch.object(
                ScoreCache, "ranked_openers",
                side_effect=AssertionError("a card expansion read the ranking")):
            data = collect_report(sources, ReportRequest(
                report_kind="leaderboard",
                branch_target=parse_report_branch_target("crane")))["data"]

        self.assertTrue(data["detail"]["available"])
        self.assertNotIn("columns", data,
                         "a card expansion carried the ranking back")

    def test_a_detail_for_a_word_outside_the_vocabulary_says_so(self):
        # Asking about a word the candidate list does not hold is an ordinary
        # client request, not an error.
        sources = self._leaderboard_sources(
            ["crane", "slate"], ["crane", "slate", "raise", "howdy"]
        )
        data = collect_report(sources, ReportRequest(
            report_kind="leaderboard",
            branch_target=parse_report_branch_target("zzzzz")))["data"]
        self.assertFalse(data["detail"]["available"])
        self.assertEqual(data["detail"]["response_groups"], [])

    def test_leaderboard_detail_for_an_unfinished_opener_says_so(self):
        # howdy collides both answers into one unsolved group, so it is
        # pending -- an ordinary thing to ask about while a sweep runs, and
        # not an error.
        sources = self._leaderboard_sources(
            ["crane", "slate"], ["crane", "slate", "raise", "howdy"]
        )
        data = collect_report(sources, ReportRequest(
            report_kind="leaderboard",
            branch_target=parse_report_branch_target("howdy")))["data"]
        self.assertFalse(data["detail"]["available"])
        self.assertEqual(data["detail"]["response_groups"], [])

    def test_a_report_opens_the_cache_read_only(self):
        # The report server writes no table: the connection refuses a write
        # rather than each report abstaining from one.
        cache = report_model._open_report_cache(self.sources, ANSWERS)
        self.addCleanup(cache.close)

        self.assertTrue(cache.read_only)
        with self.assertRaises(sqlite3.OperationalError):
            cache.write_opener_erd("crane", ERD_ALL, 1.5, 2, 2)

    def test_a_read_only_cache_stores_no_decomposition(self):
        # The partition of the answers by a guess is a pure function of its
        # key, so a reader computes it in memory and leaves the file alone.
        cache = report_model._open_report_cache(self.sources, ANSWERS)
        self.addCleanup(cache.close)

        groups = ResponseCache(ANSWERS, score_cache=cache).group_words(
            "crane", list(ANSWERS))

        self.assertTrue(groups)
        writer = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        self.addCleanup(writer.close)
        self.assertEqual(writer._conn.execute(
            "SELECT COUNT(*) FROM response_decomposition").fetchone()[0], 0)

    def test_leaderboard_and_card_requests_leave_the_cache_untouched(self):
        sources = self._leaderboard_sources(
            ["crane", "slate"], ["crane", "slate", "raise", "howdy"])
        self._store_opener_reductions(sources, ["crane", "slate"])

        def fingerprint():
            # Opening a WAL database can create an empty -wal sidecar, so an
            # absent one and an empty one are the same state.
            wal = self.cache_path + "-wal"
            database = os.stat(self.cache_path)
            return (database.st_mtime_ns, database.st_size,
                    os.stat(wal).st_size if os.path.exists(wal) else 0)

        before = fingerprint()
        collect_report(sources, ReportRequest(report_kind="leaderboard"))
        self._standing_for(sources, "raise")
        collect_report(sources, ReportRequest(
            report_kind="leaderboard",
            branch_target=parse_report_branch_target("crane")))

        self.assertEqual(fingerprint(), before)

    def test_a_ranking_and_its_count_describe_one_field(self):
        """The swarm stores a row whenever it finishes an opener, so rows read
        and then counted in separate statements can disagree about the field."""
        answers = ["crane", "slate"]
        sources = self._leaderboard_sources(
            answers, ["crane", "slate", "raise", "howdy"])
        self._store_opener_reductions(sources, answers)
        reader = ScoreCache(sources.cache_path, answers,
                            checkpoint_on_close=False, read_only=True)
        self.addCleanup(reader.close)
        writer = ScoreCache(sources.cache_path, answers,
                            checkpoint_on_close=False)
        self.addCleanup(writer.close)

        class FinishAnOpenerBeforeTheCount:
            def __init__(self, connection, on_count):
                self._connection = connection
                self._on_count = on_count

            def execute(self, statement, *arguments):
                if "COUNT(*)" in statement:
                    self._on_count()
                return self._connection.execute(statement, *arguments)

            def __getattr__(self, name):
                return getattr(self._connection, name)

        reader._conn = FinishAnOpenerBeforeTheCount(
            reader._conn,
            lambda: writer.write_opener_erd("howdy", ERD_ALL, 3.0, 4, 2))

        ranking = reader.opener_ranking(ERD_ALL)

        self.assertEqual(len(ranking["rows"]), 3)
        self.assertEqual(ranking["count"], 3)
        # The next read sees the opener the swarm finished meanwhile.
        self.assertEqual(reader.opener_ranking(ERD_ALL)["count"], 4)

    def test_the_ranking_stops_at_the_limit_but_counts_every_finished_opener(self):
        sources = self._leaderboard_sources(
            ["crane", "slate"], ["crane", "slate", "raise", "howdy"])
        self._store_opener_reductions(sources, ["crane", "slate"])

        data = collect_report(sources, ReportRequest(
            report_kind="leaderboard", filters=ReportFilters(limit=2)))["data"]

        self.assertEqual([row["word"] for row in leaderboard_rows(data)],
                         ["crane", "slate"])
        self.assertEqual(data["total_rows"], 3)
        self.assertEqual(data["counts"], {"complete": 3, "pending": 1})

    def test_the_response_group_scale_is_the_widest_split_among_finished_openers(self):
        sources = self._leaderboard_sources(
            ["crane", "slate"], ["crane", "slate", "raise", "howdy"])
        self._store_opener_reductions(sources, ["crane", "slate"])

        data = collect_report(
            sources, ReportRequest(report_kind="leaderboard"))["data"]

        self.assertEqual(data["maximum_response_group_count"], 2)

    def test_a_ranking_with_no_finished_opener_has_no_response_group_scale(self):
        sources = self._leaderboard_sources(
            ["crane", "slate"], ["crane", "slate", "raise", "howdy"])

        data = collect_report(
            sources, ReportRequest(report_kind="leaderboard"))["data"]

        self.assertNotIn("maximum_response_group_count", data)
        self.assertEqual(data["counts"], {"complete": 0, "pending": 4})

    def test_leaderboard_report_counts_partition_the_candidate_list(self):
        report = collect_report(
            self.sources, ReportRequest(report_kind="leaderboard")
        )
        data = report["data"]
        counts = data["counts"]
        self.assertEqual(
            counts["complete"] + counts["pending"],
            data["candidate_count"],
        )
        self.assertEqual(len(leaderboard_rows(data)), counts["complete"])
        erds = [row["erd"] for row in leaderboard_rows(data)]
        self.assertEqual(erds, sorted(erds))
        rows = leaderboard_rows(data)
        self.assertEqual([row["rank"] for row in rows],
                         list(range(1, len(rows) + 1)))

    def test_leaderboard_reports_honest_empty_on_cache_error(self):
        # A cache failure must not publish a truncated ranking that reads as
        # complete; the report is empty with the error on the source.
        sources = self._leaderboard_sources(
            ["crane", "slate"], ["crane", "slate", "raise"]
        )
        with patch.object(
            ScoreCache, "ranked_openers",
            side_effect=sqlite3.OperationalError("cache read failed"),
        ):
            report = collect_report(
                sources, ReportRequest(report_kind="leaderboard")
            )
        self.assertFalse(report["sources"]["cache"]["ok"])
        self.assertIn("cache read failed", report["sources"]["cache"]["error"])
        data = report["data"]
        self.assertEqual(data["rows"], [])
        self.assertEqual(data["total_rows"], 0)
        self.assertEqual(
            data["counts"], {"complete": 0, "pending": 0}
        )
        self.assertEqual(data["candidate_count"], 3)

    def test_rich_spine_parser_preserves_legacy_tuple_contract(self):
        path = "3:KHAKI:--y--/33→4:NURDY:---y-/17"
        expected = [
            (3, "KHAKI", "--y--", "33"),
            (4, "NURDY", "---y-", "17"),
        ]
        self.assertEqual(parse_rich_spine(path), expected)
        self.assertEqual(erd_search._parse_spine(path), expected)

    def test_worker_descent_is_normalized_without_changing_parser(self):
        parsed = parse_rich_spine("3:KHAKI:--y--/33→4:RAISE:---y-/17")
        descent = normalize_worker_descent(parsed, set(ANSWERS))
        self.assertEqual(descent[0], {
            "guess_depth": 3,
            "word": "khaki",
            "pattern": "--y--",
            "answer_count_text": "33",
            "word_is_answer": True,
        })
        self.assertFalse(descent[1]["word_is_answer"])
        self.assertIsInstance(parsed[0], tuple)

    def test_branch_reference_is_stable_long_and_distinct(self):
        reference = branch_reference(b"branch-one")
        self.assertEqual(reference, branch_reference(b"branch-one"))
        self.assertEqual(len(reference), 12)
        self.assertNotEqual(reference, branch_reference(b"branch-two"))
        self.assertNotIn("@", reference)

    def test_empty_sources_produce_complete_json_report(self):
        report = collect_overview_report(self.sources)
        self.assertEqual(json.loads(json.dumps(report)), report)
        self.assertEqual(set(report), {
            "schema_version", "report_kind", "generated_at", "branch_target",
            "filters", "tree", "sources", "data",
        })
        self.assertFalse(report["tree"])
        self.assertTrue(report["sources"]["queue"]["ok"])
        self.assertTrue(report["sources"]["telemetry"]["ok"])
        self.assertTrue(report["sources"]["cache"]["ok"])
        self.assertEqual(report["data"]["branches"], [])
        self.assertEqual(report["data"]["workers"], [])

    def test_queue_and_cache_fail_independently(self):
        missing_directory = os.path.join(self.temporary_directory.name, "missing")
        unavailable_queue = ReportOpeners(
            queue_path=os.path.join(missing_directory, "queue.sqlite3"),
            cache_path=self.cache_path,
            answer_list_path=self.answer_list_path,
            candidate_list_path=self.candidate_list_path,
            telemetry_path=os.path.join(missing_directory, "telemetry.sqlite3"),
        )
        report = collect_overview_report(unavailable_queue)
        self.assertFalse(report["sources"]["queue"]["ok"])
        self.assertFalse(report["sources"]["telemetry"]["ok"])
        self.assertTrue(report["sources"]["cache"]["ok"])

        unavailable_cache = ReportOpeners(
            queue_path=self.queue_path,
            cache_path=os.path.join(missing_directory, "cache.sqlite3"),
            answer_list_path=self.answer_list_path,
            candidate_list_path=self.candidate_list_path,
            telemetry_path=self.telemetry_path,
        )
        report = collect_overview_report(unavailable_cache)
        self.assertTrue(report["sources"]["queue"]["ok"])
        self.assertFalse(report["sources"]["cache"]["ok"])

    def test_missing_queue_opener_does_not_create_database_files(self):
        missing_queue_path = os.path.join(
            self.temporary_directory.name, "missing-queue.sqlite3"
        )
        missing_telemetry_path = os.path.join(
            self.temporary_directory.name, "missing-telemetry.sqlite3"
        )
        unavailable_queue = ReportOpeners(
            queue_path=missing_queue_path,
            cache_path=self.cache_path,
            answer_list_path=self.answer_list_path,
            candidate_list_path=self.candidate_list_path,
            telemetry_path=missing_telemetry_path,
        )

        report = collect_overview_report(unavailable_queue)

        self.assertFalse(report["sources"]["queue"]["ok"])
        self.assertFalse(report["sources"]["telemetry"]["ok"])
        self.assertFalse(os.path.exists(missing_queue_path))
        self.assertFalse(os.path.exists(missing_telemetry_path))

    def test_answer_list_failure_skips_queue_and_cache_normalization(self):
        with (
            patch("report_model.load_word_list", side_effect=OSError("missing answers")),
            patch("report_model.ERDQueue") as queue_class,
        ):
            report = collect_overview_report(self.sources)
        queue_class.assert_not_called()
        self.assertFalse(report["sources"]["queue"]["ok"])
        self.assertIn("missing answers", report["sources"]["queue"]["error"])
        self.assertFalse(report["sources"]["cache"]["ok"])
        self.assertIn("missing answers", report["sources"]["cache"]["error"])
        self.assertEqual(report["data"]["branches"], [])
        self.assertEqual(report["data"]["workers"], [])

    def test_answer_list_failure_only_degrades_the_answer_asterisk(self):
        # Queue/tree/hotspot reports use the answer list purely to decorate
        # words with word_is_answer/best_guess_is_answer -- they are fully
        # meaningful without it. A missing or unreadable answer list must
        # cost only that decoration, not the report, and must never be
        # blamed on the (perfectly healthy) queue database.
        branch_key = ScoreCache.encode_subset(ANSWERS[:3])
        queue = self._open_queue()
        queue.create_branch(
            branch_key, 3, 5, opener="salet", opener_pattern=0,
            budget=4, spine="salet ----- crane y----",
        )
        queue._conn.execute(
            "UPDATE active_branches SET best_guess = 'crane', best_erd = 2.25 "
            "WHERE branch_id = ?",
            (queue._intern_branch(branch_key),),
        )
        queue.close()

        with patch("report_model.load_word_list", side_effect=OSError("missing answers")):
            queue_report = collect_report(self.sources, ReportRequest(report_kind="queue"))
            tree_report = collect_report(self.sources, ReportRequest(tree=True))
            hotspot_report = collect_report(self.sources, ReportRequest(report_kind="hotspots"))

        for report in (queue_report, tree_report, hotspot_report):
            self.assertTrue(report["sources"]["queue"]["ok"])
            self.assertIsNone(report["sources"]["queue"]["error"])

        # crane is a real answer word, but with the answer list unreadable
        # neither the spine step nor the best guess can be starred.
        row = queue_report["data"]["rows"][0]
        self.assertEqual(row["spine"][1]["word"], "crane")
        self.assertFalse(row["spine"][1]["word_is_answer"])
        self.assertEqual(row["best_guess"], "crane")
        self.assertFalse(row["best_guess_is_answer"])

        root_step = tree_report["data"]["nodes"][0]["step"]
        self.assertEqual(root_step["word"], "salet")
        self.assertFalse(root_step["word_is_answer"])

        self.assertEqual(hotspot_report["data"]["rows"][0]["best_guess"], "crane")
        self.assertFalse(hotspot_report["data"]["rows"][0]["best_guess_is_answer"])

    def test_queue_collection_error_does_not_relabel_attached_telemetry(self):
        with patch.object(
            ERDQueue, "counts_by_status",
            side_effect=sqlite3.OperationalError("queue read failed"),
        ):
            report = collect_overview_report(self.sources)
        self.assertFalse(report["sources"]["queue"]["ok"])
        self.assertIn("queue read failed", report["sources"]["queue"]["error"])
        self.assertTrue(report["sources"]["telemetry"]["ok"])
        self.assertIsNone(report["sources"]["telemetry"]["error"])

    def test_programming_error_in_queue_collection_is_not_masked(self):
        with patch.object(ERDQueue, "counts_by_status", side_effect=KeyError("bug")):
            with self.assertRaises(KeyError):
                collect_overview_report(self.sources)

    def test_epoch_metadata_is_queue_opener_metadata(self):
        queue = self._open_queue()
        queue.set_epoch(7, label="bounded-claims", git_sha="abcdef12")
        queue.close()
        report = collect_overview_report(self.sources)
        self.assertEqual(report["sources"]["queue"]["epoch"], 7)
        self.assertEqual(report["sources"]["queue"]["label"], "bounded-claims")
        self.assertEqual(report["sources"]["queue"]["git_sha"], "abcdef12")
        self.assertEqual(set(report["sources"]["telemetry"]), {
            "path", "ok", "error",
        })

    def test_custom_paths_are_retained_without_erd_search_ownership(self):
        self.assertEqual(self.sources.answer_list_path, self.answer_list_path)
        self.assertEqual(
            self.sources.candidate_list_path, self.candidate_list_path
        )
        report = collect_overview_report(self.sources)
        self.assertEqual(report["sources"]["queue"]["path"], self.queue_path)
        self.assertEqual(report["sources"]["cache"]["path"], self.cache_path)

    def test_active_branch_and_worker_normalize_domain_fields(self):
        now = int(time.time())
        branch_key = ScoreCache.encode_subset(ANSWERS[:3])
        queue = self._open_queue()
        queue.add_pending_many([(branch_key, 3, 9, "SALET", 0)])
        queue.claim_next("worker-2")
        queue.create_branch(
            branch_key, 3, 10, priority=9, opener="SALET",
            opener_pattern=0, budget=4, spine="SALET ----- CRANE y----",
        )
        queue._conn.execute(
            "INSERT INTO candidate_claims "
            "(branch_id, idx, claimed_by, claimed_at, done, done_at) "
            "VALUES (?, 0, 'worker-2', ?, 1, ?)",
            (queue._intern_branch(branch_key), now, now),
        )
        queue._conn.execute(
            "UPDATE active_branches SET bulk_done_candidates = 2, "
            "one_level_erd_pruned_candidates = 1, "
            "two_level_erd_pruned_candidates = 1, "
            "best_guess = 'CRANE', best_erd = 2.25, best_max_depth = 3, "
            "nodes_spent = 1234 WHERE branch_id = ?",
            (queue._intern_branch(branch_key),),
        )
        queue.heartbeat(
            "worker-2", pid=42, current_branch_key=branch_key, n_words=3,
            started_at=now, claims_done=7, claim_idx=4,
            claim_started_at=now, cache_hits=5, cache_misses=2, n_ok=3,
            n_cutoff=4, n_pruned=1, best_guess="CRANE", best_erd=2.25,
            bound_erd=2.5, cur_candidate="NURDY", cur_max_depth=5,
            cur_nodes=900, node_rate=45.5,
            cur_path="3:KHAKI:--y--/3→4:NURDY:---y-/2",
        )
        queue.close()

        with patch("report_model.time.time", return_value=now):
            report = collect_overview_report(self.sources)
        branch = report["data"]["branches"][0]
        worker = report["data"]["workers"][0]
        self.assertEqual(branch["branch_status"], "evaluating")
        self.assertEqual(branch["branch_worker_status"], "active")
        self.assertEqual(branch["raw_status"], "in_progress")
        self.assertFalse(branch["is_cooperative"])
        self.assertEqual(branch["guess_depth"], 2)
        self.assertEqual(branch["opener_pattern"], "-----")
        self.assertEqual(branch["completed_candidate_count"], 1)
        self.assertEqual(branch["bulk_completed_candidate_count"], 2)
        self.assertEqual(branch["one_level_erd_pruned_candidate_count"], 1)
        self.assertEqual(branch["two_level_erd_pruned_candidate_count"], 1)
        self.assertEqual(branch["best_max_remaining_depth"], 3)
        self.assertNotIn("best_max_depth", branch)
        self.assertTrue(branch["best_guess_is_answer"])
        self.assertEqual(worker["candidate_index"], 4)
        self.assertNotIn("claim_idx", worker)
        self.assertEqual(worker["current_max_guess_depth"], 5)
        self.assertNotIn("cur_max_depth", worker)
        self.assertTrue(worker["current_candidate_is_answer"])
        self.assertTrue(worker["best_guess_is_answer"])
        self.assertTrue(worker["descent"][0]["word_is_answer"])
        self.assertEqual(report["data"]["worker_totals"]["cache_hit_count"], 5)
        self.assertGreater(report["data"]["disk"]["total_bytes"], 0)
        self.assertGreaterEqual(report["data"]["disk"]["queue_wal_bytes"], 0)

    def test_all_gray_legacy_spine_fallback_has_one_guess(self):
        branch_key = b"legacy-gray"
        queue = self._open_queue()
        queue.create_branch(
            branch_key, 2, 4, opener="SALET", opener_pattern=0
        )
        queue.close()
        report = collect_overview_report(self.sources)
        branch = report["data"]["branches"][0]
        self.assertEqual(branch["guess_depth"], 1)
        self.assertEqual(branch["spine"][0]["pattern"], "-----")

    def test_cooperative_branch_is_active_and_counted(self):
        queue = self._open_queue()
        queue.create_branch(b"cooperative", 3, 5)
        queue.close()
        report = collect_overview_report(self.sources)
        self.assertTrue(report["data"]["branches"][0]["is_cooperative"])
        self.assertEqual(
            report["data"]["queue_counts"]["evaluating_cooperative_branch_count"], 1
        )

    def test_finalizing_user_branch_is_not_counted_as_evaluating(self):
        branch_key = b"finalizing-user"
        queue = self._open_queue()
        queue.add_pending_many([(branch_key, 3, 5, "SALET", 0)])
        queue.claim_next("worker-1")
        queue.create_branch(branch_key, 3, 5)
        queue.try_finalize_branch(branch_key)
        queue.close()

        report = collect_overview_report(self.sources)
        queue_counts = report["data"]["queue_counts"]
        self.assertEqual(queue_counts["evaluating_user_branch_count"], 0)
        self.assertEqual(queue_counts["finalizing_branch_count"], 1)

    def test_overview_uses_one_queue_snapshot_and_preserves_worker_ramps(self):
        now = int(time.time())
        branch_key = b"ramp-branch"
        queue = self._open_queue()
        queue.create_branch(branch_key, 3, 5)
        branch_id = queue._intern_branch(branch_key)
        queue._conn.executemany(
            "INSERT INTO candidate_claims "
            "(branch_id, idx, claimed_by, claimed_at, done, done_at) "
            "VALUES (?, ?, 'worker-1', ?, 1, ?)",
            [(branch_id, index, now, now) for index in (1, 3)],
        )
        queue.heartbeat("worker-1", 1, branch_key, 3, now, 2)
        queue.close()

        with (
            patch.object(
                ERDQueue, "report_queue_rows", autospec=True,
                side_effect=ERDQueue.report_queue_rows,
            ) as report_queue_rows,
            patch("report_model.time.time", return_value=now),
        ):
            report = collect_overview_report(self.sources)

        self.assertEqual(report_queue_rows.call_count, 1)
        self.assertEqual(
            decode_candidate_bitmap(
                report["data"]["branches"][0]["completed_candidate_bitmap"],
                report["data"]["branches"][0]["candidate_count"]),
            [1, 3]
        )

    def test_active_report_rows_ignore_inactive_claim_history(self):
        now = int(time.time())
        active_branch_key = b"active-branch"
        inactive_branch_key = b"inactive-branch"
        queue = self._open_queue()
        queue.create_branch(active_branch_key, 3, 5)
        queue.heartbeat("worker-1", 1, active_branch_key, 3, now, 0)
        queue.create_branch(inactive_branch_key, 3, 100_000)
        inactive_branch_id = queue._intern_branch(inactive_branch_key)
        queue._conn.execute("BEGIN")
        queue._conn.executemany(
            "INSERT INTO candidate_claims "
            "(branch_id, idx, claimed_by, claimed_at, done, done_at) "
            "VALUES (?, ?, 'worker-2', ?, 1, ?)",
            (
                (inactive_branch_id, candidate_index, now, now)
                for candidate_index in range(100_000)
            ),
        )
        queue._conn.execute("COMMIT")

        started_at = time.monotonic()
        result = queue.report_queue_rows({"branch_worker_statuses": ("active",)})
        elapsed_seconds = time.monotonic() - started_at
        queue.close()

        self.assertEqual(
            [row["branch_key"] for row in result["rows"]], [active_branch_key]
        )
        self.assertLess(elapsed_seconds, 1.0)

    def test_branch_report_lists_live_off_branch_claim_holders(self):
        now = int(time.time())
        parent_key = b"parent-branch"
        child_key = b"child-branch"
        queue = self._open_queue()
        queue.create_branch(
            parent_key, 3, 10, opener="SALET", opener_pattern=0, budget=5
        )
        queue.create_branch(
            child_key, 2, 10, opener="SALET", opener_pattern=6, budget=4
        )
        parent_id = queue._intern_branch(parent_key)
        queue._conn.execute(
            "INSERT INTO candidate_claims "
            "(branch_id, idx, claimed_by, claimed_at, done) "
            "VALUES (?, 17, 'worker-5', ?, 0)",
            (parent_id, now),
        )
        queue.heartbeat(
            "worker-5", pid=55, current_branch_key=child_key, n_words=2,
            started_at=now, claims_done=9, claim_idx=3, claim_started_at=now,
            cur_candidate="BEEFY", cur_max_depth=5,
        )
        queue.close()
        report = collect_report(self.sources, ReportRequest(
            report_kind="auto",
            branch_target=parse_report_branch_target(
                "@" + branch_reference(parent_key)
            ),
            filters=ReportFilters(),
        ))
        ownership = report["data"]["branch_ownership"]
        self.assertEqual(ownership["live_workers"], [])
        self.assertEqual(
            [worker["worker_id"] for worker in ownership["claim_holders_off_branch"]],
            ["worker-5"],
        )
        off_branch_holder = ownership["claim_holders_off_branch"][0]
        self.assertEqual(off_branch_holder["branch_reference"], branch_reference(child_key))
        self.assertEqual(off_branch_holder["in_flight_claim_count"], 1)
        self.assertEqual(off_branch_holder["branch_context"][0]["word"], "salet")
        self.assertEqual(off_branch_holder["branch_context"][0]["pattern"], "---g-")

    def test_finalizing_branch_remains_visible_after_worker_departure(self):
        now = int(time.time())
        live_key = b"live-finalizing"
        dead_key = b"dead-finalizing"
        queue = self._open_queue()
        for key, worker_id in ((live_key, "worker-1"), (dead_key, "worker-3")):
            queue.create_branch(key, 2, 1)
            queue.try_finalize_branch(key)
            queue.heartbeat(worker_id, 10, key, 2, now, 0)
        queue._conn.execute(
            "UPDATE worker_heartbeat SET updated_at = ? WHERE worker_id = 'worker-3'",
            (now - 31,),
        )
        queue.close()
        with patch("report_model.time.time", return_value=now):
            report = collect_overview_report(self.sources)
        self.assertEqual(len(report["data"]["branches"]), 2)
        branches = {
            row["branch_key_hex"]: row for row in report["data"]["branches"]
        }
        self.assertEqual(branches[live_key.hex()]["branch_status"], "finalizing")
        self.assertEqual(branches[live_key.hex()]["branch_worker_status"], "active")
        self.assertEqual(branches[dead_key.hex()]["branch_status"], "finalizing")
        self.assertEqual(branches[dead_key.hex()]["branch_worker_status"], "waiting")
        self.assertEqual(
            set(branches), {live_key.hex(), dead_key.hex()}
        )
        self.assertEqual(report["data"]["queue_counts"]["finalizing_branch_count"], 2)
        self.assertEqual(len(report["data"]["workers"]), 2)
        self.assertEqual(sum(worker["is_live"] for worker in report["data"]["workers"]), 1)

    def test_worker_on_removed_branch_is_not_on_a_live_branch(self):
        now = int(time.time())
        live_key = b"live-branch-xx"
        removed_key = b"gone-branch-xx"
        queue = self._open_queue()
        queue.create_branch(live_key, 2, 4)
        queue.heartbeat("worker-1", 1, live_key, 2, now, 0)
        # worker-2 still names a branch that has no pending or active row, as
        # happens for one heartbeat interval after a branch is finalized and
        # removed while the worker moves on to its next claim.
        queue.heartbeat("worker-2", 2, removed_key, 2, now, 0)
        queue.close()
        with patch("report_model.time.time", return_value=now):
            report = collect_overview_report(self.sources)
        branch_keys = {
            row["branch_key_hex"] for row in report["data"]["branches"]
        }
        self.assertEqual(branch_keys, {live_key.hex()})
        workers = {
            worker["worker_id"]: worker for worker in report["data"]["workers"]
        }
        self.assertTrue(workers["worker-1"]["on_active_branch"])
        self.assertFalse(workers["worker-2"]["on_active_branch"])

    def test_idle_worker_is_not_on_a_live_branch(self):
        now = int(time.time())
        queue = self._open_queue()
        queue.heartbeat("worker-1", 1, None, 0, now, 0)
        queue.close()
        with patch("report_model.time.time", return_value=now):
            report = collect_overview_report(self.sources)
        worker = report["data"]["workers"][0]
        self.assertIsNone(worker["branch_key_hex"])
        self.assertFalse(worker["on_active_branch"])

    def test_branch_worker_without_candidate_is_coordinating(self):
        now = int(time.time())
        key = b"coord-branch-x"
        queue = self._open_queue()
        queue.create_branch(key, 2, 4)
        queue.heartbeat("worker-1", 1, key, 2, now, 0, cur_candidate="crane")
        queue.heartbeat("worker-2", 2, key, 2, now, 0)
        queue.close()
        with patch("report_model.time.time", return_value=now):
            report = collect_overview_report(self.sources)
        workers = {
            worker["worker_id"]: worker for worker in report["data"]["workers"]
        }
        self.assertEqual(workers["worker-1"]["state"], "working")
        self.assertEqual(workers["worker-2"]["state"], "coordinating")

    def test_overview_status_filter_tracks_worker_arrival_and_departure(self):
        now = int(time.time())
        working_key = b"working-branch"
        waiting_key = b"waiting-branch"
        queue = self._open_queue()
        queue.create_branch(working_key, 2, 4)
        queue.create_branch(waiting_key, 3, 4)
        queue.heartbeat("worker-1", 1, working_key, 2, now, 0)
        queue.close()

        active_request = ReportRequest(filters=ReportFilters(
            branch_worker_statuses=("active",)
        ))
        with patch("report_model.time.time", return_value=now):
            active_report = collect_report(self.sources, active_request)
        self.assertEqual(
            [row["branch_key_hex"] for row in active_report["data"]["branches"]],
            [working_key.hex()],
        )

        queue = self._open_queue()
        queue._conn.execute(
            "UPDATE worker_heartbeat SET updated_at = ? WHERE worker_id = ?",
            (now - WORKER_LIVENESS_SECONDS - 1, "worker-1"),
        )
        queue.close()
        with patch("report_model.time.time", return_value=now):
            active_report = collect_report(self.sources, active_request)
            waiting_report = collect_report(self.sources, ReportRequest(
                filters=ReportFilters(branch_worker_statuses=("waiting",), limit=1)
            ))
        self.assertEqual(active_report["data"]["branches"], [])
        self.assertEqual(len(waiting_report["data"]["branches"]), 1)
        self.assertEqual(
            waiting_report["data"]["branches"][0]["branch_worker_status"], "waiting"
        )

    def test_pending_overview_includes_scheduled_branch_before_evaluation(self):
        branch_key = b"queued-branch"
        queue = self._open_queue()
        queue.add_pending_many([(branch_key, 3, 5, "raise", 0)])
        queue.close()

        report = collect_report(self.sources, ReportRequest(
            filters=ReportFilters(branch_statuses=("queued",))
        ))
        self.assertEqual(len(report["data"]["branches"]), 1)
        branch = report["data"]["branches"][0]
        self.assertEqual(branch["branch_key_hex"], branch_key.hex())
        self.assertEqual(branch["branch_status"], "queued")
        self.assertIsNone(branch["branch_worker_status"])
        self.assertIsNone(branch["candidate_count"])

    def test_candidate_progress_batch_handles_all_states(self):
        first_key = b"first"
        second_key = b"second"
        missing_key = b"missing"
        queue = self._open_queue()
        queue.create_branch(first_key, 2, 4)
        queue.create_branch(second_key, 2, 4)
        queue._conn.execute(
            "INSERT INTO candidate_claims (branch_id, idx, done) VALUES (?, 0, 1)",
            (queue._intern_branch(first_key),),
        )
        queue._conn.execute(
            "UPDATE active_branches SET bulk_done_candidates = 3, "
            "one_level_erd_pruned_candidates = 3 "
            "WHERE branch_id = ?", (queue._intern_branch(second_key),),
        )
        progress = queue.candidate_progress_by_branch_keys(
            [first_key, second_key, missing_key]
        )
        self.assertEqual(queue.candidate_progress_by_branch_keys([]), {})
        self.assertEqual(progress[first_key]["completed_candidate_count"], 1)
        self.assertEqual(progress[second_key]["bulk_completed_candidate_count"], 3)
        self.assertEqual(progress[missing_key], {
            "completed_candidate_count": 0,
            "bulk_completed_candidate_count": 0,
            "one_level_erd_pruned_candidate_count": 0,
            "two_level_erd_pruned_candidate_count": 0,
        })
        queue.close()

    def test_cache_summary_and_dispatch(self):
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        now = int(time.time())
        cache._conn.execute(
            "INSERT INTO branch_best_by_policy "
            "(branch_key, policy, answer_list_id, best_guess, best_score, updated_at) "
            "VALUES (?, ?, ?, 'salet', 2.0, ?)",
            (b"exact", ERD_ALL, cache.answer_list_id, now),
        )
        cache._conn.execute(
            "INSERT INTO branch_loss_by_policy "
            "(branch_key, policy, answer_list_id, loss_budget, updated_at) "
            "VALUES (?, ?, ?, 3, ?)",
            (b"loss", ERD_ALL, cache.answer_list_id, now),
        )
        self.assertEqual(cache.erd_report_summary(ERD_ALL, now - 1), {
            "exact_branch_count": 1,
            "recent_exact_branch_count": 1,
            "budgeted_result_count": 0,
            "budgeted_branch_count": 0,
            "recent_budgeted_result_count": 0,
            "loss_branch_count": 1,
        })
        cache.close()
        report = collect_report(self.sources, ReportRequest())
        self.assertEqual(report["data"]["cache_summary"]["exact_branch_count"], 1)
        self.assertEqual(ReportRequest().report_kind, "auto")
        with self.assertRaisesRegex(ValueError, "unsupported report kind: hotspot"):
            collect_report(self.sources, ReportRequest("hotspot"))

    def test_result_totals_are_carried_and_recounted_on_schedule(self):
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        self.addCleanup(cache.close)
        sources = SimpleNamespace(cache_path=self.cache_path)

        def insert(branch_key):
            cache._conn.execute(
                "INSERT INTO branch_best_by_policy (branch_key, policy, "
                "answer_list_id, best_guess, best_score, updated_at) "
                "VALUES (?, ?, ?, 'salet', 2.0, 1)",
                (branch_key, ERD_ALL, cache.answer_list_id))

        def exact_count(generated_at):
            return report_model._erd_result_totals(
                cache, sources, generated_at)["exact_branch_count"]

        for branch_key in (b"first", b"second"):
            insert(branch_key)
        started_at = 1_000_000
        self.assertEqual(exact_count(started_at), 2)
        insert(b"third")
        self.assertEqual(exact_count(started_at + 2), 3)
        # A repair deletes below the mark: counting on cannot see it, and the
        # scheduled recount does.
        cache._conn.execute(
            "DELETE FROM branch_best_by_policy WHERE branch_key = ?", (b"first",))
        recount_at = started_at + report_model.RESULT_TOTALS_RECOUNT_SECONDS
        self.assertEqual(exact_count(recount_at), 3)
        self.assertEqual(exact_count(recount_at + 1), 2)

    def test_exact_distribution_is_carried_and_recounted_on_schedule(self):
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        self.addCleanup(cache.close)
        sources = SimpleNamespace(cache_path=self.cache_path)

        def insert(branch_key):
            cache._conn.execute(
                "INSERT INTO branch_best_by_policy (branch_key, policy, "
                "answer_list_id, best_guess, best_score, max_depth, updated_at) "
                "VALUES (?, ?, ?, 'salet', 2.0, 3, 1)",
                (branch_key, ERD_ALL, cache.answer_list_id))

        def at_depth_three(generated_at):
            return report_model._exact_result_distribution(
                cache, sources, generated_at)["counts"][(3, None)]

        for branch_key in (b"first", b"second"):
            insert(branch_key)
        started_at = 1_000_000
        self.assertEqual(at_depth_three(started_at), 2)
        insert(b"third")
        self.assertEqual(at_depth_three(started_at + 2), 3)
        cache._conn.execute(
            "DELETE FROM branch_best_by_policy WHERE branch_key = ?", (b"first",))
        recount_at = started_at + report_model.RESULT_TOTALS_RECOUNT_SECONDS
        self.assertEqual(at_depth_three(recount_at), 3)
        self.assertEqual(at_depth_three(recount_at + 1), 2)

    def test_cache_report_counts_one_cache_while_results_land(self):
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        cache.write(ScoreCache.encode_subset(ANSWERS[:3]), ERD_ALL, "cigar",
                    2.0, max_depth=3)
        cache.close()
        original = ScoreCache.exact_result_distribution
        landed = []

        def land_one_first(score_cache, policy, previous=None):
            if not landed:
                landed.append(True)
                writer = ScoreCache(self.cache_path, ANSWERS,
                                    checkpoint_on_close=False)
                writer.write(ScoreCache.encode_subset(ANSWERS[3:6]), ERD_ALL,
                             "awake", 2.2, max_depth=4)
                writer.close()
            return original(score_cache, policy, previous)

        with patch.object(ScoreCache, "exact_result_distribution",
                          land_one_first):
            data = report_model.collect_cache_report(
                self.sources, ReportRequest(report_kind="cache"))["data"]

        self.assertEqual(landed, [True])
        self.assertEqual(data["summary"]["exact_branch_count"], 1)
        self.assertEqual(
            data["distributions"]["state_branch_counts"]["exact_branch_count"],
            1)
        later = report_model.collect_cache_report(
            self.sources, ReportRequest(report_kind="cache"))["data"]
        self.assertEqual(
            later["distributions"]["state_branch_counts"]["exact_branch_count"],
            2)

    def test_cache_reference_resolves_finalized_branch_without_a_spine(self):
        branch_key = b"finalized branch"
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        cache.write(branch_key, ERD_ALL, "salet", 2.0)
        reference = branch_reference(branch_key)
        queue = self._open_queue()
        resolved = resolve_branch_reference(queue, reference[:8], cache)
        self.assertEqual(bytes(resolved["branch_key"]), branch_key)
        self.assertIsNone(resolved["spine"])
        queue.close()
        cache.close()

    def test_branch_reference_migration_backfills_once(self):
        branch_key = b"pre-migration branch"
        # A database that predates the migration, not the current cache that
        # setUp created.
        for suffix in ("", "-wal", "-shm"):
            if os.path.exists(self.cache_path + suffix):
                os.remove(self.cache_path + suffix)
        connection = sqlite3.connect(self.cache_path)
        connection.execute(
            "CREATE TABLE schema_migrations "
            "(name TEXT PRIMARY KEY, completed_at INTEGER NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE branch_best_by_policy "
            "(branch_key BLOB NOT NULL, policy TEXT NOT NULL, "
            "answer_list_id TEXT NOT NULL, best_guess TEXT NOT NULL, "
            "best_score REAL NOT NULL, updated_at INTEGER NOT NULL, "
            "PRIMARY KEY (branch_key, policy, answer_list_id))"
        )
        connection.execute(
            "CREATE TABLE branch_loss_by_policy "
            "(branch_key BLOB NOT NULL, policy TEXT NOT NULL, "
            "answer_list_id TEXT NOT NULL, loss_budget INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, "
            "PRIMARY KEY (branch_key, policy, answer_list_id))"
        )
        connection.execute(
            "INSERT INTO branch_best_by_policy VALUES (?, 'policy', 'answers', "
            "'salet', 2.0, 1)", (branch_key,)
        )
        connection.commit()
        connection.close()
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        migration_count = cache._conn.execute(
            "SELECT COUNT(*) FROM schema_migrations "
            "WHERE name = 'add_branch_references'"
        ).fetchone()[0]
        indexes = {row[1] for row in cache._conn.execute(
            "PRAGMA index_list(branch_best_by_policy)"
        )}
        self.assertEqual(migration_count, 1)
        self.assertIn("idx_branch_best_by_policy_reference", indexes)
        self.assertEqual(cache._conn.execute(
            "SELECT branch_reference FROM branch_best_by_policy"
        ).fetchone()[0], branch_reference(branch_key))
        cache.close()
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        self.assertEqual(cache._conn.execute(
            "SELECT COUNT(*) FROM schema_migrations "
            "WHERE name = 'add_branch_references'"
        ).fetchone()[0], 1)
        cache.close()

    def test_cache_reference_reports_ambiguous_prefix_without_a_spine(self):
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        first_key = second_key = None
        keys_by_prefix = {}
        for index in range(10000):
            branch_key = f"branch {index}".encode()
            prefix = branch_reference(branch_key)[:4]
            if prefix in keys_by_prefix:
                first_key, second_key = keys_by_prefix[prefix], branch_key
                break
            keys_by_prefix[prefix] = branch_key
        self.assertIsNotNone(first_key)
        cache.write(first_key, ERD_ALL, "salet", 2.0)
        cache.write_loss(second_key, ERD_ALL, 3)
        queue = unittest.mock.Mock()
        queue.branch_rows_for_reference_prefix.return_value = [{
            "branch_key": first_key,
            "spine": "salet -----",
        }]
        queue.row_spine_text.return_value = "salet -----"
        with self.assertRaisesRegex(ValueError, "ambiguous") as raised:
            resolve_branch_reference(queue, branch_reference(first_key)[:4], cache)
        self.assertEqual(len(raised.exception.candidates), 2)
        self.assertIsNone(raised.exception.candidates[1]["spine"])
        cache.close()


class ERDFractionTest(unittest.TestCase):
    def test_a_fraction_is_never_reduced(self):
        # 54/18 is eighteen answers and fifty-four guesses across them; 3/1
        # would name a different population.
        self.assertEqual(
            attach_erd_fractions({"erd": 54 / 18}, 18),
            {"erd": 3.0, "erd_numerator": 54, "erd_denominator": 18})

    def test_a_padded_ceiling_reports_the_lattice_point_beneath_it(self):
        # At 3,209 answers the padding is 3.2e-6 in numerator units, beyond
        # the noise an exact value is allowed, so only a bound admits it.
        padded = 3 / 3209 + _CEIL_EPS
        row = attach_erd_fractions(
            {"ceiling": padded, "best_erd": padded}, 3209)
        self.assertEqual(
            (row["ceiling_numerator"], row["ceiling_denominator"]), (3, 3209))
        self.assertEqual(
            (row["best_erd_numerator"], row["best_erd_denominator"]),
            (None, None))

    def test_every_bound_field_admits_the_ceiling_padding(self):
        row = attach_erd_fractions({
            field: 52 / 19 + _CEIL_EPS for field in (
                "ceiling", "bound_erd", "available_bound", "wanted_ceiling")
        }, 19)
        for field in ("ceiling", "bound_erd", "available_bound", "wanted_ceiling"):
            self.assertEqual(
                (row[f"{field}_numerator"], row[f"{field}_denominator"]),
                (52, 19))

    def test_an_off_lattice_value_keeps_its_decimal_and_no_fraction(self):
        # 2.1 over eight answers is 16.8 guesses: no snapping to 17/8.
        self.assertEqual(
            attach_erd_fractions({"best_erd": 2.1}, 8),
            {"best_erd": 2.1, "best_erd_numerator": None,
             "best_erd_denominator": None})

    def test_a_value_with_no_known_answer_count_stays_decimal_only(self):
        for answer_count in (None, 0, True):
            self.assertEqual(
                attach_erd_fractions({"erd": 2.0, "ceiling": None}, answer_count),
                {"erd": 2.0, "erd_numerator": None, "erd_denominator": None,
                 "ceiling": None, "ceiling_numerator": None,
                 "ceiling_denominator": None})

    def test_a_report_row_is_expressed_over_its_own_answer_count(self):
        # A branch, a worker's current branch, and a finalization each name
        # their own answer count, at whatever depth they sit; a payload with
        # no answer count of its own is left for its producer.
        report = {"data": {
            "branches": [{"answer_count": 19, "best_erd": 52 / 19,
                          "ceiling": 53 / 19 + _CEIL_EPS}],
            "workers": [{"answer_count": 8, "bound_erd": 2.5}],
            "nested": {"rows": [[{"answer_count": 2, "erd": 1.5}]]},
            "queue": {"best_erd": 1.5},
            "statistic": {"answer_count": 4, "mean_erd": 2.0},
        }}
        report_model._attach_report_erd_fractions(report)
        data = report["data"]
        self.assertEqual(
            (data["branches"][0]["best_erd_numerator"],
             data["branches"][0]["ceiling_numerator"],
             data["branches"][0]["ceiling_denominator"]), (52, 53, 19))
        self.assertEqual(data["workers"][0]["bound_erd_numerator"], 20)
        self.assertEqual(data["nested"]["rows"][0][0]["erd_numerator"], 3)
        self.assertEqual(data["queue"], {"best_erd": 1.5})
        self.assertEqual(data["statistic"], {"answer_count": 4, "mean_erd": 2.0})


class OpenerReportTest(unittest.TestCase):
    setUp = ReportModelTest.setUp
    tearDown = ReportModelTest.tearDown
    _open_queue = ReportModelTest._open_queue

    def _opener_rows_for(self, word):
        report = collect_report(self.sources, ReportRequest(
            report_kind="openers",
            branch_target=parse_report_branch_target([word]),
        ))
        return {row["opener"]: row for row in report["data"]["rows"]}

    def test_collapsed_report_is_one_row_per_request_whatever_the_branch_count(self):
        # The report's unit is the request: a root that spawned a hundred
        # branches is one row, not a hundred, and no branch rows are emitted
        # until a request is named.
        queue = self._open_queue()
        queue.add_pending_many([
            (ScoreCache.encode_subset(ANSWERS[:2] + [f"w{index:04d}"]), 3, 5,
             "salet", index)
            for index in range(40)
        ])
        queue.add_pending_many([
            (ScoreCache.encode_subset(ANSWERS[:2] + [f"x{index:04d}"]), 3, 3,
             "crane", index)
            for index in range(15)
        ])
        queue.close()

        report = collect_report(
            self.sources, ReportRequest(report_kind="openers"))

        data = report["data"]
        self.assertEqual(len(data["summary"]), 2)
        self.assertEqual(data["rows"], [])
        self.assertEqual(data["matched_rows"], 0)
        rollups = {row["opener"]: row for row in data["summary"]}
        self.assertEqual(rollups["salet"]["branch_count"], 40)
        self.assertEqual(rollups["salet"]["open_branch_count"], 40)
        self.assertEqual(rollups["salet"]["done_branch_count"], 0)
        self.assertEqual(rollups["crane"]["branch_count"], 15)
        # Naming one request is what opens its branches.
        self.assertEqual(len(self._opener_rows_for("crane")), 1)

    def _queue_words(self, *rows):
        queue = self._open_queue()
        for index, (word, priority, count) in enumerate(rows):
            queue.add_pending_many([
                (ScoreCache.encode_subset(
                    ANSWERS[:2] + [f"{word}{item:04d}"]), 3, priority, word,
                 index * 100 + item)
                for item in range(count)
            ])
        queue.close()

    def _openers(self, **filters):
        report = collect_report(self.sources, ReportRequest(
            report_kind="openers", filters=ReportFilters(**filters)))
        return report["data"]

    def test_opener_state_filter_narrows_and_reports_what_it_hid(self):
        self._queue_words(("salet", 5, 3), ("crane", 1, 2))
        queue = self._open_queue()
        # CRANE's branches all finish, which resolves its memberships and
        # completes its only request, so the word reads complete.
        for item in range(2):
            queue.mark_done(
                ScoreCache.encode_subset(ANSWERS[:2] + [f"crane{item:04d}"]))
        queue.mark_openers_complete(queue.openers_ready_to_complete())
        queue.close()

        every = self._openers()
        self.assertEqual(every["total_opener_count"], 2)
        complete = self._openers(opener_states=("complete",))
        self.assertEqual(
            [row["opener"] for row in complete["summary"]], ["crane"])
        queued = self._openers(opener_states=("queued",))
        self.assertEqual(
            [row["opener"] for row in queued["summary"]], ["salet"])
        # The total is the unfiltered count, so a filtered report can say how
        # much it is hiding rather than looking like the whole queue.
        self.assertEqual(complete["total_opener_count"], 2)
        self.assertEqual(
            complete["matched_opener_count"], len(complete["summary"]))
        # Each state's count is what checking it alone would list, whatever
        # is checked now.
        self.assertEqual(complete["facet_counts"], {
            "opener_state": {"queued": 1, "active": 0, "complete": 1}})
        self.assertEqual(every["facet_counts"], complete["facet_counts"])

    def test_opener_report_marks_openers_that_are_themselves_answers(self):
        # SALET is in ANSWERS; RAISE is only in the candidate list (set up in
        # setUp), so the two words exercise both sides of opener_is_answer --
        # the field the web notch and the terminal '*' both key off.
        self._queue_words(("salet", 5, 1), ("raise", 5, 1))
        rows = {row["opener"]: row for row in self._openers()["summary"]}
        self.assertTrue(rows["salet"]["opener_is_answer"])
        self.assertFalse(rows["raise"]["opener_is_answer"])
        membership_rows = self._opener_rows_for("salet")
        self.assertTrue(membership_rows["salet"]["opener_is_answer"])

    def test_opener_sorts_order_by_the_column_named(self):
        self._queue_words(("salet", 5, 3), ("crane", 9, 1), ("nurdy", 1, 7))
        queue = self._open_queue()
        queue._conn.execute(
            "UPDATE opener_work SET requested_at = CASE opener "
            "WHEN 'salet' THEN 100 WHEN 'crane' THEN 300 "
            "WHEN 'nurdy' THEN 200 END"
        )
        queue._conn.commit()
        queue.close()

        # Every word is queued, so the default is the queue's own order.
        self.assertEqual(
            [row["opener"] for row in
             self._openers(sort="default")["summary"]],
            ["crane", "salet", "nurdy"])
        self.assertEqual(
            [row["opener"] for row in
             self._openers(sort="priority")["summary"]],
            ["crane", "salet", "nurdy"])
        self.assertEqual(
            [row["opener"] for row in
             self._openers(sort="word")["summary"]],
            ["crane", "nurdy", "salet"])
        self.assertEqual(
            [row["opener"] for row in
             self._openers(sort="branches")["summary"]],
            ["nurdy", "salet", "crane"])
        self.assertEqual(
            [row["opener"] for row in
             self._openers(sort="open")["summary"]],
            ["nurdy", "salet", "crane"])
        self.assertEqual(
            [row["opener"] for row in
             self._openers(sort="requested")["summary"]],
            ["crane", "nurdy", "salet"])
        self.assertEqual(
            [row["opener"] for row in
             self._openers(sort="age")["summary"]],
            ["salet", "nurdy", "crane"])

    def test_every_opener_sort_orders_by_the_column_it_names(self):
        """Every sort the server implements orders rows by its own field.

        The expected orders are declared as a table whose keys are checked
        against `_OPENER_SORT_KEYS`, so a sort added to the dispatch table
        without an ordering declared here fails rather than shipping
        unexercised.  `_sorted_openers` returns the rows untouched when its
        lookup misses, so an unimplemented sort leaves them in queue order —
        which none of these expectations match.
        """
        self._queue_words(("salet", 5, 3), ("crane", 9, 1), ("nurdy", 1, 2))
        queue = self._open_queue()
        queue._conn.execute(
            "UPDATE opener_work SET requested_at = CASE opener "
            "WHEN 'salet' THEN 100 WHEN 'crane' THEN 300 "
            "WHEN 'nurdy' THEN 200 END"
        )
        queue._conn.commit()
        branch_keys = {
            word: [ScoreCache.encode_subset(ANSWERS[:2] + [f"{word}{item:04d}"])
                   for item in range(count)]
            for word, count in (("salet", 3), ("crane", 1), ("nurdy", 2))
        }
        # NURDY finishes entirely, SALET partly, CRANE not at all, which
        # separates done from open and leaves one word complete.
        queue.mark_done(branch_keys["salet"][0])
        for key in branch_keys["nurdy"]:
            queue.mark_done(key)
        queue.mark_openers_complete(queue.openers_ready_to_complete())
        queue.close()
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        cache.write_completed_opener_summary("nurdy", ERD_ALL, 30, 10_000, 5_000)
        cache.write_completed_opener_summary("salet", ERD_ALL, 40, 30_000, 2_000)
        cache.close()

        expected = {
            "default": ["crane", "salet", "nurdy"],
            "erd": ["crane", "salet", "nurdy"],
            "age": ["salet", "nurdy", "crane"],
            "word": ["crane", "nurdy", "salet"],
            "priority": ["crane", "salet", "nurdy"],
            "branches": ["salet", "nurdy", "crane"],
            "open": ["salet", "crane", "nurdy"],
            "done": ["nurdy", "salet", "crane"],
            # No word holds a worker here, so this is the tie-break by word.
            # It still separates the sort from an unimplemented one, but it
            # does not distinguish worker counts.
            "workers": ["crane", "nurdy", "salet"],
            "completed": ["nurdy", "crane", "salet"],
            "requested": ["crane", "nurdy", "salet"],
            "elapsed": ["nurdy", "crane", "salet"],
            "worker_time": ["nurdy", "crane", "salet"],
        }
        self.assertEqual(sorted(expected), sorted(report_model._OPENER_SORT_KEYS))
        # ERD and the report's fallback disagree on this data, so a sort that
        # reached the server empty could not pass as ERD order.
        self.assertNotEqual(expected["erd"], expected["completed"])
        for sort, order in expected.items():
            with self.subTest(sort=sort):
                self.assertEqual(
                    [row["opener"] for row in self._openers(sort=sort)["summary"]],
                    order)

    def test_opener_timing_fields_and_sorts_roll_up_finalized_branches(self):
        self._queue_words(("salet", 5, 1), ("crane", 3, 1), ("nurdy", 1, 1))
        queue = self._open_queue()
        salet_key = ScoreCache.encode_subset(ANSWERS[:2] + ["salet0000"])
        crane_key = ScoreCache.encode_subset(ANSWERS[:2] + ["crane0000"])
        queue.add_branch_finalize_log(
            salet_key, "SALET -----", 3, 3, 10, 40, 100, 1,
            total_bundle_wall_time_millis=2_000,
        )
        queue.add_branch_finalize_log(
            crane_key, "CRANE -----", 3, 3, 20, 30, 100, 1,
            total_bundle_wall_time_millis=5_000,
        )
        queue.mark_done(salet_key)
        queue.mark_done(crane_key)
        queue.mark_openers_complete(queue.openers_ready_to_complete())
        queue.close()
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        cache.write_completed_opener_summary("salet", ERD_ALL, 40, 30_000, 2_000)
        cache.write_completed_opener_summary("crane", ERD_ALL, 30, 10_000, 5_000)
        cache.close()

        rows = {row["opener"]: row for row in self._openers()["summary"]}
        self.assertEqual(rows["salet"]["elapsed_time_millis"], 30_000)
        self.assertEqual(rows["salet"]["worker_time_millis"], 2_000)
        self.assertEqual(rows["crane"]["elapsed_time_millis"], 10_000)
        self.assertEqual(rows["crane"]["worker_time_millis"], 5_000)
        self.assertEqual(rows["crane"]["completed_at"], 30)
        self.assertIsNone(rows["nurdy"]["elapsed_time_millis"])
        self.assertIsNone(rows["nurdy"]["worker_time_millis"])
        self.assertEqual(
            [row["opener"] for row in
             self._openers(sort="elapsed")["summary"]],
            ["salet", "crane", "nurdy"],
        )
        self.assertEqual(
            [row["opener"] for row in
             self._openers(sort="worker_time")["summary"]],
            ["crane", "salet", "nurdy"],
        )
        # The default puts unfinished work first, then the newest finished.
        self.assertEqual(
            [row["opener"] for row in self._openers()["summary"]],
            ["nurdy", "salet", "crane"],
        )

    def test_the_default_order_is_each_states_own(self):
        # Two active words, two queued, two finished.
        self._queue_words(("baker", 1, 2), ("cider", 2, 2), ("zebra", 9, 1),
                          ("eager", 3, 1), ("fable", 5, 1), ("gamut", 4, 1))
        self._finish("fable")
        self._finish("gamut")
        queue = self._open_queue()
        queue._conn.execute(
            "UPDATE opener_work SET state = 'active', started_at = CASE opener "
            "WHEN 'baker' THEN 100 WHEN 'cider' THEN 500 END "
            "WHERE opener IN ('baker', 'cider')")
        # BAKER started first, but finished a branch after CIDER started.
        queue.mark_done(self._branch_of("baker", 0))
        queue._conn.execute(
            "UPDATE branch_opener_work SET resolved_at = 900 "
            "WHERE resolved_at IS NOT NULL AND opener_work_id = ("
            "SELECT opener_work_id FROM opener_work WHERE opener = 'baker')")
        queue._conn.execute(
            "UPDATE opener_work SET completed_at = CASE opener "
            "WHEN 'fable' THEN 50 WHEN 'gamut' THEN 70 END "
            "WHERE opener IN ('fable', 'gamut')")
        queue._conn.commit()
        queue.close()
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        cache._conn.execute("DELETE FROM completed_opener_summaries")
        cache._conn.commit()
        cache.close()

        rows = self._openers(group_by="none")["summary"]

        # Active by latest branch finished, queued next up first (ZEBRA's
        # priority 9 leads, though it sorts last by word), finished newest first.
        self.assertEqual([row["opener"] for row in rows],
                         ["baker", "cider", "zebra", "eager", "gamut", "fable"])
        self.assertEqual(
            {row["opener"]: row["last_branch_finished_at"] for row in rows
             if row["state"] == "active"},
            {"baker": 900, "cider": None})

    def test_a_requeued_word_is_not_dated_by_its_earlier_run(self):
        # CRANE finished once, then was queued again and started; until the
        # new run finishes a branch, its activity is its new start.
        self._queue_words(("crane", 1, 1))
        self._finish("crane")
        queue = self._open_queue()
        queue._conn.execute("UPDATE branch_opener_work SET resolved_at = 900")
        queue.add_pending_many([(self._branch_of("crane", 1), 3, 1, "crane", 1)])
        queue._conn.execute(
            "UPDATE opener_work SET state = 'active', started_at = 1000 "
            "WHERE state != 'complete'")
        queue._conn.commit()
        queue.close()

        row = self._openers()["summary"][0]

        self.assertEqual(row["state"], "active")
        self.assertIsNone(row["last_branch_finished_at"])

    def test_active_opener_elapsed_time_starts_when_work_is_claimed(self):
        self._queue_words(("salet", 5, 1))
        queue = self._open_queue()
        queue._conn.execute(
            "UPDATE opener_work SET state = 'active', started_at = 100 "
            "WHERE opener = 'salet'"
        )
        queue._conn.commit()
        queue.close()

        with patch("report_model.time.time", return_value=130):
            row = self._openers()["summary"][0]

        self.assertEqual(row["started_at"], 100)
        self.assertEqual(row["elapsed_time_millis"], 30_000)
        self.assertIsNone(row["worker_time_millis"])

    def test_opener_report_keeps_erd_summary_shape_when_cache_unavailable(self):
        self._queue_words(("salet", 5, 1))
        unavailable_sources = replace(
            self.sources, answer_list_path="unused-answers"
        )

        report = collect_opener_report(
            unavailable_sources, ReportRequest(report_kind="openers")
        )

        self.assertIn("error", report["sources"]["cache"])
        self.assertIn("erd_summary", report["data"]["summary"][0])
        self.assertIsNone(report["data"]["summary"][0]["erd_summary"])

    def test_requeued_opener_hides_completed_run_timing(self):
        self._queue_words(("salet", 5, 1))
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        cache.write_completed_opener_summary("salet", ERD_ALL, 160, 60_000, 2_000)
        cache.close()

        row = self._openers()["summary"][0]

        self.assertEqual(row["state"], "queued")
        self.assertIsNone(row["completed_at"])
        self.assertIsNone(row["elapsed_time_millis"])
        self.assertIsNone(row["worker_time_millis"])

    def _cache_every_group_of(self, word):
        # Solves every response group of the word in the cache, so a report
        # that reduced the word on read would find it complete at 1.75.
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        now = int(time.time())
        for _pattern_code, words in ResponseCache(
                ANSWERS, score_cache=None).group_words(word, ANSWERS).items():
            if words:
                cache._conn.execute(
                    "INSERT OR REPLACE INTO branch_best_by_policy "
                    "(branch_key, policy, answer_list_id, best_guess, "
                    " best_score, max_depth, solve_budget, updated_at) "
                    "VALUES (?, ?, ?, 'salet', 1.0, 1, ?, ?)",
                    (ScoreCache.encode_subset(words), ERD_ALL,
                     cache.answer_list_id, GAME_GUESSES - 1, now),
                )
        cache._conn.commit()
        cache.close()

    def test_a_finished_opener_reports_the_erd_the_swarm_stored(self):
        # CRANE's groups would reduce to 1.75; the stored 2.5 is what shows,
        # because the report reads the opener's ERD and never derives one.
        self._queue_words(("crane", 3, 1), ("salet", 5, 1))
        self._cache_every_group_of("crane")
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        cache.write_opener_erd("crane", ERD_ALL, 2.5, 3, 4)
        cache.close()
        queue = self._open_queue()
        for word in ("crane", "salet"):
            queue.mark_done(
                ScoreCache.encode_subset(ANSWERS[:2] + [f"{word}0000"]))
        queue.mark_openers_complete(queue.openers_ready_to_complete())
        queue.close()

        rows = {row["opener"]: row for row in self._openers()["summary"]}

        self.assertEqual(rows["crane"]["erd_summary"], {
            "state": "complete", "erd": 2.5, "max_remaining_depth": 3,
            "resolved_group_count": 4, "infeasible_group_count": 0,
            "response_group_count": 4,
            # Ten guesses across the whole four-answer list.
            "erd_numerator": 10, "erd_denominator": 4,
        })
        # Finished with no stored row: there is nothing to read, and nothing
        # is derived in its place.
        self.assertEqual(rows["salet"]["state"], "complete")
        self.assertIsNone(rows["salet"]["erd_summary"])

    def test_an_unfinished_opener_reports_queue_progress_and_no_erd(self):
        # NURDY splits the answers into two singletons, which queue add never
        # takes, and one two-answer group, which it queues as a branch.
        groups = ResponseCache(ANSWERS, score_cache=None).group_words(
            "nurdy", ANSWERS)
        pattern_code, pair = next(
            (code, words) for code, words in groups.items() if len(words) == 2)
        pair_key = ScoreCache.encode_subset(pair)
        queue = self._open_queue()
        queue.add_pending_many([(pair_key, 2, 5, "nurdy", pattern_code)])
        queue.close()
        # Every group cached is still no ERD for a word the queue owes.
        self._cache_every_group_of("nurdy")

        expected = {
            "state": "pending", "erd": None, "max_remaining_depth": None,
            "resolved_group_count": 2, "infeasible_group_count": 0,
            "response_group_count": 3,
            "erd_numerator": None, "erd_denominator": None,
        }
        self.assertEqual(self._openers()["summary"][0]["erd_summary"], expected)

        queue = self._open_queue()
        queue.mark_done(pair_key)
        queue.close()
        self.assertEqual(self._openers()["summary"][0]["erd_summary"],
                         {**expected, "resolved_group_count": 3})

    def _nurdy_queued_without_its_pair(self):
        # NURDY's two-answer group left out of the queue, the way
        # `queue add --max-branch-size 1` leaves it: no branch, no result.
        groups = ResponseCache(ANSWERS, score_cache=None).group_words(
            "nurdy", ANSWERS)
        pair = next(words for words in groups.values() if len(words) == 2)
        queue = self._open_queue()
        queue.add_pending_many([(
            ScoreCache.encode_subset(ANSWERS[:2] + ["nurdy0000"]), 3, 5,
            "nurdy", 0)])
        queue.close()
        return ScoreCache.encode_subset(pair)

    def test_a_group_the_queue_skipped_is_not_solved_until_the_cache_says_so(self):
        pair_key = self._nurdy_queued_without_its_pair()

        summary = self._openers()["summary"][0]["erd_summary"]
        self.assertEqual(summary["state"], "pending")
        self.assertEqual(summary["resolved_group_count"], 2)
        self.assertEqual(summary["response_group_count"], 3)

        # A later poll looks the still-unsettled group up again.
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        cache.write(pair_key, ERD_ALL, "salet", 1.5, max_depth=2,
                    solve_budget=GAME_GUESSES - 1)
        cache._conn.commit()
        cache.close()
        summary = self._openers()["summary"][0]["erd_summary"]
        self.assertEqual(summary["resolved_group_count"], 3)

    def test_a_group_the_queue_skipped_that_is_a_loss_makes_the_opener_infeasible(self):
        pair_key = self._nurdy_queued_without_its_pair()
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        cache.write_loss(pair_key, ERD_ALL, GAME_GUESSES - 1)
        cache._conn.commit()
        cache.close()

        summary = self._openers()["summary"][0]["erd_summary"]

        self.assertEqual(summary["state"], "infeasible")
        self.assertEqual(summary["infeasible_group_count"], 1)
        self.assertEqual(summary["resolved_group_count"], 2)

    def test_a_word_is_partitioned_once_until_the_queue_takes_more_of_it(self):
        self._nurdy_queued_without_its_pair()
        with patch.object(ResponseCache, "group_words",
                          autospec=True,
                          side_effect=ResponseCache.group_words) as group_words:
            self._openers()
            self._openers()
            self.assertEqual(group_words.call_count, 1)
            queue = self._open_queue()
            queue.add_pending_many([(
                ScoreCache.encode_subset(ANSWERS[:2] + ["nurdy0001"]), 3, 5,
                "nurdy", 1)])
            queue.close()
            self._openers()
            self.assertEqual(group_words.call_count, 2)

    def test_response_groups_are_counted_from_stored_decompositions(self):
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        writer = ResponseCache(ANSWERS, score_cache=cache)
        for word in ANSWERS:
            writer.group_words(word, ANSWERS)
        cache._conn.commit()
        cache.close()
        self._queue_words(*((word, 5, 1) for word in ANSWERS))
        with patch("wordle_engine.calculate_response",
                   side_effect=AssertionError("the partition is stored")):
            rows = self._openers()["summary"]
        engine = ResponseCache(ANSWERS, score_cache=None)
        self.assertEqual(
            {row["opener"]: row["erd_summary"]["response_group_count"]
             for row in rows},
            {word: len(engine.group_words(word, ANSWERS)) for word in ANSWERS})

    def _branch_of(self, word, item):
        return ScoreCache.encode_subset(ANSWERS[:2] + [f"{word}{item:04d}"])

    def _finish(self, *words):
        queue = self._open_queue()
        for word in words:
            for row in queue._conn.execute(
                    "SELECT b.branch_key FROM branch_opener_work m "
                    "JOIN opener_work s USING (opener_work_id) "
                    "JOIN branches b ON b.branch_id = m.branch_id "
                    "WHERE s.opener = ? AND m.resolved_at IS NULL",
                    (word,)).fetchall():
                queue.mark_done(bytes(row["branch_key"]))
        queue.mark_openers_complete(queue.openers_ready_to_complete())
        queue.close()

    def _openers_counting(self, **filters):
        """The report's data, and every word whose branches it counted."""
        counted = []
        original = ERDQueue.opener_branch_counts

        def recording(queue, openers):
            openers = list(openers)
            counted.extend(openers)
            return original(queue, openers)

        with patch.object(ERDQueue, "opener_branch_counts", recording):
            data = self._openers(**filters)
        return data, counted

    def test_branches_are_counted_for_the_words_shown_and_the_active_ones(self):
        self._queue_words(*[(word, 50 - index, 2) for index, word in
                            enumerate(("salet", "crane", "nurdy", "khaki",
                                       "scope", "abbey"))])
        queue = self._open_queue()
        self.assertEqual(queue.claim_next("worker-0")["opener"], "salet")
        queue.close()

        data, counted = self._openers_counting(
            group_by="none", sort="word", limit=2, opener_offset=2)

        shown = [row["opener"] for row in data["summary"]]
        self.assertEqual(shown, ["khaki", "nurdy"])
        # SALET is active, and the default order would place it by its
        # latest finished branch, so it is counted whatever the order.
        self.assertEqual(sorted(counted), ["khaki", "nurdy", "salet"])
        for row in data["summary"]:
            self.assertEqual((row["branch_count"], row["open_branch_count"],
                              row["done_branch_count"]), (2, 2, 0))
        # The totals are over every matched word, not the page.
        self.assertEqual(data["matched_branch_count"], 12)

    def test_an_order_by_branch_counts_counts_every_word_first(self):
        self._queue_words(("salet", 5, 1), ("crane", 4, 3), ("nurdy", 3, 2))

        for sort in ("branches", "open", "done", "erd"):
            data, counted = self._openers_counting(
                group_by="none", sort=sort, limit=1)
            self.assertEqual(sorted(counted), ["crane", "nurdy", "salet"],
                             sort)
        data, _ = self._openers_counting(group_by="none", sort="branches",
                                         limit=1)
        self.assertEqual([row["opener"] for row in data["summary"]],
                         ["crane"])

    def test_a_word_finished_while_the_report_reads_keeps_its_counts(self):
        self._queue_words(("salet", 5, 1), ("crane", 4, 3), ("nurdy", 3, 2))
        original = ERDQueue.opener_branch_counts
        finished = []

        def finish_first(queue, openers):
            if not finished:
                finished.append("crane")
                self._finish("crane")
            return original(queue, openers)

        with patch.object(ERDQueue, "opener_branch_counts", finish_first):
            data = self._openers(group_by="none", sort="branches")

        rows = {row["opener"]: row for row in data["summary"]}
        self.assertEqual(rows["crane"]["state"], "queued")
        self.assertEqual(rows["crane"]["branch_count"], 3)
        self.assertEqual(rows["crane"]["open_branch_count"], 3)
        self.assertEqual(data["matched_branch_count"], 6)
        self.assertEqual(
            {row["opener"]: row["state"]
             for row in self._openers()["summary"]}["crane"], "complete")

    def test_a_finished_word_reads_the_totals_recorded_when_it_finished(self):
        self._queue_words(("crane", 1, 2))
        self._finish("crane")
        # With its memberships gone, only the recorded totals can say what
        # the word owned.
        queue = self._open_queue()
        queue._conn.execute("DELETE FROM branch_opener_work")
        queue.close()

        row = self._openers()["summary"][0]

        self.assertEqual(row["state"], "complete")
        self.assertEqual(
            (row["branch_count"], row["direct_branch_count"],
             row["direct_done_branch_count"]), (2, 2, 2))
        self.assertIsNotNone(row["completed_at"])

    def test_a_queue_from_before_totals_were_recorded_gains_them_when_opened(self):
        self._queue_words(("crane", 1, 2))
        self._finish("crane")
        queue = self._open_queue()
        # opener_work as it stood before completion totals existed.
        queue._conn.executescript("""
            PRAGMA legacy_alter_table = ON;
            CREATE TABLE opener_work_before (
                opener_work_id     INTEGER PRIMARY KEY,
                opener             TEXT,
                requested_priority INTEGER NOT NULL,
                requested_at       INTEGER NOT NULL,
                started_at         INTEGER,
                state              TEXT    NOT NULL DEFAULT 'queued');
            INSERT INTO opener_work_before
                SELECT opener_work_id, opener, requested_priority,
                       requested_at, started_at, state FROM opener_work;
            DROP TABLE opener_work;
            ALTER TABLE opener_work_before RENAME TO opener_work;
        """)
        resolved_at = queue._conn.execute(
            "SELECT MAX(resolved_at) FROM branch_opener_work").fetchone()[0]
        queue.close()
        # The swarm's next writable open migrates it; a report never does.
        self._open_queue().close()

        row = self._openers(opener_states=("complete",))["summary"][0]

        self.assertEqual(
            (row["branch_count"], row["direct_branch_count"],
             row["direct_done_branch_count"]), (2, 2, 2))
        self.assertEqual(row["completed_at"], resolved_at)

    def test_a_word_is_counted_live_until_every_request_is_finished(self):
        self._queue_words(("crane", 1, 2))
        self._finish("crane")
        queue = self._open_queue()
        add_second_request(queue, [(self._branch_of("crane", 2), 3, 1,
                                    "crane", 2)])
        queue.close()

        row = self._openers()["summary"][0]
        self.assertEqual(row["state"], "queued")
        self.assertEqual((row["branch_count"], row["direct_done_branch_count"]),
                         (3, 2))

        self._finish("crane")
        row = self._openers()["summary"][0]
        self.assertEqual(row["state"], "complete")
        self.assertEqual(
            (row["branch_count"], row["direct_branch_count"],
             row["direct_done_branch_count"]), (3, 3, 3))

    def test_a_withdrawn_request_records_its_totals(self):
        self._queue_words(("crane", 1, 2))
        queue = self._open_queue()
        queue.mark_done(self._branch_of("crane", 0))
        queue.remove_pending(self._branch_of("crane", 1))
        stored = queue._conn.execute(
            "SELECT state, completed_at, completed_branch_count, "
            "completed_direct_done_branch_count FROM opener_work").fetchone()
        queue.close()

        self.assertEqual(stored["state"], "complete")
        self.assertIsNotNone(stored["completed_at"])
        self.assertEqual((stored["completed_branch_count"],
                          stored["completed_direct_done_branch_count"]), (1, 1))

    def test_open_branches_and_workers_are_counted_once_per_word(self):
        # CRANE holds two requests owning one branch, and shares it with
        # SALET; one live worker is on it, and a worker whose heartbeat has
        # lapsed is on another of SALET's.
        shared = self._branch_of("crane", 0)
        lapsed = self._branch_of("salet", 1)
        queue = self._open_queue()
        queue.add_pending_many([(shared, 3, 5, "crane", 0)])
        add_second_request(queue, [(shared, 3, 5, "crane", 0)])
        queue.add_pending_many([(shared, 3, 3, "salet", 0),
                                (lapsed, 3, 3, "salet", 1)])
        now = int(time.time())
        queue.heartbeat("worker-1", 1, shared, 3, now, 0)
        queue.heartbeat("worker-2", 2, lapsed, 3, now, 0)
        queue._conn.execute(
            "UPDATE worker_heartbeat SET updated_at = ? "
            "WHERE worker_id = 'worker-2'",
            (now - erd_queue.WORKER_LIVENESS_SECONDS - 60,))
        queue._conn.commit()
        queue.close()

        rows = {row["opener"]: row for row in self._openers()["summary"]}

        self.assertEqual(
            (rows["crane"]["open_branch_count"], rows["crane"]["worker_count"]),
            (1, 1))
        self.assertEqual(
            (rows["salet"]["open_branch_count"], rows["salet"]["worker_count"]),
            (2, 1))

    def test_only_the_words_shown_are_summarized_unless_ordered_by_erd(self):
        # An unfinished word's summary looks up its response groups; at the
        # whole queue's depth, doing that for words no page shows costs
        # seconds.  Ordering by ERD needs every word's.
        self._queue_words(("crane", 1, 1), ("salet", 2, 1), ("nurdy", 3, 1))
        real = report_model._opener_erd_summaries
        summarized = []

        def spy(sources, rows, *args):
            summarized.append(sorted(row["opener"] for row in rows))
            return real(sources, rows, *args)

        with patch("report_model._opener_erd_summaries", side_effect=spy):
            page = self._openers(limit=1, group_by="none")["summary"]
            self.assertEqual(summarized, [[page[0]["opener"]]])
            summarized.clear()
            self._openers(limit=1, group_by="none", sort="erd")
            self.assertEqual(summarized, [["crane", "nurdy", "salet"]])
        self.assertIsNotNone(page[0]["erd_summary"])

    def test_the_list_projects_the_sweep_from_the_windows_finishes(self):
        # Three of five words finished, two within the three-day window: two
        # words remain at two every three days, so three days to go.  SALET
        # finished two days ago, outside a one-day window and inside this one;
        # NURDY four days ago, outside it.  A finish is the request
        # completing, whatever the cache's timing summary says: CRANE's
        # summary is days old (its last group was resolved under another
        # word's spine) and SALET has none at all.  The projection is over
        # every word whatever the view filters.
        self.assertEqual(report_model.OPENER_ETA_WINDOW_DAYS, 3)
        self._queue_words(("crane", 1, 1), ("salet", 2, 1), ("nurdy", 3, 1),
                          ("abbey", 4, 1), ("tarse", 5, 1))
        self._finish("crane", "salet", "nurdy")
        now = int(time.time())
        queue = self._open_queue()
        queue._conn.execute(
            "UPDATE opener_work SET completed_at = CASE opener "
            "WHEN 'crane' THEN ? WHEN 'salet' THEN ? WHEN 'nurdy' THEN ? END "
            "WHERE state = 'complete'",
            (now - 3600, now - 2 * 24 * 3600, now - 4 * 24 * 3600))
        queue._conn.commit()
        queue.close()
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        cache._conn.execute("DELETE FROM completed_opener_summaries")
        cache.write_completed_opener_summary(
            "crane", ERD_ALL, now - 5 * 24 * 3600, 1, 1)
        cache.close()

        for filters in ({}, {"opener_states": ("complete",)}):
            data = self._openers(**filters)
            self.assertEqual(
                (data["eta_window_days"], data["finished_in_eta_window_count"],
                 data["unfinished_opener_count"], data["eta_seconds"]),
                (3, 2, 2, 3 * 24 * 3600))
        self.assertIsNone(report_model._opener_eta_seconds(5, 0, 3))

    def test_branch_totals_count_only_words_with_unfinished_work(self):
        self._queue_words(("crane", 1, 2), ("salet", 5, 3))
        self._finish("crane")

        data = self._openers()

        self.assertEqual(data["matched_opener_count"], 2)
        self.assertEqual(data["matched_branch_count"], 3)
        self.assertEqual(data["matched_open_branch_count"], 3)

    def test_branch_totals_count_a_shared_branch_once(self):
        # Two different words owning one branch is the case the report exists
        # to show, and it is exactly where summing per-word counts goes wrong.
        shared_key = ScoreCache.encode_subset(ANSWERS[:2])
        solo_key = ScoreCache.encode_subset(ANSWERS[2:4])
        queue = self._open_queue()
        queue.add_pending_many([(shared_key, 2, 5, "salet", 0)])
        queue.add_pending_many([(shared_key, 2, 3, "crane", 0),
                                (solo_key, 2, 3, "crane", 1)])
        queue.close()

        data = self._openers()

        self.assertEqual(
            sum(row["branch_count"] for row in data["summary"]), 3)
        self.assertEqual(data["matched_branch_count"], 2)
        self.assertEqual(data["matched_open_branch_count"], 2)
        # The totals follow the filter, so they describe the words on screen.
        narrowed = self._openers(opener_states=("complete",))
        self.assertEqual(narrowed["matched_branch_count"], 0)
        self.assertEqual(narrowed["matched_open_branch_count"], 0)

    def test_opener_offset_pages_through_the_words(self):
        self._queue_words(*[(word, 5, 1) for word in
                            ("salet", "crane", "nurdy", "khaki", "scope")])

        pages = [
            self._openers(sort="word", limit=2, opener_offset=offset)
            for offset in (0, 2, 4, 6)
        ]

        self.assertEqual(
            [[row["opener"] for row in page["summary"]] for page in pages],
            [["crane", "khaki"], ["nurdy", "salet"], ["scope"], []],
        )
        # Every page reports the same matched total and its own start, which
        # is what lets a client know it has more to page through.
        for offset, page in zip((0, 2, 4, 6), pages):
            self.assertEqual(page["matched_opener_count"], 5)
            self.assertEqual(page["opener_offset"], offset)
        # Paging is over the matched words, so a state filter repaginates
        # rather than leaving holes where the filtered-out words were.
        filtered = self._openers(
            sort="word", limit=2, opener_offset=0, opener_states=("queued",))
        self.assertEqual(filtered["matched_opener_count"], 5)

    def test_group_rollups_count_a_shared_branch_once(self):
        # Same defect as the report's own totals, one level down: two words in
        # the same group owning one branch must not count it twice.
        shared_key = ScoreCache.encode_subset(ANSWERS[:2])
        solo_key = ScoreCache.encode_subset(ANSWERS[2:4])
        queue = self._open_queue()
        queue.add_pending_many([(shared_key, 2, 5, "salet", 0)])
        queue.add_pending_many([(shared_key, 2, 5, "crane", 0),
                                (solo_key, 2, 5, "crane", 1)])
        queue.close()

        data = self._openers(group_by="state")

        group = next(group for group in data["summary_groups"]
                     if group["label"] == "queued")
        self.assertEqual(group["rollup"]["opener_count"], 2)
        self.assertEqual(
            sum(row["branch_count"] for row in group["rows"]), 3)
        self.assertEqual(group["rollup"]["branch_count"], 2)
        self.assertEqual(group["rollup"]["open_branch_count"], 2)
        self.assertEqual(group["rollup"]["done_branch_count"], 0)

    def test_branch_rows_page_like_the_words_do(self):
        queue = self._open_queue()
        queue.add_pending_many([
            (ScoreCache.encode_subset(ANSWERS[:2] + [f"w{index:04d}"]), 3, 5,
             "salet", index)
            for index in range(5)
        ])
        queue.close()
        salet = parse_report_branch_target(["salet"])

        pages = [
            collect_report(self.sources, ReportRequest(
                report_kind="openers", branch_target=salet,
                filters=ReportFilters(limit=2, branch_row_offset=offset),
            ))["data"]
            for offset in (0, 2, 4, 6)
        ]

        self.assertEqual([len(page["rows"]) for page in pages], [2, 2, 1, 0])
        for offset, page in zip((0, 2, 4, 6), pages):
            # Every page names the same matched total and its own start, so a
            # client knows there is more to page through.
            self.assertEqual(page["matched_rows"], 5)
            self.assertEqual(page["branch_row_offset"], offset)
        # The pages partition the branch rows: no row on two pages, none lost.
        seen = [row["branch_key_hex"] for page in pages for row in page["rows"]]
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(len(seen), 5)

    def test_opener_grouping_buckets_words_with_their_own_rollup(self):
        self._queue_words(("salet", 5, 3), ("crane", 5, 1), ("nurdy", 1, 7))

        groups = self._openers(group_by="queue_position")["summary_groups"]

        self.assertEqual([group["label"] for group in groups],
                         ["active", "next 10", "complete"])
        self.assertEqual(groups[1]["rollup"]["opener_count"], 3)
        # The rollup counts the group's branches, so a collapsed group still
        # says how much work it holds.
        self.assertEqual(groups[1]["rollup"]["branch_count"], 11)
        self.assertEqual(groups[1]["rollup"]["open_branch_count"], 11)
        # Every word lands in exactly one group.
        self.assertEqual(
            sum(len(group["rows"]) for group in groups),
            len(self._openers()["summary"]))

    def test_queue_position_bands_widen_tenfold(self):
        # Twelve queued words on a descending ladder, one of them active and
        # one finished: positions count only the queued, highest first.
        words = [f"w{index:02d}" for index in range(14)]
        self._queue_words(*((word, 100 - index, 1)
                            for index, word in enumerate(words)))
        queue = self._open_queue()
        queue._conn.execute(
            "UPDATE opener_work SET state = 'active' WHERE opener = 'w05'")
        queue._conn.commit()
        queue.close()
        self._finish("w13")

        data = self._openers(group_by="queue_position", limit=20)

        self.assertEqual(
            [(group["label"], [row["opener"] for row in group["rows"]])
             for group in data["summary_groups"]],
            [("active", ["w05"]),
             ("next 10", ["w00", "w01", "w02", "w03", "w04", "w06", "w07",
                          "w08", "w09", "w10"]),
             ("11–100", ["w11", "w12"]),
             ("complete", ["w13"])])
        positions = {row["opener"]: row["queue_position"]
                     for row in data["summary"]}
        self.assertEqual((positions["w00"], positions["w06"], positions["w12"]),
                         (1, 6, 12))
        self.assertIsNone(positions["w05"])
        self.assertIsNone(positions["w13"])

    def test_queue_position_bands_name_thousands_with_separators(self):
        self.assertEqual(
            [report_model._queue_position_group_key(
                {"state": "queued", "queue_position": position})
             for position in (1, 10, 11, 100, 101, 1_000, 1_001, 10_001)],
            [(1, "next 10"), (1, "next 10"), (2, "11–100"), (2, "11–100"),
             (3, "101–1,000"), (3, "101–1,000"), (4, "1,001–10,000"),
             (5, "10,001–100,000")])

    def test_each_group_pages_on_its_own(self):
        # ZONAL is the only active word and sorts last by every default; a
        # single page cut across the whole list would leave it off the first.
        self._queue_words(("abbey", 5, 1), ("crane", 3, 1), ("zonal", 1, 1))
        queue = self._open_queue()
        queue._conn.execute(
            "UPDATE opener_work SET state = 'active' WHERE opener = 'zonal'")
        queue._conn.commit()
        queue.close()

        def groups(**filters):
            data = self._openers(group_by="state", limit=1, sort="word",
                                 **filters)
            self.assertEqual(
                [row["opener"] for row in data["summary"]],
                [row["opener"] for group in data["summary_groups"]
                 for row in group["rows"]])
            return [(group["label"], group["offset"],
                     [row["opener"] for row in group["rows"]],
                     group["rollup"]["opener_count"],
                     group["rollup"]["unfinished_opener_count"],
                     group["rollup"]["active_opener_count"])
                    for group in data["summary_groups"]]

        self.assertEqual(groups(), [
            ("active", 0, ["zonal"], 1, 1, 1),
            ("queued", 0, ["abbey"], 2, 2, 0),
            ("complete", 0, [], 0, 0, 0),
        ])
        # Paging one group leaves every other where it was.
        self.assertEqual(groups(group_offsets=(("queued", 1),)), [
            ("active", 0, ["zonal"], 1, 1, 1),
            ("queued", 1, ["crane"], 2, 2, 0),
            ("complete", 0, [], 0, 0, 0),
        ])

    def test_a_state_with_no_words_still_heads_its_group(self):
        self._queue_words(("abbey", 5, 1), ("crane", 3, 1))

        def labels(**filters):
            return [(group["label"], group["rollup"]["opener_count"])
                    for group in self._openers(
                        group_by="state", **filters)["summary_groups"]]

        self.assertEqual(labels(opener_states=("active", "queued")),
                         [("active", 0), ("queued", 2)])
        self.assertEqual(labels(),
                         [("active", 0), ("queued", 2), ("complete", 0)])
        # A state the filter leaves out heads nothing.
        self.assertEqual(labels(opener_states=("queued",)), [("queued", 2)])

    def test_opener_time_grouping_boundaries(self):
        generated_at = 1_787_270_400  # 21 Aug 2026 00:00 UTC (Friday)
        base_row = {"state": "complete", "worker_count": 0,
                    "requested_priority": 0, "completed_at": generated_at,
                    "elapsed_time_millis": 0, "worker_time_millis": 0,
                    "requested_at": generated_at}
        completed = lambda seconds_ago: _opener_group_key(
            {**base_row, "completed_at": generated_at - seconds_ago},
            "completed", generated_at)[1]
        duration = lambda field, millis: _opener_group_key(
            {**base_row, field: millis},
            "elapsed" if field == "elapsed_time_millis" else "worker_time",
            generated_at)[1]

        self.assertEqual(completed(0), "today")
        self.assertEqual(completed(24 * 60 * 60), "earlier this week")
        self.assertEqual(completed(7 * 24 * 60 * 60), "earlier this month")
        self.assertEqual(completed(31 * 24 * 60 * 60), "earlier this year")
        self.assertEqual(completed(366 * 24 * 60 * 60), "older")
        self.assertEqual(
            [duration("elapsed_time_millis", millis) for millis in
             (0, 60 * 60 * 1000, 24 * 60 * 60 * 1000,
              7 * 24 * 60 * 60 * 1000, 30 * 24 * 60 * 60 * 1000)],
            ["[0, 1 hour)", "[1 hour, 1 day)", "[1 day, 1 week)",
             "[1 week, 1 month)", "[1 month, ∞)"],
        )
        self.assertEqual(
            _opener_group_key(
                {**base_row, "requested_at": generated_at - 24 * 60 * 60},
                "requested", generated_at)[1],
            "[1 day, 1 week)",
        )
        self.assertEqual(
            _opener_group_key(
                {**base_row, "completed_at": None, "elapsed_time_millis": None,
                 "worker_time_millis": None},
                "completed", generated_at)[1],
            "not completed",
        )

    def test_opener_only_filters_and_sorts_are_rejected_elsewhere(self):
        for filters, message in (
            ({"opener_states": ("queued",)}, "opener_state requires"),
            ({"opener_offset": 2}, "opener_offset requires"),
            ({"sort": "branches"}, "requires an opener report"),
        ):
            with self.subTest(filters=filters):
                with self.assertRaisesRegex(ValueError, message):
                    validate_report_request(ReportRequest(
                        report_kind="queue", filters=ReportFilters(**filters)))
        with self.assertRaisesRegex(ValueError, "opener reports must be"):
            validate_report_request(ReportRequest(
                report_kind="openers", filters=ReportFilters(sort="nodes")))
        validate_report_request(ReportRequest(
            report_kind="openers", filters=ReportFilters(sort="age")))
        for group_by in ("completed", "elapsed", "worker_time", "requested"):
            with self.subTest(group_by=group_by):
                validate_report_request(ReportRequest(
                    report_kind="openers", filters=ReportFilters(group_by=group_by)))
        with self.assertRaisesRegex(ValueError, "opener reports must be"):
            validate_report_request(ReportRequest(
                report_kind="openers",
                filters=ReportFilters(group_by="cache_state")))

    def test_one_word_queued_twice_merges_into_one_row(self):
        # A queue can hold two unfinished requests for one word.  The report
        # is per word: the two fold into one row, the branch they both own is
        # counted once, and the priority reported is the one that actually
        # schedules.
        shared_key = ScoreCache.encode_subset(ANSWERS[:2])
        solo_key = ScoreCache.encode_subset(ANSWERS[2:4])
        queue = self._open_queue()
        queue.add_pending_many([(shared_key, 2, 1, "salet", 0)])
        add_second_request(queue, [(shared_key, 2, 7, "salet", 0),
                                   (solo_key, 2, 7, "salet", 1)])
        queue.close()

        report = collect_report(
            self.sources, ReportRequest(report_kind="openers"))

        self.assertEqual(len(report["data"]["summary"]), 1)
        row = report["data"]["summary"][0]
        self.assertEqual(row["opener"], "salet")
        self.assertEqual(row["request_count"], 2)
        self.assertEqual(row["requested_priority"], 7)
        self.assertEqual(row["branch_count"], 2)
        self.assertEqual(row["open_branch_count"], 2)
        self.assertEqual(row["worker_count"], 0)

    def test_opener_report_exposes_multiple_owners_with_requested_and_effective_priority(self):
        branch_key = ScoreCache.encode_subset(ANSWERS[:2])
        queue = self._open_queue()
        queue.add_pending_many([(branch_key, 2, 1, "salet", 0)])
        queue.add_pending_many([(branch_key, 2, 9, "crane", 1)])
        queue.close()

        report = collect_report(
            self.sources, ReportRequest(report_kind="openers"))

        self.assertTrue(report["sources"]["queue"]["ok"])
        self.assertEqual(len(report["data"]["summary"]), 2)
        # Each owner's own row comes from naming that owner's word; the shared
        # branch is still never reduced to one owner's claim.
        rows = {**self._opener_rows_for("salet"), **self._opener_rows_for("crane")}
        self.assertEqual(set(rows), {"salet", "crane"})
        self.assertEqual(rows["salet"]["requested_priority"], 1)
        self.assertEqual(rows["crane"]["requested_priority"], 9)
        # Both rows report the branch's own effective (MAX) priority, not
        # each request's own requested priority — a shared branch is never
        # reduced to a single owner's claim.
        self.assertEqual(rows["salet"]["branch_effective_priority"], 9)
        self.assertEqual(rows["crane"]["branch_effective_priority"], 9)
        self.assertTrue(rows["salet"]["is_shared"])
        self.assertEqual(rows["salet"]["owner_count"], 2)
        self.assertEqual(rows["salet"]["branch_status"], "queued")
        self.assertIsNone(rows["salet"]["branch_worker_status"])

    def test_opener_report_filters_by_word_but_keeps_global_shared_detection(self):
        branch_key = ScoreCache.encode_subset(ANSWERS[:2])
        solo_key = ScoreCache.encode_subset(ANSWERS[2:4])
        queue = self._open_queue()
        queue.add_pending_many([(branch_key, 2, 1, "salet", 0)])
        queue.add_pending_many([(branch_key, 2, 9, "crane", 1)])
        queue.add_pending_many([(solo_key, 2, 1, "salet", 2)])
        queue.close()

        report = collect_opener_report(
            self.sources,
            ReportRequest(
                report_kind="openers",
                branch_target=parse_report_branch_target(["salet"]),
            ),
        )

        rows = report["data"]["rows"]
        self.assertEqual({row["opener"] for row in rows}, {"salet"})
        shared_row = next(r for r in rows
                          if bytes.fromhex(r["branch_key_hex"]) == branch_key)
        # The word filter drops crane's own row, but shared detection still
        # reflects crane's (unfiltered) ownership of the same branch.
        self.assertTrue(shared_row["is_shared"])
        self.assertEqual(shared_row["owner_count"], 2)
        solo_row = next(r for r in rows
                        if bytes.fromhex(r["branch_key_hex"]) == solo_key)
        self.assertFalse(solo_row["is_shared"])

    def test_shared_branch_count_spans_matched_rows_not_the_limited_window(self):
        shared_key = ScoreCache.encode_subset(ANSWERS[:2])
        solo_key = ScoreCache.encode_subset(ANSWERS[2:4])
        queue = self._open_queue()
        # SALET owns a solo branch and one shared with NURDY, in that order, so
        # a limit of one leaves the shared branch outside the returned rows.
        queue.add_pending_many([(solo_key, 2, 1, "salet", 0),
                                (shared_key, 2, 1, "salet", 1)])
        queue.add_pending_many([(shared_key, 2, 1, "nurdy", 2)])
        queue.close()

        salet = ReportRequest(
            report_kind="openers",
            branch_target=parse_report_branch_target(["salet"]),
        )
        full = collect_report(self.sources, salet)
        limited = collect_report(self.sources, ReportRequest(
            report_kind="openers", branch_target=salet.branch_target,
            filters=ReportFilters(limit=1),
        ))

        self.assertEqual(full["data"]["matched_rows"], 2)
        self.assertEqual(full["data"]["shared_branch_count"], 1)
        # The limit truncates the returned rows only.  Both counts describe
        # every matched row, so a shared branch whose rows all fall past the
        # limit is still counted as shared.
        self.assertEqual(len(limited["data"]["rows"]), 1)
        self.assertFalse(limited["data"]["rows"][0]["is_shared"])
        self.assertEqual(limited["data"]["matched_rows"], 2)
        self.assertEqual(limited["data"]["shared_branch_count"], 1)

    def test_workers_report_exposes_scheduling_role_and_opener_work_id(self):
        branch_key = ScoreCache.encode_subset(ANSWERS[:2])
        queue = self._open_queue()
        queue.add_pending_many([(branch_key, 2, 1, "salet", 0)])
        opener_work_id = queue.opener_work_rows()[0]["opener_work_id"]
        now = int(time.time())
        queue.heartbeat("worker-1", 1, branch_key, 2, now, 0,
                        opener_work_id=opener_work_id,
                        scheduling_role="preferred")
        queue.close()

        report = collect_report(
            self.sources, ReportRequest(report_kind="workers"))

        worker = report["data"]["rows"][0]
        self.assertEqual(worker["answer_count"], 2)
        self.assertEqual(worker["opener_work_id"], opener_work_id)
        self.assertEqual(worker["scheduling_role"], "preferred")


class WordProgressReportTest(unittest.TestCase):
    setUp = ReportModelTest.setUp
    tearDown = ReportModelTest.tearDown
    _open_queue = ReportModelTest._open_queue

    NOW = 1_800_000_000

    def _finalize(self, queue, spine, n_words, nodes, wall_time_millis,
                  created_at, finalized_at, epoch=0, branch_key=None):
        queue.add_branch_finalize_log(
            ScoreCache.encode_subset(ANSWERS[:1]) if branch_key is None
            else branch_key,
            spine, n_words, 3,
            created_at, finalized_at, nodes, 1,
            total_bundle_wall_time_millis=wall_time_millis)
        queue._conn.execute(
            "UPDATE telemetry.branch_finalize_log SET epoch = ? "
            "WHERE spine = ?", (epoch, spine))

    def _open_branch(self, queue, spine, n_words, created_at,
                     answer_slice=slice(0, 2)):
        queue.create_branch(
            ScoreCache.encode_subset(ANSWERS[answer_slice]), n_words, 5,
            opener="salet", spine=spine)
        queue._conn.execute(
            "UPDATE active_branches SET created_at = ? WHERE spine = ?",
            (created_at, spine))

    def _request(self, epoch=None, branch_target=("salet",)):
        return ReportRequest(
            report_kind="word_progress",
            branch_target=parse_report_branch_target(list(branch_target)),
            epoch=epoch)

    # Every SALET response group over the shared four-word list holds a single
    # answer, which is `trivial` by construction and can never be inherited.
    # Two more answers that share the all-grey group give the attribution
    # something real to attach to.
    WIDER_ANSWERS = ANSWERS + ["humid", "vodou"]
    INHERITED_PATTERN = "-----"

    def _widen_answer_list(self):
        with open(self.answer_list_path, "w") as answer_file:
            answer_file.write("\n".join(self.WIDER_ANSWERS) + "\n")

    def _group_branch_key(self, pattern):
        """The branch key of one of SALET's response groups."""
        groups = ResponseCache(self.WIDER_ANSWERS, score_cache=None).group_words(
            "salet", list(self.WIDER_ANSWERS))
        for pattern_code, answer_words in groups.items():
            if answer_words and fmt_pattern(pattern_code) == pattern:
                return ScoreCache.encode_subset(answer_words), answer_words
        raise AssertionError(f"SALET has no response group {pattern}")

    def _inherit_group(self, pattern, payer_spine="TARSE -y-g-"):
        """Leave a group solved by another opener, as production would.

        The branch carries a finalize log under the other opener's spine and an
        exact result in the cache; nothing at all is recorded under SALET, which
        is exactly how a group reads when someone else got to the branch first.
        """
        self._widen_answer_list()
        branch_key, answer_words = self._group_branch_key(pattern)
        queue = self._open_queue()
        self._finalize(queue, payer_spine, len(answer_words), 400, 4_000,
                       10, 20, branch_key=branch_key)
        # A descendant of the payer's spine: its cost is part of what that
        # opener spent reaching a solved branch, so the rollup must include it.
        self._finalize(queue, payer_spine + " CRANE -----", 1, 600, 6_000,
                       12, 30, branch_key=ScoreCache.encode_subset(ANSWERS[:1]))
        queue.close()
        cache = ScoreCache(self.cache_path, self.WIDER_ANSWERS,
                           checkpoint_on_close=False)
        cache.write(branch_key, ERD_ALL, "crane", 1.5, max_depth=2)
        cache.close()
        return branch_key

    def test_group_solved_by_another_opener_is_reported_as_inherited(self):
        pattern = self.INHERITED_PATTERN
        self._inherit_group(pattern)

        data = collect_report(self.sources, self._request())["data"]

        row = next(row for row in data["response_groups"]
                   if row["pattern"] == pattern)
        # Solved, but by someone else, and with no work of SALET's to show.
        self.assertEqual(row["state"], "solved")
        self.assertFalse(row["started"])
        self.assertEqual(row["provenance"], "inherited")
        self.assertEqual(row["paid_by"], "TARSE")
        # The table shows one word, and for this group it is not "solved".
        self.assertEqual(row["display_state"], "inherited")
        self.assertEqual(data["totals"]["provenance_counts"]["inherited"], 1)
        self.assertEqual(data["totals"]["display_state_counts"]["inherited"], 1)
        # Without the rollup the cost is unmeasured, and says so rather than
        # reporting a zero that would read as "cost nothing".
        self.assertFalse(row["inherited_cost_known"])
        self.assertEqual(row["inherited_search_node_count"], 0)
        self.assertFalse(data["totals"]["inherited_cost_known"])

    def test_a_one_guess_payer_names_the_branch_and_a_deeper_one_does_not(self):
        """The spine's length decides, because the row records where the work
        happened.

        A finalize row written at a one-guess node is itself the proof that
        the branch is that opener's response group.  A deeper row is proof
        that it is not: no single guess of that opener isolates the answer
        set, so the opener carries only how many guesses it took.
        """
        pattern = self.INHERITED_PATTERN
        self._inherit_group(pattern, payer_spine="TARSE -y-g-")
        row = next(row for row in
                   collect_report(self.sources, self._request())["data"]
                   ["response_groups"] if row["pattern"] == pattern)
        self.assertEqual(row["paid_by"], "TARSE")
        self.assertEqual(row["paid_by_guess_depth"], 1)
        self.assertEqual(row["paid_by_pattern"], "-y-g-")
        self.assertEqual([step["word"] for step in row["paid_by_spine"]],
                         ["tarse"])

        self.tearDown()
        self.setUp()
        self._inherit_group(pattern, payer_spine="TARSE yg--- CLIPT -y--g")
        row = next(row for row in
                   collect_report(self.sources, self._request())["data"]
                   ["response_groups"] if row["pattern"] == pattern)
        self.assertEqual(row["paid_by"], "TARSE")
        self.assertEqual(row["paid_by_guess_depth"], 2)
        # Nothing colours the tiles, because no response of TARSE alone
        # reaches this branch.
        self.assertIsNone(row["paid_by_pattern"])
        # The whole spine is still carried, for the tooltip and the link.
        self.assertEqual([step["word"] for step in row["paid_by_spine"]],
                         ["tarse", "clipt"])

    def test_inherited_cost_rolls_up_the_payer_whole_subtree(self):
        pattern = self.INHERITED_PATTERN
        self._inherit_group(pattern)

        data = collect_report(self.sources, replace(
            self._request(), inherited_cost=True))["data"]

        row = next(row for row in data["response_groups"]
                   if row["pattern"] == pattern)
        self.assertTrue(row["inherited_cost_known"])
        # The payer's own branch plus its descendant, not the branch alone.
        self.assertEqual(row["inherited_search_node_count"], 1_000)
        self.assertEqual(row["inherited_wall_time_millis"], 10_000)
        self.assertEqual(row["inherited_branch_count"], 2)
        totals = data["totals"]
        self.assertEqual(totals["inherited_search_node_count"], 1_000)
        self.assertTrue(totals["inherited_cost_known"])
        # Inherited work is never folded into this opener's measured total:
        # the two answer different questions and their sum is a third.
        self.assertEqual(totals["search_node_count"], 0)
        # The inherited figures were recorded too, and their epoch says when,
        # although this opener recorded nothing of its own.
        self.assertEqual(row["telemetry_epochs"], [])
        self.assertEqual(data["telemetry_epochs"],
                         row["inherited_telemetry_epochs"])
        self.assertTrue(data["telemetry_epochs"])

    def test_an_epoch_filter_scopes_the_inherited_cost_too(self):
        # "Only this epoch's records" must hold for every figure shown: the
        # payer's work was recorded in another epoch, so none of it counts.
        pattern = self.INHERITED_PATTERN
        self._inherit_group(pattern)
        queue = self._open_queue()
        recorded_epoch = queue.epoch
        queue.close()

        data = collect_report(self.sources, replace(
            self._request(), inherited_cost=True,
            epoch=recorded_epoch + 1))["data"]

        row = next(row for row in data["response_groups"]
                   if row["pattern"] == pattern)
        self.assertEqual(row["inherited_search_node_count"], 0)
        self.assertEqual(row["inherited_telemetry_epochs"], [])
        self.assertEqual(data["telemetry_epochs"], [])
        self.assertEqual(data["selected_telemetry_epoch"], recorded_epoch + 1)

    def test_every_word_progress_sort_orders_by_the_nodes_it_names(self):
        """Both orders are declared, and the dispatch table is checked.

        "What did this group cost" and "what did my request cost" are the same
        number only until another opener pays for part of the tree.  Defaulting
        to the tree's cost puts every inherited group last on zero under the
        other ranking, which is correct for that question and useless for the
        first — so neither can stand in for both.
        """
        self._inherit_group(self.INHERITED_PATTERN)
        queue = self._open_queue()
        self._finalize(queue, "SALET -y---", 1, 10, 100, 10, 20)
        queue.close()

        expected = {
            # The inherited group cost 1,000 nodes; SALET's own work cost 10.
            "tree_nodes": [self.INHERITED_PATTERN, "-y---"],
            # SALET spent nothing on the inherited group, so it ranks below
            # the one group SALET actually worked.
            "own_nodes": ["-y---", self.INHERITED_PATTERN],
        }
        self.assertEqual(sorted(expected),
                         sorted(report_model._WORD_PROGRESS_SORT_KEYS))
        self.assertEqual(sorted(expected),
                         sorted(report_model.WORD_PROGRESS_SORT_FIELDS))
        for sort, order in expected.items():
            with self.subTest(sort=sort):
                data = collect_report(self.sources, replace(
                    self._request(), inherited_cost=True,
                    filters=replace(ReportFilters(), sort=sort)))["data"]
                self.assertEqual(
                    [row["pattern"] for row in data["response_groups"]][:2],
                    order)
        # The default is the tree's cost.
        data = collect_report(self.sources, replace(
            self._request(), inherited_cost=True))["data"]
        self.assertEqual(
            [row["pattern"] for row in data["response_groups"]][:2],
            expected[report_model.WORD_PROGRESS_DEFAULT_SORT])

    def test_inherited_cost_is_refused_by_reports_that_cannot_price_it(self):
        """An option only one report honours must be refused by the rest.

        Only word progress attributes inherited work, so only it can price it.
        Accepted elsewhere the flag would answer a question the report never
        asks — and answer it silently, which is how a request reaches the
        server, changes nothing, and reports success.
        """
        for report_kind in ("openers", "queue", "cache", "leaderboard",
                            "hotspots", "workers"):
            with self.subTest(report_kind=report_kind):
                with self.assertRaises(ValueError) as raised:
                    validate_report_request(ReportRequest(
                        report_kind=report_kind, inherited_cost=True))
                self.assertIn("word progress", str(raised.exception))
        # The report that does attribute inherited work accepts it, and every
        # report accepts its absence.
        validate_report_request(replace(self._request(), inherited_cost=True))
        validate_report_request(ReportRequest(report_kind="openers"))

    def test_word_progress_refuses_a_sort_it_cannot_serve(self):
        # Substituting a default here would render a successful report in an
        # order nobody asked for, which is the failure the openers ERD sort
        # shipped with.
        with self.assertRaises(ValueError) as raised:
            validate_report_request(replace(
                self._request(), filters=replace(ReportFilters(), sort="erd")))
        self.assertIn("tree_nodes", str(raised.exception))
        for sort in report_model.WORD_PROGRESS_SORT_FIELDS:
            validate_report_request(replace(
                self._request(), filters=replace(ReportFilters(), sort=sort)))

    def test_rollup_attributes_descendant_cost_to_its_top_level_group(self):
        queue = self._open_queue()
        self._finalize(queue, "SALET -y---", 1, 100, 1000, 10, 20)
        self._finalize(queue, "SALET -y--- CRANE -----", 1, 900, 9000, 12, 30)
        self._finalize(queue, "SALET ----- NURDY -----", 1, 7, 70, 15, 25)
        queue.close()

        report = collect_report(self.sources, self._request())

        rows = {row["pattern"]: row for row in report["data"]["response_groups"]}
        # Both SALET -y--- rows fold into the one group, deepest included.
        self.assertEqual(rows["-y---"]["search_node_count"], 1000)
        self.assertEqual(rows["-y---"]["branch_count"], 2)
        self.assertEqual(rows["-----"]["search_node_count"], 7)
        # Every response group appears, including ones never worked.
        self.assertEqual(len(rows), 4)
        self.assertFalse(rows["-y-y-"]["started"])
        self.assertEqual(rows["-y-y-"]["search_node_count"], 0)
        self.assertIsNone(rows["-y-y-"]["elapsed_time_millis"])

    def test_rollup_reports_elapsed_and_worker_time_separately(self):
        queue = self._open_queue()
        # One branch spanning 100s of wall clock that consumed 400s of
        # worker-time: four workers on it, not a 400s stretch of the clock.
        self._finalize(queue, "SALET -y---", 1, 5, 400_000, 1_000, 1_100)
        queue.close()

        report = collect_report(self.sources, self._request())

        row = next(row for row in report["data"]["response_groups"]
                   if row["pattern"] == "-y---")
        self.assertEqual(row["elapsed_time_millis"], 100_000)
        self.assertEqual(row["wall_time_millis"], 400_000)

    def test_completed_root_reports_its_finalization_time(self):
        queue = self._open_queue()
        self._finalize(queue, "SALET -y---", 1, 5, 1_000, 100, 200)
        queue.close()

        with patch("report_model._word_progress_group_state",
                   return_value="solved"):
            data = collect_report(self.sources, self._request())["data"]

        self.assertEqual(data["completed_at"], 200)
        self.assertIsNone(data["estimate"])

    def test_completed_root_keeps_its_completion_time_across_epoch_rollover(self):
        branch_key = ScoreCache.encode_subset(ANSWERS[:2])
        queue = self._open_queue()
        queue.add_pending_many([(branch_key, 2, 1, "salet", 0)])
        with patch("erd_queue.time.time", return_value=300):
            queue.mark_done(branch_key)
        queue.set_epoch(1)
        queue.close()

        with patch("report_model._word_progress_group_state",
                   return_value="solved"):
            data = collect_report(self.sources, self._request(epoch=1))["data"]

        self.assertIsNone(data["work_latest_at"])
        self.assertEqual(data["completed_at"], 300)

    def test_rollup_can_be_fenced_to_an_explicit_epoch(self):
        queue = self._open_queue()
        self._finalize(queue, "SALET -y---", 1, 100, 10, 10, 20, epoch=0)
        self._finalize(queue, "SALET -----", 1, 500, 10, 10, 20, epoch=1)
        queue.close()

        rows = {row["pattern"]: row for row
                in collect_report(self.sources,
                                  self._request(epoch=1))["data"]["response_groups"]}
        self.assertTrue(rows["-----"]["started"])
        self.assertFalse(rows["-y---"]["started"])

    def test_default_rollup_includes_prior_epochs_and_records_them(self):
        queue = self._open_queue()
        self._finalize(queue, "SALET -y---", 1, 100, 10, 10, 20, epoch=0)
        self._finalize(queue, "SALET -----", 1, 500, 10, 10, 20, epoch=1)
        queue.set_epoch(2)
        queue.close()

        data = collect_report(self.sources, self._request())["data"]
        rows = {row["pattern"]: row for row in data["response_groups"]}

        self.assertEqual(data["epoch"], 2)
        self.assertIsNone(data["selected_telemetry_epoch"])
        self.assertEqual(data["telemetry_epochs"], [0, 1])
        self.assertTrue(rows["-y---"]["started"])
        self.assertEqual(rows["-y---"]["search_node_count"], 100)
        self.assertEqual(rows["-y---"]["telemetry_epochs"], [0])
        self.assertEqual(rows["-----"]["search_node_count"], 500)
        self.assertEqual(rows["-----"]["telemetry_epochs"], [1])

    def test_word_progress_prefers_queue_telemetry_to_cached_summary(self):
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        cache.add_opener_response_group_summary(
            "salet", "-y---", ERD_ALL, 900, 9_000, 1, 2, 0)
        cache.close()
        queue = self._open_queue()
        self._finalize(queue, "SALET -y---", 1, 100, 1_000, 10, 20)
        queue.close()

        rows = {row["pattern"]: row for row in
                collect_report(self.sources, self._request())["data"]["response_groups"]}
        self.assertEqual(rows["-y---"]["branch_count"], 1)
        self.assertEqual(rows["-y---"]["search_node_count"], 100)
        self.assertEqual(rows["-y---"]["open_branch_count"], 0)

    def test_word_progress_uses_cached_summary_without_queue_telemetry(self):
        cache = ScoreCache(self.cache_path, ANSWERS, checkpoint_on_close=False)
        cache.add_opener_response_group_summary(
            "salet", "-y---", ERD_ALL, 100, 1_000, 10, 20, 0)
        cache.add_opener_response_group_summary(
            "salet", "-y---", ERD_ALL, 900, 9_000, 12, 30, 1)
        cache.close()

        rows = {row["pattern"]: row for row in
                collect_report(self.sources, self._request())["data"]["response_groups"]}
        self.assertEqual(rows["-y---"]["branch_count"], 2)
        self.assertEqual(rows["-y---"]["search_node_count"], 1_000)
        self.assertEqual(rows["-y---"]["telemetry_epochs"], [0, 1])

    def test_work_started_is_distinct_from_when_the_word_was_requested(self):
        branch_key = ScoreCache.encode_subset(ANSWERS[:2])
        queue = self._open_queue()
        queue.add_pending_many([(branch_key, 2, 1, "salet", 0)])
        requested_at = queue.opener_work_rows()[0]["requested_at"]
        # Work opens well after the request: the root waits behind others.
        self._finalize(queue, "SALET -y---", 1, 100, 10,
                       requested_at + 86_400, requested_at + 90_000)
        queue.close()

        data = collect_report(self.sources, self._request())["data"]

        self.assertEqual(data["totals"]["requested_at"], requested_at)
        self.assertEqual(data["work_started_at"], requested_at + 86_400)
        self.assertNotEqual(data["work_started_at"],
                            data["totals"]["requested_at"])

    def test_request_time_stamped_after_the_work_it_asked_for_is_dropped(self):
        # A queue rebuild restamps every opener_work row with its own clock
        # while the branches keep their true creation times, which leaves the
        # request looking later than the work.  Reporting that stamp would
        # claim the swarm started before the word was asked for.
        branch_key = ScoreCache.encode_subset(ANSWERS[:2])
        queue = self._open_queue()
        queue.add_pending_many([(branch_key, 2, 1, "salet", 0)])
        requested_at = queue.opener_work_rows()[0]["requested_at"]
        self._finalize(queue, "SALET -y---", 1, 100, 10,
                       requested_at - 86_400, requested_at - 80_000)
        queue.close()

        data = collect_report(self.sources, self._request())["data"]

        self.assertEqual(data["work_started_at"], requested_at - 86_400)
        self.assertIsNone(data["totals"]["requested_at"])

    @staticmethod
    def _estimated_branch(spine, remaining, state, estimated_seconds,
                          live_worker_count=1, departed_worker_count=0,
                          unworked_seconds=None, sample_duration_seconds=60):
        return {
            "spine": spine, "answer_count": 50,
            "candidate_count": 1_000, "done_candidate_count": 1_000 - remaining,
            "live_worker_count": live_worker_count,
            "departed_worker_count": departed_worker_count,
            "worker_count": live_worker_count + departed_worker_count,
            "unworked_seconds": unworked_seconds,
            "eta": {"state": state, "estimated_seconds": estimated_seconds,
                    "sample_duration_seconds": sample_duration_seconds},
        }

    def test_estimate_is_the_longest_open_branch(self):
        # Open branches run concurrently on their own workers, so the work
        # under the word is done when the slowest branch is -- however many
        # candidates the quick ones still hold.
        estimate = _word_progress_estimate([
            self._estimated_branch("SALET -y---", 900, "ready", 100),
            self._estimated_branch("SALET ----- CRONY -----", 50, "rough", 400,
                                   live_worker_count=2),
            # Workers on it, but its sample has not seen both kinds of work.
            {**self._estimated_branch("SALET --y--", 30, "learning", None)},
            # No live worker, so no wall time to scale its sample to.
            {**self._estimated_branch("SALET ---y-", 20, None, None,
                                      live_worker_count=0), "eta": None},
            # Every candidate done: it waits on sub-branches, not on itself.
            {**self._estimated_branch("SALET y----", 0, None, None),
             "eta": None},
        ])

        self.assertEqual(estimate["estimated_seconds"], 400)
        self.assertTrue(estimate["provisional"])
        self.assertEqual(estimate["estimated_branch_count"], 2)
        self.assertEqual(estimate["estimated_remaining_candidate_count"], 950)
        self.assertEqual(estimate["longest_branch"], {
            "spine": "SALET ----- CRONY -----", "spine_steps": [],
            "answer_count": 50,
            "remaining_candidate_count": 50, "live_worker_count": 2,
            "worker_count": 2, "unworked_seconds": None})
        self.assertEqual(estimate["learning_branch_count"], 1)
        self.assertEqual(estimate["learning_remaining_candidate_count"], 30)
        self.assertEqual(estimate["unworked_branch_count"], 1)
        self.assertEqual(estimate["unworked_remaining_candidate_count"], 20)
        # The four kinds partition the open branches, so a reader can check
        # the parts against the total.
        self.assertEqual(estimate["candidates_done_branch_count"], 1)
        self.assertEqual(estimate["open_branch_count"], 5)
        self.assertEqual(
            estimate["estimated_branch_count"]
            + estimate["learning_branch_count"]
            + estimate["unworked_branch_count"]
            + estimate["candidates_done_branch_count"],
            estimate["open_branch_count"])

    def test_estimate_says_how_long_the_furthest_sampling_branch_has_sampled(self):
        # The branch closest to a price is the one the reader is waiting on.
        estimate = _word_progress_estimate([
            self._estimated_branch("SALET -y---", 900, "learning", None,
                                   sample_duration_seconds=95),
            self._estimated_branch("SALET --y--", 900, "learning", None,
                                   sample_duration_seconds=40),
        ])

        self.assertEqual(estimate["learning_sample_seconds"], 95)
        self.assertEqual(estimate["required_sample_seconds"],
                         report_model.BRANCH_ETA_ROUGH_SAMPLE_SECONDS)

    def test_a_departed_worker_keeps_its_branch_priced_during_its_grace(self):
        # Priced from the departed worker, so it is not a branch with no
        # worker, and the estimate says how long it has gone unworked.
        estimate = _word_progress_estimate([
            self._estimated_branch("SALET -y---", 900, "rough", 300,
                                   live_worker_count=0,
                                   departed_worker_count=1,
                                   unworked_seconds=12),
        ])

        self.assertEqual(estimate["estimated_branch_count"], 1)
        self.assertEqual(estimate["unworked_branch_count"], 0)
        self.assertEqual(estimate["longest_branch"]["worker_count"], 1)
        self.assertEqual(estimate["longest_branch"]["unworked_seconds"], 12)

    @staticmethod
    def _heartbeat_row(current, previous=None, started_at=None, left_at=None,
                       updated_at=1_000):
        return {"current_branch_key": current, "previous_branch_key": previous,
                "previous_branch_started_at": started_at,
                "previous_branch_left_at": left_at,
                "updated_at": updated_at, "pid": None}

    def test_a_worker_counts_toward_the_branch_it_left_for_a_tenth_of_its_stint(self):
        # Held for 300 s, so it still counts 30 s after leaving and not after.
        rows = [self._heartbeat_row(b"child", b"parent", 600, 900)]

        live, departed = report_model._branch_worker_presence(rows, 930)
        self.assertEqual(live[b"child"], 1)
        self.assertEqual(departed[b"parent"], [900])

        live, departed = report_model._branch_worker_presence(rows, 931)
        self.assertNotIn(b"parent", departed)

    def test_a_departure_grace_never_exceeds_a_minute(self):
        # Held for an hour: a tenth would be six minutes, the cap is one.
        rows = [self._heartbeat_row(b"child", b"parent", 0, 3_600,
                                    updated_at=3_661)]

        _live, departed = report_model._branch_worker_presence(rows, 3_660)
        self.assertEqual(departed[b"parent"], [3_600])
        _live, departed = report_model._branch_worker_presence(rows, 3_661)
        self.assertNotIn(b"parent", departed)

    def test_a_worker_back_on_the_branch_it_left_is_only_live_there(self):
        # Counted once, as live: a departure that has been undone is no
        # departure, and counting both would price the branch at two workers.
        rows = [self._heartbeat_row(b"parent", b"parent", 600, 900)]

        live, departed = report_model._branch_worker_presence(rows, 910)
        self.assertEqual(live[b"parent"], 1)
        self.assertNotIn(b"parent", departed)

    def test_a_dead_worker_gives_the_branch_it_left_no_grace(self):
        rows = [self._heartbeat_row(b"child", b"parent", 600, 900,
                                    updated_at=0)]

        live, departed = report_model._branch_worker_presence(rows, 910)
        self.assertEqual(live, {})
        self.assertEqual(departed, {})

    def test_a_provisional_estimate_says_what_will_firm_it_up(self):
        estimate = _word_progress_estimate([
            {**self._estimated_branch("SALET -y---", 900, "rough", 100),
             "eta": {"state": "rough", "estimated_seconds": 100,
                     "sample_duration_seconds": 250,
                     "worker_count_changed": False,
                     "worker_count_sample_complete": True}},
            {**self._estimated_branch("SALET --y--", 900, "rough", 50),
             "eta": {"state": "rough", "estimated_seconds": 50,
                     "sample_duration_seconds": 600,
                     "worker_count_changed": True,
                     "worker_count_sample_complete": True}},
        ])
        # The shortest sample is the last to firm up.
        self.assertEqual(estimate["provisional_sample_seconds"], 250)
        self.assertTrue(estimate["provisional_worker_count_changed"])
        self.assertFalse(estimate["provisional_worker_count_unknown"])

    def test_estimate_is_provisional_only_when_a_branch_sample_is_rough(self):
        estimate = _word_progress_estimate([
            self._estimated_branch("SALET -y---", 900, "ready", 100),
            self._estimated_branch("SALET --y--", 50, "ready", 40),
        ])

        self.assertFalse(estimate["provisional"])
        self.assertEqual(estimate["estimated_seconds"], 100)

    def test_estimate_names_no_time_until_a_branch_has_a_sample(self):
        estimate = _word_progress_estimate([
            self._estimated_branch("SALET -y---", 900, "learning", None),
        ])

        self.assertIsNone(estimate["estimated_seconds"])
        self.assertIsNone(estimate["longest_branch"])
        self.assertEqual(estimate["learning_branch_count"], 1)

    def test_estimate_is_absent_when_no_open_branch_has_candidates_left(self):
        self.assertIsNone(_word_progress_estimate([
            {**self._estimated_branch("SALET -y---", 0, None, None),
             "eta": None},
        ]))

    def test_estimate_prices_each_open_branch_from_its_own_sample(self):
        now = int(time.time())
        worked_key = ScoreCache.encode_subset(ANSWERS[0:2])
        queue = self._open_queue()
        self._open_branch(queue, "SALET -y---", 2, now - 300, slice(0, 2))
        self._open_branch(queue, "SALET ----y", 2, now - 300, slice(2, 4))
        queue.heartbeat("worker-0", os.getpid(), worked_key, 2, now, 0)
        for _ in range(2):
            bundle_id, [idx], _forced = queue.claim_next_bundle(
                worked_key, "worker-0", 5, list(range(5)), [0.0] * 5,
                small_count=1, count_cap=1)
            self.assertTrue(queue.apply_candidate_result(
                worked_key, idx, claimed_by="worker-0", bundle_id=bundle_id,
                evaluation_time_millis=3_000))
        queue.close()

        data = collect_report(self.sources, self._request())["data"]

        estimate = data["estimate"]
        # Two evaluations at 3 s each leave three more, on one worker.
        self.assertAlmostEqual(estimate["estimated_seconds"], 9)
        self.assertTrue(estimate["provisional"])
        self.assertEqual(estimate["longest_branch"]["spine"], "SALET -y---")
        self.assertEqual(estimate["longest_branch"]["live_worker_count"], 1)
        self.assertEqual(estimate["unworked_branch_count"], 1)
        self.assertEqual(estimate["unworked_remaining_candidate_count"], 5)
        branches = {branch["spine"]: branch
                    for branch in data["active_branches"]}
        self.assertEqual(branches["SALET -y---"]["eta"]["state"], "rough")
        self.assertIsNone(branches["SALET ----y"]["eta"])
        json.dumps(data["active_branches"])

    def test_a_worker_that_just_left_a_branch_still_prices_it(self):
        # The worker went to help another branch five seconds ago, after five
        # minutes on this one, so its heartbeat names only the other branch.
        now = int(time.time())
        worked_key = ScoreCache.encode_subset(ANSWERS[0:2])
        helped_key = ScoreCache.encode_subset(ANSWERS[4:6])
        queue = self._open_queue()
        self._open_branch(queue, "SALET -y---", 2, now - 300, slice(0, 2))
        queue.heartbeat("worker-0", os.getpid(), worked_key, 2, now, 0)
        for _ in range(2):
            bundle_id, [idx], _forced = queue.claim_next_bundle(
                worked_key, "worker-0", 5, list(range(5)), [0.0] * 5,
                small_count=1, count_cap=1)
            self.assertTrue(queue.apply_candidate_result(
                worked_key, idx, claimed_by="worker-0", bundle_id=bundle_id,
                evaluation_time_millis=3_000))
        queue.heartbeat("worker-0", os.getpid(), helped_key, 2, now, 0,
                        previous_branch_key=worked_key,
                        previous_branch_started_at=now - 305,
                        previous_branch_left_at=now - 5)
        queue.close()

        data = collect_report(self.sources, self._request())["data"]

        [branch] = data["active_branches"]
        self.assertEqual(branch["live_worker_count"], 0)
        self.assertEqual(branch["departed_worker_count"], 1)
        self.assertEqual(branch["worker_count"], 1)
        self.assertGreaterEqual(branch["unworked_seconds"], 5)
        self.assertEqual(branch["spine_steps"], [
            {"word": "salet", "pattern": "-y---",
             "word_is_answer": "salet" in ANSWERS}])
        estimate = data["estimate"]
        self.assertAlmostEqual(estimate["estimated_seconds"], 9)
        self.assertEqual(estimate["unworked_branch_count"], 0)
        self.assertEqual(estimate["longest_branch"]["unworked_seconds"],
                         branch["unworked_seconds"])

    def test_word_progress_requires_a_word_target(self):
        with self.assertRaises(ValueError):
            validate_report_request(ReportRequest(
                report_kind="word_progress",
                branch_target=parse_report_branch_target(None)))

    def test_word_progress_accepts_a_spine_of_more_than_one_guess(self):
        # The rollup scopes telemetry by spine prefix and a longer spine is
        # simply a longer prefix, so "why is CRANE --g-- SALET taking so long"
        # is the same question at a greater guess_depth.
        validate_report_request(ReportRequest(
            report_kind="word_progress",
            branch_target=parse_report_branch_target(
                ["crane", "--g--", "salet"])))

    def test_deeper_spine_scopes_the_rollup_to_its_own_subtree(self):
        # SALET played as a root and SALET played after CRANE reach different
        # branches.  Sharing a trailing word must not merge their work.
        branch_key = ScoreCache.encode_subset(ANSWERS[:2])
        queue = self._open_queue()
        queue.add_pending_many([(branch_key, 2, 1, "crane", 0)])
        self._finalize(queue, "CRANE --g-- SALET -y---", 1, 700, 70, 10, 20)
        self._finalize(queue, "SALET -y---", 1, 100, 10, 10, 20)
        queue.close()

        deeper = collect_report(self.sources, self._request(
            branch_target=["crane", "--g--", "salet"]))["data"]
        root = collect_report(self.sources, self._request())["data"]

        self.assertEqual(deeper["spine_prefix"], "CRANE --g-- SALET")
        self.assertEqual(deeper["totals"]["search_node_count"], 700)
        self.assertEqual(root["totals"]["search_node_count"], 100)

    def test_group_with_only_open_branches_counts_as_started(self):
        # The group is being worked right now and has finalized nothing.
        # Reading it as untouched would hide exactly the state this report
        # exists to show.
        queue = self._open_queue()
        self._open_branch(queue, "SALET -y---", 1, 5_000)
        queue.close()

        data = collect_report(self.sources, self._request())["data"]

        row = next(row for row in data["response_groups"]
                   if row["pattern"] == "-y---")
        self.assertTrue(row["started"])
        self.assertEqual(row["open_branch_count"], 1)
        # Nothing has finalized, so cost is genuinely zero-so-far and the
        # finalize-derived span is unknown, not zero.
        self.assertEqual(row["branch_count"], 0)
        self.assertEqual(row["search_node_count"], 0)
        self.assertIsNone(row["elapsed_time_millis"])
        self.assertEqual(data["totals"]["started_response_group_count"], 1)

    def test_open_branches_can_start_the_clock_before_any_finalization(self):
        queue = self._open_queue()
        self._open_branch(queue, "SALET -y---", 1, 5_000)
        queue.close()

        data = collect_report(self.sources, self._request())["data"]

        self.assertEqual(data["work_started_at"], 5_000)

    def test_open_branch_predating_a_finalization_moves_work_start_earlier(self):
        queue = self._open_queue()
        self._finalize(queue, "SALET -----", 1, 100, 10, 9_000, 9_500)
        self._open_branch(queue, "SALET -y---", 1, 5_000)
        queue.close()

        data = collect_report(self.sources, self._request())["data"]

        self.assertEqual(data["work_started_at"], 5_000)

    def test_open_and_finalized_branches_fold_into_one_group(self):
        queue = self._open_queue()
        self._finalize(queue, "SALET -y---", 1, 400, 40, 6_000, 6_500)
        self._open_branch(queue, "SALET -y--- CRANE -----", 1, 7_000)
        queue.close()

        data = collect_report(self.sources, self._request())["data"]

        row = next(row for row in data["response_groups"]
                   if row["pattern"] == "-y---")
        self.assertEqual(row["branch_count"], 1)
        self.assertEqual(row["open_branch_count"], 1)
        self.assertEqual(row["search_node_count"], 400)
        self.assertEqual(data["totals"]["started_response_group_count"], 1)


if __name__ == "__main__":
    unittest.main()


class TreePageMatchesTheReferenceTest(unittest.TestCase):
    """Every tree page the report builds equals the page built from every row.

    The queue holds each shape a page meets: queued and finished response
    groups with no spine, deeper branches with spines and live workers, two
    openers sharing a guess word below them, and a branch from before spines
    were recorded.
    """

    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.queue = ERDQueue(os.path.join(self._directory.name, "q.sqlite3"))
        self.addCleanup(self.queue.close)
        keys = (f"b{index:04d}".encode() for index in range(1000))
        pending = []
        for priority, opener in enumerate(("salet", "crane", "nurdy")):
            for pattern in (0, 1, 27, 80, 242):
                pending.append((next(keys), 3 + pattern % 7, 10 * priority,
                                opener, pattern))
        self.queue.add_pending_many(pending)
        for branch_key, *_rest in pending[::4]:
            self.queue.mark_done(branch_key)
        rows = []
        for spine, answer_count, worker_count in (
                ("SALET ----y CRANE y----", 4, 1),
                ("SALET ----y CRANE -y---", 3, 0),
                ("SALET ----y KHAKI -----", 2, 2),
                ("SALET ----y CRANE y---- NURDY g----", 2, 1),
                ("SALET --gg- CRANE ggggg", 1, 0),
                ("CRANE ----- SALET -y---", 5, 0),
                ("CRANE ----- SALET -y--- KHAKI", 5, 0),
                ("NURDY yyyyy", 2, 3)):
            rows.append({"branch_key": next(keys), "spine": spine,
                         "answer_count": answer_count,
                         "worker_count": worker_count, "priority": 5})
        rows.append({"branch_key": next(keys), "budget": 4,
                     "answer_count": 2, "worker_count": 1})
        rows.append({"branch_key": next(keys), "budget": 5,
                     "answer_count": 3})
        write_tree_rows(self.queue, rows)
        self.queue.heartbeat("worker-9", 9, pending[1][0], 3,
                             int(time.time()), 0)

    def _assert_pages_match(self, request):
        """Walk every page of the request's node, comparing each one."""
        cursor, pages = None, 0
        while True:
            paged = replace(request, tree_cursor=cursor)
            filters, prefix = report_model._tree_filters(self.queue, paged)
            built = report_model._tree_layout(
                self.queue, filters, paged, prefix, set(ANSWERS))
            self.assertEqual(
                built, reference_layout_of_queue(self.queue, paged, ANSWERS),
                paged)
            pages += 1
            cursor = (built.get("paging") or {}).get("next_cursor")
            if cursor is None:
                return built, pages

    def _expandable_spines(self, layout):
        return [node["spine"] for node in layout["nodes"]
                if node["has_children"] and node["spine"]]

    def test_every_page_of_every_node_matches(self):
        visited = []
        for limit in (1, 2, 10):
            parents = [None]
            while parents:
                request = ReportRequest(
                    report_kind="queue", tree=True, tree_parent=parents.pop(),
                    filters=ReportFilters(limit=limit))
                self._assert_pages_match(request)
                parents.extend(self._expandable_spines(
                    {"nodes": self._all_nodes(request)}))
                visited.append(request.tree_parent)
        # The root and every node with children beneath it, at each limit.
        self.assertEqual(len(visited), 3 * 5, visited)

    def _all_nodes(self, request):
        nodes, cursor = [], None
        while True:
            paged = replace(request, tree_cursor=cursor)
            filters, prefix = report_model._tree_filters(self.queue, paged)
            built = report_model._tree_layout(
                self.queue, filters, paged, prefix, set(ANSWERS))
            nodes.extend(built["nodes"])
            cursor = (built.get("paging") or {}).get("next_cursor")
            if cursor is None:
                return nodes

    def test_the_root_holds_every_shape(self):
        nodes = self._all_nodes(ReportRequest(report_kind="queue", tree=True))
        self.assertEqual(
            sum(node["step"] is None for node in nodes), 2)
        self.assertTrue(any(node["branch_key_hex"] is None
                            and node["step"] for node in nodes))
        self.assertTrue(any(node["subtree_worker_count"] > node["worker_count"]
                            for node in nodes))
        self.assertTrue(any(node["branch_status"] == "done" for node in nodes))
        self.assertTrue(any(node["child_count"] > 1 for node in nodes))

    def test_filtered_pages_match(self):
        for filters in (
                ReportFilters(branch_statuses=("done",)),
                ReportFilters(branch_statuses=("queued", "evaluating")),
                ReportFilters(branch_worker_statuses=("active",)),
                ReportFilters(minimum_answer_count=4, limit=2),
                ReportFilters(maximum_answer_count=2),
                ReportFilters(priority=5),
                ReportFilters(sort="size", limit=3)):
            with self.subTest(filters=filters):
                self._assert_pages_match(ReportRequest(
                    report_kind="queue", tree=True, filters=filters))
                self._assert_pages_match(ReportRequest(
                    report_kind="queue", tree=True, filters=filters,
                    tree_parent="SALET ----y"))

    def test_worker_and_branch_target_pages_match(self):
        for request in (
                ReportRequest(report_kind="queue", tree=True, worker_id="9"),
                ReportRequest(report_kind="queue", tree=True, worker_id="1"),
                ReportRequest(report_kind="queue", tree=True,
                              worker_id="worker-404"),
                ReportRequest(report_kind="workers", tree=True),
                ReportRequest(tree=True, branch_target=parse_report_branch_target(
                    "SALET")),
                ReportRequest(tree=True, branch_target=parse_report_branch_target(
                    "SALET ----y CRANE")),
                ReportRequest(tree=True, branch_target=parse_report_branch_target(
                    "SALET ----y"))):
            with self.subTest(request=request):
                self._assert_pages_match(request)

    def test_a_node_with_only_cold_rows_beneath_it_has_rows(self):
        has_rows, words, pathless_rows = self.queue.report_tree_child_words(
            {"branch_statuses": ("done",)}, "salet -----")
        self.assertTrue(has_rows)
        self.assertEqual((words, pathless_rows), ([], []))

    def test_a_page_reads_one_queue_while_branches_finish(self):
        # The page's words are read before their branches, so a word whose
        # only matching branch finishes in between would keep its group on
        # the page with no node in it.
        request = ReportRequest(
            report_kind="queue", tree=True,
            filters=ReportFilters(branch_statuses=("queued",), limit=1))
        queued_crane = [
            bytes(row["branch_key"]) for row in self.queue._conn.execute(
                "SELECT b.branch_key FROM pending_branches AS p "
                "JOIN branches AS b USING (branch_id) "
                "WHERE p.opener = 'crane' AND p.status = 'pending'")]
        writer = ERDQueue(self.queue.db_path)
        self.addCleanup(writer.close)
        original = ERDQueue.report_tree_child_nodes
        finished = []

        def finish_first(queue, *arguments, **keywords):
            if not finished:
                for branch_key in queued_crane:
                    writer.mark_done(branch_key)
                finished.append(True)
            return original(queue, *arguments, **keywords)

        sources = replace(ReportOpeners.defaults(),
                          queue_path=self.queue.db_path, telemetry_path=None)
        with (
            patch.object(ERDQueue, "report_tree_child_nodes", finish_first),
            patch("report_model._decorative_answer_set",
                  return_value=set(ANSWERS)),
        ):
            data = report_model.collect_tree_report(sources, request)["data"]

        self.assertEqual(finished, [True])
        self.assertEqual(data["paging"]["returned_group_count"], 1)
        self.assertEqual({node["step"]["word"] for node in data["nodes"]},
                         {"crane"})
        self.assertEqual(len(data["nodes"]), len(queued_crane))

    def test_a_cursor_between_groups_matches(self):
        for cursor in ("aaaaa", "khaki", "zzzzz", "unknown:1:00",
                       "unknown:1:ff"):
            request = ReportRequest(report_kind="queue", tree=True,
                                    tree_cursor=cursor,
                                    filters=ReportFilters(limit=2))
            filters, prefix = report_model._tree_filters(self.queue, request)
            self.assertEqual(
                report_model._tree_layout(
                    self.queue, filters, request, prefix, set(ANSWERS)),
                reference_layout_of_queue(self.queue, request, ANSWERS),
                cursor)


class TreePageCursorTest(unittest.TestCase):
    """Paging a tree page whose groups are not all named by a guess word.

    A node with no spine has no word to group by, so its group is keyed by a
    synthetic node id that sorts ahead of every worded group.  A cursor names
    one or the other, and the two do not order against each other as plain
    strings.
    """

    def _row(self, word, spine=None):
        branch_key = ScoreCache.encode_subset([word])
        row = {
            "branch_key": branch_key,
            "branch_key_hex": branch_key.hex(),
            "branch_status": "queued",
            "branch_worker_status": None,
            "answer_count": 1,
            "worker_count": 0,
            "priority": 1,
            "completed_candidate_count": 0,
            "candidate_count": 3,
        }
        if spine is not None:
            row["spine"] = spine
        return row

    def _worded_rows(self):
        return [
            self._row("crane", "CRANE y----"),
            self._row("nurdy", "NURDY -y---"),
            self._row("salet", "SALET --g--"),
        ]

    def _page(self, rows, cursor=None, limit=1):
        request = ReportRequest(
            report_kind="queue",
            tree=True,
            filters=ReportFilters(limit=limit),
            tree_cursor=cursor,
        )
        return tree_layout(rows, request, ANSWERS)

    def _words(self, page):
        return [(node["step"] or {}).get("word") for node in page["nodes"]]

    def test_paging_past_a_spineless_group_keeps_every_worded_group(self):
        spineless = self._row("khaki")
        rows = [spineless] + self._worded_rows()
        first = self._page(rows)
        cursor = first["paging"]["next_cursor"]
        self.assertEqual(cursor, "unknown:1:" + spineless["branch_key_hex"])
        # Each worded group sorts after the spineless one in the page order and
        # below it as a plain string, which is what a string cursor gets wrong.
        self.assertTrue(all(word < cursor for word in ("crane", "nurdy", "salet")))
        second = self._page(rows, cursor=cursor)
        self.assertEqual(second["paging"]["total_group_count"], 4)
        self.assertEqual(second["paging"]["returned_group_count"], 1)
        self.assertEqual(self._words(second), ["crane"])

    def test_walking_every_page_visits_each_group_exactly_once(self):
        rows = [self._row("khaki")] + self._worded_rows()
        visited, cursor = [], None
        for _ in range(len(rows) + 1):
            page = self._page(rows, cursor=cursor)
            visited.extend(
                (node["step"] or {}).get("word") or node["node_id"]
                for node in page["nodes"]
            )
            cursor = page["paging"]["next_cursor"]
            if cursor is None:
                break
        self.assertIsNone(cursor)
        self.assertEqual(len(visited), len(set(visited)))
        self.assertEqual(visited[1:], ["crane", "nurdy", "salet"])

    def test_a_cursor_whose_group_has_gone_resumes_where_it_stood(self):
        rows = self._worded_rows()
        after_word = self._page(rows, cursor="khaki", limit=10)
        self.assertEqual(self._words(after_word), ["nurdy", "salet"])
        after_spineless = self._page(rows, cursor="unknown:1:" + "ab" * 5, limit=10)
        self.assertEqual(
            self._words(after_spineless), ["crane", "nurdy", "salet"]
        )


class WorkerBundleProgressTest(unittest.TestCase):
    """A worker's position within the bundle it currently holds.

    The branch's completed-candidate count advances once per bundle, so this
    position is the only per-poll progress signal a bundle offers.
    """

    @staticmethod
    def _claim(candidate_index, rank, bundle_id, worker_id, done=False):
        return {
            "candidate_index": candidate_index,
            "state": "done" if done else "in_flight",
            "completion_kind": "evaluated" if done else None,
            "worker_id": worker_id,
            "bundle_id": bundle_id,
            "best_first_rank": rank,
            "republish_count": 0,
        }

    @staticmethod
    def _worker(worker_id, candidate_index):
        return {"worker_id": worker_id, "candidate_index": candidate_index}

    def test_position_follows_best_first_order_not_candidate_index(self):
        # The packer hands a bundle out in best-first order, which is scattered
        # across the candidate index space; the worker walks that order.
        claims = [
            self._claim(9483, 1215, "worker-4:1:1", "worker-4"),
            self._claim(13891, 1213, "worker-4:1:1", "worker-4"),
            self._claim(3115, 1220, "worker-4:1:1", "worker-4"),
            self._claim(4395, 1218, "worker-4:1:1", "worker-4"),
        ]
        workers = [self._worker("worker-4", 9483)]
        report_model._attach_worker_bundle_progress(workers, claims)
        progress = workers[0]["bundle_progress"]
        self.assertEqual(progress["reported_position"], 2)
        self.assertEqual(progress["candidate_count"], 4)
        self.assertEqual(progress["completed_candidate_count"], 0)
        self.assertEqual(progress["bundle_id"], "worker-4:1:1")

    def test_position_is_unknown_at_a_bundle_boundary(self):
        # The heartbeat still names the previous bundle's candidate: that
        # bundle committed (its rows lost their bundle_id) and the next was
        # claimed, both before the worker heartbeated again.
        claims = [
            self._claim(500, 40, "worker-2:1:9", "worker-2"),
            self._claim(700, 41, "worker-2:1:9", "worker-2"),
            self._claim(120, None, None, None, done=True),
        ]
        workers = [self._worker("worker-2", 120)]
        report_model._attach_worker_bundle_progress(workers, claims)
        progress = workers[0]["bundle_progress"]
        self.assertIsNone(progress["reported_position"])
        self.assertEqual(progress["candidate_count"], 2)

    def test_evaluated_members_stay_in_the_bundle_and_are_counted_done(self):
        # complete_candidate leaves bundle_id in place, so an evaluation-phase
        # bundle keeps a stable size while its members finish one at a time.
        claims = [
            self._claim(30, 1, "worker-0:1:3", "worker-0", done=True),
            self._claim(20, 2, "worker-0:1:3", "worker-0", done=True),
            self._claim(10, 3, "worker-0:1:3", "worker-0"),
        ]
        workers = [self._worker("worker-0", 10)]
        report_model._attach_worker_bundle_progress(workers, claims)
        progress = workers[0]["bundle_progress"]
        self.assertEqual(progress["candidate_count"], 3)
        self.assertEqual(progress["completed_candidate_count"], 2)
        self.assertEqual(progress["reported_position"], 3)

    def test_a_worker_holding_no_bundle_reports_none(self):
        claims = [self._claim(10, 1, "worker-1:1:1", "worker-1")]
        workers = [self._worker("worker-3", 10)]
        report_model._attach_worker_bundle_progress(workers, claims)
        self.assertIsNone(workers[0]["bundle_progress"])

    def test_each_worker_gets_its_own_bundle(self):
        claims = [
            self._claim(11, 1, "worker-0:1:1", "worker-0"),
            self._claim(10, 2, "worker-0:1:1", "worker-0"),
            self._claim(80, 7, "worker-1:1:1", "worker-1"),
        ]
        workers = [self._worker("worker-0", 10), self._worker("worker-1", 80)]
        report_model._attach_worker_bundle_progress(workers, claims)
        self.assertEqual(workers[0]["bundle_progress"]["reported_position"], 2)
        self.assertEqual(workers[0]["bundle_progress"]["candidate_count"], 2)
        self.assertEqual(workers[1]["bundle_progress"]["reported_position"], 1)
        self.assertEqual(workers[1]["bundle_progress"]["candidate_count"], 1)

    def test_unranked_members_sort_last_without_raising(self):
        # A claim written outside the packer carries no best_first_position.
        claims = [
            self._claim(60, None, "worker-5:1:1", "worker-5"),
            self._claim(50, None, "worker-5:1:1", "worker-5"),
            self._claim(70, 3, "worker-5:1:1", "worker-5"),
        ]
        workers = [self._worker("worker-5", 50)]
        report_model._attach_worker_bundle_progress(workers, claims)
        self.assertEqual(workers[0]["bundle_progress"]["reported_position"], 2)


class WorkerWorkPositionTest(unittest.TestCase):
    """Where a worker's marker is drawn on the candidate sweep.

    The position must be resolved against the same completed set the strip is
    filled from, so a marker can never be drawn inside a fully completed cell.
    """

    @staticmethod
    def _claim(candidate_index, rank, worker_id, done=False):
        return {
            "candidate_index": candidate_index,
            "state": "done" if done else "in_flight",
            "completion_kind": "evaluated" if done else None,
            "worker_id": worker_id,
            "bundle_id": None if done else "%s:1:1" % worker_id,
            "best_first_rank": rank,
            "republish_count": 0,
        }

    @staticmethod
    def _worker(worker_id, candidate_index):
        return {"worker_id": worker_id, "candidate_index": candidate_index}

    def test_an_unfinished_heartbeat_candidate_is_used_unchanged(self):
        claims = [self._claim(40, 7, "worker-1"), self._claim(41, 8, "worker-1")]
        workers = [self._worker("worker-1", 41)]
        report_model._attach_worker_work_positions(workers, claims)
        self.assertEqual(workers[0]["work_position"],
                         {"candidate_index": 41, "state": "working"})

    def test_a_finished_heartbeat_candidate_falls_back_to_the_held_claim(self):
        # The worker completed 40 and moved on; 55 is where the work now is.
        claims = [self._claim(40, 7, "worker-1", done=True),
                  self._claim(55, 8, "worker-1"),
                  self._claim(70, 9, "worker-1")]
        workers = [self._worker("worker-1", 40)]
        report_model._attach_worker_work_positions(workers, claims)
        self.assertEqual(workers[0]["work_position"],
                         {"candidate_index": 55, "state": "working"})

    def test_the_fallback_takes_the_lowest_ranked_claim_not_the_lowest_index(self):
        claims = [self._claim(90, 3, "worker-1"), self._claim(20, 9, "worker-1")]
        workers = [self._worker("worker-1", 12345)]
        report_model._attach_worker_work_positions(workers, claims)
        self.assertEqual(workers[0]["work_position"]["candidate_index"], 90)

    def test_a_worker_between_bundles_reports_its_last_position(self):
        claims = [self._claim(40, 7, "worker-1", done=True)]
        workers = [self._worker("worker-1", 40)]
        report_model._attach_worker_work_positions(workers, claims)
        self.assertEqual(workers[0]["work_position"],
                         {"candidate_index": 40, "state": "last_reported"})

    def test_a_worker_with_no_position_at_all_gets_none(self):
        workers = [self._worker("worker-1", None)]
        report_model._attach_worker_work_positions(workers, [])
        self.assertIsNone(workers[0]["work_position"])

    def test_another_workers_claims_never_place_this_worker(self):
        claims = [self._claim(55, 8, "worker-2")]
        workers = [self._worker("worker-1", 40)]
        report_model._attach_worker_work_positions(workers, claims)
        self.assertEqual(workers[0]["work_position"],
                         {"candidate_index": 40, "state": "last_reported"})

    def test_a_working_position_is_never_a_completed_candidate(self):
        """The guarantee the display rests on, stated directly."""
        claims = [self._claim(index, index, "worker-1", done=index < 8)
                  for index in range(10)]
        done = {claim["candidate_index"] for claim in claims
                if claim["state"] == "done"}
        for reported in list(done) + [8, 9, None]:
            with self.subTest(reported=reported):
                workers = [self._worker("worker-1", reported)]
                report_model._attach_worker_work_positions(workers, claims)
                position = workers[0]["work_position"]
                if position["state"] == "working":
                    self.assertNotIn(position["candidate_index"], done)


class WorkDistributionReportTest(unittest.TestCase):
    """Bands over the epoch's finalized branches, and the shares priced on them."""

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        directory = self.temporary_directory.name
        self.queue_path = os.path.join(directory, "queue.sqlite3")
        self.telemetry_path = os.path.join(directory, "telemetry.sqlite3")
        self.answer_list_path = os.path.join(directory, "answers.txt")
        with open(self.answer_list_path, "w") as answer_file:
            answer_file.write("\n".join(ANSWERS) + "\n")
        self.sources = ReportOpeners(
            queue_path=self.queue_path,
            cache_path=os.path.join(directory, "cache.sqlite3"),
            answer_list_path=self.answer_list_path,
            candidate_list_path=self.answer_list_path,
            telemetry_path=self.telemetry_path,
        )
        self.queue = ERDQueue(self.queue_path, telemetry_path=self.telemetry_path)
        self.addCleanup(self.queue.close)
        ScoreCache(self.sources.cache_path, ANSWERS,
                   checkpoint_on_close=False).close()

    def _claims(self, branch_key, count, nodes, evaluation_time_millis,
                coordination_time_millis=10):
        """Finalize a branch that took `count` claims of these sizes each."""
        now = int(time.time())
        self.queue.add_branch_finalize_log(
            branch_key, None, 10, 4, now, now, count * nodes, count,
            n_bundles=1, evaluation_time_millis=count * evaluation_time_millis,
            coordination_time_millis=count * coordination_time_millis)

    def _report(self, **overrides):
        request = ReportRequest(report_kind="work_distribution", **overrides)
        return collect_work_distribution_report(self.sources, request)

    def test_band_labels_name_every_edge_and_the_open_top_band(self):
        self.assertEqual(
            work_distribution_band_labels((2, 30)),
            ["<=2s", "2-30s", ">30s"],
        )
        # Each bound takes the largest unit that states it as a whole number,
        # and a range names its unit once when both bounds share it.
        self.assertEqual(
            work_distribution_band_labels((2, 30, 300, 3600)),
            ["<=2s", "2-30s", "30s-5m", "5m-1h", ">1h"],
        )
        self.assertEqual(
            work_distribution_band_labels((90, 120, 7200, 86400)),
            ["<=90s", "90s-2m", "2m-2h", "2h-1d", ">1d"],
        )
        # Counts in the chosen unit still carry separators.
        self.assertEqual(
            work_distribution_band_labels((61, 86400 * 1500)),
            ["<=61s", "61s-1,500d", ">1,500d"],
        )
        self.assertEqual(
            len(work_distribution_band_labels()),
            len(WORK_DISTRIBUTION_BAND_EDGE_SECONDS) + 1,
        )

    def test_every_band_is_present_even_when_the_sample_populates_none(self):
        report = self._report()
        data = report["data"]
        self.assertEqual(
            [band["band_label"] for band in data["bands"]],
            work_distribution_band_labels(),
        )
        self.assertTrue(all(band["branch_count"] == 0 for band in data["bands"]))
        self.assertEqual(data["totals"]["claim_count"], 0)
        # No population, so no share can be computed; a zero here would read as
        # a measured zero share rather than as an absent denominator.
        self.assertTrue(all(band["branch_share"] is None for band in data["bands"]))

    def test_shares_are_priced_against_the_sampled_totals(self):
        cheap = ScoreCache.encode_subset(["salet", "crane"])
        costly = ScoreCache.encode_subset(["salet", "crane", "nurdy"])
        self.queue.create_branch(cheap, 2, 2)
        self.queue.create_branch(costly, 3, 2)
        self._claims(cheap, 30, 1, 10, coordination_time_millis=30)
        self._claims(costly, 2, 500_000, 400_000, coordination_time_millis=30)

        bands = self._report()["data"]["bands"]
        cheap_band, costly_band = bands[0], bands[3]

        self.assertAlmostEqual(cheap_band["branch_share"], 0.5)
        self.assertAlmostEqual(cheap_band["claim_share"], 30 / 32)
        self.assertAlmostEqual(cheap_band["search_node_share"], 30 / 1_000_030)
        self.assertAlmostEqual(cheap_band["search_nodes_per_branch"], 30.0)
        self.assertAlmostEqual(costly_band["claim_share"], 2 / 32)
        for key in ("branch_share", "claim_share", "search_node_share",
                    "worker_time_share"):
            with self.subTest(key=key):
                self.assertAlmostEqual(
                    sum(band[key] for band in bands), 1.0)

    def test_coordination_per_unit_work_prices_coordination_against_nodes(self):
        # Per-claim coordination differs between the two branches, so a ratio
        # built from claim share instead of coordination-time share comes out
        # to a different number here.  Uniform coordination would make the two
        # definitions numerically identical and the assertion blind.
        cheap = ScoreCache.encode_subset(["salet", "crane"])
        costly = ScoreCache.encode_subset(["salet", "crane", "nurdy"])
        self.queue.create_branch(cheap, 2, 2)
        self.queue.create_branch(costly, 3, 2)
        self._claims(cheap, 30, 1, 10, coordination_time_millis=30)
        self._claims(costly, 2, 500_000, 400_000, coordination_time_millis=500)

        bands = self._report()["data"]["bands"]

        coordination_total = 30 * 30 + 2 * 500
        self.assertAlmostEqual(
            bands[0]["coordination_share_per_work_share"],
            (900 / coordination_total) / (30 / 1_000_030),
            places=3,
        )
        self.assertAlmostEqual(
            bands[3]["coordination_share_per_work_share"],
            (1_000 / coordination_total) / (1_000_000 / 1_000_030),
            places=6,
        )
        # The claim-share reading of the same band is a different number, so
        # this assertion fails against a ratio built from claim counts.
        self.assertNotAlmostEqual(
            bands[0]["coordination_share_per_work_share"],
            (30 / 32) / (30 / 1_000_030),
            places=3,
        )

    def test_a_band_that_searched_nothing_withholds_the_ratio(self):
        # An infinite ratio would sort above every real imbalance and read as
        # the worst band in the table, which is the opposite of the truth: a
        # band with no search has nothing to say about coordination balance.
        # The sample as a whole did search, so this band's node share is a
        # measured zero rather than an absent denominator -- the production
        # shape of an empty band, and the one a None-guard alone misses.
        searching = ScoreCache.encode_subset(["salet", "crane", "nurdy"])
        self.queue.create_branch(searching, 3, 2)
        self._claims(searching, 2, 500_000, 400_000)

        bands = self._report()["data"]["bands"]

        self.assertEqual(bands[0]["search_node_count"], 0)
        self.assertEqual(bands[0]["search_node_share"], 0.0)
        self.assertIsNone(bands[0]["coordination_share_per_work_share"])
        self.assertEqual(bands[3]["search_node_share"], 1.0)

    def test_a_sample_with_no_search_at_all_withholds_every_share(self):
        branch_key = ScoreCache.encode_subset(["salet", "crane"])
        self.queue.create_branch(branch_key, 2, 2)
        self._claims(branch_key, 4, 0, 10)

        bands = self._report()["data"]["bands"]

        self.assertEqual(bands[0]["claim_count"], 4)
        self.assertIsNone(bands[0]["search_node_share"])
        self.assertIsNone(bands[0]["coordination_share_per_work_share"])

    def test_the_report_names_its_population_and_scan_cost(self):
        branch_key = ScoreCache.encode_subset(["salet", "crane"])
        self.queue.create_branch(branch_key, 2, 2)
        self._claims(branch_key, 6, 1, 10)

        data = self._report()["data"]

        self.assertEqual(data["population"], "epoch_finalized_branches")
        # No window given means the whole epoch, which is what makes a branch's
        # lifetime worker time the band key rather than a recent slice of it.
        self.assertIsNone(data["since_seconds"])
        self.assertIsNone(data["window_started_at"])
        self.assertIsNotNone(data["scan_seconds"])
        self.assertEqual(data["band_edge_seconds"],
                         list(WORK_DISTRIBUTION_BAND_EDGE_SECONDS))

    def test_an_unreadable_queue_marks_the_source_rather_than_raising(self):
        sources = replace(self.sources, queue_path=os.path.join(
            self.temporary_directory.name, "missing", "queue.sqlite3"))
        request = ReportRequest(report_kind="work_distribution")

        report = collect_work_distribution_report(sources, request)

        self.assertFalse(report["sources"]["queue"]["ok"])
        self.assertEqual(report["data"]["population"], None)

    def test_the_report_refuses_options_that_would_narrow_its_population(self):
        for overrides, message in (
            ({"tree": True}, "--tree cannot be used"),
            ({"branch_target": parse_report_branch_target("SALET")},
             "cannot take a branch target"),
            ({"filters": ReportFilters(branch_statuses=("queued",))},
             "--branch-status"),
            ({"filters": ReportFilters(branch_worker_statuses=("active",))},
             "--branch-worker-status"),
            ({"filters": ReportFilters(priority=5)}, "--priority"),
            # Zero is a real requested priority, so presence is what matters.
            ({"filters": ReportFilters(priority=0)}, "--priority"),
            ({"filters": ReportFilters(limit=0)}, "--limit"),
            ({"sample_size": 1000}, "--sample-size"),
            ({"filters": ReportFilters(
                finalization_cursor_direction="after",
                finalization_cursor_recorded_at=1,
                finalization_cursor_id=1)}, "finalization_cursor"),
            ({"filters": ReportFilters(sort="nodes")}, "--sort"),
            ({"filters": ReportFilters(limit=10)}, "--limit"),
            ({"filters": ReportFilters(budget=3)},
             "budget is not recorded per claim"),
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, message):
                    validate_report_request(ReportRequest(
                        report_kind="work_distribution", **overrides))

    def test_the_report_accepts_the_answer_count_range_it_applies(self):
        # Every filter the report honors must pass validation, or the refusal
        # list has swept up one it can actually answer.
        validate_report_request(ReportRequest(
            report_kind="work_distribution",
            filters=ReportFilters(minimum_answer_count=5,
                                  maximum_answer_count=50)))

    def test_an_answer_count_range_scopes_the_bands_and_is_reported(self):
        small = ScoreCache.encode_subset(["salet", "crane"])
        large = ScoreCache.encode_subset(["salet", "crane", "nurdy"])
        now = int(time.time())
        self.queue.add_branch_finalize_log(
            small, None, 4, 4, now, now, 6, 6, n_bundles=1,
            evaluation_time_millis=300, coordination_time_millis=60)
        self.queue.add_branch_finalize_log(
            large, None, 80, 4, now, now, 1_000_000, 2, n_bundles=1,
            evaluation_time_millis=800_000, coordination_time_millis=20)

        data = self._report(
            filters=ReportFilters(minimum_answer_count=50))["data"]

        self.assertEqual(data["minimum_answer_count"], 50)
        self.assertIsNone(data["maximum_answer_count"])
        self.assertEqual(data["totals"]["branch_count"], 1)
        self.assertEqual(data["totals"]["claim_count"], 2)
        # Shares are of the narrowed population, so the surviving band holds
        # all of it rather than the fraction it held of the whole sample.
        self.assertEqual(data["bands"][3]["claim_share"], 1.0)
        self.assertEqual(data["bands"][0]["claim_count"], 0)
