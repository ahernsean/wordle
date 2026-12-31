"""Unit tests for ERDQueue: covers methods not exercised by the integration tests.

The integration tests (test_erd_parallel, test_erd_scaling, test_erd_fixes)
exercise ERDQueue through _BranchWorker, which reaches claim_next,
claim_next_bundle, complete_candidate, update_branch_best, read_branch_best,
mark_branch_tainted, read_branch_meta, branch_done_candidates,
try_finalize_branch, delete_branch, and branches_in_progress.  What they do
NOT reach are the operator/supervisor methods only called from erd_search.py:
recover_active_branches, reset_stale_in_progress, cancel_active_branch,
status_by_branch_keys, active_branches_by_keys, get_active_branch,
claims_for_branch, heartbeats_with_branch, worker_counts_by_branch,
set_meta/get_meta, and total_branches.  claim_next/mark_done are also tested
here for completeness.
"""
import collections
import itertools
import os
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest import mock

import erd_queue
from report_model import ReportFilters
from cache_sqlite import ScoreCache
from erd_queue import (
    OPENER_PRIORITY_MAX,
    OPENER_PRIORITY_MIN,
    ERDQueue as ProductionERDQueue,
    cost_size_bucket,
    _COST_MODEL_MIN_WEIGHT,
)
from tests.queue_invariants import OpenerWorkInvariantCheckMixin, add_second_request

WORDS = ["crane", "slate", "trace", "stale", "tales"]
N_CANDIDATES = 20
# Fixed remaining-guess budget for TestCostModel: those tests exercise
# policy/size-bucket mechanics, which are independent of the budget value.
COST_MODEL_BUDGET = 5


# Identity best-first order with a uniform cost_lower_bound: nothing is ever
# ERD-pruned (cost_lower_bound 0.0 never meets any real bound), so
# claim_next_bundle(small_count=1, count_cap=1) hands out exactly one idx per
# call, in ascending order — the single-candidate-claim contract these tests
# were written against.
_IDENTITY_ORDER = list(range(N_CANDIDATES))
_ZERO_LOWER_BOUND = [0.0] * N_CANDIDATES


class InvariantCheckedERDQueue(OpenerWorkInvariantCheckMixin,
                               ProductionERDQueue):
    pass


ERDQueue = InvariantCheckedERDQueue


class _TmpQueue(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.queue_path = os.path.join(self._tmp.name, "q.sqlite3")
        self.q = ERDQueue(self.queue_path)
        self.addCleanup(self.q.close)
        self.key = ScoreCache.encode_subset(WORDS)

    def _claim_one_idx(self, branch_key, worker_id="worker-0",
                       expected_opener_work_id=None,
                       expected_opener_priority=None):
        """claim_next_bundle(small_count=1, count_cap=1) unwrapped to a bare
        idx (or None) — the old claim_candidate single-index contract, for
        tests exercising something other than the packer itself."""
        claim = self.q.claim_next_bundle(
            branch_key, worker_id, N_CANDIDATES, _IDENTITY_ORDER,
            _ZERO_LOWER_BOUND, small_count=1, count_cap=1,
            expected_opener_work_id=expected_opener_work_id,
            expected_opener_priority=expected_opener_priority)
        return claim[1][0] if claim is not None else None


class TestLegacyPriorityMigration(unittest.TestCase):
    def test_migration_neutralizes_only_unfinished_legacy_priorities(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            queue_path = os.path.join(temporary_directory, 'q.sqlite3')
            queue = ProductionERDQueue(queue_path)
            active_key = ScoreCache.encode_subset(WORDS)
            pending_key = ScoreCache.encode_subset(WORDS[:4])
            done_key = ScoreCache.encode_subset(WORDS[:3])
            queue.create_branch(active_key, len(WORDS), N_CANDIDATES,
                                priority=0, opener='crane')
            queue.add_pending_many([
                (pending_key, 4, 0, 'slate', 0),
                (done_key, 3, 0, 'trace', 0),
            ])
            queue._conn.execute(
                'UPDATE active_branches SET priority = ?',
                (erd_queue.LEGACY_PROMOTED_PRIORITY_MIN,))
            queue._conn.execute(
                "UPDATE pending_branches SET priority = ?",
                (erd_queue.LEGACY_PROMOTED_PRIORITY_MIN + 1,))
            queue._conn.execute(
                "UPDATE pending_branches SET status = 'done' WHERE branch_id = ?",
                (queue._intern_branch(done_key),))
            queue._conn.execute("""
                UPDATE opener_work SET state = 'complete'
                WHERE opener_work_id = (
                    SELECT opener_work_id FROM branch_opener_work WHERE branch_id = ?
                )
            """, (queue._intern_branch(done_key),))
            queue._conn.execute(
                "UPDATE branch_opener_work SET resolved_at = 1 WHERE branch_id = ?",
                (queue._intern_branch(done_key),))
            queue._conn.execute(
                "DELETE FROM schema_migrations "
                "WHERE name = 'neutralize_legacy_promoted_priorities'")
            queue.close()

            queue = ProductionERDQueue(queue_path)
            self.addCleanup(queue.close)
            self.assertEqual(queue.get_active_branch(active_key)['priority'], 0)
            self.assertEqual(queue.get_pending_branch(pending_key)['priority'], 0)
            self.assertEqual(
                queue.get_pending_branch(done_key)['priority'],
                erd_queue.LEGACY_PROMOTED_PRIORITY_MIN + 1)
            self.assertEqual(queue.check_opener_work_invariants(), [])
            self.assertEqual(queue._conn.execute(
                "SELECT COUNT(*) FROM schema_migrations "
                "WHERE name = 'neutralize_legacy_promoted_priorities'").fetchone()[0],
                1)


class TestBranchLifecycle(_TmpQueue):
    def test_create_branch_returns_true_first_call(self):
        self.assertTrue(self.q.create_branch(self.key, len(WORDS), N_CANDIDATES))

    def test_create_branch_returns_false_on_duplicate(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        self.assertFalse(self.q.create_branch(self.key, len(WORDS), N_CANDIDATES))

    def test_create_branch_commits_active_row_and_ownership_together(self):
        other_key = ScoreCache.encode_subset(WORDS[:4])
        self.q.add_pending_many([(other_key, 4, 1, "crane", 42)])
        opener_work_id = self.q.opener_work_rows()[0]["opener_work_id"]
        statements = []
        self.q._conn.set_trace_callback(statements.append)
        try:
            self.assertTrue(self.q.create_branch(
                self.key, len(WORDS), N_CANDIDATES, budget=5,
                opener="crane", opener_pattern=42,
                opener_work_id=opener_work_id))
        finally:
            self.q._conn.set_trace_callback(None)
        transaction = "\n".join(statements)
        self.assertLess(transaction.index("BEGIN IMMEDIATE"),
                        transaction.index("INSERT OR IGNORE INTO active_branches"))
        self.assertLess(transaction.index("INSERT OR IGNORE INTO active_branches"),
                        transaction.index("INSERT INTO branch_opener_work"))
        self.assertLess(transaction.index("INSERT INTO branch_opener_work"),
                        transaction.index("COMMIT"))

    def test_losing_create_does_not_attach_incompatible_opener_work(self):
        self.q.add_pending_many([(self.key, len(WORDS), 1, "crane", 0)])
        opener_a = self.q.opener_work_rows()[0]["opener_work_id"]
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES,
                             budget=4, opener_work_id=opener_a)
        other_key = ScoreCache.encode_subset(WORDS[:4])
        self.q.add_pending_many([(other_key, 4, 1, "slate", 42)])
        opener_b = max(row["opener_work_id"] for row in self.q.opener_work_rows())

        self.assertFalse(self.q.create_branch(
            self.key, len(WORDS), N_CANDIDATES,
            budget=5, opener_work_id=opener_b))
        self.assertEqual(self.q.branches_in_progress(opener_b), [])

    def test_attach_opener_work_rejects_replaced_incompatible_branch(self):
        other_key = ScoreCache.encode_subset(WORDS[:4])
        self.q.add_pending_many([(other_key, 4, 1, "crane", 0)])
        opener_work_id = self.q.opener_work_rows()[0]["opener_work_id"]
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)

        self.assertFalse(self.q.attach_branch_opener_work(
            self.key, opener_work_id, budget=4, ceiling=None,
            n_words=len(WORDS), opener_pattern=0))
        self.assertEqual(self.q.branches_in_progress(opener_work_id), [])

    def test_attach_opener_work_accepts_compatible_branch(self):
        other_key = ScoreCache.encode_subset(WORDS[:4])
        self.q.add_pending_many([(other_key, 4, 1, "crane", 0)])
        opener_work_id = self.q.opener_work_rows()[0]["opener_work_id"]
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)

        self.assertTrue(self.q.attach_branch_opener_work(
            self.key, opener_work_id, budget=5, ceiling=None,
            n_words=len(WORDS), opener_pattern=0))
        self.assertEqual(len(self.q.branches_in_progress(opener_work_id)), 1)

    def test_attach_opener_work_rejects_completed_opener(self):
        other_key = ScoreCache.encode_subset(WORDS[:4])
        self.q.add_pending_many([(other_key, 4, 1, "crane", 0)])
        opener_work_id = self.q.opener_work_rows()[0]["opener_work_id"]
        self.assertTrue(self.q.remove_pending(other_key))
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)

        self.assertFalse(self.q.attach_branch_opener_work(
            self.key, opener_work_id, budget=5, ceiling=None,
            n_words=len(WORDS), opener_pattern=0))
        self.assertEqual(len(self.q.direct_branches_in_progress()), 1)

    def test_attach_opener_work_compares_compatible_lattice_ceilings(self):
        other_key = ScoreCache.encode_subset(WORDS[:4])
        self.q.add_pending_many([(other_key, 4, 1, "crane", 0)])
        opener_work_id = self.q.opener_work_rows()[0]["opener_work_id"]
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES,
                             budget=5, ceiling=2.0)

        self.assertTrue(self.q.attach_branch_opener_work(
            self.key, opener_work_id, budget=5, ceiling=1.8,
            n_words=len(WORDS), opener_pattern=0))

    def test_attach_opener_work_compares_off_lattice_ceilings(self):
        other_key = ScoreCache.encode_subset(WORDS[:4])
        self.q.add_pending_many([(other_key, 4, 1, "crane", 0)])
        opener_work_id = self.q.opener_work_rows()[0]["opener_work_id"]
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES,
                             budget=5, ceiling=2.01)

        self.assertTrue(self.q.attach_branch_opener_work(
            self.key, opener_work_id, budget=5, ceiling=1.99,
            n_words=len(WORDS), opener_pattern=0))

    def test_direct_claim_rejects_newly_owned_branch(self):
        other_key = ScoreCache.encode_subset(WORDS[:4])
        self.q.add_pending_many([(other_key, 4, 1, "crane", 0)])
        opener_work_id = self.q.opener_work_rows()[0]["opener_work_id"]
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)
        self.assertTrue(self.q.attach_branch_opener_work(
            self.key, opener_work_id, budget=5, ceiling=None,
            n_words=len(WORDS), opener_pattern=0))

        self.assertIsNone(self.q.claim_next_bundle(
            self.key, "worker-0", N_CANDIDATES, _IDENTITY_ORDER,
            _ZERO_LOWER_BOUND, small_count=1, count_cap=1,
            expected_opener_work_id=None))

    def test_claim_rejects_resolved_expected_owner(self):
        self.q.add_pending_many([(self.key, len(WORDS), 1, "crane", 7)])
        opener_work_id = self.q.opener_work_rows()[0]["opener_work_id"]
        self.q.create_branch(
            self.key, len(WORDS), N_CANDIDATES, budget=5,
            opener_work_id=opener_work_id, opener_pattern=7)
        self.q.mark_done(self.key)
        self.q.delete_branch(self.key)
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)

        self.assertIsNone(self.q.claim_next_bundle(
            self.key, "worker-0", N_CANDIDATES, _IDENTITY_ORDER,
            _ZERO_LOWER_BOUND, small_count=1, count_cap=1,
            expected_opener_work_id=opener_work_id,
            expected_opener_priority=1))

    def test_claim_rejects_stale_expected_opener_priority(self):
        self.q.add_pending_many([(self.key, len(WORDS), 1, "crane", 7)])
        opener_work_id = self.q.opener_work_rows()[0]["opener_work_id"]
        self.q.create_branch(
            self.key, len(WORDS), N_CANDIDATES, budget=5,
            opener_work_id=opener_work_id, opener_pattern=7)
        self.q.set_opener_work_priority(opener_work_id, 9)

        self.assertIsNone(self.q.claim_next_bundle(
            self.key, "worker-0", N_CANDIDATES, _IDENTITY_ORDER,
            _ZERO_LOWER_BOUND, small_count=1, count_cap=1,
            expected_opener_work_id=opener_work_id,
            expected_opener_priority=1))
        self.assertEqual(self.q.claims_for_branch(self.key), [])

    def test_exact_direct_root_retires_only_its_descendants(self):
        other_root_key = ScoreCache.encode_subset(WORDS[:4])
        descendant_key = ScoreCache.encode_subset(WORDS[:3])
        self.q.add_pending_many([
            (self.key, len(WORDS), 1, "crane", 7),
            (other_root_key, 4, 1, "crane", 42),
        ])
        opener_work_id = self.q.opener_work_rows()[0]["opener_work_id"]
        self.q.create_branch(
            self.key, len(WORDS), N_CANDIDATES, budget=5,
            opener_work_id=opener_work_id, opener_pattern=7)
        self.q.create_branch(
            descendant_key, 3, N_CANDIDATES, budget=4,
            opener_work_id=opener_work_id, opener_pattern=7,
            parent_branch_key=self.key)
        self._claim_one_idx(descendant_key, expected_opener_work_id=opener_work_id)

        self.q.try_finalize_branch(self.key)
        self.q.mark_done(self.key)

        self.assertIsNone(self.q.get_active_branch(descendant_key))
        self.assertEqual(self.q.claims_for_branch(descendant_key), [])
        self.assertFalse(self.q.create_branch(
            descendant_key, 3, N_CANDIDATES, budget=4,
            opener_work_id=opener_work_id, opener_pattern=7,
            parent_branch_key=self.key))
        other_root = self.q.get_pending_branch(other_root_key)
        self.assertEqual(other_root["status"], "pending")
        live_memberships = self.q.opener_membership_rows(opener_work_id)
        self.assertEqual(
            [(row["branch_id"], row["opener_pattern"])
             for row in live_memberships],
            [(self.q._intern_branch(other_root_key), 42)])

    def test_exact_direct_root_preserves_descendant_with_another_owner(self):
        other_root_key = ScoreCache.encode_subset(WORDS[:4])
        descendant_key = ScoreCache.encode_subset(WORDS[:3])
        self.q.add_pending_many([
            (self.key, len(WORDS), 1, "crane", 7),
            (other_root_key, 4, 1, "slate", 42),
        ])
        openers = {row["opener"]: row
                   for row in self.q.opener_work_rows()}
        self.q.create_branch(
            self.key, len(WORDS), N_CANDIDATES, budget=5,
            opener_work_id=openers["crane"]["opener_work_id"], opener_pattern=7)
        self.q.create_branch(
            descendant_key, 3, N_CANDIDATES, budget=4,
            opener_work_id=openers["crane"]["opener_work_id"], opener_pattern=7,
            parent_branch_key=self.key)
        self.assertTrue(self.q.attach_branch_opener_work(
            descendant_key, openers["slate"]["opener_work_id"], budget=4,
            ceiling=None, n_words=3, opener_pattern=42,
            parent_branch_key=other_root_key))

        self.q.try_finalize_branch(self.key)
        self.q.mark_done(self.key)

        self.assertIsNotNone(self.q.get_active_branch(descendant_key))
        live_memberships = self.q.opener_membership_rows()
        descendant_memberships = [row for row in live_memberships
                                  if row["branch_id"]
                                  == self.q._intern_branch(descendant_key)]
        self.assertEqual(len(descendant_memberships), 1)
        self.assertEqual(descendant_memberships[0]["opener"], "slate")

    def test_malformed_pending_schema_reports_schema_drift(self):
        self.q.add_pending_many([(self.key, len(WORDS), 1, "crane", 0)])
        queue_path = self.queue_path
        self.q.close()
        conn = sqlite3.connect(queue_path)
        try:
            conn.executescript("""
                CREATE TABLE pending_branches_without_pattern (
                    branch_id INTEGER PRIMARY KEY,
                    n_words INTEGER NOT NULL,
                    priority INTEGER NOT NULL DEFAULT 0,
                    opener TEXT,
                    status TEXT NOT NULL DEFAULT 'pending',
                    claimed_by TEXT,
                    claimed_at INTEGER,
                    completed_at INTEGER
                );
                INSERT INTO pending_branches_without_pattern
                    (branch_id, n_words, priority, opener, status,
                     claimed_by, claimed_at, completed_at)
                    SELECT branch_id, n_words, priority, opener, status,
                           claimed_by, claimed_at, completed_at
                    FROM pending_branches;
                DROP TABLE pending_branches;
                ALTER TABLE pending_branches_without_pattern
                    RENAME TO pending_branches;
            """)
            conn.commit()
        finally:
            conn.close()

        with self.assertRaisesRegex(RuntimeError,
                                    "pending_branches is missing (a column|columns)"):
            ERDQueue(queue_path)

    def test_opener_work_migration_preserves_opener_pattern_idempotently(self):
        self.q.add_pending_many([(self.key, len(WORDS), 1, "crane", 42)])
        self.q._conn.execute("DELETE FROM branch_opener_work")
        self.q._conn.execute("DELETE FROM opener_work")
        self.q.close()

        migrated = ERDQueue(self.queue_path)
        try:
            claimed = migrated.claim_next("worker-0")
            self.assertEqual(claimed["opener_pattern"], 42)
            self.assertEqual(claimed["opener"], "crane")
            self.assertLessEqual(
                migrated.opener_work_rows()[0]["requested_at"], int(time.time()))
        finally:
            migrated.close()

        reopened = ERDQueue(self.queue_path)
        try:
            self.assertEqual(len(reopened.opener_work_rows()), 1)
            self.assertEqual(reopened.opener_work_rows()[0]["root_count"], 1)
        finally:
            reopened.close()

    def _revert_to_pre_opener_schema(self):
        """Rewrite the queue file at self.queue_path into the pre-Tier-B
        source_work/branch_source_work/source_word/source_pattern shape,
        starting from whatever opener_* rows the current test has already
        populated through self.q.  Used to prove rename_source_to_opener
        migrates a real legacy database rather than only a synthetic one.

        ALTER TABLE ... RENAME TO does not rename a table's indexes -- a
        real pre-Tier-B database carries idx_source_work_priority_order and
        idx_branch_source_work_source under those exact names, from when
        they were first created against source_work/branch_source_work, not
        under the new names with the old ones dropped.  So the old-named
        indexes are recreated here (before the column/table renames below,
        so RENAME COLUMN carries their definitions forward the same way it
        does for the views) rather than simply removing the new ones."""
        self.q.close()
        conn = sqlite3.connect(self.queue_path)
        try:
            conn.executescript("""
                DROP VIEW IF EXISTS active_branch_owner_rows;
                DROP VIEW IF EXISTS live_branch_opener_rows;
                DROP INDEX IF EXISTS idx_opener_work_priority_order;
                CREATE INDEX idx_source_work_priority_order
                    ON opener_work(requested_priority DESC, opener_work_id);
                DROP INDEX IF EXISTS idx_branch_opener_work_opener;
                CREATE INDEX idx_branch_source_work_source
                    ON branch_opener_work(opener_work_id, branch_id);
                ALTER TABLE opener_work RENAME COLUMN opener TO source_word;
                ALTER TABLE opener_work
                    RENAME COLUMN opener_work_id TO source_work_id;
                ALTER TABLE opener_work RENAME TO source_work;
                ALTER TABLE branch_opener_work
                    RENAME COLUMN opener_pattern TO root_pattern;
                ALTER TABLE branch_opener_work
                    RENAME COLUMN opener_work_id TO source_work_id;
                ALTER TABLE branch_opener_work RENAME TO branch_source_work;
                ALTER TABLE pending_branches RENAME COLUMN opener TO source_word;
                ALTER TABLE pending_branches
                    RENAME COLUMN opener_pattern TO source_pattern;
                ALTER TABLE active_branches RENAME COLUMN opener TO source_word;
                ALTER TABLE active_branches
                    RENAME COLUMN opener_pattern TO source_pattern;
                ALTER TABLE active_branches RENAME COLUMN
                    requires_opener_membership TO requires_source_membership;
                ALTER TABLE worker_heartbeat
                    RENAME COLUMN opener_work_id TO source_work_id;
            """)
            conn.commit()
        finally:
            conn.close()

    def test_rename_source_to_opener_migration_preserves_data_on_a_legacy_database(self):
        pending_key = ScoreCache.encode_subset(WORDS[:4])
        self.q.add_pending_many([(self.key, len(WORDS), 1, "crane", 42)])
        self.q.add_pending_many([(pending_key, 4, 1, "slate", 7)])
        claimed = self.q.claim_next("worker-0")
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES,
                             priority=claimed["priority"],
                             opener_work_id=claimed["opener_work_id"],
                             opener="crane", opener_pattern=42)

        self._revert_to_pre_opener_schema()

        migrated = ERDQueue(self.queue_path)
        try:
            table_names = {row["name"] for row in migrated._conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'")}
            self.assertIn("opener_work", table_names)
            self.assertIn("branch_opener_work", table_names)
            self.assertNotIn("source_work", table_names)
            self.assertNotIn("branch_source_work", table_names)

            # ALTER TABLE ... RENAME TO does not rename a table's indexes, so
            # the legacy-named indexes (still attached to opener_work/
            # branch_opener_work after the table rename above) must be
            # dropped explicitly rather than left to coexist as duplicates
            # alongside the newly created ones.
            index_names = {row["name"] for row in migrated._conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'")}
            self.assertNotIn("idx_source_work_priority_order", index_names)
            self.assertNotIn("idx_branch_source_work_source", index_names)
            self.assertIn("idx_opener_work_priority_order", index_names)
            self.assertIn("idx_branch_opener_work_opener", index_names)

            opener_rows = {row["opener"]: row
                          for row in migrated.opener_work_rows()}
            self.assertEqual(set(opener_rows), {"crane", "slate"})
            pending_row = migrated._conn.execute(
                "SELECT opener, opener_pattern FROM pending_branches "
                "WHERE opener = 'slate'").fetchone()
            self.assertEqual(pending_row["opener"], "slate")
            self.assertEqual(pending_row["opener_pattern"], 7)
            active_row = migrated._conn.execute(
                "SELECT opener, opener_pattern, requires_opener_membership "
                "FROM active_branches WHERE opener = 'crane'").fetchone()
            self.assertEqual(active_row["opener"], "crane")
            self.assertEqual(active_row["opener_pattern"], 42)

            membership_row = migrated._conn.execute(
                "SELECT opener_pattern FROM branch_opener_work "
                "LIMIT 1").fetchone()
            self.assertEqual(membership_row["opener_pattern"], 42)

            # The migrated schema must still validate against current code's
            # expectations, and the pre-opener-aware backfill (which fires
            # only when opener_work is empty) must not have run a second
            # time against data the rename already carried over.
            migrated._assert_schema()
            self.assertEqual(len(migrated.opener_work_rows()), 2)
            self.assertEqual(migrated.check_opener_work_invariants(), [])
        finally:
            migrated.close()

        # Idempotent: reopening an already-migrated database applies no
        # further ALTER TABLE and leaves the data exactly as it was.
        reopened = ERDQueue(self.queue_path)
        try:
            self.assertEqual(len(reopened.opener_work_rows()), 2)
            reopened._assert_schema()
        finally:
            reopened.close()

    def test_rename_source_to_opener_migration_is_a_noop_on_a_fresh_database(self):
        # A fresh database is created directly under the new opener_* names
        # (the schema script already spells them that way), so the rename
        # migration must find nothing to rename rather than raising on a
        # missing source_work/branch_source_work table.
        self.q.add_pending_many([(self.key, len(WORDS), 1, "crane", 42)])
        self.q.close()

        reopened = ERDQueue(self.queue_path)
        try:
            self.assertEqual(len(reopened.opener_work_rows()), 1)
            self.assertEqual(reopened.opener_work_rows()[0]["opener"], "crane")
        finally:
            reopened.close()

    def test_first_claim_records_opener_work_start_time(self):
        self.q.add_pending_many([(self.key, len(WORDS), 1, "crane", 42)])

        claimed = self.q.claim_next("worker-0")

        opener_row = self.q.opener_work_rows()[0]
        self.assertEqual(opener_row["opener_work_id"], claimed["opener_work_id"])
        self.assertEqual(opener_row["state"], "active")
        self.assertIsNotNone(opener_row["started_at"])

    def test_view_migration_rebuilds_drifted_views_without_rewriting_current_views(self):
        expected_views = {
            row["name"]: row["sql"]
            for row in self.q._conn.execute("""
                SELECT name, sql FROM sqlite_master
                WHERE type = 'view'
                  AND name IN ('live_branch_opener_rows',
                               'active_branch_owner_rows')
            """)
        }
        self.q.close()
        conn = sqlite3.connect(self.queue_path)
        try:
            conn.execute("DROP VIEW live_branch_opener_rows")
            conn.execute(
                "CREATE VIEW live_branch_opener_rows AS SELECT 0 AS branch_id")
            conn.commit()
        finally:
            conn.close()

        rebuilt = ERDQueue(self.queue_path)
        try:
            actual_views = {
                row["name"]: row["sql"]
                for row in rebuilt._conn.execute("""
                    SELECT name, sql FROM sqlite_master
                    WHERE type = 'view'
                      AND name IN ('live_branch_opener_rows',
                                   'active_branch_owner_rows')
                """)
            }
            self.assertEqual(actual_views, expected_views)
        finally:
            rebuilt.close()

        statements = []
        original_connect = sqlite3.connect

        def traced_connect(*args, **kwargs):
            conn = original_connect(*args, **kwargs)
            if args[0] == self.queue_path:
                conn.set_trace_callback(statements.append)
            return conn

        with mock.patch("erd_queue.sqlite3.connect", side_effect=traced_connect):
            reopened = ERDQueue(self.queue_path)
            reopened.close()
        self.assertFalse(any(
            statement.lstrip().upper().startswith(("DROP VIEW", "CREATE VIEW"))
            for statement in statements
        ))

    def test_opener_work_migration_marks_terminal_roots_complete(self):
        self.q.add_pending_many([(self.key, len(WORDS), 1, "crane", 42)])
        self.q.mark_done(self.key)
        self.q._conn.execute("DELETE FROM branch_opener_work")
        self.q._conn.execute("DELETE FROM opener_work")
        self.q.close()

        migrated = ERDQueue(self.queue_path)
        try:
            rows = migrated.opener_work_rows()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["state"], "complete")
        finally:
            migrated.close()

        reopened = ERDQueue(self.queue_path)
        try:
            self.assertEqual(reopened.opener_work_rows()[0]["state"], "complete")
        finally:
            reopened.close()

    def test_get_branch_returns_row(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)
        row = self.q.get_branch(self.key)
        self.assertIsNotNone(row)
        self.assertEqual(row["n_words"], len(WORDS))
        self.assertEqual(row["budget"], 5)

    def test_create_branch_accepts_consistent_spine_budget(self):
        # SALET ABORT DOGMA = guess_depth 3; budget 3; 3 + 3 == root_budget 6.
        spine = 'SALET -g-g- ABORT y---- DOGMA y---y'
        self.assertTrue(self.q.create_branch(
            self.key, len(WORDS), N_CANDIDATES,
            budget=3, spine=spine, root_budget=6))

    def test_create_branch_rejects_spine_budget_mismatch(self):
        # The duplicated-guess spine: guess_depth 4 with budget 3 violates
        # budget + guess_depth == root_budget.  Must raise, not persist.
        bad = 'SALET -g-g- ABORT y---- ABORT y---- DOGMA y---y'
        with self.assertRaises(ValueError):
            self.q.create_branch(
                self.key, len(WORDS), N_CANDIDATES,
                budget=3, spine=bad, root_budget=6)
        self.assertIsNone(self.q.get_branch(self.key))

    def test_get_branch_returns_none_after_delete(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        self.q.delete_branch(self.key)
        self.assertIsNone(self.q.get_branch(self.key))

    def test_get_active_branch_agrees_with_get_branch(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        self.assertEqual(
            self.q.get_active_branch(self.key)["n_words"],
            self.q.get_branch(self.key)["n_words"])

    def test_get_active_branch_returns_none_when_absent(self):
        self.assertIsNone(self.q.get_active_branch(self.key))

    def test_update_branch_best_sets_value(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        self.q.update_branch_best(self.key, "crane", 2.0, max_depth=3)
        guess, erd, _ceiling = self.q.read_branch_best(self.key)
        self.assertEqual(guess, "crane")
        self.assertAlmostEqual(erd, 2.0)

    def test_update_branch_best_is_monotone(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        self.q.update_branch_best(self.key, "crane", 2.0)
        self.q.update_branch_best(self.key, "slate", 3.0)  # worse — must be rejected
        guess, erd, _ceiling = self.q.read_branch_best(self.key)
        self.assertEqual(guess, "crane")
        self.assertAlmostEqual(erd, 2.0)

    def test_update_branch_best_at_a_stale_budget_cannot_lower_a_recreated_branch(self):
        # A branch finalizes, is deleted, and is re-created at a smaller budget
        # -- the same answer set reached by a longer spine.  A worker whose
        # claim on the old incarnation was reclaimed is still evaluating, and
        # folds in a cost computed at the larger budget.  It is below anything
        # the smaller budget can achieve, so the monotone test alone accepts
        # it and the branch finalizes under its own optimum.
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)
        self.q.delete_branch(self.key)
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=3)
        self.q.update_branch_best(self.key, "crane", 3.0, max_depth=3, budget=3)

        self.q.update_branch_best(self.key, "slate", 1.5, max_depth=5, budget=5)

        guess, erd, _ceiling = self.q.read_branch_best(self.key)
        self.assertEqual(guess, "crane")
        self.assertAlmostEqual(erd, 3.0)

    def test_update_branch_best_at_the_branch_budget_still_lowers(self):
        # The guard rejects a stale budget, never a legitimate improvement.
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=3)
        self.q.update_branch_best(self.key, "crane", 3.0, max_depth=3, budget=3)
        self.q.update_branch_best(self.key, "slate", 2.0, max_depth=3, budget=3)
        guess, erd, _ceiling = self.q.read_branch_best(self.key)
        self.assertEqual(guess, "slate")
        self.assertAlmostEqual(erd, 2.0)

    def test_update_branch_best_admits_a_branch_whose_budget_predates_the_column(self):
        # A NULL stored budget carries no assertion to contradict, so it is
        # admitted -- the same rule the claim transaction applies.
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        self.q.update_branch_best(self.key, "crane", 2.0, max_depth=3, budget=5)
        guess, erd, _ceiling = self.q.read_branch_best(self.key)
        self.assertEqual(guess, "crane")
        self.assertAlmostEqual(erd, 2.0)

    def test_update_branch_best_without_a_budget_asks_for_no_check(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=3)
        self.q.update_branch_best(self.key, "crane", 2.0, max_depth=3)
        guess, erd, _ceiling = self.q.read_branch_best(self.key)
        self.assertEqual(guess, "crane")
        self.assertAlmostEqual(erd, 2.0)

    def test_completing_a_candidate_reissued_to_another_worker_is_refused(self):
        # The stale worker's whole hazard in one case: its claim was reclaimed,
        # the index reissued, and it now finishes.  Completing by key and index
        # alone would mark the new holder's live claim done with no result
        # behind it, and the branch could finalize a candidate nobody evaluated
        # at the budget it now holds.
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        idx = self._claim_one_idx(self.key, worker_id="worker-0")
        self.q.reclaim_claims_of_worker("worker-0")
        reissued = self._claim_one_idx(self.key, worker_id="worker-1")
        self.assertEqual(reissued, idx, "fixture did not reissue the index")

        self.assertFalse(
            self.q.complete_candidate(self.key, idx, claimed_by="worker-0"))

        self.assertEqual(self.q.branch_done_candidates(self.key), 0,
                         "a live claim was marked done by a stale worker")

    def test_completing_a_candidate_this_worker_still_holds_succeeds(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        idx = self._claim_one_idx(self.key, worker_id="worker-0")
        self.assertTrue(
            self.q.complete_candidate(self.key, idx, claimed_by="worker-0"))
        self.assertEqual(self.q.branch_done_candidates(self.key), 1)

    def test_completing_without_an_owner_still_asks_for_no_check(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        idx = self._claim_one_idx(self.key, worker_id="worker-0")
        self.assertTrue(self.q.complete_candidate(self.key, idx))
        self.assertEqual(self.q.branch_done_candidates(self.key), 1)

    def test_claim_is_current_is_false_for_a_branch_never_registered(self):
        # No branch_id means no claim can exist against it, so the answer is
        # no -- and asking must not intern the key, which would register a
        # branch as a side effect of a read.
        self.assertFalse(self.q.claim_is_current(
            b"notakey", 0, claimed_by="worker-0"))

    def test_claim_is_current_is_true_for_the_worker_that_holds_it(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)
        idx = self._claim_one_idx(self.key, worker_id="worker-0")
        self.assertTrue(self.q.claim_is_current(
            self.key, idx, claimed_by="worker-0", budget=5))

    def test_claim_is_current_is_false_once_the_claim_is_reissued(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)
        idx = self._claim_one_idx(self.key, worker_id="worker-0")
        self.q.reclaim_claims_of_worker("worker-0")
        self._claim_one_idx(self.key, worker_id="worker-1")
        self.assertFalse(self.q.claim_is_current(
            self.key, idx, claimed_by="worker-0", budget=5))

    def test_claim_is_current_is_false_at_a_budget_the_branch_no_longer_holds(self):
        # The budget clause has to be what decides this.  delete_branch also
        # deletes the claim rows, so re-creating the branch and asking straight
        # away answers False because the JOIN finds no claim at all -- true
        # with the budget clause deleted as well.  A live claim under the new
        # incarnation is what isolates it.
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)
        self._claim_one_idx(self.key, worker_id="worker-0")
        self.q.delete_branch(self.key)
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=3)
        idx = self._claim_one_idx(self.key, worker_id="worker-0")

        self.assertTrue(
            self.q.claim_is_current(self.key, idx, claimed_by="worker-0",
                                    budget=3),
            "fixture has no live claim; the budget clause decides nothing")
        self.assertFalse(self.q.claim_is_current(
            self.key, idx, claimed_by="worker-0", budget=5))

    def test_claim_is_current_is_false_for_a_branch_that_finalized(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)
        idx = self._claim_one_idx(self.key, worker_id="worker-0")
        self.q.delete_branch(self.key)
        self.assertFalse(self.q.claim_is_current(
            self.key, idx, claimed_by="worker-0", budget=5))

    def test_apply_candidate_result_writes_everything_or_nothing(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)
        idx = self._claim_one_idx(self.key, worker_id="worker-0")

        applied = self.q.apply_candidate_result(
            self.key, idx, claimed_by="worker-0", budget=5,
            nodes_spent=9, infeasible=False, tainted=True,
            best=("crane", 2.5, 3), cut=False)

        self.assertTrue(applied)
        self.assertEqual(self.q.branch_done_candidates(self.key), 1)
        guess, erd, _ceiling = self.q.read_branch_best(self.key)
        self.assertEqual(guess, "crane")
        self.assertAlmostEqual(erd, 2.5)
        row = self.q.get_branch(self.key)
        self.assertEqual(row["nodes_spent"], 9)
        self.assertTrue(row["tainted"])

    def test_apply_candidate_result_writes_nothing_once_the_claim_is_gone(self):
        # The whole point: a refusal must leave no trace of any of the five,
        # not just of the completion.
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)
        idx = self._claim_one_idx(self.key, worker_id="worker-0")
        self.q.reclaim_claims_of_worker("worker-0")
        self._claim_one_idx(self.key, worker_id="worker-1")

        applied = self.q.apply_candidate_result(
            self.key, idx, claimed_by="worker-0", budget=5,
            nodes_spent=9, infeasible=True, tainted=True,
            best=("crane", 0.5, 3), cut=True)

        self.assertFalse(applied)
        self.assertEqual(self.q.branch_done_candidates(self.key), 0,
                         "a live claim was completed by a stale worker")
        self.assertEqual(self.q.read_branch_best(self.key)[0], None,
                         "a stale best was published")
        row = self.q.get_branch(self.key)
        self.assertEqual(row["nodes_spent"], 0, "stale nodes were charged")
        self.assertFalse(row["tainted"], "a stale taint was set")
        self.assertFalse(row["cut_occurred"], "a stale cut was set")

    def test_apply_candidate_result_leaves_no_transaction_open(self):
        # It opens BEGIN IMMEDIATE; a leaked transaction would block every
        # other writer for as long as this worker lives.
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)
        idx = self._claim_one_idx(self.key, worker_id="worker-0")
        self.q.apply_candidate_result(
            self.key, idx, claimed_by="worker-0", budget=5, nodes_spent=1)
        self.assertFalse(self.q._conn.in_transaction)

    def test_read_branch_best_returns_none_none_for_missing_key(self):
        self.assertEqual(self.q.read_branch_best(b"notakey"), (None, None, None))

    def test_read_branch_best_returns_none_none_after_delete(self):
        # delete_branch removes the active_branches row but leaves the
        # branches registry entry (branch_id stays stable for re-promotion),
        # so a post-delete read finds a registered branch_id with no
        # active_branches row -- distinct from a never-registered key.
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        self.q.delete_branch(self.key)
        self.assertEqual(self.q.read_branch_best(self.key), (None, None, None))

    def test_mark_branch_tainted_sets_flag(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=3)
        self.q.mark_branch_tainted(self.key)
        meta = self.q.read_branch_meta(self.key)
        self.assertTrue(meta[3])  # tainted

    def test_mark_branch_tainted_is_monotone(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=3)
        self.q.mark_branch_tainted(self.key)
        self.q.mark_branch_tainted(self.key)  # no-op — can't un-taint
        self.assertTrue(self.q.read_branch_meta(self.key)[3])

    def test_read_branch_meta_full_tuple(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=4)
        self.q.update_branch_best(self.key, "crane", 1.5, max_depth=3)
        meta = self.q.read_branch_meta(self.key)
        self.assertEqual(meta[0], "crane")
        self.assertAlmostEqual(meta[1], 1.5)
        self.assertEqual(meta[2], 3)    # best_max_depth
        self.assertFalse(meta[3])       # not tainted
        self.assertEqual(meta[4], 4)    # budget

    def test_try_finalize_branch_exactly_one_winner(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        self.assertTrue(self.q.try_finalize_branch(self.key))
        self.assertFalse(self.q.try_finalize_branch(self.key))

    def test_read_branch_meta_returns_none_for_missing_key(self):
        self.assertIsNone(self.q.read_branch_meta(b"notakey"))


class TestCandidateClaiming(_TmpQueue):
    def setUp(self):
        super().setUp()
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)

    def test_claim_refuses_a_budget_the_branch_was_not_created_at(self):
        """A finalized branch can be re-created at another budget, so a caller
        holding an older active_branches row can be describing a branch that no
        longer exists.  Ownership and priority both survive that re-creation,
        so the budget the caller intends to evaluate at is what separates them.
        A row predating the column admits any budget."""
        budgeted_key = ScoreCache.encode_subset(WORDS[:3])
        self.q.create_branch(budgeted_key, 3, N_CANDIDATES, budget=4)

        self.assertIsNone(self.q.claim_next_bundle(
            budgeted_key, "worker-0", N_CANDIDATES, _IDENTITY_ORDER,
            _ZERO_LOWER_BOUND, small_count=1, count_cap=1, expected_budget=5))
        self.assertIsNotNone(self.q.claim_next_bundle(
            budgeted_key, "worker-0", N_CANDIDATES, _IDENTITY_ORDER,
            _ZERO_LOWER_BOUND, small_count=1, count_cap=1, expected_budget=4))
        self.assertIsNotNone(self.q.claim_next_bundle(
            self.key, "worker-0", N_CANDIDATES, _IDENTITY_ORDER,
            _ZERO_LOWER_BOUND, small_count=1, count_cap=1, expected_budget=5))

    def test_claim_returns_none_for_finalized_branch(self):
        self.q.try_finalize_branch(self.key)  # transitions status to 'finalized'
        idx = self._claim_one_idx(self.key, "worker-0")
        self.assertIsNone(idx)

    def test_claim_returns_none_for_missing_branch(self):
        # Branch doesn't exist at all (never created).
        key2 = ScoreCache.encode_subset(WORDS[:2])
        idx = self._claim_one_idx(key2, "worker-0")
        self.assertIsNone(idx)

    def test_claim_returns_each_index_exactly_once(self):
        claimed = set()
        for _ in range(N_CANDIDATES):
            idx = self._claim_one_idx(self.key, "worker-0")
            self.assertIsNotNone(idx)
            claimed.add(idx)
        self.assertEqual(len(claimed), N_CANDIDATES)
        # All candidates claimed — next call returns None.
        self.assertIsNone(self._claim_one_idx(self.key, "worker-0"))

    def test_forward_path_does_not_rewind_for_holes_before_exhaustion(self):
        # Claim the first three slots, then free the middle one the way
        # reclaim_stale_claims does: the row is deleted, reopening a gap.
        for _ in range(3):
            self._claim_one_idx(self.key, "worker-0")
        self.q._conn.execute(
            "DELETE FROM candidate_claims WHERE branch_id = ? AND idx = 1",
            (self.q._intern_branch(self.key),))
        # pack_cursor is at 3 (< N_CANDIDATES): the forward path claims the
        # next fresh slot (3), not the hole at idx 1 — holes are picked up
        # only once the cursor exhausts the full best-first order
        # (adaptive_claim_packing.md §5), the O(1)-amortized common path.
        idx = self._claim_one_idx(self.key, "worker-1")
        self.assertEqual(idx, 3)

    def test_holes_pass_refills_reclaimed_hole_after_cursor_exhausted(self):
        claimed = [self._claim_one_idx(self.key, "worker-0")
                  for _ in range(N_CANDIDATES)]
        hole = claimed[5]
        self.q._conn.execute(
            "DELETE FROM candidate_claims WHERE branch_id = ? AND idx = ?",
            (self.q._intern_branch(self.key), hole))
        # pack_cursor == N_CANDIDATES now, so this call falls back to
        # holes_pass and picks the freed slot back up.
        idx = self._claim_one_idx(self.key, "worker-1")
        self.assertEqual(idx, hole)

    def test_complete_candidate_marks_done(self):
        idx = self._claim_one_idx(self.key, "worker-0")
        self.q.complete_candidate(self.key, idx)
        self.assertEqual(self.q.branch_done_candidates(self.key), 1)

    def test_claims_for_branch_returns_rows(self):
        self._claim_one_idx(self.key, "worker-0")
        rows = self.q.claims_for_branch(self.key)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["idx"], 0)

    def test_claims_for_branch_empty_after_delete(self):
        self._claim_one_idx(self.key, "worker-0")
        self.q.delete_branch(self.key)
        self.assertEqual(self.q.claims_for_branch(self.key), [])

    def test_returns_retry_sentinel_when_mark_claims_done_races_the_forward_pack(self):
        # mark_claims_done (the mid-loop publisher) can insert done=1 rows for
        # a fresh branch's whole best-first prefix before the packer ever
        # runs over it (issue #214).  A claim_next_bundle call over that same
        # prefix finds every packed position already taken; the branch
        # remains claimable (the cursor advanced past a real prefix, just not
        # one this call could hand out), so it must report CLAIM_RETRY, not a
        # plain "no work anywhere" None.
        self.q.mark_claims_done(self.key, _IDENTITY_ORDER)
        result = self.q.claim_next_bundle(
            self.key, "worker-0", N_CANDIDATES, _IDENTITY_ORDER,
            _ZERO_LOWER_BOUND, small_count=N_CANDIDATES,
            count_cap=N_CANDIDATES)
        self.assertIs(result, erd_queue.CLAIM_RETRY)

    def test_retry_sentinel_resolves_to_a_bundle_on_the_next_call(self):
        small_count = 5
        self.q.mark_claims_done(self.key, _IDENTITY_ORDER[:small_count])
        first = self.q.claim_next_bundle(
            self.key, "worker-0", N_CANDIDATES, _IDENTITY_ORDER,
            _ZERO_LOWER_BOUND, small_count=small_count,
            count_cap=small_count)
        self.assertIs(first, erd_queue.CLAIM_RETRY)

        second = self.q.claim_next_bundle(
            self.key, "worker-0", N_CANDIDATES, _IDENTITY_ORDER,
            _ZERO_LOWER_BOUND, small_count=small_count,
            count_cap=small_count)
        self.assertIsNotNone(second)
        self.assertIsNot(second, erd_queue.CLAIM_RETRY)
        _bundle_id, indices, _forced = second
        self.assertEqual(indices,
                         _IDENTITY_ORDER[small_count:small_count * 2])


class TestStartupRecovery(_TmpQueue):
    def test_reset_stale_in_progress_restores_pending(self):
        self.q.add_pending_many([(self.key, len(WORDS), 0, "salet", 0)])
        self.q.claim_next("worker-0")   # transitions row to in_progress
        n = self.q.reset_stale_in_progress()
        self.assertEqual(n, 1)
        row = self.q.get_pending_branch(self.key)
        self.assertEqual(row["status"], "pending")

    def test_reset_stale_in_progress_returns_zero_when_nothing_stale(self):
        self.q.add_pending_many([(self.key, len(WORDS), 0, "salet", 0)])
        self.assertEqual(self.q.reset_stale_in_progress(), 0)

    def test_recover_active_branches_frees_in_flight_claims_only(self):
        # A user-queued branch is identified by its pending_branches row.
        self.q.add_pending_many([(self.key, len(WORDS), 0, None, None)])
        opener_work_id = self.q.opener_work_rows()[0]["opener_work_id"]
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        self._claim_one_idx(
            self.key, "worker-0", opener_work_id, 0)
        n_b, n_c = self.q.recover_active_branches()
        self.assertEqual(n_b, 1)
        self.assertEqual(n_c, 1)
        # The branch row survives so the re-promoting worker adopts it.
        self.assertIsNotNone(self.q.get_branch(self.key))
        # The in-flight (done=0) claim is freed.
        self.assertEqual(self.q.claims_for_branch(self.key), [])

    def test_recover_active_branches_reopens_dead_finalize(self):
        # A finalizer killed between try_finalize_branch and delete_branch
        # leaves the row 'finalized' with no live owner; recovery reopens it.
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        self.assertTrue(self.q.try_finalize_branch(self.key))
        self.q.recover_active_branches()
        row = self.q.get_branch(self.key)
        self.assertEqual(row["status"], "open")
        self.assertIsNone(row["finalized_at"])
        self.assertTrue(self.q.try_finalize_branch(self.key))

    def test_reclaim_stale_finalize(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        self.assertTrue(self.q.try_finalize_branch(self.key))
        # A fresh finalize belongs to a live rival: not reclaimable.
        self.assertFalse(self.q.reclaim_stale_finalize(self.key, 60))
        # Past the takeover window it is reclaimable, exactly once.
        self.q._conn.execute(
            "UPDATE active_branches SET finalized_at = finalized_at - 120 "
            "WHERE branch_id = ?", (self.q._intern_branch(self.key),))
        self.assertTrue(self.q.reclaim_stale_finalize(self.key, 60))
        self.assertEqual(self.q.get_branch(self.key)["status"], "open")
        self.assertFalse(self.q.reclaim_stale_finalize(self.key, 60))

    def test_recover_active_branches_preserves_completed_claims(self):
        # User-queued branch: has a pending_branches row.
        d0_key = self.key
        self.q.add_pending_many([(d0_key, len(WORDS), 0, None, None)])
        opener_work_id = self.q.opener_work_rows()[0]["opener_work_id"]
        self.q.create_branch(d0_key, len(WORDS), N_CANDIDATES)
        idx_done = self._claim_one_idx(
            d0_key, "worker-0", opener_work_id, 0)
        self.q.complete_candidate(d0_key, idx_done)

        # Cooperative branch: no pending_branches row.
        coop_words = WORDS[:3]
        coop_key = ScoreCache.encode_subset(coop_words)
        self.q.create_branch(coop_key, len(coop_words), N_CANDIDATES)
        # Simulate two claims: idx 0 completed, idx 1 stale in-flight.
        idx0 = self._claim_one_idx(coop_key, "worker-0")
        self.q.complete_candidate(coop_key, idx0)
        idx1 = self._claim_one_idx(coop_key, "worker-0")
        self.assertIsNotNone(idx1)

        n_b, n_c = self.q.recover_active_branches()
        self.assertEqual(n_b, 2)
        self.assertEqual(n_c, 1)

        # Both branch rows survive, and each keeps its done=1 claims.
        for key, done_idx in ((d0_key, idx_done), (coop_key, idx0)):
            self.assertIsNotNone(self.q.get_branch(key))
            claims = self.q.claims_for_branch(key)
            done_claims = [c for c in claims if c["done"] == 1]
            self.assertEqual([c["idx"] for c in done_claims], [done_idx])
            # Stale in-flight claims (done=0) are freed so those candidates
            # become re-claimable gaps for the next worker.
            self.assertEqual([c for c in claims if c["done"] == 0], [])

        # The freed gap keeps its place in the best-first order: pack_cursor
        # is past it (2), but a recorded hole outranks every position the
        # cursor has not reached, so the next claim takes the gap rather than
        # the next fresh slot.
        next_idx = self._claim_one_idx(coop_key, "worker-1")
        self.assertEqual(next_idx, idx1)


class TestCancelAndInspection(_TmpQueue):
    def test_cancel_active_branch_removes_branch_and_claims(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        self._claim_one_idx(self.key, "worker-0")
        self.q.add_pending_many([(self.key, len(WORDS), 0, "crane", 0)])
        self.q.cancel_active_branch(self.key, remove_from_queue=False)
        self.assertIsNone(self.q.get_branch(self.key))
        self.assertEqual(self.q.claims_for_branch(self.key), [])
        self.assertIsNotNone(self.q.get_pending_branch(self.key))  # pending survives

    def test_cancel_active_branch_with_remove_from_queue(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        self.q.add_pending_many([(self.key, len(WORDS), 0, "crane", 0)])
        self.q.cancel_active_branch(self.key, remove_from_queue=True)
        self.assertIsNone(self.q.get_pending_branch(self.key))

    def test_status_by_branch_keys_returns_only_requested_keys(self):
        k2 = ScoreCache.encode_subset(WORDS[:3])
        self.q.add_pending_many([(self.key, len(WORDS), 0, "crane", 0)])
        self.q.add_pending_many([(k2, 3, 0, "crane", 0)])
        result = self.q.status_by_branch_keys([self.key])
        self.assertIn(self.key, result)
        self.assertNotIn(k2, result)

    def test_status_by_branch_keys_empty_input_returns_empty(self):
        self.assertEqual(self.q.status_by_branch_keys([]), {})

    def test_active_branches_by_keys_returns_only_requested_keys(self):
        k2 = ScoreCache.encode_subset(WORDS[:3])
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        self.q.create_branch(k2, 3, N_CANDIDATES)
        result = self.q.active_branches_by_keys([self.key])
        self.assertIn(self.key, result)
        self.assertNotIn(k2, result)

    def test_active_branches_by_keys_empty_input_returns_empty(self):
        self.assertEqual(self.q.active_branches_by_keys([]), {})

    def test_heartbeats_with_branch_joins_worker_and_branch(self):
        now = int(time.time())
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, 5)
        self.q.heartbeat("worker-0", pid=1, current_branch_key=self.key,
                         n_words=len(WORDS), started_at=now, claims_done=0)
        rows = self.q.heartbeats_with_branch()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["worker_id"], "worker-0")

    def test_heartbeats_with_branch_names_the_branch_the_worker_left(self):
        now = int(time.time())
        left_key = ScoreCache.encode_subset(WORDS[:4])
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, 5)
        self.q.heartbeat("worker-0", pid=1, current_branch_key=self.key,
                         n_words=len(WORDS), started_at=now, claims_done=0,
                         previous_branch_key=left_key,
                         previous_branch_started_at=now - 300,
                         previous_branch_left_at=now - 5)
        [row] = self.q.heartbeats_with_branch()
        self.assertEqual(bytes(row["previous_branch_key"]), left_key)
        self.assertEqual(row["previous_branch_started_at"], now - 300)
        self.assertEqual(row["previous_branch_left_at"], now - 5)

    def test_a_heartbeat_before_any_departure_names_no_previous_branch(self):
        now = int(time.time())
        self.q.heartbeat("worker-0", pid=1, current_branch_key=self.key,
                         n_words=len(WORDS), started_at=now, claims_done=0)
        [row] = self.q.heartbeats_with_branch()
        self.assertIsNone(row["previous_branch_key"])
        self.assertIsNone(row["previous_branch_left_at"])

    def test_migration_adds_the_previous_branch_columns_to_an_older_queue(self):
        self.q.close()
        conn = sqlite3.connect(self.queue_path)
        try:
            # The table as it stood before the columns, rebuilt by copying,
            # since this SQLite cannot drop a column.
            kept = [row[1] for row in conn.execute(
                "PRAGMA table_info(worker_heartbeat)")
                if not row[1].startswith("previous_branch_")]
            conn.executescript(f"""
                ALTER TABLE worker_heartbeat RENAME TO worker_heartbeat_current;
                CREATE TABLE worker_heartbeat AS
                    SELECT {", ".join(kept)} FROM worker_heartbeat_current;
                DROP TABLE worker_heartbeat_current;
            """)
            conn.commit()
        finally:
            conn.close()
        self.q = ERDQueue(self.queue_path)
        columns = {row["name"] for row in self.q._conn.execute(
            "PRAGMA table_info(worker_heartbeat)")}
        self.assertLessEqual({"previous_branch_id", "previous_branch_started_at",
                              "previous_branch_left_at"}, columns)

    def test_worker_counts_by_branch_counts_live_workers(self):
        now = int(time.time())
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, 5)
        self.q.heartbeat("worker-0", pid=1, current_branch_key=self.key,
                         n_words=len(WORDS), started_at=now, claims_done=0)
        counts = self.q.worker_counts_by_branch(timeout_seconds=60)
        self.assertEqual(counts.get(self.key), 1)

    def test_worker_counts_by_branch_excludes_stale_heartbeats(self):
        now = int(time.time())
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, 5)
        self.q.heartbeat("worker-0", pid=1, current_branch_key=self.key,
                         n_words=len(WORDS), started_at=now, claims_done=0)
        self.q._conn.execute(
            "UPDATE worker_heartbeat SET updated_at = 0 WHERE worker_id = 'worker-0'")
        counts = self.q.worker_counts_by_branch(timeout_seconds=30)
        self.assertEqual(counts.get(self.key, 0), 0)

    def test_branches_in_progress_returns_open_branches(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        self.assertEqual(len(self.q.branches_in_progress()), 1)

    def test_branches_in_progress_excludes_finalized_branches(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES)
        self.q.try_finalize_branch(self.key)
        self.assertEqual(len(self.q.branches_in_progress()), 0)

    def test_total_branches(self):
        self.q.add_pending_many([(self.key, len(WORDS), 0, "crane", 0)])
        self.assertEqual(self.q.total_branches(), 1)


class TestMetaKV(_TmpQueue):
    def test_set_and_get_meta_round_trip(self):
        self.q.set_meta("run_id", "abc123")
        self.assertEqual(self.q.get_meta("run_id"), "abc123")

    def test_get_meta_returns_none_for_missing_key(self):
        self.assertIsNone(self.q.get_meta("nonexistent"))

    def test_set_meta_overwrites_existing_value(self):
        self.q.set_meta("k", "v1")
        self.q.set_meta("k", "v2")
        self.assertEqual(self.q.get_meta("k"), "v2")


class TestCheckpoint(_TmpQueue):
    def _wal_size(self):
        wal_path = os.path.join(self._tmp.name, "q.sqlite3-wal")
        return os.path.getsize(wal_path) if os.path.exists(wal_path) else 0

    def test_checkpoint_truncates_wal_after_writes(self):
        for i in range(50):
            self.q.add_pending_many(
                [(f"{i:05d}".encode(), 1, 0, None, 0)])
        self.assertGreater(self._wal_size(), 0)
        self.q.checkpoint()
        self.assertEqual(self._wal_size(), 0)

    def test_checkpoint_does_not_raise_on_empty_queue(self):
        self.q.checkpoint()  # no rows written yet — must be a no-op, not an error


class TestClaimNext(_TmpQueue):
    def test_legacy_priority_is_clamped_but_still_claimable(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES,
                             priority=erd_queue.LEGACY_PROMOTED_PRIORITY_MIN,
                             opener='crane')

        owner = self.q.owner_row_for_branch(self.key)
        self.assertEqual(owner['owner_priority'], 0)
        self.assertEqual(
            [bytes(row['branch_key'])
             for row in self.q.direct_branches_in_progress()], [self.key])
        self.assertIsNotNone(self.q.claim_next_bundle(
            self.key, 'worker-0', N_CANDIDATES, _IDENTITY_ORDER,
            _ZERO_LOWER_BOUND, small_count=1, count_cap=1))
        self.q._conn.execute(
            'UPDATE active_branches SET priority = 0 WHERE branch_id = ?',
            (self.q._intern_branch(self.key),))

    def test_invariant_reports_legacy_priority_with_opener_and_membership(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES,
                             priority=erd_queue.LEGACY_PROMOTED_PRIORITY_MIN,
                             opener='crane')

        violations = self.q.check_opener_work_invariants()

        self.assertIn(
            '1 open branch at or above legacy priority 1,000,000: crane '
            'without live membership', violations)
        self.q._conn.execute(
            'UPDATE active_branches SET priority = 0 WHERE branch_id = ?',
            (self.q._intern_branch(self.key),))

    def test_opener_work_invariant_checker_reports_each_violation(self):
        other_key = ScoreCache.encode_subset(WORDS[:4])
        direct_key = ScoreCache.encode_subset(WORDS[:3])
        self.q.add_pending_many([
            (self.key, len(WORDS), 1, "crane", 7),
            (other_key, 4, 2, "slate", 42),
        ])
        openers = {row["opener"]: row for row in self.q.opener_work_rows()}
        claimed = self.q.claim_next(
            "worker-0", openers["crane"]["opener_work_id"])
        self.q.create_branch(
            self.key, len(WORDS), N_CANDIDATES,
            priority=claimed["priority"], opener_work_id=claimed["opener_work_id"])
        self.q.create_branch(
            direct_key, 3, N_CANDIDATES, priority=OPENER_PRIORITY_MIN - 1)
        self.q._conn.execute(
            "DELETE FROM branch_opener_work WHERE opener_work_id = ?",
            (openers["crane"]["opener_work_id"],))
        self.q._conn.execute(
            "DELETE FROM pending_branches WHERE branch_id = ?",
            (self.q._intern_branch(other_key),))
        self.q._conn.execute(
            "UPDATE opener_work SET requested_priority = -1 "
            "WHERE opener_work_id = ?",
            (openers["crane"]["opener_work_id"],))
        self.q._conn.execute(
            "UPDATE opener_work SET state = 'complete' "
            "WHERE opener_work_id = ?",
            (openers["slate"]["opener_work_id"],))
        self.q._conn.execute(
            "UPDATE branch_opener_work SET parent_branch_id = ? "
            "WHERE opener_work_id = ?",
            (self.q._intern_branch(direct_key),
             openers["slate"]["opener_work_id"])
        )

        violations = self.q.check_opener_work_invariants()
        joined = "\n".join(violations)
        self.assertIn("has neither pending/in-progress work", joined)
        self.assertIn("complete opener_work_id", joined)
        self.assertIn("unfinished opener_work_id", joined)
        self.assertIn("opener-owned open branch_id", joined)
        self.assertIn(
            f"requested priority -1 outside "
            f"{OPENER_PRIORITY_MIN}..{OPENER_PRIORITY_MAX}", joined)
        # Below the range rather than above it: OPENER_PRIORITY_MAX + 1 is
        # exactly LEGACY_PROMOTED_PRIORITY_MIN, which the legacy-band check
        # claims first.
        self.assertIn(
            f"effective priority {OPENER_PRIORITY_MIN - 1} outside "
            f"{OPENER_PRIORITY_MIN}..{OPENER_PRIORITY_MAX}", joined)
        self.assertIn("that the same request does not own", joined)
        self.assertNotIn(
            self.key,
            [bytes(row["branch_key"])
             for row in self.q.direct_branches_in_progress()])
        self.assertIsNone(self.q.claim_next_bundle(
            self.key, "worker-1", N_CANDIDATES, _IDENTITY_ORDER,
            _ZERO_LOWER_BOUND, small_count=1, count_cap=1))
        self.q.clear()

    def test_reconcile_orphaned_branch_ownership_demotes_stranded_branch(self):
        # Mirrors claim_next_bundle's one-level ERD pruning retracting the
        # in-flight candidate whose promoted sub-branch stays open (issue
        # #215): the branch's only membership row is gone but the branch
        # itself is untouched and still status='open'.
        self.q.add_pending_many([(self.key, len(WORDS), 9, "crane", 7)])
        crane = self.q.claim_next("worker-0")
        self.q.create_branch(
            self.key, len(WORDS), N_CANDIDATES, budget=5,
            priority=crane["priority"], opener=crane["opener"],
            opener_pattern=crane["opener_pattern"],
            opener_work_id=crane["opener_work_id"])
        branch_id = self.q._intern_branch(self.key)
        # This is the branch's only membership, so retracting it must also
        # retire the request itself -- exactly what _complete_finished_
        # opener_work does once nothing live references it -- to keep the
        # rest of the database internally consistent while isolating the
        # one violation under test.
        self.q._conn.execute(
            "DELETE FROM branch_opener_work WHERE branch_id = ?", (branch_id,))
        self.q._conn.execute(
            "UPDATE opener_work SET state = 'complete' "
            "WHERE opener_work_id = ?", (crane["opener_work_id"],))

        violations = self.q.check_opener_work_invariants()
        self.assertEqual(violations,
                         [f"opener-owned open branch_id {branch_id} has no "
                          "live membership"])
        self.assertEqual(self.q.direct_branches_in_progress(), [])

        demoted = self.q.reconcile_orphaned_branch_ownership()

        self.assertEqual(demoted, [branch_id])
        self.assertEqual(
            self.q.get_active_branch(self.key)["requires_opener_membership"], 0)
        self.assertEqual(self.q.check_opener_work_invariants(), [])
        self.assertEqual(
            [bytes(row["branch_key"])
             for row in self.q.direct_branches_in_progress()],
            [self.key])
        # Visible is not the same as claimable: claim_next_bundle's
        # direct-claim guard also requires no unresolved membership row, so
        # demotion must restore both, not just flip the flag.
        self.assertIsNotNone(self.q.claim_next_bundle(
            self.key, "worker-1", N_CANDIDATES, _IDENTITY_ORDER,
            _ZERO_LOWER_BOUND, small_count=1, count_cap=1))

    def test_reconcile_orphaned_branch_ownership_is_noop_when_healthy(self):
        self.q.add_pending_many([(self.key, len(WORDS), 9, "crane", 7)])
        crane = self.q.claim_next("worker-0")
        self.q.create_branch(
            self.key, len(WORDS), N_CANDIDATES, budget=5,
            priority=crane["priority"], opener=crane["opener"],
            opener_pattern=crane["opener_pattern"],
            opener_work_id=crane["opener_work_id"])

        self.assertEqual(self.q.reconcile_orphaned_branch_ownership(), [])
        self.assertEqual(
            self.q.get_active_branch(self.key)["requires_opener_membership"], 1)

    def test_resolve_branch_memberships_self_heals_orphaned_sibling(self):
        # Two branches promoted under the same opener-work request: the root
        # (self.key) finalizes normally while its sibling (other_key) was
        # already orphaned by a one-level ERD-prune race and never touched
        # again.  Finalizing the root must not silently strand the sibling
        # forever -- resolving any membership sweeps for this routine
        # pruning residue and demotes it so it stays claimable.
        other_key = ScoreCache.encode_subset(WORDS[:4])
        self.q.add_pending_many([
            (self.key, len(WORDS), 9, "crane", 7),
            (other_key, 4, 9, "crane", 8),
        ])
        opener_work_id = self.q.opener_work_rows()[0]["opener_work_id"]
        root = self.q.claim_next("worker-0", opener_work_id)
        self.q.create_branch(
            self.key, len(WORDS), N_CANDIDATES, budget=5,
            priority=root["priority"], opener=root["opener"],
            opener_pattern=root["opener_pattern"],
            opener_work_id=root["opener_work_id"])
        sibling = self.q.claim_next("worker-0", opener_work_id)
        self.q.create_branch(
            other_key, 4, N_CANDIDATES, budget=5,
            priority=sibling["priority"], opener=sibling["opener"],
            opener_pattern=sibling["opener_pattern"],
            opener_work_id=sibling["opener_work_id"])
        other_branch_id = self.q._intern_branch(other_key)
        self.q._conn.execute(
            "DELETE FROM branch_opener_work WHERE branch_id = ?",
            (other_branch_id,))

        self.q.mark_done(self.key)
        self.q.delete_branch(self.key)

        self.assertEqual(
            self.q.get_active_branch(other_key)["requires_opener_membership"], 0)
        self.assertEqual(self.q.check_opener_work_invariants(), [])
        self.assertEqual(
            [bytes(row["branch_key"])
             for row in self.q.direct_branches_in_progress()],
            [other_key])
        self.assertIsNotNone(self.q.claim_next_bundle(
            other_key, "worker-1", N_CANDIDATES, _IDENTITY_ORDER,
            _ZERO_LOWER_BOUND, small_count=1, count_cap=1))

    def test_claim_next_returns_none_when_queue_empty(self):
        self.assertIsNone(self.q.claim_next("worker-0"))

    def test_claim_next_returns_branch_info(self):
        self.q.add_pending_many([(self.key, len(WORDS), 0, "crane", 0)])
        claimed = self.q.claim_next("worker-0")
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed["branch_key"], self.key)
        self.assertEqual(claimed["n_words"], len(WORDS))

    def test_claim_next_then_mark_done(self):
        self.q.add_pending_many([(self.key, len(WORDS), 0, "crane", 0)])
        self.q.claim_next("worker-0")
        self.q.mark_done(self.key)
        row = self.q.get_pending_branch(self.key)
        self.assertEqual(row["status"], "done")

    def test_claim_next_second_call_returns_none_after_only_one_pending(self):
        self.q.add_pending_many([(self.key, len(WORDS), 0, "crane", 0)])
        self.q.claim_next("worker-0")       # claims the only pending branch
        self.assertIsNone(self.q.claim_next("worker-1"))  # nothing left

    def test_equal_priority_opener_work_keeps_started_opener_admitted(self):
        later_key = ScoreCache.encode_subset(WORDS[:3])
        earlier_second_key = ScoreCache.encode_subset(WORDS[1:])
        self.q.add_pending_many([
            (self.key, len(WORDS), 5, "crane", 0),
            (earlier_second_key, 4, 5, "crane", 1),
        ])
        self.q.add_pending_many([(later_key, 3, 5, "slate", 0)])

        first = self.q.claim_next("worker-0")
        self.assertEqual(first["opener"], "crane")
        second = self.q.claim_next("worker-1")
        self.assertEqual(second["opener"], "crane")

    def test_opener_priority_updates_active_and_pending_membership(self):
        self.assertFalse(self.q.has_opener_work())
        self.q.add_pending_many([(self.key, len(WORDS), 1, "crane", 0)])
        self.assertTrue(self.q.has_opener_work())
        claimed = self.q.claim_next("worker-0")
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES,
                             priority=claimed["priority"],
                             opener_work_id=claimed["opener_work_id"])
        self.assertTrue(self.q.set_opener_work_priority(
            claimed["opener_work_id"], 9))
        self.assertEqual(self.q.get_branch(self.key)["priority"], 9)
        self.assertEqual(self.q.opener_work_candidates()[0]["requested_priority"], 9)
        rows = self.q.opener_work_rows()
        self.assertEqual(rows[0]["root_count"], 1)
        self.assertEqual(rows[0]["branch_count"], 1)
        self.assertIsNotNone(self.q.claim_next_bundle(
            self.key, "worker-1", N_CANDIDATES, _IDENTITY_ORDER,
            _ZERO_LOWER_BOUND, small_count=1, count_cap=1,
            expected_opener_work_id=claimed["opener_work_id"]))

    def test_opener_work_candidates_continue_after_a_bounded_scan(self):
        other_key = ScoreCache.encode_subset(WORDS[:4])
        self.q.add_pending_many([
            (self.key, len(WORDS), 9, "crane", 0),
            (other_key, len(WORDS) - 1, 4, "slate", 1),
        ])

        first = self.q.opener_work_candidates(limit=1)
        second = self.q.opener_work_candidates(limit=1, after=first[0])

        self.assertEqual([row["opener"] for row in first + second],
                         ["crane", "slate"])

    def test_opener_work_ids_for_branches_includes_every_shared_owner(self):
        self.q.add_pending_many([
            (self.key, len(WORDS), 1, "crane", 7),
            (self.key, len(WORDS), 9, "slate", 42),
        ])
        owners = {row["opener"]: row["opener_work_id"]
                  for row in self.q.opener_work_rows()}
        claimed = self.q.claim_next("worker-0", owners["slate"])
        self.q.create_branch(
            self.key, len(WORDS), N_CANDIDATES, budget=5,
            priority=claimed["priority"], opener=claimed["opener"],
            opener_pattern=claimed["opener_pattern"],
            opener_work_id=claimed["opener_work_id"])

        self.assertEqual(
            self.q.opener_work_ids_for_branches([self.key]),
            {owners["crane"], owners["slate"]})

    def test_opener_priority_rejects_invalid_and_completed_requests(self):
        self.q.add_pending_many([(self.key, len(WORDS), 1, "crane", 0)])
        opener_work_id = self.q.opener_work_rows()[0]["opener_work_id"]
        for priority in (-1, OPENER_PRIORITY_MAX + 1):
            with self.assertRaisesRegex(
                    ValueError,
                    f"between {OPENER_PRIORITY_MIN} and {OPENER_PRIORITY_MAX}"):
                self.q.set_opener_work_priority(opener_work_id, priority)
        self.assertEqual(
            self.q.opener_work_rows()[0]["requested_priority"], 1)

        self.q.claim_next("worker-0", opener_work_id)
        self.q.mark_done(self.key)
        self.assertFalse(self.q.set_opener_work_priority(opener_work_id, 2))
        self.assertEqual(
            self.q.opener_work_rows()[0]["requested_priority"], 1)

    def test_add_pending_many_rejects_priority_outside_range(self):
        other_key = ScoreCache.encode_subset(WORDS[:4])
        for priority in (-1, OPENER_PRIORITY_MAX + 1):
            with self.assertRaisesRegex(
                    ValueError,
                    f"between {OPENER_PRIORITY_MIN} and {OPENER_PRIORITY_MAX}"):
                self.q.add_pending_many([
                    (self.key, len(WORDS), 1, "crane", 0),
                    (other_key, 4, priority, "slate", 0),
                ])
        # The whole batch is rejected before any write, so neither the
        # out-of-range row nor the valid row it travelled with is queued.
        self.assertEqual(self.q.opener_work_rows(), [])
        self.assertFalse(self.q.has_pending_row(self.key))
        self.assertFalse(self.q.has_pending_row(other_key))
        self.assertEqual(self.q.check_opener_work_invariants(), [])

    def test_owner_row_for_branch_has_canonical_direct_and_opener_columns(self):
        direct_key = ScoreCache.encode_subset(WORDS[:3])
        self.q.create_branch(direct_key, 3, N_CANDIDATES, priority=3)
        direct_row = self.q.owner_row_for_branch(direct_key)
        direct_list_row = self.q.direct_branches_in_progress()[0]
        self.assertEqual(set(direct_row.keys()), set(direct_list_row.keys()))
        self.assertIsNone(direct_row["opener_work_id"])
        self.assertEqual(direct_row["owner_priority"], 3)

        self.q.add_pending_many([(self.key, len(WORDS), 7, "crane", 42)])
        claimed = self.q.claim_next("worker-0")
        self.q.create_branch(
            self.key, len(WORDS), N_CANDIDATES, priority=claimed["priority"],
            opener_work_id=claimed["opener_work_id"], opener_pattern=42)
        opener_row = self.q.owner_row_for_branch(self.key)
        opener_list_row = self.q.branches_in_progress(
            claimed["opener_work_id"])[0]
        self.assertEqual(set(opener_row.keys()), set(opener_list_row.keys()))
        self.assertEqual(opener_row["opener_work_id"], claimed["opener_work_id"])

    def test_shared_root_claim_uses_selected_owner_pattern(self):
        self.q.add_pending_many([(self.key, len(WORDS), 1, "crane", 7)])
        self.q.add_pending_many([(self.key, len(WORDS), 9, "slate", 42)])
        slate = next(row for row in self.q.opener_work_rows()
                     if row["opener"] == "slate")
        claimed = self.q.claim_next("worker-0", slate["opener_work_id"])
        self.assertEqual(claimed["opener"], "slate")
        self.assertEqual(claimed["opener_pattern"], 42)

    def test_active_shared_root_uses_selected_owner_metadata(self):
        self.q.add_pending_many([(self.key, len(WORDS), 1, "crane", 7)])
        self.q.add_pending_many([(self.key, len(WORDS), 9, "slate", 42)])
        rows = {row["opener"]: row for row in self.q.opener_work_rows()}
        crane = self.q.claim_next("worker-0", rows["crane"]["opener_work_id"])
        self.q.create_branch(
            self.key, len(WORDS), N_CANDIDATES, priority=crane["priority"],
            opener=crane["opener"],
            opener_pattern=crane["opener_pattern"],
            opener_work_id=crane["opener_work_id"])

        active = self.q.branches_in_progress(rows["slate"]["opener_work_id"])[0]
        self.assertEqual(active["owner_opener"], "slate")
        self.assertEqual(active["owner_opener_pattern"], 42)
        self.assertEqual(active["owner_priority"], 9)

    def test_completed_owner_stays_resolved_when_branch_is_reactivated(self):
        self.q.add_pending_many([(self.key, len(WORDS), 9, "crane", 7)])
        crane = self.q.claim_next("worker-0")
        self.q.create_branch(
            self.key, len(WORDS), N_CANDIDATES, budget=5,
            priority=crane["priority"], opener=crane["opener"],
            opener_pattern=crane["opener_pattern"],
            opener_work_id=crane["opener_work_id"])
        self.q.mark_done(self.key)
        self.q.delete_branch(self.key)

        self.q.add_pending_many([(self.key, len(WORDS), 1, "slate", 42)])
        slate = next(row for row in self.q.opener_work_rows()
                     if row["opener"] == "slate")
        self.q.create_branch(
            self.key, len(WORDS), N_CANDIDATES, budget=4,
            priority=1, opener="slate", opener_pattern=42,
            opener_work_id=slate["opener_work_id"])

        candidates = self.q.opener_work_candidates()
        self.assertEqual([row["opener"] for row in candidates], ["slate"])
        provenance = self.q._conn.execute("""
            SELECT opener.opener, membership.resolved_at
            FROM branch_opener_work AS membership
            JOIN opener_work AS opener USING (opener_work_id)
            WHERE membership.branch_id = ?
            ORDER BY opener.opener_work_id
        """, (self.q._intern_branch(self.key),)).fetchall()
        self.assertEqual(provenance[0]["opener"], "crane")
        self.assertIsNotNone(provenance[0]["resolved_at"])
        self.assertEqual(provenance[1]["opener"], "slate")
        self.assertIsNone(provenance[1]["resolved_at"])

    def test_cut_branch_keeps_live_membership_for_pending_exact_work(self):
        self.q.add_pending_many([(self.key, len(WORDS), 9, "crane", 7)])
        crane = self.q.claim_next("worker-0")
        self.q.create_branch(
            self.key, len(WORDS), N_CANDIDATES, budget=5,
            priority=crane["priority"], opener=crane["opener"],
            opener_pattern=crane["opener_pattern"],
            opener_work_id=crane["opener_work_id"])
        self.q.requeue_pending(self.key)
        self.q.delete_branch(self.key)

        candidates = self.q.opener_work_candidates()
        self.assertEqual([row["opener"] for row in candidates], ["crane"])
        membership = self.q._conn.execute("""
            SELECT resolved_at FROM branch_opener_work
            WHERE branch_id = ? AND opener_work_id = ?
        """, (self.q._intern_branch(self.key),
              crane["opener_work_id"])).fetchone()
        self.assertIsNone(membership["resolved_at"])

    def test_clear_removes_opener_work_before_readding_shared_root(self):
        self.q.add_pending_many([(self.key, len(WORDS), 999, "audio", 0)])
        self.q.clear()
        self.q.add_pending_many([(self.key, len(WORDS), 1, "scope", 0)])
        claimed = self.q.claim_next("worker-0")
        self.assertEqual(claimed["opener"], "scope")
        self.assertEqual(claimed["priority"], 1)

    def test_remove_pending_removes_opener_work_membership(self):
        self.q.add_pending_many([(self.key, len(WORDS), 9, "crane", 0)])
        branch_id = self.q._intern_branch(self.key)

        self.assertTrue(self.q.remove_pending(self.key))
        self.assertEqual(self.q._conn.execute(
            "SELECT COUNT(*) FROM branch_opener_work WHERE branch_id = ?",
            (branch_id,)).fetchone()[0], 0)

        self.q.add_pending_many([(self.key, len(WORDS), 1, "slate", 42)])
        claimed = self.q.claim_next("worker-0")
        self.assertEqual(claimed["opener"], "slate")
        self.assertEqual(claimed["priority"], 1)

    def test_forced_active_removal_removes_opener_work_membership(self):
        self.q.add_pending_many([(self.key, len(WORDS), 9, "crane", 0)])
        claimed = self.q.claim_next("worker-0")
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES,
                             priority=claimed["priority"],
                             opener_work_id=claimed["opener_work_id"])
        branch_id = self.q._intern_branch(self.key)

        self.q.cancel_active_branch(self.key, remove_from_queue=True)
        self.assertEqual(self.q._conn.execute(
            "SELECT COUNT(*) FROM branch_opener_work WHERE branch_id = ?",
            (branch_id,)).fetchone()[0], 0)

        self.q.add_pending_many([(self.key, len(WORDS), 1, "slate", 42)])
        claimed = self.q.claim_next("worker-1")
        self.assertEqual(claimed["opener"], "slate")
        self.assertEqual(claimed["priority"], 1)

    def test_opener_membership_rows_reports_multiple_owners_with_effective_priority(self):
        # Two requests own the same root: one row per (opener_work_id,
        # branch_id) membership, each keeping its own requested priority
        # while the branch's effective priority is the MAX across both.
        self.q.add_pending_many([(self.key, len(WORDS), 1, "crane", 7)])
        self.q.add_pending_many([(self.key, len(WORDS), 9, "slate", 42)])

        rows = self.q.opener_membership_rows()
        self.assertEqual(len(rows), 2)
        by_word = {row["opener"]: row for row in rows}
        self.assertEqual(set(by_word), {"crane", "slate"})
        self.assertEqual(by_word["crane"]["requested_priority"], 1)
        self.assertEqual(by_word["slate"]["requested_priority"], 9)
        # Both rows report the same branch at its effective (MAX) priority,
        # not each owner's own requested priority — a shared branch is never
        # presented as though only its own requester set its priority.
        self.assertEqual(by_word["crane"]["branch_priority"], 9)
        self.assertEqual(by_word["slate"]["branch_priority"], 9)
        self.assertEqual(bytes(by_word["crane"]["branch_key"]), self.key)
        self.assertEqual(by_word["crane"]["pending_status"], "pending")
        self.assertIsNone(by_word["crane"]["active_status"])

        filtered = self.q.opener_membership_rows(opener="slate")
        self.assertEqual([row["opener"] for row in filtered], ["slate"])

    def test_opener_membership_rows_worker_count_ignores_stale_heartbeat(self):
        # A heartbeat row survives a crashed worker (only unregister_worker/
        # clear remove it), so worker_count must be fenced by liveness like
        # worker_counts_by_branch() and report_queue_rows()'s workers CTE —
        # otherwise a dead worker's residual row would report this branch as
        # active forever, disagreeing with the queue report's own count.
        self.q.add_pending_many([(self.key, len(WORDS), 1, "slate", 0)])
        branch_id = self.q._intern_branch(self.key)
        stale_at = int(time.time()) - 10 * 30  # far past WORKER_LIVENESS_SECONDS
        self.q._conn.execute("""
            INSERT INTO worker_heartbeat
                (worker_id, pid, current_branch_id, updated_at)
            VALUES ('dead-worker', 1, ?, ?)
        """, (branch_id, stale_at))

        self.assertEqual(self.q.opener_membership_rows()[0]["worker_count"], 0)
        self.q._conn.execute(
            "DELETE FROM worker_heartbeat WHERE worker_id = 'dead-worker'")

    def test_opener_membership_rows_excludes_resolved_by_default(self):
        # A pending root discovered to already be cache-reusable is marked
        # done without ever being promoted to an active branch (the
        # claim_one() cache-reuse path) — mark_done resolves its membership
        # immediately since there is no active row to defer resolution to.
        self.q.add_pending_many([(self.key, len(WORDS), 9, "crane", 7)])
        self.q.mark_done(self.key)

        self.assertEqual(self.q.opener_membership_rows(), [])
        resolved_rows = self.q.opener_membership_rows(include_resolved=True)
        self.assertEqual(len(resolved_rows), 1)
        self.assertIsNotNone(resolved_rows[0]["resolved_at"])

    def test_heartbeat_rejects_unknown_scheduling_role(self):
        with self.assertRaisesRegex(ValueError, "unknown scheduling_role"):
            self.q.heartbeat(
                "worker-0", 1, None, None, 0, 0, scheduling_role="bogus")

    def test_heartbeats_with_branch_prefers_workers_own_selected_owner(self):
        # A branch shared by two requests (both own the same root): the
        # worker recorded against the *other* owner must not display this
        # branch's own opener label — heartbeats_with_branch must key off the
        # worker's own opener_work_id, not an arbitrary branch-level column.
        self.q.add_pending_many([(self.key, len(WORDS), 1, "crane", 7)])
        self.q.add_pending_many([(self.key, len(WORDS), 9, "slate", 42)])
        rows = {row["opener"]: row for row in self.q.opener_work_rows()}
        claimed = self.q.claim_next("worker-0", rows["crane"]["opener_work_id"])
        self.q.create_branch(
            self.key, len(WORDS), N_CANDIDATES, priority=claimed["priority"],
            opener=claimed["opener"],
            opener_pattern=claimed["opener_pattern"],
            opener_work_id=claimed["opener_work_id"])

        self.q.heartbeat("worker-0", 1, self.key, len(WORDS), 0, 0,
                         opener_work_id=rows["slate"]["opener_work_id"],
                         scheduling_role="preferred")
        heartbeat_row = self.q.heartbeats_with_branch()[0]
        self.assertEqual(heartbeat_row["opener"], "slate")
        self.assertEqual(heartbeat_row["opener_pattern"], 42)
        self.assertEqual(heartbeat_row["priority"], 9)
        self.assertEqual(heartbeat_row["scheduling_role"], "preferred")

    def test_invariant_checker_flags_scheduling_role_opener_mismatch(self):
        self.q.heartbeat("worker-0", 1, None, None, 0, 0)
        self.q._conn.execute(
            "UPDATE worker_heartbeat SET opener_work_id = 999, "
            "scheduling_role = NULL WHERE worker_id = 'worker-0'")
        violations = self.q.check_opener_work_invariants()
        self.assertTrue(any("worker worker-0" in violation
                            for violation in violations))
        self.q._conn.execute(
            "DELETE FROM worker_heartbeat WHERE worker_id = 'worker-0'")


class TestReladderUnfinishedOpenerPriorities(_TmpQueue):
    """max_unfinished_opener_priority / shift_unfinished_opener_priorities.

    These back erd_search's fix for issue #276: an append with no room below
    the incumbent shifts every unfinished request up instead of clamping."""

    def test_max_is_none_on_an_empty_queue(self):
        self.assertIsNone(self.q.max_unfinished_opener_priority())

    def test_max_ignores_completed_requests(self):
        self.q.add_pending_many([(self.key, len(WORDS), 5, "crane", 0)])
        opener_work_id = self.q.opener_work_rows()[0]["opener_work_id"]
        self.q.claim_next("worker-0", opener_work_id)
        self.q.mark_done(self.key)
        self.assertIsNone(self.q.max_unfinished_opener_priority())

    def test_shift_raises_every_unfinished_requested_priority(self):
        other_key = ScoreCache.encode_subset(WORDS[:4])
        self.q.add_pending_many([
            (self.key, len(WORDS), 5, "crane", 0),
            (other_key, 4, 0, "slate", 0),
        ])
        shifted = self.q.shift_unfinished_opener_priorities(10)
        self.assertEqual(shifted, 2)
        priorities = {row["opener"]: row["requested_priority"]
                     for row in self.q.opener_work_rows()}
        self.assertEqual(priorities, {"crane": 15, "slate": 10})
        self.assertEqual(self.q.max_unfinished_opener_priority(), 15)
        self.assertEqual(self.q.lowest_unfinished_opener_priority(), 10)

    def test_shift_propagates_to_pending_and_active_branches(self):
        self.q.add_pending_many([(self.key, len(WORDS), 5, "crane", 0)])
        claimed = self.q.claim_next("worker-0")
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES,
                             priority=claimed["priority"],
                             opener_work_id=claimed["opener_work_id"])

        self.q.shift_unfinished_opener_priorities(10)

        self.assertEqual(self.q.get_branch(self.key)["priority"], 15)
        self.assertEqual(self.q.get_pending_branch(self.key)["priority"], 15)

    def test_shift_leaves_completed_work_untouched(self):
        other_key = ScoreCache.encode_subset(WORDS[:4])
        self.q.add_pending_many([(self.key, len(WORDS), 5, "crane", 0)])
        opener_work_id = self.q.opener_work_rows()[0]["opener_work_id"]
        self.q.claim_next("worker-0", opener_work_id)
        self.q.mark_done(self.key)
        self.q.add_pending_many([(other_key, 4, 0, "slate", 0)])

        self.q.shift_unfinished_opener_priorities(10)

        priorities = {row["opener"]: row["requested_priority"]
                     for row in self.q.opener_work_rows()}
        self.assertEqual(priorities, {"crane": 5, "slate": 10})

    def test_shift_preserves_relative_order_and_ties(self):
        other_key = ScoreCache.encode_subset(WORDS[:4])
        self.q.add_pending_many([
            (self.key, len(WORDS), 5, "crane", 0),
            (other_key, 4, 5, "slate", 0),
        ])
        self.q.shift_unfinished_opener_priorities(7)
        priorities = {row["opener"]: row["requested_priority"]
                     for row in self.q.opener_work_rows()}
        self.assertEqual(priorities, {"crane": 12, "slate": 12})

    def test_shift_rejects_non_positive_amounts(self):
        with self.assertRaisesRegex(ValueError, "must be positive"):
            self.q.shift_unfinished_opener_priorities(0)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            self.q.shift_unfinished_opener_priorities(-1)

    def test_shift_refuses_and_touches_nothing_past_the_maximum(self):
        self.q.add_pending_many([
            (self.key, len(WORDS), OPENER_PRIORITY_MAX - 2, "crane", 0)])

        with self.assertRaisesRegex(ValueError, "past the maximum"):
            self.q.shift_unfinished_opener_priorities(3)

        self.assertEqual(
            self.q.opener_work_rows()[0]["requested_priority"],
            OPENER_PRIORITY_MAX - 2)


class TestOpenerRowsRequestedPriority(_TmpQueue):
    """opener_rows()'s requested_priority column.

    A word can hold more than one opener_work request, and their priorities
    are unrelated: a re-request does not renumber what an earlier, already
    finished request was queued at."""

    def _mark_opener_work_complete(self, branch_key):
        self.q.claim_next("worker-0")
        self.q.mark_done(branch_key)

    def test_reflects_the_outstanding_request_not_a_finished_one(self):
        other_key = ScoreCache.encode_subset(WORDS[:4])
        self.q.add_pending_many([(self.key, len(WORDS), 50, "crane", 0)])
        self._mark_opener_work_complete(self.key)

        self.q.add_pending_many([(other_key, 4, 10, "crane", 0)])

        row = {r["opener"]: r for r in self.q.opener_rows()}["crane"]
        self.assertEqual(row["requested_priority"], 10)
        self.assertEqual(row["request_count"], 2)
        self.assertTrue(row["has_incomplete_request"])

    def test_falls_back_to_the_completed_priority_once_nothing_is_outstanding(self):
        other_key = ScoreCache.encode_subset(WORDS[:4])
        self.q.add_pending_many([(self.key, len(WORDS), 50, "crane", 0)])
        self._mark_opener_work_complete(self.key)
        self.q.add_pending_many([(other_key, 4, 10, "crane", 0)])
        self._mark_opener_work_complete(other_key)

        row = {r["opener"]: r for r in self.q.opener_rows()}["crane"]
        self.assertEqual(row["requested_priority"], 50)
        self.assertFalse(row["has_incomplete_request"])


class TestOpenerBranchCountsAreExact(_TmpQueue):
    """opener_branch_counts() and branch_counts_by_group() against counts
    taken directly from the memberships.

    The fixture holds every shape that makes a naive count wrong: branches
    shared across words, a done branch, a membership re-opened onto a branch
    that reads done, a promoted child, a word with two unfinished requests,
    and a finished word."""

    def setUp(self):
        super().setUp()
        k = {name: ScoreCache.encode_subset(words) for name, words in {
            "ab": WORDS[:2], "cd": WORDS[2:4], "bc": WORDS[1:3],
            "de": WORDS[3:5], "abc": WORDS[:3], "cde": WORDS[2:5],
            "ae": [WORDS[0], WORDS[4]]}.items()}
        self.keys = k
        self.q.add_pending_many([(k["ab"], 2, 50, "crane", 0),
                                 (k["cd"], 2, 50, "crane", 1),
                                 (k["bc"], 2, 50, "crane", 2)])
        self.q.add_pending_many([(k["bc"], 2, 40, "slate", 0),
                                 (k["de"], 2, 40, "slate", 1)])
        self.q.add_pending_many([(k["ab"], 2, 30, "trace", 0),
                                 (k["abc"], 3, 30, "trace", 1)])
        self.q.add_pending_many([(k["cde"], 3, 20, "stale", 0)])
        self.q.mark_done(k["cde"])
        self.q.mark_openers_complete(["stale"])
        self.q.mark_done(k["ab"])
        self.q.mark_done(k["cd"])
        # A finished branch re-promoted for another request: its membership
        # is live and its active row open while its pending row reads done.
        self.q.add_pending_many([(k["ae"], 2, 10, "tales", 1)])
        tales_request, = self.q._conn.execute(
            "SELECT opener_work_id FROM opener_work WHERE opener = 'tales'"
        ).fetchone()
        self.assertTrue(self.q.create_branch(
            k["ab"], 2, N_CANDIDATES, budget=4, opener="tales",
            opener_pattern=1, opener_work_id=tales_request,
            parent_branch_key=k["ae"]))
        add_second_request(self.q, [(k["ae"], 2, 45, "slate", 2)])
        # A branch promoted under crane's ownership below one of its groups.
        conn = self.q._conn
        child_id = self.q._intern_branch(k["de"])
        crane_request, = conn.execute(
            "SELECT opener_work_id FROM opener_work WHERE opener = 'crane'"
        ).fetchone()
        conn.execute(
            "INSERT INTO branch_opener_work (branch_id, opener_work_id, "
            "parent_branch_id, opener_pattern) VALUES (?, ?, ?, 2)",
            (child_id, crane_request, self.q._intern_branch(k["bc"])))
        # One owner's membership resolved while another's stays live, so the
        # branch is open for one word and not the other.
        conn.execute(
            "UPDATE branch_opener_work SET resolved_at = 1 "
            "WHERE opener_work_id = ? AND branch_id = ?",
            (crane_request, self.q._intern_branch(k["bc"])))
        conn.commit()
        self.unfinished = ["crane", "slate", "tales", "trace"]

    def _memberships(self):
        return self.q._conn.execute("""
            SELECT s.opener, s.state, m.branch_id, m.parent_branch_id,
                   m.resolved_at, COALESCE(p.status, '') = 'done' AS done
            FROM branch_opener_work AS m
            JOIN opener_work AS s ON s.opener_work_id = m.opener_work_id
            LEFT JOIN pending_branches AS p ON p.branch_id = m.branch_id
        """).fetchall()

    def test_the_fixture_holds_every_shape(self):
        rows = self._memberships()
        self.assertTrue(any(row["resolved_at"] is None and row["done"]
                            for row in rows))
        self.assertTrue(any(row["parent_branch_id"] is not None
                            for row in rows))
        resolved_open = {row["branch_id"] for row in rows
                         if row["resolved_at"] is not None and not row["done"]}
        self.assertTrue(any(row["branch_id"] in resolved_open
                            and row["resolved_at"] is None for row in rows))
        owners = collections.defaultdict(set)
        for row in rows:
            owners[row["branch_id"]].add(row["opener"])
        self.assertTrue(any(len(words) > 1 for words in owners.values()))
        self.assertEqual(self.q._conn.execute(
            "SELECT COUNT(*) FROM opener_work "
            "WHERE opener = 'slate' AND state != 'complete'").fetchone()[0], 2)

    def test_opener_rows_leave_unfinished_counts_to_be_counted(self):
        rows = {row["opener"]: row for row in self.q.opener_rows()}
        for word in self.unfinished:
            self.assertIsNone(rows[word]["branch_count"])
            self.assertIsNone(rows[word]["open_branch_count"])
            self.assertIsNone(rows[word]["last_branch_finished_at"])
        self.assertEqual(rows["stale"]["branch_count"], 1)
        self.assertEqual(rows["slate"]["request_count"], 2)

    def test_each_word_is_counted_from_its_memberships(self):
        expected = {}
        for word in self.unfinished:
            rows = [row for row in self._memberships()
                    if row["opener"] == word]
            resolved = [row["resolved_at"] for row in rows
                        if row["state"] != "complete"
                        and row["resolved_at"] is not None]
            expected[word] = {
                "branch_count": len({row["branch_id"] for row in rows}),
                "direct_branch_count": len({
                    row["branch_id"] for row in rows
                    if row["parent_branch_id"] is None}),
                "direct_done_branch_count": len({
                    row["branch_id"] for row in rows
                    if row["parent_branch_id"] is None and row["done"]}),
                "open_branch_count": len({
                    row["branch_id"] for row in rows
                    if row["resolved_at"] is None and not row["done"]}),
                "last_branch_finished_at": max(resolved, default=None),
            }

        counts = self.q.opener_branch_counts(self.unfinished + ["stale", None])

        self.assertEqual(
            {word: {key: row[key] for key in expected[word]}
             for word, row in counts.items()}, expected)
        self.assertEqual(self.q.opener_branch_counts([]), {})

    def test_group_totals_count_each_branch_once_however_words_are_grouped(self):
        rows = self._memberships()

        def reference(words):
            branches = {row["branch_id"] for row in rows
                        if row["opener"] in words}
            live = {row["branch_id"] for row in rows
                    if row["opener"] in words and row["resolved_at"] is None
                    and not row["done"]}
            return (len(branches), len(live))

        checked = 0
        for size in range(1, len(self.unfinished) + 1):
            for words in itertools.combinations(self.unfinished, size):
                for labels in itertools.product("xyz", repeat=size):
                    groups = dict(zip(words, labels))
                    expected = {None: reference(set(words))}
                    for label in set(labels):
                        expected[label] = reference(
                            {word for word in words
                             if groups[word] == label})
                    self.assertEqual(
                        self.q.branch_counts_by_group(groups), expected,
                        groups)
                    checked += 1
        # Every non-empty set of the four words, each split every way into
        # up to three groups.
        self.assertEqual(checked, 4 * 3 + 6 * 9 + 4 * 27 + 81)
        self.assertEqual(self.q.branch_counts_by_group({}), {None: (0, 0)})

    def test_group_totals_read_one_queue_while_workers_finish_branches(self):
        # The largest group is the whole less what only the others hold, so
        # a branch finished between those two reads would be subtracted from
        # a whole that still counted it open.
        groups = {"crane": "x", "slate": "x", "trace": "y"}
        before = self.q.branch_counts_by_group(groups)
        worker = ERDQueue(self.queue_path)
        self.addCleanup(worker.close)
        connection = self.q._conn

        class FinishBetweenReads:
            def __init__(self, finish):
                self.finish = finish

            def execute(self, sql, *parameters):
                if "held_mask" in sql:
                    self.finish()
                return connection.execute(sql, *parameters)

            def __getattr__(self, name):
                return getattr(connection, name)

        self.q._conn = FinishBetweenReads(
            lambda: worker.mark_done(self.keys["abc"]))
        try:
            during = self.q.branch_counts_by_group(groups)
        finally:
            self.q._conn = connection
        after = self.q.branch_counts_by_group(groups)

        self.assertEqual(during, before)
        self.assertNotEqual(after, before)


class TestOpenerWorkConcurrency(_TmpQueue):
    def test_interleaved_opener_lifecycle_preserves_invariants(self):
        worker_count = 4
        for batch in range(3):
            ready_to_help = threading.Barrier(worker_count)
            helped = threading.Barrier(worker_count)
            ownership = {}
            failures = []
            failures_lock = threading.Lock()

            def run_worker(worker_index):
                queue = ProductionERDQueue(self.queue_path)
                try:
                    opener = f"s{batch}{worker_index}aa"
                    branch_key = ScoreCache.encode_subset([opener])
                    priority = (batch + worker_index) % 10
                    queue.add_pending_many([
                        (branch_key, 1, priority, opener, worker_index),
                    ])
                    opener_work_id = next(
                        row["opener_work_id"] for row in queue.opener_work_rows()
                        if row["opener"] == opener
                    )
                    claimed = queue.claim_next(
                        f"owner-{batch}-{worker_index}", opener_work_id)
                    self.assertIsNotNone(claimed)
                    self.assertTrue(queue.create_branch(
                        branch_key, 1, 1, priority=priority,
                        opener=opener, opener_pattern=worker_index,
                        budget=5, opener_work_id=opener_work_id))
                    effective_priority = (priority + 1) % 10
                    self.assertTrue(queue.set_opener_work_priority(
                        opener_work_id, effective_priority))
                    ownership[worker_index] = (
                        branch_key, opener_work_id, effective_priority)
                    ready_to_help.wait()

                    helped_index = (worker_index + 1) % worker_count
                    helped_key, helped_opener_work_id, helped_priority = (
                        ownership[helped_index]
                    )
                    active = queue.branches_in_progress(
                        helped_opener_work_id)
                    self.assertEqual(len(active), 1)
                    bundle = queue.claim_next_bundle(
                        helped_key, f"helper-{batch}-{worker_index}", 1,
                        [0], [0.0], small_count=1, count_cap=1,
                        expected_opener_work_id=helped_opener_work_id,
                        expected_opener_priority=helped_priority)
                    self.assertIsNotNone(bundle)
                    queue.complete_candidate(helped_key, bundle[1][0])
                    helped.wait()

                    self.assertTrue(queue.try_finalize_branch(branch_key))
                    queue.mark_done(branch_key)
                    queue.delete_branch(branch_key)
                    # What the worker does once it has stored the ERD.
                    queue.mark_openers_complete(
                        queue.openers_ready_to_complete())

                    removable_word = f"r{batch}{worker_index}aa"
                    removable_key = ScoreCache.encode_subset([removable_word])
                    queue.add_pending_many([
                        (removable_key, 1, priority, removable_word,
                         worker_index),
                    ])
                    self.assertTrue(queue.remove_pending(removable_key))
                except Exception as exc:
                    with failures_lock:
                        failures.append(exc)
                    ready_to_help.abort()
                    helped.abort()
                finally:
                    queue.close()

            threads = [
                threading.Thread(target=run_worker, args=(worker_index,))
                for worker_index in range(worker_count)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=20)
            self.assertFalse(
                [thread for thread in threads if thread.is_alive()],
                "opener lifecycle stress threads did not finish")
            if failures:
                raise failures[0]
            self.assertEqual(self.q.check_opener_work_invariants(), [])


class TestCostModel(_TmpQueue):
    """Cost model: cold read, warm read, geometric mean, policy isolation,
    mark_claims_done, add_nodes_spent."""

    def test_cold_read_returns_none(self):
        self.assertIsNone(self.q.get_cost_typical("erd_all", 10, budget=COST_MODEL_BUDGET))

    def test_single_sample_leaves_the_cell_cold(self):
        """One observation must not make a cell authoritative for its bucket."""
        self.q.update_cost_model("erd_all", 10, 1000, budget=COST_MODEL_BUDGET)
        self.assertIsNone(self.q.get_cost_typical("erd_all", 10, budget=COST_MODEL_BUDGET))

    def test_weight_just_below_the_threshold_reads_cold(self):
        self.q.update_cost_model("erd_all", 10, 1000,
                                 weight=_COST_MODEL_MIN_WEIGHT - 0.01,
                                 budget=COST_MODEL_BUDGET)
        self.assertIsNone(self.q.get_cost_typical("erd_all", 10, budget=COST_MODEL_BUDGET))
        self.assertIsNone(self.q.get_cost_spread("erd_all", 10, budget=COST_MODEL_BUDGET))

    def test_weight_at_the_threshold_reads_warm(self):
        self.q.update_cost_model("erd_all", 10, 1000,
                                 weight=_COST_MODEL_MIN_WEIGHT,
                                 budget=COST_MODEL_BUDGET)
        result = self.q.get_cost_typical("erd_all", 10, budget=COST_MODEL_BUDGET)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result, 1000.0, delta=1.0)

    def test_geometric_mean_not_arithmetic(self):
        import math
        # Two samples: 100 and 10000.  Geometric mean = 1000; arithmetic = 5050.
        # Equal weights leave the geometric mean where a sample pair puts it.
        self.q.update_cost_model("erd_all", 5, 100,
                                 weight=_COST_MODEL_MIN_WEIGHT, budget=COST_MODEL_BUDGET)
        self.q.update_cost_model("erd_all", 5, 10000,
                                 weight=_COST_MODEL_MIN_WEIGHT, budget=COST_MODEL_BUDGET)
        result = self.q.get_cost_typical("erd_all", 5, budget=COST_MODEL_BUDGET)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result, 1000.0, delta=50.0)

    def test_weighted_batch_update(self):
        # weight=W is equivalent to adding the sample W times.
        self.q.update_cost_model("erd_all", 8, 500,
                                 weight=3.0 * _COST_MODEL_MIN_WEIGHT,
                                 budget=COST_MODEL_BUDGET)
        result = self.q.get_cost_typical("erd_all", 8, budget=COST_MODEL_BUDGET)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result, 500.0, delta=5.0)

    def test_policy_isolation(self):
        self.q.update_cost_model("erd_all", 12, 200,
                                 weight=_COST_MODEL_MIN_WEIGHT, budget=COST_MODEL_BUDGET)
        self.q.update_cost_model("max_group_size", 12, 9999,
                                 weight=_COST_MODEL_MIN_WEIGHT, budget=COST_MODEL_BUDGET)
        erd = self.q.get_cost_typical("erd_all", 12, budget=COST_MODEL_BUDGET)
        mgs = self.q.get_cost_typical("max_group_size", 12, budget=COST_MODEL_BUDGET)
        self.assertAlmostEqual(erd, 200.0, delta=5.0)
        self.assertAlmostEqual(mgs, 9999.0, delta=5.0)

    def test_size_bucket_isolation(self):
        self.q.update_cost_model("erd_all", 10, 100,
                                 weight=_COST_MODEL_MIN_WEIGHT, budget=COST_MODEL_BUDGET)
        self.q.update_cost_model("erd_all", 20, 999,
                                 weight=_COST_MODEL_MIN_WEIGHT, budget=COST_MODEL_BUDGET)
        r10 = self.q.get_cost_typical("erd_all", 10, budget=COST_MODEL_BUDGET)
        r20 = self.q.get_cost_typical("erd_all", 20, budget=COST_MODEL_BUDGET)
        self.assertAlmostEqual(r10, 100.0, delta=5.0)
        self.assertAlmostEqual(r20, 999.0, delta=5.0)

    def test_mark_claims_done_inserts_done_rows(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)
        self.q.mark_claims_done(self.key, [0, 2, 4])
        rows = self.q.claims_for_branch(self.key)
        done = {r['idx'] for r in rows if r['done'] == 1}
        self.assertEqual(done, {0, 2, 4})

    def test_completed_candidate_indexes_are_found_per_branch(self):
        # The registry hands out ids in the opposite order to the keys, so a
        # lookup that pairs ids with keys by position gives each branch the
        # other's indexes.
        later, earlier = (ScoreCache.encode_subset(WORDS[1:]),
                          ScoreCache.encode_subset(WORDS[:-1]))
        self.assertGreater(later, earlier)
        for branch_key, indexes in ((later, [5, 1, 3]), (earlier, [2, 0])):
            self.q.create_branch(branch_key, len(WORDS) - 1, N_CANDIDATES, budget=5)
            self.q.mark_claims_done(branch_key, indexes)
        # A claim a worker holds unfinished.
        self.q._conn.execute(
            "INSERT INTO candidate_claims (branch_id, idx, claimed_by, done) "
            "VALUES (?, 7, 'worker-0', 0)", (self.q._intern_branch(earlier),))
        unregistered = ScoreCache.encode_subset(WORDS[:2])
        self.assertEqual(
            self.q.completed_candidate_indexes_by_branch(
                [earlier, unregistered, later]),
            {earlier: [0, 2], unregistered: [], later: [1, 3, 5]})

    def test_mark_claims_done_skips_finalized_branch(self):
        # A publisher call that races finalization must not re-create claim
        # rows: delete_branch has removed the active row, so a fresh insert
        # would orphan the rows past the branch they belong to.
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)
        self.q.delete_branch(self.key)
        self.q.mark_claims_done(self.key, [0, 2, 4])
        self.assertEqual(self.q.claims_for_branch(self.key), [])

    def test_add_nodes_spent_accumulates(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)
        self.q.add_nodes_spent(self.key, 100)
        self.q.add_nodes_spent(self.key, 50, infeasible=True)
        self.q.add_nodes_spent(self.key, 0, infeasible=True)
        row = self.q.get_branch(self.key)
        self.assertEqual(row['nodes_spent'], 150)
        self.assertEqual(row['infeasible_candidates'], 2)
        self.assertEqual(row['infeasible_nodes'], 50)

    def test_add_backstop_telemetry_inserts_row(self):
        self.q.add_backstop_telemetry(8, 2, 65000, 500, None, 6)
        row = self.q._conn.execute(
            "SELECT * FROM backstop_telemetry ORDER BY id DESC LIMIT 1"
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row['n_words'], 8)
        self.assertEqual(row['budget'], 2)
        self.assertEqual(row['elapsed_time_millis'], 65000)
        self.assertEqual(row['nodes'], 500)
        self.assertIsNone(row['predicted_nodes'])
        self.assertEqual(row['remaining_candidates'], 6)

    def test_add_backstop_telemetry_with_warm_prediction(self):
        self.q.add_backstop_telemetry(12, 1, 120000, 1000, 800.5, 4)
        row = self.q._conn.execute(
            "SELECT * FROM backstop_telemetry ORDER BY id DESC LIMIT 1"
        ).fetchone()
        self.assertAlmostEqual(row['predicted_nodes'], 800.5, places=1)

    def test_add_nodes_spent_noop_for_nonpositive_delta(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=5)
        self.q.add_nodes_spent(self.key, 0)
        self.q.add_nodes_spent(self.key, -10)
        row = self.q.get_branch(self.key)
        self.assertEqual(row['nodes_spent'], 0)

    def test_update_cost_model_noop_for_nonpositive_nodes(self):
        from wordle_engine import ERD_ALL
        self.q.update_cost_model(ERD_ALL, 10, 0, budget=COST_MODEL_BUDGET)
        self.q.update_cost_model(ERD_ALL, 10, -5, budget=COST_MODEL_BUDGET)
        self.assertIsNone(self.q.get_cost_typical(ERD_ALL, 10, budget=COST_MODEL_BUDGET))

    def test_update_cost_model_logsums_noop_for_nonpositive_weight(self):
        from wordle_engine import ERD_ALL
        self.q.update_cost_model_logsums(ERD_ALL, 10, 3.0, 9.0, 0.0, budget=COST_MODEL_BUDGET)
        self.assertIsNone(self.q.get_cost_typical(ERD_ALL, 10, budget=COST_MODEL_BUDGET))

    def test_get_cost_spread_returns_none_for_cold_bucket(self):
        from wordle_engine import ERD_ALL
        result = self.q.get_cost_spread(ERD_ALL, 10, budget=COST_MODEL_BUDGET)
        self.assertIsNone(result)

    def test_cost_size_bucket_returns_zero_for_n_below_one(self):
        # n_words < 1 hits the early-return guard (line 33); log(0) is undefined
        # so this guard is the only valid path for zero or negative inputs.
        self.assertEqual(cost_size_bucket(0), 0)
        self.assertEqual(cost_size_bucket(-5), 0)


class TestBranchCeiling(_TmpQueue):
    """The active_branches.ceiling column: stored at create, immutable, read
    back by read_branch_best / read_branch_meta, and flagged by
    mark_branch_cut."""

    def test_create_branch_stores_ceiling(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=4,
                             ceiling=2.5)
        _, _, ceiling = self.q.read_branch_best(self.key)
        self.assertAlmostEqual(ceiling, 2.5)

    def test_create_branch_default_ceiling_is_null(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=4)
        _, _, ceiling = self.q.read_branch_best(self.key)
        self.assertIsNone(ceiling)

    def test_racing_create_does_not_overwrite_ceiling(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=4,
                             ceiling=2.5)
        created = self.q.create_branch(self.key, len(WORDS), N_CANDIDATES,
                                       budget=4, ceiling=9.0)
        self.assertFalse(created)
        _, _, ceiling = self.q.read_branch_best(self.key)
        self.assertAlmostEqual(ceiling, 2.5)

    def test_mark_branch_cut_sets_flag_in_meta(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=4,
                             ceiling=2.5)
        meta = self.q.read_branch_meta(self.key)
        self.assertAlmostEqual(meta[5], 2.5)   # ceiling
        self.assertFalse(meta[6])              # cut_occurred
        self.q.mark_branch_cut(self.key)
        self.q.mark_branch_cut(self.key)       # monotone — still set
        self.assertTrue(self.q.read_branch_meta(self.key)[6])


class TestCutResults(_TmpQueue):
    """cut_results: the durable-proof channel for ceilinged solves that ended
    as a lower bound instead of an exact optimum.  Keyed by (branch_id,
    budget, tainted); each class keeps its own maximum bound (issue #185)."""

    def test_round_trip(self):
        self.q.add_cut_result(self.key, budget=4, bound=2.5)
        self.assertEqual(self.q.read_cut_result(self.key), [(2.5, 4, False)])

    def test_missing_key_reads_empty(self):
        self.assertEqual(self.q.read_cut_result(b"notakey"), [])

    def test_higher_bound_at_same_budget_and_taint_wins(self):
        self.q.add_cut_result(self.key, budget=4, bound=2.5)
        self.q.add_cut_result(self.key, budget=4, bound=3.0)
        self.assertEqual(self.q.read_cut_result(self.key), [(3.0, 4, False)])

    def test_lower_bound_at_same_budget_and_taint_does_not_regress(self):
        self.q.add_cut_result(self.key, budget=4, bound=3.0)
        self.q.add_cut_result(self.key, budget=4, bound=2.5)
        self.assertEqual(self.q.read_cut_result(self.key), [(3.0, 4, False)])

    def test_different_budgets_kept_as_separate_rows(self):
        # A higher bound proven at a lower budget must not evict a lower
        # bound proven at a higher budget: only the budget-5 row can serve a
        # budget-5 consumer.
        self.q.add_cut_result(self.key, budget=2, bound=5.0)
        self.q.add_cut_result(self.key, budget=5, bound=1.0)
        self.assertEqual(
            sorted(self.q.read_cut_result(self.key)),
            sorted([(5.0, 2, False), (1.0, 5, False)]))

    def test_different_taint_kept_as_separate_rows(self):
        # A higher tainted bound must not evict a lower untainted one at the
        # same budget: the untainted row serves a consumer for free, while
        # the tainted row forces the consumer to inherit the taint.
        self.q.add_cut_result(self.key, budget=4, bound=2.0, tainted=False)
        self.q.add_cut_result(self.key, budget=4, bound=5.0, tainted=True)
        self.assertEqual(
            sorted(self.q.read_cut_result(self.key)),
            sorted([(2.0, 4, False), (5.0, 4, True)]))

    def test_tainted_round_trip(self):
        self.q.add_cut_result(self.key, budget=4, bound=2.5, tainted=True)
        self.assertEqual(self.q.read_cut_result(self.key), [(2.5, 4, True)])

    def test_recover_active_branches_preserves_cut_results(self):
        # A cut bound is a proof, not in-flight state: a restart kills
        # waiters, but the proof stays true.
        self.q.add_cut_result(self.key, budget=4, bound=2.5)
        self.q.recover_active_branches()
        self.assertEqual(self.q.read_cut_result(self.key), [(2.5, 4, False)])


class TestPendingRowHelpers(_TmpQueue):
    """has_pending_row / requeue_pending: the user-queued (exact-consumer)
    guards around ceilinged promotion."""

    def _queue_pending(self):
        self.q.add_pending_many(
            [(self.key, len(WORDS), 1, "crane", 0)])

    def test_has_pending_row(self):
        self.assertFalse(self.q.has_pending_row(self.key))
        self._queue_pending()
        self.assertTrue(self.q.has_pending_row(self.key))

    def test_requeue_pending_resets_in_progress(self):
        self._queue_pending()
        claimed = self.q.claim_next("worker-0")
        self.assertEqual(bytes(claimed["branch_key"]), self.key)
        self.assertIsNone(self.q.claim_next("worker-1"))  # in_progress: unclaimable
        self.assertTrue(self.q.requeue_pending(self.key))
        reclaimed = self.q.claim_next("worker-1")
        self.assertIsNotNone(reclaimed)
        self.assertEqual(bytes(reclaimed["branch_key"]), self.key)

    def test_requeue_pending_leaves_done_rows(self):
        self._queue_pending()
        self.q.claim_next("worker-0")
        self.q.mark_done(self.key)
        self.assertFalse(self.q.requeue_pending(self.key))
        self.assertIsNone(self.q.claim_next("worker-1"))

    def test_requeue_pending_noop_without_row(self):
        self.assertFalse(self.q.requeue_pending(self.key))

    def test_complete_pending_for_loss_preserves_an_uncovered_request(self):
        self._queue_pending()
        self.q.claim_next("worker-0")
        self.assertFalse(self.q.complete_pending_for_loss(
            self.key, loss_budget=3, root_budget=6))
        self.assertEqual(self.q.get_pending_branch(self.key)["status"], "pending")

    def test_complete_pending_for_loss_retires_a_covered_request(self):
        self._queue_pending()
        self.q.claim_next("worker-0")
        self.assertTrue(self.q.complete_pending_for_loss(
            self.key, loss_budget=5, root_budget=6))
        self.assertEqual(self.q.get_pending_branch(self.key)["status"], "done")
        self.q.mark_openers_complete(self.q.openers_ready_to_complete())


class TestOpenerCompletion(_TmpQueue):
    """An opener whose last branch resolves owes a reduction; it is done after."""

    def _resolve_only_branch(self):
        self.q.add_pending_many([(self.key, len(WORDS), 0, "crane", 0)])
        self.q.claim_next("worker-0")
        # The real queue, not the harness's stand-in for the worker.
        return ProductionERDQueue.mark_done(self.q, self.key)

    def _state(self, opener="crane"):
        return self.q._conn.execute(
            "SELECT state FROM opener_work WHERE opener = ?",
            (opener,)).fetchone()[0]

    def test_resolving_the_last_branch_leaves_the_opener_owing_its_reduction(self):
        self.assertEqual(self._resolve_only_branch(), ["crane"])

        self.assertEqual(self.q.openers_ready_to_complete(), ["crane"])
        self.assertNotEqual(self._state(), "complete")
        self.q.mark_openers_complete(["crane"])

    def test_an_opener_with_branches_still_owed_is_not_ready(self):
        other_key = ScoreCache.encode_subset(WORDS[:3])
        self.q.add_pending_many([
            (self.key, len(WORDS), 0, "crane", 0),
            (other_key, 3, 0, "crane", 1),
        ])
        self.q.claim_next("worker-0")
        ProductionERDQueue.mark_done(self.q, self.key)

        self.assertEqual(self.q.openers_ready_to_complete(), [])

    def test_marking_an_opener_complete_makes_it_done_and_no_longer_ready(self):
        self._resolve_only_branch()

        self.q.mark_openers_complete(["crane"])

        self.assertEqual(self._state(), "complete")
        self.assertEqual(self.q.openers_ready_to_complete(), [])

    def test_a_request_with_work_still_owed_is_not_marked_complete(self):
        self._resolve_only_branch()
        later_key = ScoreCache.encode_subset(WORDS[:3])
        add_second_request(self.q, [(later_key, 3, 5, "crane", 1)])

        # Naming the opener finishes the request that is finished and leaves
        # the one that has work owed.
        self.q.mark_openers_complete(["crane"])

        states = [row[0] for row in self.q._conn.execute(
            "SELECT state FROM opener_work WHERE opener = 'crane' "
            "ORDER BY opener_work_id")]
        self.assertEqual(states[0], "complete")
        self.assertNotIn("complete", states[1:])
        self.q.claim_next("worker-0")
        ProductionERDQueue.mark_done(self.q, later_key)
        self.q.mark_openers_complete(self.q.openers_ready_to_complete())

    def test_a_finalize_offers_only_what_its_branch_finished(self):
        self._resolve_only_branch()
        other_key = ScoreCache.encode_subset(WORDS[:3])
        self.q.add_pending_many([(other_key, 3, 0, "slate", 1)])
        self.q.claim_next("worker-1")

        # Inside its write transaction a finalize asks only about the requests
        # owning its branch.  CRANE, finished earlier and never flipped, is
        # found by the check over every request, which each worker runs
        # between claims.
        resolved = ProductionERDQueue.mark_done(self.q, other_key)

        self.assertEqual(resolved, ["slate"])
        self.assertEqual(self.q.openers_ready_to_complete(), ["crane", "slate"])
        self.q.mark_openers_complete(["crane", "slate"])

    def test_resolving_a_branch_asks_only_about_its_owners(self):
        # CRANE is left finished and never flipped; resolving SLATE's branch
        # outside the direct-group path still names SLATE, and only SLATE.
        self._resolve_only_branch()
        other_key = ScoreCache.encode_subset(WORDS[:3])
        self.q.add_pending_many([(other_key, 3, 0, "slate", 1)])
        branch_id = self.q._intern_branch(other_key)
        self.q._conn.execute("BEGIN IMMEDIATE")
        try:
            self.q._conn.execute(
                "UPDATE pending_branches SET status = 'done' WHERE branch_id = ?",
                (branch_id,))
            resolved = self.q._resolve_branch_memberships(branch_id)
        finally:
            self.q._conn.execute("ROLLBACK")
        self.assertEqual(resolved, ["slate"])
        self.q.mark_openers_complete(["crane"])

    def test_a_withdrawal_does_not_finish_an_opener_waiting_on_its_reduction(self):
        self._resolve_only_branch()
        other_key = ScoreCache.encode_subset(WORDS[:3])
        self.q.add_pending_many([(other_key, 3, 0, "slate", 1)])

        self.assertTrue(self.q.remove_pending(other_key))

        # The withdrawn request is terminal; the finished one still owes its
        # reduction and must not be marked done without an ERD.
        self.assertEqual(self._state("slate"), "complete")
        self.assertNotEqual(self._state("crane"), "complete")
        self.assertEqual(self.q.openers_ready_to_complete(), ["crane"])
        self.q.mark_openers_complete(["crane"])

    def test_marking_nothing_complete_is_a_no_op(self):
        self.q.mark_openers_complete([])

    def test_the_invariant_check_names_an_opener_that_never_got_its_reduction(self):
        self._resolve_only_branch()

        violations = self.q.check_opener_work_invariants()

        self.assertEqual(len(violations), 1)
        self.assertIn("is not done", violations[0])
        self.q.mark_openers_complete(["crane"])
        self.assertEqual(self.q.check_opener_work_invariants(), [])


class TestCeilingTelemetry(_TmpQueue):
    """The ceiling/outcome columns on branch_finalize_log, the
    cut_reuse_misses table, and the backstop epoch stamp."""

    def test_finalize_log_records_ceiling_and_outcome(self):
        self.q.add_branch_finalize_log(
            self.key, "SALET -g-g-", len(WORDS), 4, 100, 200, 5000, 3,
            ceiling=2.5, outcome="cut", best_guess="crane", best_erd=1.75,
            infeasible_candidates=2, infeasible_nodes=1_200)
        row = self.q._conn.execute(
            "SELECT ceiling, outcome, best_guess, best_erd, "
            "infeasible_candidates, infeasible_nodes "
            "FROM telemetry.branch_finalize_log"
        ).fetchone()
        self.assertAlmostEqual(row["ceiling"], 2.5)
        self.assertEqual(row["outcome"], "cut")
        self.assertEqual(row["best_guess"], "crane")
        self.assertAlmostEqual(row["best_erd"], 1.75)
        self.assertEqual(row["infeasible_candidates"], 2)
        self.assertEqual(row["infeasible_nodes"], 1_200)

    def test_an_openers_latest_request_dates_it_before_and_after_it_completes(self):
        branch_key = ScoreCache.encode_subset(["crane", "slate"])
        with mock.patch("erd_queue.time.time", return_value=1_000):
            self.q.add_pending_many([(branch_key, 2, 0, "trace", "-----")])

        self.assertEqual(self.q.latest_opener_requested_at("TRACE"), 1_000)
        self.assertIsNone(self.q.latest_opener_requested_at("crane"))
        self.q.mark_done(branch_key)
        self.q.mark_openers_complete(["trace"])
        # A worker reading after another marked the request complete reads
        # the same request.
        self.assertEqual(self.q.latest_opener_requested_at("trace"), 1_000)
        other_key = ScoreCache.encode_subset(["crane"])
        with mock.patch("erd_queue.time.time", return_value=2_000):
            self.q.add_pending_many([(other_key, 1, 0, "trace", "-----")])
        self.assertEqual(self.q.latest_opener_requested_at("trace"), 2_000)

    def test_completed_opener_timing_uses_the_spine_opener(self):
        old_branch_key = ScoreCache.encode_subset(["crane", "slate"])
        new_branch_key = ScoreCache.encode_subset(["trace", "stale"])
        self.q.add_pending_many([
            (old_branch_key, 2, 0, "trace", "-----"),
        ])
        self.q.add_branch_finalize_log(
            old_branch_key, "SALET -----", 2, 4, 100, 200, 10, 1,
            total_bundle_wall_time_millis=1_000)
        self.q.add_branch_finalize_log(
            new_branch_key, "TRACE -----", 2, 4, 120, 180, 10, 1,
            total_bundle_wall_time_millis=2_000)

        timing = self.q.completed_opener_timing("trace")

        self.assertEqual(timing["first_created_at"], 120)
        self.assertEqual(timing["completed_at"], 180)
        self.assertEqual(timing["worker_time_millis"], 2_000)

    def test_completed_opener_timing_includes_every_epoch(self):
        self.q.add_branch_finalize_log(
            self.key, "TRACE -----", 2, 4, 10, 20, 10, 1,
            total_bundle_wall_time_millis=1_000)
        self.q.set_epoch(1)
        self.q.add_branch_finalize_log(
            self.key, "TRACE -----", 2, 4, 100, 160, 10, 1,
            total_bundle_wall_time_millis=2_000)

        timing = self.q.completed_opener_timing("trace")

        self.assertEqual(timing["first_created_at"], 10)
        self.assertEqual(timing["completed_at"], 160)
        self.assertEqual(timing["worker_time_millis"], 3_000)
        self.assertEqual(set(timing["telemetry_epochs"].split(",")), {"0", "1"})

    def test_cut_reuse_miss_row(self):
        self.q.set_epoch(7)
        self.q.add_cut_reuse_miss(self.key, len(WORDS), 4,
                                  wanted_ceiling=None,
                                  available_bound=2.5, available_budget=5)
        row = self.q._conn.execute(
            "SELECT n_words, budget, wanted_ceiling, available_bound, "
            "available_budget, epoch FROM telemetry.cut_reuse_misses").fetchone()
        self.assertEqual(row["n_words"], len(WORDS))
        self.assertEqual(row["budget"], 4)
        self.assertIsNone(row["wanted_ceiling"])
        self.assertAlmostEqual(row["available_bound"], 2.5)
        self.assertEqual(row["available_budget"], 5)
        self.assertEqual(row["epoch"], 7)

    def test_backstop_telemetry_stamps_epoch(self):
        self.q.set_epoch(7)
        self.q.add_backstop_telemetry(30, 4, 61000, 12345, None, 9)
        row = self.q._conn.execute(
            "SELECT epoch FROM telemetry.backstop_telemetry").fetchone()
        self.assertEqual(row["epoch"], 7)


class TestPackerUsesCeilingBound(_TmpQueue):
    """claim_next_bundle classifies candidates against min(best_erd, ceiling):
    on a fresh ceilinged branch with no achieved best, candidates whose lower
    bound reaches the ceiling are provably-pruned freebies, so the first
    bundle is a bulk sweep instead of a small_count-limited survivor bundle."""

    def test_ceiling_bulk_completes_provably_pruned_candidates(self):
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=4,
                             ceiling=1.5)
        lower_bounds = [2.0] * N_CANDIDATES
        claim = self.q.claim_next_bundle(
            self.key, "worker-0", N_CANDIDATES, _IDENTITY_ORDER, lower_bounds,
            small_count=2, count_cap=N_CANDIDATES)
        self.assertIsNone(claim)
        self.assertEqual(self.q.branch_done_candidates(self.key), N_CANDIDATES)
        branch = self.q.get_branch(self.key)
        self.assertEqual(branch["cut_occurred"], 1)
        self.assertEqual(branch["pack_cursor"], N_CANDIDATES)

    def test_no_ceiling_same_bounds_pack_small_bundle(self):
        # Contrast case: identical lower bounds but no ceiling — nothing is
        # provably pruned against an infinite bound, so the packer stops at
        # small_count survivors.
        self.q.create_branch(self.key, len(WORDS), N_CANDIDATES, budget=4)
        lower_bounds = [2.0] * N_CANDIDATES
        claim = self.q.claim_next_bundle(
            self.key, "worker-0", N_CANDIDATES, _IDENTITY_ORDER, lower_bounds,
            small_count=2, count_cap=N_CANDIDATES)
        self.assertIsNotNone(claim)
        _, indices, _ = claim
        self.assertEqual(len(indices), 2)


class TestSpineAttribution(_TmpQueue):
    """Who first finalized a branch, and what their whole subtree cost."""

    def _log(self, branch_key, spine, nodes, wall_time_millis, finalized_at):
        self.q.add_branch_finalize_log(
            branch_key, spine, 2, 4, 10, finalized_at, nodes, 1,
            total_bundle_wall_time_millis=wall_time_millis)

    def test_first_finalizing_spine_is_the_earliest_not_the_latest(self):
        other = ScoreCache.encode_subset(WORDS[:1])
        # The same branch reached from two openers.  Whoever finished first
        # paid; a later finalization is a second opener reading the same
        # answer set, so the earlier spine is the answer whatever order the
        # rows were written in.
        self._log(self.key, "TARSE -y-g-", 400, 4_000, finalized_at=500)
        self._log(self.key, "SATER --y-y", 10, 100, finalized_at=900)
        self._log(other, "CRANE -----", 7, 70, finalized_at=100)

        spines = self.q.first_finalizing_spines([self.key, other])

        self.assertEqual(spines[self.key], "TARSE -y-g-")
        self.assertEqual(spines[other], "CRANE -----")
        # A branch nobody finalized names no spine rather than a placeholder.
        self.assertNotIn(ScoreCache.encode_subset(WORDS[1:2]), spines)

    def test_subtree_rollup_counts_descendants_and_stops_at_the_boundary(self):
        self._log(self.key, "TARSE -y-g-", 400, 4_000, finalized_at=500)
        self._log(self.key, "TARSE -y-g- CRANE -----", 600, 6_000, finalized_at=600)
        self._log(self.key, "TARSE -y-g- CRANE ----- NURDY -y---", 25, 250,
                  finalized_at=700)
        # Sibling response groups under the same opener sort either side of
        # the range and must not be counted: one whose pattern sorts above the
        # prefix and one below.  A rollup that keyed on the opener rather than
        # the spine would take both.
        self._log(self.key, "TARSE -y-gg", 999, 9_990, finalized_at=800)
        self._log(self.key, "TARSE -----", 111, 1_110, finalized_at=810)

        rollups = self.q.roll_up_spine_subtrees(["TARSE -y-g-"])

        self.assertEqual(rollups["TARSE -y-g-"]["search_node_count"], 1_025)
        self.assertEqual(rollups["TARSE -y-g-"]["wall_time_millis"], 10_250)
        self.assertEqual(rollups["TARSE -y-g-"]["branch_count"], 3)

    def test_worker_time_counts_coordination_beside_evaluation(self):
        # A small branch is pruned to a few candidates of milliseconds each,
        # so its cost is the coordination that handed them out.  A row from
        # before coordination was recorded still contributes its evaluation.
        self.q.add_branch_finalize_log(
            self.key, "XEROX -g-y-", 9, 5, 10, 13, 26, 8,
            total_bundle_wall_time_millis=3, coordination_time_millis=926)
        self.q.add_branch_finalize_log(
            self.key, "XEROX -g-y- CRANE -----", 2, 4, 10, 14, 1, 1,
            total_bundle_wall_time_millis=40)

        rollup = self.q.roll_up_spine_subtrees(["XEROX -g-y-"])["XEROX -g-y-"]
        progress = self.q.report_word_progress("XEROX", None)

        self.assertEqual(rollup["wall_time_millis"], 969)
        self.assertEqual(progress["groups"]["-g-y-"]["wall_time_millis"], 969)

    def test_subtree_rollup_names_the_epochs_it_was_recorded_in(self):
        self._log(self.key, "TARSE -y-g-", 400, 4_000, finalized_at=500)
        self.q.set_epoch(self.q.epoch + 3)
        self._log(self.key, "TARSE -y-g- CRANE -----", 600, 6_000, finalized_at=600)
        self._log(self.key, "TARSE -y-g- CRANE ----- NURDY -y---", 25, 250,
                  finalized_at=700)
        rollups = self.q.roll_up_spine_subtrees(["TARSE -y-g-", "SALET -----"])
        epoch = self.q.epoch
        self.assertEqual(rollups["TARSE -y-g-"]["telemetry_epochs"],
                         [epoch - 3, epoch])
        self.assertEqual(rollups["SALET -----"]["telemetry_epochs"], [])

    def test_subtree_rollup_reads_every_spine_from_one_scan(self):
        for index, spine in enumerate(("AAAAA -----", "MMMMM -----", "ZZZZZ -----")):
            self._log(self.key, spine, 10 * (index + 1), 100, finalized_at=index)
            self._log(self.key, spine + " CRANE -----", 1, 10, finalized_at=index)
        rollups = self.q.roll_up_spine_subtrees(
            ["ZZZZZ -----", "AAAAA -----", "MMMMM -----", "AAAAA -----"])
        self.assertEqual(rollups["AAAAA -----"]["search_node_count"], 11)
        self.assertEqual(rollups["MMMMM -----"]["search_node_count"], 21)
        self.assertEqual(rollups["ZZZZZ -----"]["search_node_count"], 31)
        self.assertEqual(self.q.roll_up_spine_subtrees([]), {})
        self.assertEqual(self.q.roll_up_spine_subtrees([""]), {})


if __name__ == "__main__":
    unittest.main()


class TestAWordIsAWordInEitherCase(_TmpQueue):

    def test_an_opener_is_stored_and_requested_once_whatever_its_case(self):
        first = self.q.add_pending_many([(self.key, len(WORDS), 5, "CRANE", 0)])
        again = self.q.add_pending_many([
            (ScoreCache.encode_subset(WORDS[:3]), 3, 5, "crane", 1)])
        self.assertTrue(first["crane"][2])
        self.assertFalse(again["crane"][2])
        self.assertEqual(again["crane"][0], first["crane"][0])
        stored = {row[0] for row in self.q._conn.execute(
            "SELECT opener FROM opener_work UNION SELECT opener "
            "FROM pending_branches")}
        self.assertEqual(stored, {"crane"})


class TestOpenBranchOwnersAreFoundByBranch(_TmpQueue):

    def test_owners_of_open_branches_are_looked_up_not_materialized(self):
        # The full sweep holds hundreds of thousands of live memberships and a
        # few dozen open branches.  A plan that materializes the memberships
        # reads every one of them to answer for those few.
        plan = " ".join(row[3] for row in self.q._conn.execute(
            "EXPLAIN QUERY PLAN SELECT * FROM active_branch_owner_rows"))
        self.assertNotIn("MATERIALIZE", plan)
        # SQLite 3.34 names the table and alias ("SEARCH TABLE
        # branch_opener_work AS membership"), later releases the alias alone.
        self.assertRegex(plan, r"SEARCH (TABLE branch_opener_work AS )?"
                               r"membership USING \S*INDEX \S+ "
                               r"\(branch_id=\?\)")


class TestQueueReportBuildsOnlyHotBranches(_TmpQueue):
    """A queued or done branch is read from its pending row alone, and a page
    is chosen before any row joins the branch registry."""

    SORTS = (None, "age", "size", "workers", "priority", "nodes", "slowest")

    def setUp(self):
        super().setUp()
        # Sizes rise against insertion order and repeat, and priorities are
        # equal throughout, so a page taken in table order is the wrong page
        # and every sort ends in ties that hot and cold branches share.
        keys = [ScoreCache.encode_subset(list(pair))
                for pair in itertools.combinations(WORDS, 2)]
        self.q.add_pending_many(
            [(key, 2 + index % 3, 5, "crane", index)
             for index, key in enumerate(keys[:8])])
        ids = {key: self.q._intern_branch(key) for key in keys[:8]}
        done, in_progress, opened, self.watched = keys[1], keys[3], keys[5], keys[6]
        ProductionERDQueue.mark_done(self.q, done)
        self.q._conn.execute("UPDATE pending_branches SET status = 'in_progress' "
                             "WHERE branch_id = ?", (ids[in_progress],))
        self.q.create_branch(opened, 3, N_CANDIDATES)
        self.q.create_branch(keys[8], 3, N_CANDIDATES)
        # A worker standing on a branch that is only queued.
        self.q.heartbeat("worker-0", 1, self.watched, 2, int(time.time()), 0)
        self.q._conn.commit()
        self.ids = {key: self.q._intern_branch(key) for key in keys[:9]}

    def _report(self, sort, limit):
        return self.q.report_queue_rows({}, sort, limit, generated_at=int(time.time()))

    def test_a_page_is_the_start_of_the_whole_ordering(self):
        for sort in self.SORTS:
            whole = self._report(sort, None)
            self.assertEqual(whole["matched_rows"], 9)
            for limit in range(1, 10):
                with self.subTest(sort=sort, limit=limit):
                    page = self._report(sort, limit)
                    self.assertEqual(page["rows"], whole["rows"][:limit])
                    self.assertEqual(page["summary"], whole["summary"])

    def test_ties_break_on_branch_id(self):
        rows = self._report("size", None)["rows"]
        order = [(-row["answer_count"], self.ids[row["branch_key"]]) for row in rows]
        self.assertEqual(order, sorted(order))
        self.assertLess(len({size for size, _branch_id in order}), len(order))

    def test_a_queued_branch_with_a_worker_counts_it(self):
        rows = self._report("workers", None)["rows"]
        self.assertEqual(rows[0]["branch_key"], self.watched)
        self.assertEqual(rows[0]["worker_count"], 1)
        self.assertEqual(rows[0]["branch_status"], "queued")
        self.assertEqual(
            [row["worker_count"] for row in rows[1:]], [0] * (len(rows) - 1))

    def test_no_statement_scans_the_registry_or_the_claims(self):
        # The registry holds a key blob for every branch ever seen and the
        # claims a row per candidate; a page looks up only its own rows.
        statements = []
        self.q._conn.set_trace_callback(statements.append)
        try:
            for sort in self.SORTS:
                self._report(sort, 2)
        finally:
            self.q._conn.set_trace_callback(None)
        reads = [statement for statement in statements if "hot_ids AS" in statement]
        self.assertEqual(len(reads), 2 * len(self.SORTS))
        for statement in reads:
            plan = " ".join(row[3] for row in self.q._conn.execute(
                "EXPLAIN QUERY PLAN " + statement))
            self.assertNotRegex(plan, r"SCAN (TABLE )?(branches|candidate_claims)\b")
            self.assertNotRegex(plan, r"(SCAN|SEARCH) (TABLE )?(branches|candidate_claims)"
                                      r"( AS \w+)? USING (COVERING )?INDEX \S+ \(\)")


def _one_branch_per_report_status(queue):
    """One branch in every state a report can name: queued, done, an
    in-progress pending row, an open and a finalized active row, and a
    cooperative branch with no pending row at all.  Returns their keys in
    that order."""
    keys = [ScoreCache.encode_subset(list(pair))
            for pair in itertools.combinations(WORDS, 2)][:6]
    assert len(set(keys)) == 6
    queue.add_pending_many(
        [(key, 3, 5, "crane", index) for index, key in enumerate(keys[:5])])
    queued, done, in_progress, opened, finalized = keys[:5]
    cooperative = keys[5]
    ids = {key: queue._intern_branch(key) for key in keys}
    ProductionERDQueue.mark_done(queue, done)
    queue._conn.execute("UPDATE pending_branches SET status = 'in_progress' "
                        "WHERE branch_id = ?", (ids[in_progress],))
    for key in (opened, finalized, cooperative):
        queue.create_branch(key, 3, N_CANDIDATES)
    queue._conn.execute("UPDATE active_branches SET status = 'finalized' "
                        "WHERE branch_id = ?", (ids[finalized],))
    queue._conn.commit()
    return keys


class TestQueueReportFacetCounts(_TmpQueue):
    """Each status filter's values are counted under every other filter."""

    def setUp(self):
        super().setUp()
        (self.queued, self.done, self.in_progress, self.opened,
         self.finalized, self.cooperative) = _one_branch_per_report_status(
            self.q)
        # A worker on the open branch makes it the one active branch; the
        # in-progress, cooperative and finalized branches have none.
        self.q.heartbeat("worker-0", pid=1, current_branch_key=self.opened,
                         n_words=2, started_at=int(time.time()), claims_done=0)

    def _facets(self, **filters):
        return self.q.report_queue_rows(
            ReportFilters(**filters), limit=1)["facet_counts"]

    def test_no_filter_counts_every_branch_by_each_status(self):
        self.assertEqual(self._facets(), {
            "branch_status": {"queued": 1, "evaluating": 3,
                              "finalizing": 1, "done": 1},
            "branch_worker_status": {"active": 1, "waiting": 3},
        })

    def test_a_status_filter_does_not_narrow_its_own_counts(self):
        # Checking "queued" must still say how many done branches checking
        # "done" as well would add; it narrows only the worker counts.
        facets = self._facets(branch_statuses=("queued",))
        self.assertEqual(facets["branch_status"], {
            "queued": 1, "evaluating": 3, "finalizing": 1, "done": 1})
        self.assertEqual(facets["branch_worker_status"],
                         {"active": 0, "waiting": 0})
        facets = self._facets(branch_statuses=("finalizing",))
        self.assertEqual(facets["branch_worker_status"],
                         {"active": 0, "waiting": 1})

    def test_a_worker_filter_narrows_the_status_counts(self):
        facets = self._facets(branch_worker_statuses=("active",))
        self.assertEqual(facets["branch_status"], {
            "queued": 0, "evaluating": 1, "finalizing": 0, "done": 0})
        self.assertEqual(facets["branch_worker_status"],
                         {"active": 1, "waiting": 3})

    def test_other_filters_narrow_every_count(self):
        # Only the cooperative branch has no pending row to name the opener
        # that queued it.
        facets = self.q.report_queue_rows({"opener": "crane"}, limit=1)[
            "facet_counts"]
        self.assertEqual(facets, {
            "branch_status": {"queued": 1, "evaluating": 2,
                              "finalizing": 1, "done": 1},
            "branch_worker_status": {"active": 1, "waiting": 2},
        })

    def test_the_summary_is_the_counts_both_filters_select(self):
        result = self.q.report_queue_rows(ReportFilters(
            branch_statuses=("evaluating", "done"),
            branch_worker_statuses=("waiting",)))
        self.assertEqual(result["summary"], {
            "branch_count": 2,
            "branch_count_by_status": {"evaluating": 2},
            "branch_count_by_worker_status": {"waiting": 2},
        })
        self.assertEqual(result["matched_rows"], len(result["rows"]))

    def test_a_facet_domain_offers_only_its_statuses(self):
        result = self.q.report_queue_rows(
            ReportFilters(branch_statuses=("evaluating", "finalizing")),
            facet_statuses=("evaluating", "finalizing"))
        self.assertEqual(result["facet_counts"]["branch_status"],
                         {"evaluating": 3, "finalizing": 1})

    def test_counts_needing_the_cold_branches_read_them(self):
        # Without a facet domain, an in-flight filter still offers queued and
        # done boxes, and their counts live only in the cold rows.
        statements = []
        self.q._conn.set_trace_callback(statements.append)
        try:
            self.q.report_queue_rows(
                ReportFilters(branch_statuses=("evaluating", "finalizing")))
        finally:
            self.q._conn.set_trace_callback(None)
        self.assertTrue(any("FROM cold_rows" in statement
                            for statement in statements))

    def test_facet_counts_alone_match_the_rows_report(self):
        filters = ReportFilters(branch_statuses=("evaluating",),
                                minimum_answer_count=2)
        self.assertEqual(
            self.q.report_queue_facet_counts(filters),
            self.q.report_queue_rows(filters)["facet_counts"])


class TestInProgressReportsReadOnlyInProgressBranches(_TmpQueue):

    def setUp(self):
        super().setUp()
        _one_branch_per_report_status(self.q)

    def _rows(self, statuses):
        result = self.q.report_queue_rows(
            ReportFilters(branch_statuses=statuses), generated_at=int(time.time()))
        return sorted((row["branch_key"], row["branch_status"])
                      for row in result["rows"]), result["summary"]["branch_count"]

    def test_an_in_progress_filter_answers_as_filtering_everything_would(self):
        everything, _count = self._rows(())
        # Including filters the narrowing must not apply to: a queued or done
        # branch has no in-progress row to start from.
        for statuses in (("evaluating",), ("finalizing",),
                         ("evaluating", "finalizing"), ("queued",),
                         ("evaluating", "queued"), ("done", "finalizing")):
            with self.subTest(statuses=statuses):
                expected = [row for row in everything if row[1] in statuses]
                self.assertEqual(self._rows(statuses), (expected, len(expected)))
        phase = self.q.overview_phase_counts()
        self.assertEqual(
            (phase["evaluating_user_branch_count"],
             phase["evaluating_cooperative_branch_count"],
             phase["finalizing_branch_count"]), (2, 1, 1))

    def test_an_in_progress_filter_starts_from_in_progress_rows(self):
        # The whole sweep's queue holds hundreds of thousands of pending rows
        # and a few dozen in progress; building every one to filter it away
        # cost seconds per overview poll.  The overview offers only the
        # in-flight statuses as facets, so counting them reads no cold row.
        statements = []
        self.q._conn.set_trace_callback(statements.append)
        try:
            self.q.report_queue_rows(
                ReportFilters(branch_statuses=("evaluating", "finalizing")),
                facet_statuses=("evaluating", "finalizing"))
            self.q.overview_phase_counts()
        finally:
            self.q._conn.set_trace_callback(None)
        reads = [statement for statement in statements
                 if "branch_ids AS" in statement or "hot_ids AS" in statement]
        self.assertEqual(len(reads), 3)
        for statement in reads:
            self.assertIn("WHERE status = 'in_progress'", statement)
            self.assertNotIn("FROM cold_rows", statement)
