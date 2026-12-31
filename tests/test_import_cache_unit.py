"""Unit tests for import_cache.py utility functions.

The import_cache module is a CLI tool (main() is # pragma: no cover), but its
utility functions — _fmt_eta, _all_cols, _pk_cols, _insert_sql, and
_copy_table_with_progress — contain real logic worth pinning.

test_erd_fixes.TestMergeKeepsBothScopes covers the merge semantics for a
branch's two kinds of result by calling _all_cols and _insert_sql directly.
The tests here focus on the helper functions and the end-to-end copy path.
"""
import hashlib
import io
import os
import sqlite3
import tempfile
import unittest
from unittest import mock

from cache_sqlite import ScoreCache
from wordle_engine import ERD_ALL
import import_cache

WORDS = ["crane", "slate", "trace", "stale", "tales"]


class _TmpDB(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def path(self, name):
        return os.path.join(self._tmp.name, name)

    def _cache(self, name):
        return ScoreCache(self.path(name), WORDS)


class TestScreenKeptAwake(unittest.TestCase):
    """A merge holds off the phone's auto-lock, which would suspend it."""

    def test_pythonista_auto_lock_follows_the_request(self):
        console = mock.Mock()
        with mock.patch.object(import_cache, "console", console):
            import_cache._set_screen_kept_awake(True)
            import_cache._set_screen_kept_awake(False)
        self.assertEqual(console.set_idle_timer_disabled.call_args_list,
                         [mock.call(True), mock.call(False)])

    def _auto_lock_calls(self, argv):
        console = mock.Mock()
        with mock.patch.object(import_cache, "console", console), \
                mock.patch("sys.argv", ["import_cache.py", *argv]), \
                mock.patch("sys.stdout", io.StringIO()), \
                mock.patch("sys.stderr", io.StringIO()):
            try:
                import_cache.main()
            except (SystemExit, sqlite3.Error):
                pass
        return [call.args[0] for call in
                console.set_idle_timer_disabled.call_args_list]

    def _source(self):
        source = os.path.join(self._tmp.name, "source.sqlite3")
        ScoreCache(source, WORDS).close()
        return source

    def test_an_import_restores_auto_lock_when_it_finishes(self):
        target = os.path.join(self._tmp.name, "target.sqlite3")
        self.assertEqual(
            self._auto_lock_calls([self._source(), "--target", target]),
            [True, False])

    def test_an_import_that_cannot_open_its_target_leaves_auto_lock_alone(self):
        target = os.path.join(self._tmp.name, "missing", "target.sqlite3")
        self.assertEqual(
            self._auto_lock_calls([self._source(), "--dry-run",
                                   "--target", target]),
            [])

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def test_without_pythonista_there_is_nothing_to_hold_off(self):
        with mock.patch.object(import_cache, "console", None):
            import_cache._set_screen_kept_awake(True)
            import_cache._set_screen_kept_awake(False)


class TestProgress(unittest.TestCase):
    """The live line a long step draws while it runs."""

    def _drawn(self, total, updates):
        output = io.StringIO()
        with mock.patch("sys.stdout", output):
            progress = import_cache._Progress("checking", total, "checked")
            for done in updates:
                progress.update(done)
            progress.finish()
        return progress, output.getvalue()

    def test_a_step_with_nothing_to_do_draws_nothing(self):
        _, output = self._drawn(0, [0])
        self.assertEqual(output, "")

    def test_the_count_never_passes_the_total(self):
        progress, output = self._drawn(3, [2, 5])
        self.assertEqual(progress.done, 3)
        # The final draw ends the line, so whatever prints next starts fresh.
        self.assertTrue(output.endswith("\n"))


class TestFmtEta(unittest.TestCase):
    def test_seconds_only(self):
        self.assertEqual(import_cache._fmt_eta(45), "45s")

    def test_minutes_and_seconds(self):
        self.assertEqual(import_cache._fmt_eta(75), "1m15s")

    def test_hours_and_minutes(self):
        self.assertEqual(import_cache._fmt_eta(3661), "1h01m")


class TestAllCols(_TmpDB):
    def test_returns_column_names_for_branch_table(self):
        sc = self._cache("c.sqlite3")
        sc.close()
        conn = sqlite3.connect(self.path("c.sqlite3"))
        try:
            cols = import_cache._all_cols(conn, "branch_best_by_policy")
        finally:
            conn.close()
        self.assertIn("branch_key", cols)
        self.assertIn("best_guess", cols)
        self.assertIn("solve_budget", cols)
        self.assertIn("answer_list_id", cols)


class TestPkCols(_TmpDB):
    def test_returns_primary_key_columns(self):
        sc = self._cache("c.sqlite3")
        sc.close()
        conn = sqlite3.connect(self.path("c.sqlite3"))
        try:
            pks = import_cache._pk_cols(conn, "branch_best_by_policy")
        finally:
            conn.close()
        self.assertIn("branch_key", pks)
        self.assertIn("policy", pks)
        self.assertIn("answer_list_id", pks)


class TestTargetHasTable(_TmpDB):
    def test_true_for_a_table_that_exists(self):
        sc = self._cache("c.sqlite3")
        sc.close()
        conn = sqlite3.connect(self.path("c.sqlite3"))
        try:
            self.assertTrue(
                import_cache._target_has_table(conn, "branch_best_by_policy"))
        finally:
            conn.close()

    def test_false_for_a_table_that_does_not_exist(self):
        conn = sqlite3.connect(self.path("empty.sqlite3"))
        try:
            self.assertFalse(
                import_cache._target_has_table(conn, "branch_best_by_policy"))
        finally:
            conn.close()


class TestInsertSql(unittest.TestCase):
    def _all_erd_cols(self):
        return list(import_cache._ERD_ROUTING_COLS) + ["extra_col"]

    def test_every_table_keeps_what_the_target_holds(self):
        # Both branch tables key a row by the scope it belongs to, so a
        # collision is two caches holding the same fact rather than two
        # different facts competing for one row.
        for table in (import_cache.CANONICAL_TABLE, import_cache.BUDGET_TABLE,
                      "response_decomposition"):
            with self.subTest(table=table):
                sql = import_cache._insert_sql(table, self._all_erd_cols())
                self.assertIn("INSERT OR IGNORE", sql)
                self.assertNotIn("DO UPDATE", sql)

    def test_other_table_returns_insert_or_ignore(self):
        sql = import_cache._insert_sql("response_decomposition", ["guess", "patterns"])
        self.assertIn("INSERT OR IGNORE", sql)
        self.assertNotIn("DO UPDATE", sql)


class TestCopyTableWithProgress(_TmpDB):
    def _make_src_with_entry(self):
        sc = self._cache("source.sqlite3")
        key = ScoreCache.encode_subset(WORDS)
        sc.write(key, ERD_ALL, "crane", 1.5, max_depth=2, solve_budget=None)
        sc.close()

    def _copy(self, table):
        conn = sqlite3.connect(self.path("target.sqlite3"), isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(f"ATTACH DATABASE '{self.path('source.sqlite3')}' AS src")
        try:
            return import_cache._copy_table_with_progress(conn, table)
        finally:
            conn.execute("DETACH DATABASE src")
            conn.close()

    def test_copy_inserts_rows_into_empty_target(self):
        # Initialize target schema via ScoreCache, then copy from source.
        target_sc = self._cache("target.sqlite3")
        target_sc.close()
        self._make_src_with_entry()

        n = self._copy("branch_best_by_policy")
        self.assertGreater(n, 0)

        sc = ScoreCache(self.path("target.sqlite3"), WORDS, checkpoint_on_close=False)
        result = sc.read(ScoreCache.encode_subset(WORDS), ERD_ALL)
        sc.close()
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "crane")

    def test_copy_is_idempotent(self):
        target_sc = self._cache("target.sqlite3")
        target_sc.close()
        self._make_src_with_entry()

        n1 = self._copy("branch_best_by_policy")
        n2 = self._copy("branch_best_by_policy")
        self.assertGreater(n1, 0)
        self.assertEqual(n2, 0)   # INSERT OR IGNORE skips already-present rows

    def test_copy_empty_source_returns_zero_and_skips(self):
        target_sc = self._cache("target.sqlite3")
        target_sc.close()
        source_sc = self._cache("source.sqlite3")
        source_sc.close()
        # No entries in source: _copy_table_with_progress should print a skip
        # message and return 0.
        n = self._copy("branch_best_by_policy")
        self.assertEqual(n, 0)


class TestRecentRate(unittest.TestCase):
    def test_a_slowdown_shows_in_the_rate_not_averaged_away(self):
        # 1,000 rows/s for 10 s, then 100 rows/s for 20 s.  Averaged from the
        # start that is 400 rows/s; the last window ran at 100.
        rate = import_cache._RecentRate(0.0)
        for second in range(1, 11):
            rate.add(float(second), 1000 * second)
        for second in range(11, 31):
            rate.add(float(second), 10000 + 100 * (second - 10))
        self.assertAlmostEqual(rate.rows_per_second(), 100.0)

    def test_before_a_full_window_the_rate_spans_everything_so_far(self):
        rate = import_cache._RecentRate(0.0)
        rate.add(1.0, 300)
        rate.add(2.0, 400)
        self.assertAlmostEqual(rate.rows_per_second(), 200.0)

    def test_no_elapsed_time_is_no_rate(self):
        rate = import_cache._RecentRate(5.0)
        self.assertEqual(rate.rows_per_second(), 0.0)
        rate.add(5.0, 100)
        self.assertEqual(rate.rows_per_second(), 0.0)


class TestPagingKey(_TmpDB):
    def _paging_key(self, table):
        self._cache("c.sqlite3").close()
        conn = sqlite3.connect(":memory:")
        conn.execute(f"ATTACH DATABASE '{self.path('c.sqlite3')}' AS src")
        try:
            return import_cache._paging_key(conn, table)
        finally:
            conn.close()

    def test_the_primary_key_in_key_order_not_column_order(self):
        # candidate_scores declares word second but keys on it last.
        self.assertEqual(self._paging_key("candidate_scores"),
                         ["subset_hash", "method", "answer_list_id", "word"])
        self.assertEqual(self._paging_key("branch_best_by_policy_and_budget"),
                         ["branch_key", "policy", "answer_list_id",
                          "solve_budget"])

    def test_a_nullable_key_pages_by_rowid(self):
        # A row-value comparison against NULL is never true, so a NULL key
        # column would make keyset paging skip that row.
        self.assertEqual(self._paging_key("answer_list"), ["rowid"])


class TestCopyPagesInKeyOrder(_TmpDB):
    """The copy reads the source by its key, one batch at a time."""

    KEYS = [ScoreCache.encode_subset(words) for words in
            (WORDS, WORDS[:4], WORDS[:3], WORDS[:2], WORDS[1:])]

    def _source_written_out_of_key_order(self):
        sc = self._cache("source.sqlite3")
        for key in self.KEYS:
            sc.write(key, ERD_ALL, "crane", 1.5, max_depth=2, solve_budget=None)
        sc.close()
        self.assertNotEqual(self.KEYS, sorted(self.KEYS))

    def _attach(self):
        self._cache("target.sqlite3").close()
        conn = sqlite3.connect(self.path("target.sqlite3"), isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(f"ATTACH DATABASE '{self.path('source.sqlite3')}' AS src")
        self.addCleanup(conn.close)
        return conn

    def test_every_row_arrives_and_in_key_order(self):
        self._source_written_out_of_key_order()
        conn = self._attach()
        with mock.patch.object(import_cache, "BATCH", 2), \
                mock.patch("sys.stdout", new_callable=io.StringIO):
            copied = import_cache._copy_table_with_progress(
                conn, "branch_best_by_policy")
        self.assertEqual(copied, len(self.KEYS))
        arrival = [row[0] for row in conn.execute(
            "SELECT branch_key FROM main.branch_best_by_policy ORDER BY rowid")]
        self.assertEqual(arrival, sorted(self.KEYS))

    def test_the_page_read_walks_the_key_index(self):
        # A sort the index does not serve would re-sort the whole remaining
        # source for every batch.
        self._source_written_out_of_key_order()
        conn = self._attach()
        statements = []
        conn.set_trace_callback(statements.append)
        for table in ("branch_best_by_policy", "candidate_scores"):
            statements.clear()
            if table == "candidate_scores":
                conn.executemany(
                    "INSERT INTO src.candidate_scores VALUES (?,?,?,?,?,?)",
                    [(f"h{n}", f"w{n}", "entropy_gain", 1.0, "a", 1)
                     for n in (3, 1, 2)])
            with mock.patch.object(import_cache, "BATCH", 1), \
                    mock.patch("sys.stdout", new_callable=io.StringIO):
                import_cache._copy_table_with_progress(conn, table)
            pages = [sql for sql in statements
                     if sql.startswith("SELECT") and "LIMIT" in sql]
            self.assertTrue(any(" > (" in sql for sql in pages), pages)
            for sql in pages:
                with self.subTest(table=table, sql=sql):
                    plan = " ".join(row[3] for row in conn.execute(
                        f"EXPLAIN QUERY PLAN {sql}"))
                    self.assertIn("sqlite_autoindex", plan)
                    self.assertNotIn("TEMP B-TREE", plan)
        conn.set_trace_callback(None)

    def _source_with_contested(self, contested_index):
        """Five rows, the one at contested_index (in key order) disputed.

        The target already holds a different certificate for that branch, as
        a live writer that beat the copy would leave it.
        """
        self._source_written_out_of_key_order()
        conn = self._attach()
        contested = sorted(self.KEYS)[contested_index]
        live = ScoreCache(self.path("target.sqlite3"), WORDS,
                          checkpoint_on_close=False)
        live.write(contested, ERD_ALL, "slate", 1.0, max_depth=2,
                   solve_budget=None)
        live.close()
        return conn

    def _copy_expecting_conflict(self, conn):
        with mock.patch.object(import_cache, "BATCH", 2), \
                mock.patch("sys.stdout", new_callable=io.StringIO), \
                mock.patch("sys.stderr", new_callable=io.StringIO):
            with self.assertRaises(import_cache.ImportConflict):
                import_cache._copy_table_with_progress(
                    conn, "branch_best_by_policy")
        return conn.execute(
            "SELECT COUNT(*) FROM main.branch_best_by_policy").fetchone()[0]

    def test_a_batch_checks_the_row_at_its_upper_edge(self):
        # Second in key order is the last row of the first batch of two.
        conn = self._source_with_contested(1)
        self.assertEqual(self._copy_expecting_conflict(conn), 1)

    def test_a_batch_checks_the_row_just_past_its_lower_edge(self):
        # Third in key order opens the second batch; the first one stands.
        conn = self._source_with_contested(2)
        self.assertEqual(self._copy_expecting_conflict(conn), 3)


class TestProgressLineFollowsRecentRate(_TmpDB):
    def test_the_eta_follows_the_slowdown(self):
        sc = self._cache("source.sqlite3")
        for words in (WORDS, WORDS[:4], WORDS[:3], WORDS[:2]):
            sc.write(ScoreCache.encode_subset(words), ERD_ALL, "crane", 1.5,
                     max_depth=2, solve_budget=None)
        sc.close()
        self._cache("target.sqlite3").close()
        conn = sqlite3.connect(self.path("target.sqlite3"), isolation_level=None)
        conn.execute(f"ATTACH DATABASE '{self.path('source.sqlite3')}' AS src")
        self.addCleanup(conn.close)

        # Two batches in a millisecond each, then one that takes 20 s.  The
        # last 10 s ran at one row per 20 s, so the remaining row is 20 s
        # away; averaged from the start it would read 6 s.
        clock = iter([0.0, 0.001, 0.002, 20.002, 20.003])
        output = io.StringIO()
        with mock.patch.object(import_cache, "BATCH", 1), \
                mock.patch.object(import_cache.time, "time",
                                  lambda: next(clock)), \
                mock.patch("sys.stdout", output):
            import_cache._copy_table_with_progress(
                conn, "branch_best_by_policy")
        # The line prints at most every half second, so the slow batch's is
        # the first one written.
        lines = output.getvalue().split("\r")[1:]
        self.assertIn("3/4", lines[0])
        self.assertIn("ETA 20s", lines[0])


class TestDroppableIndexes(_TmpDB):
    def test_returns_secondary_indexes_excluding_primary_key(self):
        sc = self._cache("c.sqlite3")
        sc.close()
        conn = sqlite3.connect(self.path("c.sqlite3"))
        try:
            indexes = import_cache._droppable_indexes(
                conn, "branch_best_by_policy")
        finally:
            conn.close()
        names = {name for name, _ in indexes}
        self.assertEqual(
            names, {"idx_branch_best_by_policy", "idx_branch_best_by_policy_reference",
                    "idx_branch_updated"})

    def test_returns_empty_for_table_with_only_a_primary_key(self):
        sc = self._cache("c.sqlite3")
        sc.close()
        conn = sqlite3.connect(self.path("c.sqlite3"))
        try:
            indexes = import_cache._droppable_indexes(conn, "answer_list")
        finally:
            conn.close()
        self.assertEqual(indexes, [])


class TestBootstrapTargetSchema(_TmpDB):
    """Merging into a target with no tables at all (a fresh device
    recovering a lost cache) must produce a fully migrated schema, and a
    target whose candidate_scores table is still under its pre-rename
    legacy name (word_scores) must be migrated in place, not left for a
    later ScoreCache open to clobber."""

    def test_creates_fully_migrated_schema_for_a_brand_new_target(self):
        target_path = self.path("target.sqlite3")
        import_cache._bootstrap_target_schema(target_path)

        conn = sqlite3.connect(target_path)
        try:
            tables = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertTrue(
                {"schema_migrations", "answer_list", "response_decomposition",
                 "branch_best_by_policy", "candidate_scores"} <= tables)
            migrations_done = conn.execute(
                "SELECT COUNT(*) FROM schema_migrations").fetchone()[0]
            self.assertGreater(migrations_done, 0)
            answer_list_rows = conn.execute(
                "SELECT COUNT(*) FROM answer_list").fetchone()[0]
            self.assertEqual(answer_list_rows, 1)
        finally:
            conn.close()

    def test_migrates_legacy_table_name_in_place_without_losing_its_row(self):
        target_path = self.path("target.sqlite3")
        # Hand-build a target whose candidate_scores table is still under
        # its pre-rename name (word_scores) with the current, subset_hash
        # schema -- the exact legacy state that used to be silently wiped
        # if a merge wrote new rows into a candidate_scores table that
        # ScoreCache's rename_word_scores migration hadn't run over yet.
        conn = sqlite3.connect(target_path)
        conn.execute("""
            CREATE TABLE word_scores (
                subset_hash    TEXT    NOT NULL,
                word           TEXT    NOT NULL,
                method         TEXT    NOT NULL,
                score          REAL    NOT NULL,
                answer_list_id TEXT    NOT NULL,
                updated_at     INTEGER NOT NULL,
                PRIMARY KEY (subset_hash, method, answer_list_id, word)
            )
        """)
        conn.execute(
            "INSERT INTO word_scores VALUES "
            "('deadbeef', 'crane', 'entropy_gain', 42.0, 'legacy_universe', 0)")
        conn.commit()
        conn.close()

        import_cache._bootstrap_target_schema(target_path)

        conn = sqlite3.connect(target_path)
        try:
            tables = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertNotIn("word_scores", tables)
            self.assertIn("candidate_scores", tables)
            rows = conn.execute(
                "SELECT word, score FROM candidate_scores").fetchall()
            self.assertEqual(rows, [("crane", 42.0)])
        finally:
            conn.close()


class TestMainSourceDeletion(_TmpDB):
    def test_refuses_to_delete_source_that_is_also_target(self):
        cache_path = self.path("cache.sqlite3")
        cache = ScoreCache(cache_path, WORDS)
        cache.close()

        stderr = io.StringIO()
        with mock.patch("sys.argv", [
                "import_cache.py", cache_path, "--target", cache_path]), \
                mock.patch("sys.stderr", stderr), \
                self.assertRaises(SystemExit) as raised:
            import_cache.main()

        self.assertEqual(raised.exception.code, 1)
        error = stderr.getvalue()
        self.assertIn(f"source {cache_path!r}", error)
        self.assertIn(f"target {cache_path!r}", error)
        self.assertIn("refer to the same file", error)
        self.assertTrue(os.path.exists(cache_path))


class TestMergeTable(_TmpDB):
    def _make_src_with_entry(self):
        sc = self._cache("source.sqlite3")
        key = ScoreCache.encode_subset(WORDS)
        sc.write(key, ERD_ALL, "crane", 1.5, max_depth=2, solve_budget=None)
        sc.close()

    def test_defers_indexes_for_an_empty_target_and_recreates_them_after(self):
        self._make_src_with_entry()
        target_sc = self._cache("target.sqlite3")
        target_sc.close()

        conn = sqlite3.connect(self.path("target.sqlite3"),
                               isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(f"ATTACH DATABASE '{self.path('source.sqlite3')}' AS src")

        seen_indexes_during_copy = {}
        real_copy = import_cache._copy_table_with_progress

        def spy_copy(conn_, table):
            seen_indexes_during_copy[table] = {
                name for name, _ in
                import_cache._droppable_indexes(conn_, table)}
            return real_copy(conn_, table)

        try:
            with mock.patch.object(import_cache, "_copy_table_with_progress",
                                   spy_copy):
                n = import_cache._merge_table(conn, "branch_best_by_policy")
        finally:
            conn.execute("DETACH DATABASE src")
            conn.close()

        self.assertGreater(n, 0)
        # Indexes were gone while the bulk copy ran ...
        self.assertEqual(
            seen_indexes_during_copy["branch_best_by_policy"], set())

        # ... and are back afterward.
        conn = sqlite3.connect(self.path("target.sqlite3"))
        try:
            final_indexes = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' "
                "AND tbl_name='branch_best_by_policy' AND sql IS NOT NULL")}
        finally:
            conn.close()
        self.assertEqual(
            final_indexes, {"idx_branch_best_by_policy", "idx_branch_best_by_policy_reference",
                            "idx_branch_updated"})

    def test_does_not_defer_indexes_for_an_already_populated_target(self):
        self._make_src_with_entry()
        target_sc = self._cache("target.sqlite3")
        # A different branch: this test is about index deferral on a populated
        # target, and a colliding row that disagreed would be refused by the
        # merge's own exact-result check before it got there.
        target_sc.write(ScoreCache.encode_subset(WORDS[:3]), ERD_ALL,
                        "slate", 2.0, max_depth=3, solve_budget=None)
        target_sc.close()

        conn = sqlite3.connect(self.path("target.sqlite3"),
                               isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(f"ATTACH DATABASE '{self.path('source.sqlite3')}' AS src")

        seen_indexes_during_copy = {}
        real_copy = import_cache._copy_table_with_progress

        def spy_copy(conn_, table):
            seen_indexes_during_copy[table] = {
                name for name, _ in
                import_cache._droppable_indexes(conn_, table)}
            return real_copy(conn_, table)

        try:
            with mock.patch.object(import_cache, "_copy_table_with_progress",
                                   spy_copy):
                import_cache._merge_table(conn, "branch_best_by_policy")
        finally:
            conn.execute("DETACH DATABASE src")
            conn.close()

        # Target already had rows: indexes must stay live throughout.
        self.assertEqual(
            seen_indexes_during_copy["branch_best_by_policy"],
            {"idx_branch_best_by_policy", "idx_branch_best_by_policy_reference",
             "idx_branch_updated"})


class TestLegacyTableNameRegression(_TmpDB):
    """End-to-end regression test for the data-loss bug: merging into a
    target whose candidate_scores table was still named word_scores used
    to have the merged rows silently destroyed the next time the cache was
    opened normally, because the rename migration would drop whatever
    candidate_scores table the merge had created and put the untouched
    legacy word_scores rows in its place."""

    def test_merge_into_legacy_named_target_preserves_both_old_and_new_rows(self):
        source_path = self.path("source.sqlite3")
        source_sc = ScoreCache(source_path, WORDS)
        source_sc.write_scores(
            ScoreCache.encode_subset(WORDS), [("slate", 1.1)], "entropy_gain")
        source_sc.close()

        target_path = self.path("target.sqlite3")
        conn = sqlite3.connect(target_path)
        conn.execute("""
            CREATE TABLE word_scores (
                subset_hash    TEXT    NOT NULL,
                word           TEXT    NOT NULL,
                method         TEXT    NOT NULL,
                score          REAL    NOT NULL,
                answer_list_id TEXT    NOT NULL,
                updated_at     INTEGER NOT NULL,
                PRIMARY KEY (subset_hash, method, answer_list_id, word)
            )
        """)
        root_hash = ScoreCache._subset_hash(ScoreCache.encode_subset(WORDS))
        answer_list_id = hashlib.sha256(
            "\n".join(WORDS).encode()).hexdigest()
        conn.execute(
            "INSERT INTO word_scores VALUES (?, 'crane', 'entropy_gain', "
            "42.0, ?, 0)", (root_hash, answer_list_id))
        conn.commit()
        conn.close()

        import_cache._bootstrap_target_schema(target_path)
        conn = sqlite3.connect(target_path, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(f"ATTACH DATABASE '{source_path}' AS src")
        try:
            n = import_cache._merge_table(conn, "candidate_scores")
        finally:
            conn.execute("DETACH DATABASE src")
            conn.close()
        self.assertEqual(n, 1)

        # Opening the target again, as the app normally would, must not
        # lose either the pre-existing legacy row or the merged one.
        sc = ScoreCache(target_path, WORDS, checkpoint_on_close=False)
        scores = sc.read_scores(
            ScoreCache.encode_subset(WORDS), "entropy_gain")
        sc.close()
        self.assertCountEqual(scores, [("crane", 42.0), ("slate", 1.1)])


class TestObsoleteCandidateErdMemo(_TmpDB):
    """An older export still carrying the derived memo must not reintroduce it.

    The table is absent from TABLES, so it is skipped by the same path any
    unrecognized table takes: the tables that still mean something merge, and
    the target is left without a table nothing reads.
    """

    def _source_with_the_memo(self):
        source_path = self.path("source.sqlite3")
        source = ScoreCache(source_path, WORDS)
        source.write(ScoreCache.encode_subset(WORDS), ERD_ALL, "crane", 1.5,
                     max_depth=2, solve_budget=None)
        source.close()
        conn = sqlite3.connect(source_path, isolation_level=None)
        conn.execute("""
            CREATE TABLE candidate_erd_by_policy (
                subset_hash TEXT NOT NULL, candidate_word TEXT NOT NULL,
                policy TEXT NOT NULL, answer_list_id TEXT NOT NULL,
                erd REAL NOT NULL, max_remaining_depth INTEGER NOT NULL,
                response_group_count INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                PRIMARY KEY (subset_hash, candidate_word, policy, answer_list_id)
            )
        """)
        conn.execute(
            "INSERT INTO candidate_erd_by_policy VALUES "
            "('h', 'crane', ?, 'x', 3.5, 5, 120, 100)", (ERD_ALL,))
        conn.commit()
        conn.close()
        return source_path

    def test_the_memo_is_not_in_the_tables_that_travel(self):
        self.assertNotIn("candidate_erd_by_policy", import_cache.TABLES)
        self.assertNotIn("opener_erd_by_policy", import_cache.TABLES)
        self.assertNotIn("opener_erd_history", import_cache.TABLES)

    def test_an_older_source_merges_without_reintroducing_the_memo(self):
        source_path = self._source_with_the_memo()
        target_path = self.path("target.sqlite3")

        with mock.patch("sys.argv", [
                "import_cache.py", source_path, "--target", target_path,
                "--keep-source"]), mock.patch("sys.stdout", io.StringIO()):
            import_cache.main()

        target = ScoreCache(target_path, WORDS, checkpoint_on_close=False)
        self.addCleanup(target.close)
        tables = {row[0] for row in target._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        self.assertNotIn("candidate_erd_by_policy", tables)
        # The branch result the memo reduced did travel.
        self.assertEqual(
            target.read_with_depth(ScoreCache.encode_subset(WORDS), ERD_ALL),
            ("crane", 1.5, 2, None))


if __name__ == "__main__":
    unittest.main()
