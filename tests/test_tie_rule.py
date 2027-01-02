"""Breaking ERD ties: a lower worst case first, then a possible answer.

`choose_under_tie_rule` starts from an exact stored result and may show a
different guess with the same ERD.  The oracle in `test_erd_oracle` is the
reference: `guess_depths` lists every ERD-optimal guess with the worst cases
it can reach, so the rule's answer is known exactly.  The lowest worst case
over those guesses is what the choice must report, and when any guess at that
worst case is a possible answer the choice must be one of them.  Which word
among equals is left to candidate order, as in the search, so the tests
accept any of them.
"""
import os
import random
import tempfile
import time
import unittest
from unittest import mock

import wordle_engine
from cache_sqlite import ScoreCache
from pattern_matrix import PatternMatrix
from tests.test_erd_oracle import (
    _ALL_ANSWER_WORDS, _ALL_GUESS_WORDS, ExactERD, _CaseMixin,
)
from wordle_engine import (
    ERD_ALL, SOLVED, ResponseCache, calculate_response, choose_under_tie_rule,
    evaluate_candidate, min_expected_guesses,
)


def rule_answer(oracle, branch, budget):
    """(acceptable guesses, lowest worst case) by the rule, from the oracle."""
    guess_depths = oracle.guess_depths(tuple(branch), budget)
    lowest = min(min(depths) for depths in guess_depths.values())
    acceptable = {guess for guess, depths in guess_depths.items()
                  if min(depths) == lowest}
    possible_answers = {guess for guess in acceptable if guess in branch}
    return (possible_answers or acceptable), lowest


class _TieRuleCase(_CaseMixin):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.oracle = ExactERD(cls.wide_pool)

    def stored_and_chosen(self, branch, budget, matrix=None, deadline=None,
                          worst_case_deadline=None):
        """Solve `branch` as the search does, then apply the rule to the
        stored result.  Returns (stored tuple, choice)."""
        score_cache = self.score_cache(list(self.answers))
        self.addCleanup(score_cache.close)
        cache = ResponseCache(list(self.answers))
        min_expected_guesses(branch, cache, score_cache, guesses=self.wide_pool,
                             budget=budget, policy=ERD_ALL,
                             pattern_matrix=matrix)
        stored = score_cache.read_for_budget(
            ScoreCache.encode_subset(branch), ERD_ALL, budget)
        choice = choose_under_tie_rule(
            branch, stored[0], stored[1], stored[2], cache, score_cache,
            guesses=self.wide_pool, policy=ERD_ALL, pattern_matrix=matrix,
            deadline=deadline, worst_case_deadline=worst_case_deadline)
        return stored, choice


class TestTheRuleMatchesTheOracle(_TieRuleCase, unittest.TestCase):

    def sweep(self, matrix):
        fired = {'lower worst case': 0, 'possible answer': 0}
        for size in range(4, 14):
            for seed in range(12):
                branch = self.branch(size, seed * 100 + size)
                budget = 3 + seed % 3
                if not self.oracle.guess_depths(tuple(branch), budget):
                    continue
                with self.subTest(branch=branch, budget=budget):
                    stored, choice = self.stored_and_chosen(
                        branch, budget, matrix=matrix)
                    acceptable, lowest = rule_answer(
                        self.oracle, branch, budget)
                    self.assertTrue(choice.complete)
                    self.assertEqual(choice.max_remaining_depth, lowest)
                    self.assertIn(choice.guess, acceptable)
                    if stored[2] > lowest:
                        fired['lower worst case'] += 1
                    if (stored[0] not in branch and choice.guess in branch):
                        fired['possible answer'] += 1
        return fired

    def test_the_matrix_kernel_chooses_what_the_oracle_allows(self):
        fired = self.sweep(self.matrix)
        # Both conditions must actually change a stored choice somewhere in
        # the sweep, or agreeing with the oracle proves nothing about them.
        self.assertGreater(fired['lower worst case'], 0)
        self.assertGreater(fired['possible answer'], 0)

    def test_the_reference_path_chooses_what_the_oracle_allows(self):
        fired = self.sweep(None)
        self.assertGreater(fired['lower worst case'], 0)
        self.assertGreater(fired['possible answer'], 0)


class TestEachCondition(_TieRuleCase, unittest.TestCase):

    def test_a_lower_worst_case_replaces_the_stored_guess(self):
        branch = self.branch(9, 209)
        stored, choice = self.stored_and_chosen(branch, 4, matrix=self.matrix)
        acceptable, lowest = rule_answer(self.oracle, branch, 4)
        self.assertGreater(stored[2], lowest)
        self.assertEqual(choice.max_remaining_depth, lowest)
        self.assertIn(choice.guess, acceptable)

    def test_a_possible_answer_replaces_a_tied_non_answer(self):
        branch = self.branch(10, 1610)
        stored, choice = self.stored_and_chosen(branch, 4, matrix=self.matrix)
        self.assertNotIn(stored[0], branch)
        self.assertEqual(choice.max_remaining_depth, stored[2])
        self.assertIn(choice.guess, branch)

    def test_a_possible_answer_at_the_floor_is_kept_without_a_solve(self):
        branch = self.branch(5, 7)
        score_cache = self.score_cache(list(self.answers))
        self.addCleanup(score_cache.close)
        heartbeats = []
        choice = choose_under_tie_rule(
            branch, branch[0], 1.8, 2, ResponseCache(list(self.answers)),
            score_cache, guesses=self.wide_pool, policy=ERD_ALL,
            pattern_matrix=self.matrix,
            heartbeat=lambda: heartbeats.append(1))
        self.assertEqual(choice, (branch[0], 2, True))
        self.assertEqual(heartbeats, [])


class TestWhatTheRuleLeavesAlone(_TieRuleCase, unittest.TestCase):

    def test_an_expired_deadline_returns_the_stored_line_as_incomplete(self):
        branch = self.branch(10, 1610)
        stored, choice = self.stored_and_chosen(
            branch, 4, matrix=self.matrix, deadline=time.time() - 1)
        self.assertEqual(choice, (stored[0], stored[2], False))

    def test_an_expired_worst_case_deadline_keeps_the_stored_worst_case(self):
        branch = self.branch(9, 209)
        stored, choice = self.stored_and_chosen(
            branch, 4, matrix=self.matrix, worst_case_deadline=time.time() - 1)
        self.assertGreater(stored[2], rule_answer(self.oracle, branch, 4)[1])
        self.assertEqual(choice.max_remaining_depth, stored[2])
        self.assertFalse(choice.complete)

    def test_the_possible_answer_check_runs_after_the_worst_case_deadline(self):
        branch = self.branch(10, 1610)
        stored, choice = self.stored_and_chosen(
            branch, 4, matrix=self.matrix, worst_case_deadline=time.time() - 1)
        self.assertNotIn(stored[0], branch)
        self.assertIn(choice.guess, branch)
        self.assertEqual(choice.max_remaining_depth, stored[2])
        self.assertFalse(choice.complete)

    def test_an_unlimited_result_has_no_worst_case_to_compare(self):
        branch = self.branch(10, 1610)
        score_cache = self.score_cache(list(self.answers))
        self.addCleanup(score_cache.close)
        choice = choose_under_tie_rule(
            branch, 'zzzzz', 2.5, None, ResponseCache(list(self.answers)),
            score_cache, guesses=self.wide_pool, policy=ERD_ALL)
        self.assertEqual(choice, ('zzzzz', None, True))

    def test_an_erd_off_the_lattice_is_returned_unchanged(self):
        branch = self.branch(10, 1610)
        score_cache = self.score_cache(list(self.answers))
        self.addCleanup(score_cache.close)
        choice = choose_under_tie_rule(
            branch, 'zzzzz', 3.142, 4, ResponseCache(list(self.answers)),
            score_cache, guesses=self.wide_pool, policy=ERD_ALL)
        self.assertEqual(choice, ('zzzzz', 4, True))

    def test_the_stored_result_is_not_replaced(self):
        branch = self.branch(10, 1610)
        score_cache = self.score_cache(list(self.answers))
        self.addCleanup(score_cache.close)
        cache = ResponseCache(list(self.answers))
        min_expected_guesses(branch, cache, score_cache, guesses=self.wide_pool,
                             budget=4, policy=ERD_ALL,
                             pattern_matrix=self.matrix)
        key = ScoreCache.encode_subset(branch)
        before = score_cache.read_for_budget(key, ERD_ALL, 4)
        choice = choose_under_tie_rule(
            branch, before[0], before[1], before[2], cache, score_cache,
            guesses=self.wide_pool, policy=ERD_ALL, pattern_matrix=self.matrix)
        self.assertNotEqual(choice.guess, before[0])
        self.assertEqual(score_cache.read_for_budget(key, ERD_ALL, 4), before)


class TestAShorterLineTheCacheKeptNoRowFor(unittest.TestCase):
    """The search stores one result per branch and keeps the first.  A line
    with the same ERD and a shorter worst case, proved when the branch is
    already stored, leaves the stored row in place, so the choice cannot be
    read back from the cache and is found again.

    PALES, TALES and WALES: searched with the answers first, PALES is stored
    at ERD 2 with worst case 3.  APTLY splits all three, the same ERD with
    worst case 2, and a search that tries it first proves that line.
    """

    branch = ['pales', 'tales', 'wales']
    # With APTLY first, the solve rejects no candidate for its worst case, so
    # it records its result as the unrestricted optimum and keeps PALES.
    reordered = ('aptly', 'pales', 'tales', 'wales')

    def setUp(self):
        handle = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
        handle.close()
        self.addCleanup(os.unlink, handle.name)
        self.score_cache = ScoreCache(handle.name, self.branch)
        self.addCleanup(self.score_cache.close)
        self.cache = ResponseCache(self.branch)
        min_expected_guesses(self.branch, self.cache, self.score_cache,
                             guesses=('pales', 'tales', 'wales', 'aptly'),
                             budget=5, policy=ERD_ALL)
        self.key = ScoreCache.encode_subset(self.branch)
        self.stored = self.score_cache.read_for_budget(self.key, ERD_ALL, 5)
        self.assertEqual(self.stored[:3], ('pales', 2.0, 3))

    def choose(self, **deadlines):
        return choose_under_tie_rule(
            self.branch, self.stored[0], self.stored[1], self.stored[2],
            self.cache, self.score_cache, guesses=self.reordered,
            policy=ERD_ALL, **deadlines)

    def test_the_shorter_line_is_chosen(self):
        choice = self.choose()
        self.assertEqual(choice, ('aptly', 2, True))
        self.assertEqual(
            self.score_cache.read_for_budget(self.key, ERD_ALL, 5), self.stored)

    def test_finding_the_guess_again_stops_at_the_worst_case_deadline(self):
        # The clock passes the deadline once the outermost solve has
        # returned, so only the search for the guess can notice it.  The
        # solve's own sub-solves come through the same name.
        solve = wordle_engine._solve_subset
        now = [0.0]
        open_solves = [0]

        def solve_then_pass_the_deadline(*args, **kwargs):
            open_solves[0] += 1
            try:
                return solve(*args, **kwargs)
            finally:
                open_solves[0] -= 1
                if open_solves[0] == 0:
                    now[0] = 100.0

        with mock.patch.object(wordle_engine, '_solve_subset',
                               solve_then_pass_the_deadline), \
                mock.patch.object(wordle_engine.time, 'time',
                                  lambda: now[0]):
            choice = self.choose(worst_case_deadline=50.0)
        self.assertEqual(choice, ('pales', 3, False))


class TestTheChoiceReportsItsOwnWorstCase(unittest.TestCase):
    """A possible answer found after the worst-case check stopped can have a
    shorter worst case than the stored guess.  The choice reports the
    answer's own.

    The branch is the 36 answers SALET leaves with BATCH among them, searched
    with 100 sampled guesses.  The stored guess there is a non-answer with
    worst case 5, and the first tied possible answer solves within 4.
    """

    def test_a_possible_answer_reports_its_own_worst_case(self):
        response = calculate_response('salet', 'batch')
        branch = sorted(word for word in _ALL_ANSWER_WORDS
                        if calculate_response('salet', word) == response)
        guesses = tuple(sorted(
            set(branch) | set(random.Random(555).sample(_ALL_GUESS_WORDS, 100))))
        handle = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
        handle.close()
        self.addCleanup(os.unlink, handle.name)
        score_cache = ScoreCache(handle.name, branch)
        self.addCleanup(score_cache.close)
        cache = ResponseCache(branch)
        matrix = PatternMatrix.build(list(guesses), branch)
        min_expected_guesses(branch, cache, score_cache, guesses=guesses,
                             budget=5, policy=ERD_ALL, pattern_matrix=matrix)
        stored = score_cache.read_for_budget(
            ScoreCache.encode_subset(branch), ERD_ALL, 5)
        choice = choose_under_tie_rule(
            branch, stored[0], stored[1], stored[2], cache, score_cache,
            guesses=guesses, policy=ERD_ALL, pattern_matrix=matrix,
            worst_case_deadline=time.time() - 1)
        self.assertNotIn(stored[0], branch)
        self.assertIn(choice.guess, branch)
        self.assertLess(choice.max_remaining_depth, stored[2])
        # The reported worst case is one the chosen guess actually reaches.
        status, cost, _max_remaining_depth, _floor = evaluate_candidate(
            branch, choice.guess, cache, score_cache, n=len(branch),
            best_erd=stored[1] + 0.5 / len(branch), guesses=guesses,
            policy=ERD_ALL, budget=choice.max_remaining_depth,
            pattern_matrix=matrix)
        self.assertEqual((status, round(cost * len(branch))),
                         (SOLVED, round(stored[1] * len(branch))))


if __name__ == '__main__':
    unittest.main()
