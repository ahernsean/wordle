# Wordle solver — codebase instructions

## Project structure

A Wordle solver with six layers:
- **Engine** (`wordle_engine.py`): core ERD search, scoring, response simulation
- **Kernel** (`pattern_matrix.py`): NumPy response-pattern matrix and vectorized candidate statistics; the engine's sole NumPy import point. NumPy is a hard requirement on every target; the pure-Python engine paths remain permanently as the reference implementation (they never call NumPy), selected by passing `pattern_matrix=None`. It is also the sole **numba** import point, and numba is **optional** — see below
- **Cache** (`cache_sqlite.py`): SQLite-backed persistence of branch results and candidate scores
- **Hints** (`hint_cache.py`): a second, read-only cache consulted for candidate order only
- **Swarm** (`erd_swarm.py`, `erd_queue.py`, `erd_search.py`): parallel ERD precache workers
- **CLI** (`wordle.py`): interactive game interface and all user-facing commands

### Swarm reporting and queue operations

All read-only swarm inspection uses `erd_search.py view`. It provides text,
JSON, JSON Lines, optional watch, semantic word/branch selection, queue,
worker, cache, tree, hotspot, and word-progress reports. Check `view --help`
and use `SWARM.md` for examples.

`view --word-progress WORD` answers "how far along is this word, and what is
holding it up": per-response-group branch/node/time totals, which groups are
untouched, request time versus work-start time, and a completion estimate:
the longest open branch's own candidate ETA. It deliberately does not estimate
unstarted groups — see SWARM.md for why the cost model cannot rank them.

Use `erd_search.py epoch show` to inspect the active telemetry epoch. See
SWARM.md for the stopped-swarm procedure required to change it.

Queue mutations remain grouped under `erd_search.py queue`: `add`, `remove`,
`clear`, `priority`, `opener-priority`, `reset-stale`, and
`reconcile-orphaned-ownership`. The `queue` group has no read-only dashboard
commands.  `erd_search.py reconcile-opener-erds` is top-level because it writes
the cache as well as reading the queue.

### Numba is optional, and only one function uses it

`branch_cost_lower_bound` is where the swarm's CPU goes: sampled across live
workers it is 94% of run time on mid-size branches and 83% on the largest.
`_widest_split_scan` is that computation written as explicit loops so numba can
compile it, and `_widest_split_jit` is the compiled entry point — about 4.5x on
the swarm end to end, measured against the telemetry's own time-by-branch-size
distribution.

**The loops are the point.** `@njit` on the array expression they replace buys
essentially nothing (measured 0.97x–2.22x), because that expression is already
NumPy and therefore already C. Numba compiles Python loops; it cannot improve a
`bincount` call. Anyone "tidying" the scan back into array operations would
silently return the module to the pre-numba speed.

The win is memory traffic, not arithmetic: the array spelling materializes an
`(n_guesses, 243)` count array to extract a single integer. For the same reason
a cleverer scan is not automatically faster — a bitset-and-popcount version
measured *slower* than this plain tally, because its inner branch defeats
vectorization.

**`_widest_split_jit` is `None` wherever numba is absent, and that is a
supported configuration, not a degraded one.** iOS has no numba, and `wordle.py`
imports this module there to play through cached results. `_widest_split` then
evaluates the NumPy expression instead and returns the identical integer. Keep
the import guarded, keep the fallback exact, and never call
`_widest_split_scan` uncompiled in production — interpreted, it is one Python
iteration per (guess word, branch word) pair.

Tests must exercise the all-green term on a branch that **contains its own
best splitter**. On a branch whose all-green groups sit on rows that lose the
maximum anyway, a scan that ignores the term entirely still agrees with NumPy,
and every equality assertion passes against a broken kernel.

**A missing numba fails the kernel tests; it does not skip them.** Same
contract as the browser engines: without numba `_widest_split_jit` is `None`,
every comparison against it comes out NumPy-versus-NumPy, and the suite goes
green having never run the code every swarm worker executes.
`SKIP_NUMBA_TESTS=1` is the deliberate opt-out for a target that genuinely
cannot install it — reach for it to state that a run does not cover the
compiled kernel, never to get a red suite green.

For the same reason the `unit` CI job installs `-r requirements.txt` rather
than a hand-listed set, so a runtime dependency cannot be added there and go
missing in CI. The `scaling` job deliberately keeps its explicit
`coverage numpy`: every assertion it makes is a wall-clock ratio, and a
first-call JIT compile would land inside the measurement.

### dependency_wait says what a stuck worker was waiting for

`worker_time.wait_dependency_time_millis` totals the time workers spend in
`cooperative_solve` waiting on a dependency, less what they evaluate, scan and
claim while there, without saying which dependency or why.

**It is a small cost, not the largest one.** Over epoch 25 (whole sweep
queued, 2,710 worker-hours) `worker_time` charges 71.6% of worker time to
evaluation, 13.4% to scheduling, 7.0% to claiming, 3.3% to finalizing, 3.6% to
other, and
1.17% to `wait_dependency`; every other wait together is under 0.1%.  Epochs
23 and 24 agree (1.25%, 1.07%).  The 61.5% once quoted for epoch 21 was
`idle_millis`, a residual of everything the per-claim phases did not measure,
which grew through a run and reset on restart; it was never an attribution
to dependency waiting, and the partition that replaced it puts waiting at
about 1%.

`telemetry.dependency_wait` carries one row per `cooperative_solve` episode that
reached the wait loop: the dependency's spine, size and budget, how the episode
divided between claiming that branch, helping elsewhere, and being stuck, and
how it ended.

**The `blocks_*` counters say why each sleep happened.** A worker in that loop
tries the branch alone, then anywhere else, then a pair onto the branch, and
only then sleeps:

| counter | cause | reached by |
|---|---|---|
| `blocks_worker_cap` | the branch is at `MAX_WORKERS_PER_BRANCH` | raising the cap |
| `blocks_no_candidates` | nothing left to hand out | nothing the cap can do |
| `blocks_awaiting_finalize` | every candidate done, a rival finalizing | nothing the cap can do |
| `blocks_help_capped` | `MAX_HELP_RECURSION_DEPTH` forbade scanning | raising that cap |
| `blocks_other` | the dependency changed identity, or a retry ran out | nothing; it keeps the sum honest |

Those are different problems with different fixes, and a total cannot tell
them apart.

**Every sleep increments exactly one counter, so the five sum to the episode's
sleep count.** That is what `blocks_other` is for — a claim transaction can
decline for reasons with no column of their own, and dropping those would leave
`blocked_time_millis` holding time no counter accounts for. A counter that is a
partition can be audited; a counter that is a selection cannot.

**A counter counts sleeps, not time, and the sleeps are not one length.** A
help-capped sleep is a single 50 ms poll, so a worker parked for a minute adds
about 1,200 to `blocks_help_capped`, while one awaiting-finalize sleep covers a
whole wait on a rival.  Compare the counters as reasons, never as shares of
time; the time per reason is `worker_time`'s `wait_<reason>_time_millis`.  On
epoch 25, 147,279 help-capped sleeps were 0.08% of worker time, and
`blocks_worker_cap` was 1 sleep of 149,810: the cap is not what holds a
waiting worker.

**Every reason is reported by the code that decided it, never sampled
afterwards.** The two claim outcomes come from `ERDQueue.last_claim_decline()`,
set inside the claim transaction at each of its `return None` sites; the other
two are the branch condition the worker is standing in. Nothing on this path
reads live state, so no counter can disagree with the moment it describes.

**Each episode also says where its time went.**  Its row splits the episode
by the activity `worker_time` charged it to -- evaluation, claiming,
finalizing, scheduling, waiting (every named wait), other -- from the time
account's running totals at its start and end, so the six partition it the
way `worker_time`'s columns partition an interval.  An episode opened while
another is open on the same worker is `enclosed`: its time is already in the
outer row, so a total over episodes sums only the rows with `enclosed = 0`.
That split is what tells an episode spent evaluating the dependency from one
spent handing out and finalizing its bundles, which no total over
`worker_time` can, since a long episode spans many of its intervals.

That property is the design, not an optimization. **Occupancy is counted
against the claims the claim transaction is about to create, so only that
transaction can say whether the cap refused a claim** — anything reconstructing
it afterwards is reading a system that has already moved, and a holder count
from one instant beside an availability count from another does not blur the
answer, it inverts it. An episode that never reached the loop writes no row.

### Worker time is a partition

`telemetry.worker_time` holds one row per worker per
`WORKER_TIME_INTERVAL_SECONDS` (60): the worker's whole wall time over the
interval, split by what it was doing. The activity columns sum to
`interval_time_millis` exactly, so a share read from them is a share of real time.
A sum of per-candidate spans cannot give that: each candidate's evaluation
span contains every candidate evaluated inside it (a dependency wait that helps
elsewhere), so the sum counts nested work twice, and a sleep falls between
candidates, inside no span at all.

**There is no per-claim telemetry, and it should not come back.**
One row per claim was about 12 million rows a day, most of the telemetry file,
spent answering questions these per-interval and per-branch totals answer
directly.

**Each span is charged to the innermost open activity and nothing else.**
`_WorkerTimeAccount` keeps a stack; `_charged_to` puts a whole method on it
(`claim_one` and `_help_other_branch` are scheduling, `_claim_bundle` is
claiming, `maybe_finalize` is finalizing, `cooperative_solve` is
`wait_dependency`) and `evaluate_claim` wraps the engine call as evaluation.
`cooperative_solve` runs inside the evaluation of the candidate that promoted
the dependency, so without its own activity every poll of its wait loop would
be charged to that candidate as evaluation, and to its branch's evaluation
time. **Every sleep names its reason**:
`_idle_wait(seconds, reason)` charges `wait_<reason>`, so a new wait needs a
reason with a column of its own. Time no activity covers is `other_time_millis`;
durations are floored to milliseconds and `other_time_millis` takes the remainder,
so the integers partition with no rounding residue.

The same rows carry what #379 needs to test its hypothesis:
`max_heartbeat_gap_time_millis` (the longest interval between heartbeat rows
actually written, which is what stale-claim reclaim reads),
`heartbeats_deferred` (writes skipped for a checkpoint pause), and
`max_tick_gap_time_millis` with the activity it opened in. Alongside them,
`telemetry.checkpoint_pause` records every supervisor quiesce and how long it
held, and `telemetry.claim_reclaim` records every worker whose claims a
reclaim freed, with its heartbeat age at that moment.

A branch's coordination and evaluation time travel with its other costs:
`bundle_stats` records both per bundle and `branch_finalize_log` sums them per
branch, and `view --work-distribution` bands finalized branches by evaluation
time. **A branch's evaluation time is the account's own evaluation charge,
owned by the bundle being evaluated** (`activity("evaluation",
owner=bundle_id)`), never its bundles' wall time. A parent bundle's clock runs
on while its candidate helps a child branch, and restarts after a forced
member, so wall time counts the child's work twice and the forced member's
never. Owned time is the innermost charge, so the branches' evaluation times
sum to the workers' `evaluation_time_millis` exactly.

The branch view's ETA needs evaluation times while a branch is still open, so
they live on the branch's own `candidate_claims` rows (`evaluation_time_millis`,
`evaluation_bound_erd`, `branch_worker_count`), written by the transaction that
completes each candidate. Those rows go when the branch finalizes, so nothing
there accumulates.

### Priority ladders, and the fan-out they prevent

**Openers tied at one priority all become eligible at once, and the swarm
spreads across every one of them.** When a worker blocks on a dependency,
`_help_other_branch` prefers *starting an opener with no branch open yet* over
*joining a branch of the opener it is already on*: its first loop skips any
opener that already holds a **joinable** open branch and promotes a fresh one.
The guard that would stop this is a strict `priority < fallback_priority`
comparison, and ties are let through deliberately (issue #214 — a worker
blocked on an opener's only branch must be able to widen that opener). So a
flat batch of N openers becomes N simultaneously-active openers, one recruited
per blocking event, each left with a single open branch and the rest of its
response groups still pending. The signature in `view --queue` is many active
openers each showing `open=1` with dozens pending behind them.

Joinable means **open and unoccupied**. An opener whose open branches all have
workers is not covered by the join loop, so it promotes another of its own
pending branches instead of recruiting a fresh opener — the widening that keeps
one opener's response groups moving rather than starting the next opener. See
one worker per branch below.

`queue add` therefore lays openers on a **descending priority ladder**,
`--priority-step` apart (default 5), which breaks every tie so the guard fires
and the swarm finishes one opener before starting the next.

`queue add` **appends**: with no `--priority`, a batch descends from just below
the lowest priority the queue still owes work, so new work never preempts
queued work. Ladders run downward from the top of the range — that is what
leaves room beneath each batch for the next to append into. Only work still
*owed* holds the ceiling down, so a drained queue returns the full range.
`--priority` names the *last* opener's rung and is the deliberate way to jump
the queue; a request the range cannot hold is refused rather than quietly
seated lower.

**Adding an opener that is already queued changes nothing.** It keeps its
request and its rung, takes no rung on the new ladder, and is reported as
already queued; `queue opener-priority` is how it moves. `add_pending_many`
enforces this where requests are created: it looks up the opener's unfinished
request and attaches to it inside the same write transaction, so neither a
repeated command nor two at once can create a second. A queue written before
this held can still carry two unfinished requests for one opener, which is why
the readers of requests (`queue opener-priority`, the openers report) still
handle that shape.

`SOURCE_PRIORITY_MIN`/`SOURCE_PRIORITY_MAX` bound requested priorities at
0–999,999 — one rung per opener with room to spare, since the full candidate
list at step 5 occupies 75,000 values. Priorities at or above
`LEGACY_PROMOTED_PRIORITY_MIN` (1,000,000) are the legacy promoted band and
never preempt requested work.

**A claim that finds work is flat in queued openers. A claim that finds none
is linear in them.** `_BranchWorker._opener_work_candidates` is a generator
over `ERDQueue.opener_work_candidates(limit=1, after=...)`, so a claim served
by the highest-priority opener issues one bounded query and returns. That is
the steady-state case.

It is not enough to make a queue of every candidate viable, because roughly one
claim in six finds nothing. `_claim_one_uninstrumented` records every opener it
visits in `opener_work_rows`, together with that opener's open branches. When no
opener offers an unoccupied branch or a promotable pending one, the loop runs to
exhaustion and that list ends up holding every unfinished request — one cursor
query, one `branches_in_progress` and a `_promote_opener_work` attempt per
opener. The cursor does not bound this path; it is linear in queue size.

**Measured on a synthetic queue of stuck openers: 74 ms for one scan at 506
openers, 12.3 s at 14,000.** Statements are exactly `6N + 4`, and wall time is
super-linear (~N^1.29) because the queue file outgrows cache. Folded into the
observed 16.7% fallback rate, the 506-opener point reproduces epoch 17's
measured coordination share to within a percentage point without being fitted
to it; 14,000 predicts 98%, which is a swarm that does nothing but scan.

**That scan runs only when no opener has anything to offer, and a queue of
pending openers always has.** No scan selected nothing in a 393,923-claim
window of epoch 18, nor in epochs 23 and 24 (`worker_time.fruitless_scans`),
all with about a thousand openers queued or fewer.  At full depth the claim
path was measured on a copy of the production queue with every remaining
opener queued (12,276 unfinished, 609,659 live memberships, 11 Oct 2026), not
on a running swarm: its queries stayed flat, `opener_work_candidates(limit=1)`
1.1 ms and `branches_in_progress(opener_work_id)` under 1 ms.  So the whole
sweep can be queued at once.  Exhaustion is the drained or fully-occupied condition, which a
sweep reaches only at its tail; `worker_time.fruitless_scans` is what says so,
and a linear scan there costs seconds per claim at that depth.  Do not read
the flat common case as a guarantee for the whole scheduler.

**A scan that selects nothing is counted in `worker_time.fruitless_scans`**,
so the fallback rate is measured rather than inferred; its duration is already
in `scheduling_time_millis` with every other scan.

**Returning None is not the same as selecting nothing.** A scan that promotes a
branch and loses its bundle to a racing worker returns None from the short
served path, never having walked to exhaustion; `_scan_selected_work` marks it
so it stays out of the count.

### Reports and views at full-queue depth

The whole sweep queued at once is about 12,000 unfinished openers, 600,000
live memberships and as many queue rows.  Three shapes that were invisible at
a few hundred openers stopped reports there, and must not come back:

- **Nothing may count per node by scanning every node.** `_tree_layout` once
  counted each node's children that way; at 155,510 rows the overview tree did
  not finish in ten minutes.  Count once per parent.
- **A report counts in SQL, never by shipping memberships to Python.** The
  Openers report's per-word open branches come from `opener_branch_counts`, its worker
  counts from the live heartbeats (`opener_worker_counts`, a handful of rows),
  and its cross-word branch totals from one pass that reduces to one row per
  (group, branch) before counting (`branch_counts_by_group`): a
  `COUNT(DISTINCT)` per group builds a set of every branch for each.  Word lists
  go in as one JSON parameter (`json_each`), and `idx_opener_work_opener` is
  what lets them join to their requests without a scan per word.
- **`live_branch_opener_rows` stays a single-table view.** It is the right side
  of the LEFT JOIN in `active_branch_owner_rows`, and SQLite cannot flatten a
  join there: as a join it materialized every live membership to find the
  owners of a few dozen open branches, 2.5 s per read of the open branches at
  full depth against 0.2 ms now.  `TestOpenBranchOwnersAreFoundByBranch` checks
  the plan.

- **A queue report builds only its hot branches.**  `report_queue_rows`
  joins the active row, the live workers and the opener priority only for
  branches that are active, in progress or have a worker on them -- a few
  dozen.  Every other branch is queued or done and is read from its
  `pending_branches` row alone; it is counted grouped by its own status and
  paged before it meets the hot rows.  Ties break on `branch_id`, so a page
  is chosen from integers, and only the page's rows look up their key and
  count their completed candidates.  Building every branch's full row to
  count statuses and keep a page of fifty was 4-11 s per poll at 600,000
  branches; this is 0.4-0.7 s.

- **The overview's cache totals are counted on, not recounted.**  Every
  stored result is about two million rows, and counting them on each
  two-second poll cost 1.9 s.  `ScoreCache.erd_result_totals` counts only
  the rows above the highest rowid an earlier count saw, which on the
  normal path are exactly the new ones, since results are only inserted.
  The report server carries the last totals per cache file and recounts
  from nothing every `RESULT_TOTALS_RECOUNT_SECONDS`, which is how a
  repair or migration that deletes results reaches the totals.
  The Cache report's distribution of results by `max_depth` and
  `solve_budget` is counted on the same way
  (`ScoreCache.exact_result_distribution`), since a `GROUP BY` over every
  result was 2.4 s per poll; its loss rows are read afresh, because a loss
  is raised in place where no rowid mark can see it.  The report reads its
  summary and distributions from one cache snapshot so the two agree.

- **The Openers report counts a word's memberships only for its page.**
  `opener_rows` reads `opener_work` alone, and the order, the state filter
  and every grouping need nothing more.  `opener_branch_counts` then counts
  memberships for the words shown, for the active words (the default order
  places them by their latest finished branch), and for every word only when
  the order is by branch counts or ERD.  The cross-word totals are a real
  total and still dedupe every matched membership, but in one pass: the
  smaller groups are counted from the branches their own words hold, and the
  largest is the whole less what only the others hold.  Those counts reach
  Python as one row per pair of group bitmasks, never as memberships.  The
  whole report reads one snapshot (`ERDQueue.begin_read_snapshot`): read
  separately, a word finished between listing and counting has no counts,
  and a difference taken across two moments can report more open branches
  than branches.  Counting every word
  and every group from every membership was 4.0-4.9 s per poll at 9,400
  unfinished openers; this is about 0.8-1.2 s, most of it that one pass.

- **A tree page reads only its own words' branches.**  A page groups a
  node's children by guess word, so it is chosen from the distinct words
  beneath the node -- at most the vocabulary, however many branches sit
  under them -- and only the page's words have their branches reduced in
  SQL, to a row per child (`report_tree_child_words`,
  `report_tree_child_nodes`).  A cold row is one step, its opener and
  pattern, so it can stand only directly under the root and is reached
  through its opener column, never through a path computed for each of
  them.  Building every node from every matched row to keep one page was
  30-35 s per request for the root at 600,000 branches; this is about 1 s.
  The two reads share one queue snapshot.

- **A filter's counts come from the aggregate the report already runs.**
  Each status checkbox shows how many items checking it would list: its
  facet counted under every filter but its own.  The queue's status
  summary is one `GROUP BY (branch_status, branch_worker_status)`, so it
  runs with both status conditions lifted, and the summary and every
  facet are reduced in Python from its seven rows at most.  Lifting the
  status filter makes an in-flight view count the cold branches, about
  0.3 s at full depth; the Overview offers only the in-flight statuses
  (`facet_statuses`), so it never does.  A report that lists rows
  already in memory -- a word's response groups, the openers -- counts
  them before its status filter.
  The Workers report counts workers, not branches, and reads only the
  branches its workers are on (`branch_keys`), so checking `done` costs
  what checking nothing does rather than a pass over every done branch.

### The coordination window feeds the publish threshold

`_BranchWorker._last_claim_complete` is the origin of the **coordination
window**: a claim's coordination is the span from the previous claim's
completion to its own, less its evaluation. It feeds `_coord_ema`, which
`_publish_threshold` reads on every promotion decision, and
`bundle_stats.coordination_time_millis`, which carries it to the branch's finalize
row. It restarts at every wait, after every finalize, and around a helped
sub-branch, through `_restart_coordination_window`, because none of those spans
is the cost of handing work from one claim to the next.  A bundle's two-level
prune moves the window past itself for the same reason: it is evaluation,
already charged as such, and the next evaluated candidate would otherwise
count it a second time -- wholly so after a bundle the prune empties.

Three costs on that path are already removed and must not come back.
`_claim_paired_branch` rewalks the branches the main loop recorded instead of
re-reading them. It passes `sweep_finalize=False`, because the main walk already
swept those same branches for finalization and a repeat sweep costs a done-count
query per branch to find what the first already found. And
`_claim_active_branch` defers `decode_subset` and `WorkContext.from_branch_row`
until a branch is actually claimed or finalized, because at sweep scale most
rows it walks are rejected on occupancy and a rejected row needs neither.
Together these take statements per opener from 8 to 6 and the 506-opener scan
from ~104 ms to ~70 ms.

**Reusing the recording is not the same as assuming nothing changed.** Other
workers run while the scan does, and an exhausted scan is the long one, so the
branches it walked first were judged against the oldest information it holds.
`_claim_paired_branch` therefore re-reads *occupancy* — one query — and when the
refreshed map differs from the one the scan opened with, it walks the recording
for a branch nobody holds before it walks it for one to join. A branch another
worker finished is free work, and free work outranks every pairing. The gate
matters: without it that extra walk runs on every exhausted scan to find
nothing. A branch another worker *opened* mid-scan is not in the recording at
all; it keeps its place in the queue and is taken at the next claim boundary,
where selection runs from a fresh read.

**The budget a caller intends to evaluate at is a precondition of the claim
transaction**, checked against `active_branches.budget` in the same read that
already checks status, so the guard costs no query. A finalized branch can be
re-created at another budget under the same opener work — the same answer set
reached by a second spine of a different length — so any caller holding an
`active_branches` row read earlier may be describing a branch that no longer
exists. Ownership and priority both survive that re-creation and so catch
nothing; without this check the claim succeeds and the candidates are evaluated
at the old budget while being reduced into the new branch. A row whose stored
budget is NULL predates the column and is admitted, matching how callers derive
a budget from the spine for those.

The shape to avoid elsewhere is a scan that returns *all* unfinished openers
and loops over them on every claim — that spelling measured 0.6 ms per claim
at 64 openers and 157 ms at 15,000, and reintroducing it on the served path
would be invisible at batch sizes of a few dozen and fatal at sweep scale.
`opener_work_candidates` accepts `limit=None` for exactly one reason: operator
commands want every matching request and are not on the claim path. Do not
call it that way from a worker.

**A cursor walk must stop where its filter stops matching.** The cursor is
one query per row, and each query scans the priority index from the top
rather than seeking to the cursor, so walking every queued opener is
quadratic: 34 s at 8,960 openers.  `_help_other_branch` once skipped openers
below its priority gate with `continue`, and since nothing after the first
such opener can pass, a blocked worker read the rest of the queue for
nothing, ticking no heartbeat, and lost its claims to stale reclaim (#379).
A worker silent for `STALL_REPORT_SECONDS` logs its own stack
(`_StallWatchdog`), so the next such loop names itself in the worker log.

### One worker per branch

**Two workers on one branch is a loss at production vocabulary, not a gain.**
They evaluate candidates against a stale `best_erd` ceiling and explore subtrees
a sequential best-first search prunes. Measured on a 296-word production branch
at the full candidate list: six workers took 955.4s against 584.9s for one, on
1.79x the nodes. Spreading the same six one-per-branch drained six real branches
2.29x faster than ganging them.

The effect is **regime-dependent, and candidate count is the lever** — room to
run ahead of the ceiling. Below ~3,000 candidates concentration genuinely wins
(1.82x at 230); above it, it loses (0.79x at 3,062). Production runs at 14,855,
so a fixture built at test scale will show the opposite sign. That is why
`TestSingleBranchDoesNotConcentrateWorkers` fixes `_BASE_CANDIDATES` above the
crossover, and why it asserts structurally rather than on the clock.

Work selection therefore takes an unoccupied branch first, promotes one of the
current opener's pending branches next, and only pairs a second worker onto an
occupied branch when nothing anywhere is free. Never a third.

**Occupancy is unfinished claims, never heartbeats.** A `done = 0`
`candidate_claims` row *is* a worker on that branch: it is written by the same
transaction that hands out the bundle, so a branch reads as taken the instant it
is taken. Heartbeats are reporting state — they lag by design (a worker writes
one only once it is already evaluating), so at startup every worker would read
every branch as free. `worker_counts_by_branch` is for `status` and the reports;
`claim_holders_by_branch` is for scheduling.

**The cap is enforced in the claim transaction; the filter is an optimization.**
`claim_next_bundle` re-counts holders inside its `BEGIN IMMEDIATE`, which is what
makes the cap hold when several workers pick the same branch before any has
claimed it. Filtering the candidate list first changes no outcome — it saves
opening a write transaction against each occupied branch. Do not remove the
transaction check on the grounds that selection already filtered.

**Occupancy needs no liveness test of its own.** A crashed worker's `done = 0`
rows are freed by `reclaim_stale_claims`, by `reclaim_claims_of_worker` on a
supervised respawn, and by `recover_active_branches` at restart — so a branch
nobody is working drains to zero holders through paths that already exist. A
worker that simply finished its bundle leaves no unfinished claims at all, which
is how a partly-solved branch resumes: sequential hand-off over a branch's life
is normal, and only *concurrent* occupancy is capped.

### A branch's exact results are keyed by scope

A branch has two kinds of exact result and they are separate facts: the
**unrestricted optimum** in `branch_best_by_policy`, and one **budget-specific**
result per budget in `branch_best_by_policy_and_budget` (keyed by
`(branch_key, policy, answer_list_id, solve_budget)`).  Both can be right and
differ, so neither table's write may displace the other's.

Read through `ScoreCache.read_for_budget`, never `read_with_depth`, when a
budget is in play: the unrestricted result wins when its `max_depth` fits the
budget, and only otherwise does the result solved at *exactly* that budget
apply.  `wordle_engine._cache_reuse` stays the single statement of the rule;
`read_for_budget` only selects which result to put to it.  The memory mirror is
keyed by scope for the same reason the tables are.

**A second exact result at a scope already stored does not replace it** — it
is returned, and the caller adopts it before reducing anything.  `max_depth` is
ancestor-visible, so a solver that kept its own worst case would hand its
parent a value the stored child does not support: the same inconsistent
ancestry, reached without an overwrite.  `_solve_subset` therefore takes
`write`'s return value rather than its own locals.  A second result that
disagrees on *cost* cannot be reconciled by adoption and raises
`CacheWriteConflict`.

**Sameness is `exact_results_agree`: equal cost AND equal `max_depth`.**
`import_cache` states the same rule in SQL to compare whole tables; a merge
cannot adopt, because the incoming ancestors are already reduced, so it refuses
instead.

**Creating the row is the check.**  `write` inserts with `ON CONFLICT DO
NOTHING` and reconciles only when the insert finds the scope taken; a read
followed by an insert leaves a window two workers both pass through, and the
loser's write would displace a result an ancestor had reduced with neither
noticing.  The reconciliation reads through `_read_stored_row`, never the
session mirror, which can predate the other writer.  Anything else that
invalidates a branch clears the mirror by matching the branch, not by the
scopes some earlier query happened to list.

Only `branch_best_by_policy` is the "one row per branch" table.  Any count,
report, or query that means branches must not union the two: a branch with
results at three budgets is one branch.

### A candidate's own ERD is derived; an opener's is stored

A branch result is a certificate; a **candidate's** ERD at a branch is an *ERD reduction*
over the results of that candidate's response groups, and the two are not
alike.  `report_model.reduce_candidate_erd` is the only thing that produces
one, and it produces it on every read from the group facts the caller has
already materialized.

The reason is that a reduction has no way to defend itself.  It asserts "every one
of my response groups is an exact result", and every path that deletes a branch
result — a repair, a reverification, a `queue add --delete-erd-cache` — would
falsify that assertion silently.  A stored reduction is keyed by the *parent*
branch, so given a deleted child there is no way to ask which reductions read it; a
reverse index would cost up to 243 rows per reduction, and a generation counter
would invalidate everything on each deletion anyway.  Deriving costs less than
either: the callers already hold the rows, so a reduction is arithmetic over memory
(measured at ~40 µs per candidate across the whole vocabulary), and the report
then describes the cache as it actually stands.

**A reduction must select each child at the budget the parent would use.**  Callers
read group facts through `report_branch_states` at the branch's own
`group_budget`, which applies `_exact_row_for_budget` and the same reusability gate `read_for_budget`
does.  A child whose only exact result was solved at some other budget arrives
as `missing`, and the candidate reads `pending` — never reduced in.

Do not reintroduce a durable memo keyed by branch, and do not add one to
`EXPORT_TABLES`/`TABLES`.

**An opener's reduction is stored, by the worker that finishes the opener.**
`opener_erd_by_policy` holds each finished opener's own ERD: one row per
candidate word, bounded at the vocabulary rather than at every (branch,
candidate) pair the dropped `candidate_erd_by_policy` was keyed by.  The worker
whose branch finalize resolves an opener's last branch reduces its response
groups, stores the row, records the completion timing, and only then marks the
opener done (`_BranchWorker._complete_openers`).  That order is forced: the
queue and the cache are separate databases with no shared transaction, so
flipping first would leave a window in which an opener is done with no ERD.
A failure before the flip leaves the opener not done, which is true, and
each worker's look over every request between claims, about once a minute
(`_BranchWorker._complete_stranded_openers`), offers it again.  A finalize
itself asks `ERDQueue.openers_ready_to_complete` only about the requests owning
the branch it resolved: it holds the write lock, and asking about every request
there cost 58 ms per finalize at full-queue depth.  `ScoreCache.write_opener_erd` raises on a failed write, disk errors
included, because the flip is conditioned on the row existing.

An opener is done when no further computation is needed on it, which in
practice means its ERD is stored.  Two workers finishing an opener's last two
branches together can both reduce it; the reduction is a pure function of cached
results and the row is replaced with identical values, so the repeat is
harmless and is deliberately not locked against.

A repair, a reverification or a `queue add --delete-erd-cache` is an
exceptional event and owns its own surgery on the rows it falsifies; nothing
on the normal path is shaped around it.  `erd_search.py reconcile-opener-erds`
stores the ERD of any done opener that has none, which is also how openers
finished before this was so are brought in.

**The leaderboard is an ordered read of those rows.**  `idx_opener_erd_rank`
covers the ranking's own sort key, `(erd, max_remaining_depth, opener)`, so the
ranking is a walk of the index and a `limit` stops it early.  Measured: 4.0 ms
at 1,052 rows, and 41.9 ms at a synthetic 14,855 (13.6 ms with a limit of 200).
The build it replaced reduced every opener's response groups on every request
-- about 1.4 million of them, ~14 s on the production cache, and a quarter of a
gigabyte of strings held between builds -- to answer a question the swarm had
already answered once per opener.  Candidates with no stored ERD are counted as
pending; the leaderboard has no `infeasible` count, since no opener has ever
been infeasible and one would be done with no row, which a display can show
when it first happens.

**An opener's position is read the same way.**  `ScoreCache.opener_standing`
answers "where does TARSE stand" from two counts and two bounded seeks over the
same index (0.018 ms against 2.3 ms at 14,855 openers).  The opener's own row
is excluded from every one of those queries, so it is placed among the others
and cannot be counted past itself, and all four reads share one snapshot
because the swarm stores a row whenever it finishes an opener.  A named
opener's card reads its one row and partitions the answer list for its
response-group breakdown; it never reads the ranking.

**An opener's stored ERD is the authoritative answer, and the rule above is
about a different table.**  What #288 dropped was `candidate_erd_by_policy`, a
reduction keyed by (branch, candidate): an unbounded set whose dependencies
could not be enumerated, so a deleted branch row falsified reductions nobody
could name.  `opener_erd_by_policy` holds one row per opener and depends only
on that opener's own top-level groups.  Do not read "a reduction cannot defend
itself" as covering it: computing an exact ERD for every opener is what the
swarm is for, and the exceptional operation that deletes those groups deletes
the row with them.

Its rows are keyed by answer list and carry no candidate-list identity, because
the candidate list is the fixed vocabulary every queued opener is drawn from.
Changing that vocabulary is an exceptional operation, and it clears the table
(`ScoreCache.delete_all_opener_erds`) and runs `reconcile-opener-erds` itself;
the leaderboard does not filter against the list on every read.

`opener_erd_by_policy` is local to each machine and travels in neither
`EXPORT_TABLES` nor `TABLES`: it is derived from branch results the export
already carries, and each machine's swarm stores its own.

**Each completion is also kept, and never replaced.**  `opener_erd_by_policy`
holds an opener's result as it stands now, and is replaced whenever the opener
is solved again.  `opener_erd_history` holds one row per completion, written in
the step that stores the ERD, before the opener is marked done.  That step is
`erd_swarm.store_finished_opener`, and both a worker and `reconcile-opener-erds`
finish an opener through it, so neither can mark one done without the record.
Each row holds the exact
total guesses over the answer count (unreduced, so a difference of one is one
guess across every answer's game), the worst case, and when: the last finalize
among the opener's own branches made since its latest request, or that request
itself when there is none.  That is how a
second sweep says whether an opener's result changed, and by how much.  A
completion is keyed by its time, so two workers recording one completion agree
and the second changes nothing; the same completion with another result raises
`OpenerHistoryConflict` rather than rewriting what was observed.  The leaderboard
lookup shows an opener's history with the change at each step, and the ranking
counts the openers whose completions disagree.  The table is history and
nothing else: no solve, ranking, cache reuse or export reads it, and like
`opener_erd_by_policy` it stays on the machine that wrote it.  It lives in the
cache rather than the telemetry file because telemetry is per-sweep and is
discarded between sweeps.

**The obsolete `candidate_erd_by_policy` is dropped on every writable open, not
once behind a migration flag.**  A process running code from before the table
was removed recreates it, and a one-shot migration that has already recorded
itself as done never looks again — which is exactly what happened on the
production cache, where the table reappeared after its migration was marked
complete.  The check is a `sqlite_master` lookup, so carrying it permanently
costs one indexed read per open.

### The report server writes no table

A report server reads. If a value needs computing and persisting, something
upstream computes it -- the swarm, at the moment its inputs are complete -- and
the report server reads the result. Enforce this structurally rather than by
classifying values: the report server opens the cache read-only, so a write it
attempts has nowhere to land.

"Is this a record or a memo?" is not a usable test. An opener's ERD is a derived
quantity like any other; computing it discovers a value that already exists. The
rule is about *who does the work*, not what kind of value it is: a report that
computes and stores on the way to answering makes its latency depend on the
store being cold, and makes a poll-driven page the thing that keeps the data
current.

Every `ScoreCache` a report opens goes through `report_model._open_report_cache`,
which states the rule once. A read-only cache refuses a write, and
`write_decomposition` returns without storing: a guess's partition of the
answers is a pure function of its key, so a reader that finds it missing
recomputes it in memory and leaves the file to a writer. A read-only open also
refuses to create the file, so a mistyped path reports a cache error instead of
an empty cache.

Exceptions are possible, and they are to be discussed and chosen, not drifted
into.

### A hint cache names a word and nothing else

`--hint-cache` opens a quarantined historical cache alongside the live one.
Its rows were produced by earlier solver versions, so they are descriptive
history, not certificates: a historical row may put its word first in a
branch's candidate order, and may do nothing else.  It is never an exact hit,
never a reduction input, never a ceiling, never a loss, never a queue-admission
answer, and never an export source.

`HintCache` is the whole interface, and the guarantee is structural rather
than procedural: its queries select `best_guess` alone, so no stored ERD,
`max_remaining_depth`, or `solve_budget` has a path out of the module.  Do not
widen them, and do not hand the historical file to anything that takes a
`ScoreCache` — that type has `read_for_budget`, and any caller holding one can
take an exact hit from it.

The artifact is opened `mode=ro&immutable=1`, which is stricter than
`read_only=True` on a `ScoreCache`: plain `mode=ro` still touches the `-shm`
sidecar.  `immutable=1` in exchange ignores an uncheckpointed WAL, so the open
refuses a nonempty `-wal` instead of silently reading a stale snapshot.

The hint is applied at two levels, and both ask at the branch's own budget so
the artifact's budget-specific rows are not passed over.
`wordle_engine._hint_first` runs inside the recursion, on the budget the frame
is solving at.  `_BranchWorker._hint_first_in_order` runs on the swarm's branch
packing order, on `active_branches.budget` — written once by `create_branch`,
never updated, and refused to a joiner at a different budget, which is what
keeps `claim_next_bundle`'s shared `pack_cursor` indexing one stable order.
`_packing_stats_cache` is keyed by `(branch_key, budget)` for the same reason:
a finalized branch can be re-created at another budget, and the order left
behind describes the old one.  Both sites are ordering; neither can change an
optimum.

**The hint must reach every frame, not just the entry one.**
`_solve_subset` passes `hint_cache` to `evaluate_candidate` in its candidate
loop as well as forwarding it into the sub-branch recursion.  Dropping either
leaves deeper frames unhinted while every result assertion still passes, so
`test_descendant_frames_get_their_own_ordering_hints` asserts on the branch
sizes actually looked up.

**Hint counters come in two populations and must not be mixed.**
`hint_lookups`/`hint_hits`/`hint_accepted`/`hint_rejected` count *lookups* from
both sites — a cooperative branch is looked up once per worker that computes
its packing order — so they give coverage and legality rates, never branch
counts.  `hint_inline_placements`/`hint_inline_wins` are the separate
same-population pair: one worker owns an inline `_solve_subset` frame from
placement to winner, so their ratio is meaningful.  A cooperative branch's
winner is decided once, at finalize, and is recorded per branch in
`branch_finalize_log.hint_was_winner` — never added to a process counter that
several workers each contributed placements to.

### An expensive report is rebuilt on its own event, not on the poll

`report_client.html` polls every two seconds. A report whose answer changes
only when something upstream finishes should be served from a cache that
revalidates rather than rebuilt per poll: the leaderboard is an ordered read of
stored rows, but its encoded body is hundreds of kilobytes at full vocabulary,
and re-encoding it for every client every two seconds is work with no new
answer in it.

`REVALIDATED_REPORT_KINDS` names the reports served from a cache that
revalidates instead of rebuilding. A kind belongs there only if its answer is a
function of something the signal covers. **The queue-backed reports are
deliberately excluded**: their subject is what the swarm is doing right now, so
serving one a minute old would make a liveness dashboard report a liveness it
no longer has. Caching them would be cheap and wrong.

`report_model.opener_completion_signal` is the signal: two indexed counts over
`opener_work` where `state = 'complete'`, about 0.14 ms. It moves exactly when
an opener finishes, which is what grows the leaderboard's answer. A worker
stores an opener's ERD before it marks the opener done, so by the time the
signal moves the row it announces is already there.

**The obvious signal is a branch-result watermark, and it does not work.**
`MAX(updated_at)` over the branch tables is the conservative choice — it cannot
miss a change — and it is useless here, because it covers every branch written
at any depth. Measured on the production swarm: the watermark changed **189
times in 180 seconds** (median gap 1.0 s) while openers completed about **once
every 27 minutes**. A signal that fires faster than the poll interval caches
nothing. Do not reach for the watermark again without re-measuring that ratio;
a 90-second sample taken during a quiet stretch shows zero changes and reads as
a green light.

The signal is a hint and never an answer: a rebuild reads the stored rows, so
a stale signal costs freshness and never correctness. It is also not
exhaustive — a repair, a reverification or an import changes the cache without
completing any queue work — so
`REPORT_CACHE_MAX_AGE_SECONDS` bounds how long such a change can go unnoticed.
That age is a backstop for the rare case, not the mechanism. A signal that
cannot be read at all returns `None`, which must be treated as "assume
changed": serving a cached report on no information asserts a freshness the
server cannot support.

The encoded body is cached alongside the report, because re-encoding the
ranking on every poll is its own cost once the read is cheap.

### Completed work has two records, and they can disagree

"Already solved" is answered by the **permanent cache**
(`ScoreCache.report_branch_states`, budget-aware), never by the queue and never
by telemetry. The queue is consulted only to report new-versus-already-queued.

But the queue keeps its own record: a finished branch holds a `done`
`pending_branches` row, and `add_pending_many`'s UPSERT carries priority
forward without touching `status`. A branch can therefore be absent from the
cache and still unclaimable, which is the seam any "recompute this" operation
has to close on **both** sides.

**Liveness lives in `active_branches` + `candidate_claims`, not in
`pending_branches.status`.** `create_branch` accepts any branch key regardless
of pending status, so a branch finished for one request can be re-promoted as
another request's descendant and hold live claims while its pending row still
reads `done`. Any guard deciding "is a worker using this?" must read the active
row; the queue status alone will delete claims out from under their owner.

### ERD-prune provenance

Use **one-level ERD prune** for a candidate completed by the vectorized
closed-form candidate bound, and **two-level ERD prune** for a candidate
completed by the response-group `BranchFloorTable` bound. Reports must show
these as separate metrics wherever candidate-prune completion is displayed.

The SQLite names `bulk_done_candidates`, `bulk_done_bound`, and the historical
`claimed_by = 'bulk-elimination'` value predate that vocabulary. They remain as
legacy storage and compatibility names, not user-facing terminology. Existing
`bulk-elimination` claims are one-level ERD prunes. New claims use
`one-level-erd-prune` or `two-level-erd-prune`, and the legacy aggregate remains
the sum of both provenance-specific counters. Do not rename the legacy columns
without a separate compatibility migration.

---

## Anchored vocabulary

These terms have precise meanings throughout the codebase. Use them
consistently and do not substitute synonyms.

| Term | Meaning |
|---|---|
| **guess** | A word actually played as a turn in the game. |
| **candidate** | A word under evaluation during search — not yet played. A
candidate becomes the guess when it wins. |
| **branch** | The remaining answer words after a guess + response. Identified
by a (guess, pattern) pair at each level. |
| **spine** | The sequence of (guess, pattern) pairs played to reach a branch:
one *path* to it, not the branch itself. The same branch — its remaining answer
set — can be reached by multiple spines, and those spines may be of different
lengths. |
| **opener** | A candidate word selected as the first guess of the game. Every
word the swarm sweeps is queued as an opener. |
| **opener work** | A queued request to solve one opener's whole tree at a
priority, and the ownership every branch in that tree inherits. An opener has
at most one unfinished request: adding it again joins that request, and only a
finished opener queued again gets a new one. It answers "who asked for this
branch?", never "where is it?" — position is the spine's job. |
| **ERD reduction** | Combining the exact results of a node's response groups
into that node's own ERD: one level of the recurrence evaluated over cached
results rather than by searching. As a verb, to *reduce* an ERD. Never "fold",
which this codebase uses only for running aggregates and checkpoints. |

**An opener is an opener by construction, not by convention.** `queue add` is
the only path that creates a top-level request, and it hardcodes `branch_budget
= GAME_GUESSES - 1`; with the invariant `budget + guess_depth = GAME_GUESSES`
that fixes `guess_depth = 1`. There is no `--spine` flag. A word queued at any
other depth is not an unused-but-valid state — it is unrepresentable, because
the recorded budget would assert a `guess_depth` the spine contradicts.

A descendant inherits its opener and the opener's response pattern from its
parent unchanged, so a branch four levels deep still names the opener that
requested it; the guess at the root of *that* branch appears only in the spine.

**Legacy naming.** Tier B (#280) renamed the Linux-only queue identifiers and
schema — `erd_queue.py`, `erd_swarm.py`, `erd_search.py`, `report_model.py`,
`report_terminal.py`, and their tests — from `source_*` to `opener_*`. Tier C
(#281) did the same for the phone-shared cache: `cache_sqlite.py`'s
`completed_source_summaries` and `root_response_group_summaries` tables,
their `source_word` columns, and every caller now read `opener`/
`completed_opener_summaries`/`opener_response_group_summaries`. The rename is
a migration (`ScoreCache._rename_source_summaries_to_opener`), not a
find/replace: it runs once per database, guarded by `schema_migrations`, and
fails loudly if it ever finds both an old- and new-named table present at
once (a half-applied prior run) rather than guessing which copy holds the
good rows. One `source_*` spelling remains deliberately: `report_model.py`'s
branch/membership JSON output keeps the wire key `"root_pattern"` even though
the field is read internally from the renamed `opener_pattern` column —
`report_client.html` reads that exact key and is outside Tier B's rename
scope, so the key name is a deliberate compatibility exception, not a
leftover.

Do not introduce new `source_*` names anywhere else; read every other
`source_*` spelling you encounter as a bug.

The phase boundary between candidate and guess is explicit in the code:
```python
for i, candidate in enumerate(candidate_list):
    status, cost, md, floor = evaluate_candidate(branch_words, candidate, ...)
    if cost < best_erd:
        best_guess = candidate   # ← candidate becomes the guess here
```

### Depth and budget

The guess axis is **remaining depth** (guesses still needed under optimal play),
viewed four ways. A bare `depth` is forbidden — always qualify it.

| Term | Meaning |
|---|---|
| **guess_depth** | Guesses already *played* to reach a branch — the number of
guesses on its spine. Root (no guess) = 0; a one-guess seed = 1. The source of
truth. |
| **budget** | *Allowed* remaining depth (the cap). The only quantity the ERD
recurrence reads; each level spends one. |
| **ERD** | Expected remaining depth — the mean line length; the objective
(`cost` / `best_erd`). |
| **max_remaining_depth** | Maximum remaining depth — worst-case line length.
Feasibility gate (solvable iff `≤ budget`) and cache-reuse key (reusable at any
`budget ≥ max_remaining_depth`). |

The Wordle game must be solved in three guesses to win. In the code,
`GAME_GUESSES = 6` is the root's budget.  Invariant at every node: `budget +
guess_depth = GAME_GUESSES`, so `guess_depth = GAME_GUESSES − budget`.  ERD and
`max_remaining_depth` are the mean and max of the same per-answer distribution.

---

## Naming rules

**Use full names. Do not abbreviate identifiers.**
- `max_group_size`, not `max_grp` or `grp`
- `candidate_list`, not `cand_list`
- `branch_words`, not `branch_wds`
- `entropy_gain`, not `ent`

**Acronyms and initialisms keep uniform casing in identifiers.**
Neither an acronym (NASA, POSIX) nor an initialism (ERD, SQL, HTML) is an
ordinary word. When embedding one in a PascalCase or UPPER_CASE identifier,
preserve its casing as a unit — do not title-case it.
- Correct: `ERDQueue`, `SQLCache`, `HTMLParser`, `MPIWorker`, `NASAFeed`, `POSIXPath`
- Wrong: `ErdQueue`, `SqlCache`, `HtmlParser`, `MpiWorker`, `NasaFeed`, `PosixPath`. These misrepresent the acronym/initialism as an ordinary word
- Correct: `ScoreCache`, `BranchWorker`. Score, Cache, Branch, Worker are ordinary words, not acronyms
- Correct: `erd_policy`, `sql_query`, `posix_path`. Snake case variables and parameters that use lowercase uniformly are proper and do not misrepresent anything.

**Names must include all essential context.**

Be careful to consider context when choosing a name. Picking a bound without
naming what it bounds hides context. Choosing an optimization strategy that
omits what is being optimized hides context.

The clearest violation of this rule in this codebase's history was
`ScoringMethod.MINIMAX`. `MINIMAX` names an optimization strategy (minimize the
maximum) but omits what is being minimized — the **group size**. Without that
context, the "minimax" name is uninterpretable. The proper term in this case is
"max group size". The name of the optimization strategy cannot omit "group
size". `MINIMAX` is now only a legacy SQLite key in migration code. Never
introduce it elsewhere.

The same principle applies everywhere: a name must be self-describing without
external context.

**A duration names the time it measures, and keeps its unit.** A name that
ends in a bare unit says how a quantity is measured and never what it is:
`wall_millis` could be anything counted in milliseconds. Name the quantity and
the unit: `wall_time_millis`, `coordination_time_millis`,
`wait_dependency_time_millis`. A configured span names what kind of span it is
(`ARRIVE_DURATION_MILLIS`, `STUCK_REQUEST_TIMEOUT_MILLIS`,
`CLIENT_POLL_INTERVAL_MILLIS`), and `duration_millis` already names the time.

The unit stays because durations here are kept in both seconds and
milliseconds, and they meet: reports divide millisecond totals by 1,000 before
formatting them beside second-based windows. A bare `coordination_time` leaves
the reader of a column, a JSON key or a SQL query no way to tell whether to
divide, and a wrong guess is off by 1,000 while still looking plausible. A bare
`_time` can also read as a timestamp, which this codebase names `_at`.
`test_every_schema_names_its_time_quantities` refuses a bare-unit column.

**Scoring method names** — use these and no others:

| Enum | SQLite key | Short display | Long display |
|---|---|---|---|
| `MAX_GROUP_SIZE` | `max_group_size` | `max-grp` | `Worst-case group size` |
| `ENTROPY_GAIN` | `entropy_gain` | — | `Entropy gain`
| `WEIGHTED_AVG` | `weighted_avg` | — | `Weighted avg group size` |
| `PROB_FINISH` | `prob_finish` | — | `P(finish next turn)` |

Do not use `minimax`, `max`, `group`, `g-max`, `wt`, or other shorthands for
`MAX_GROUP_SIZE`. The word "group" alone refers to a group of words. It has no
meaning as a number; its use as one would ambiguously refer to count, size, or
identity.

**Response partitions** are "response groups" (the sets of answer words that
produce the same response pattern to a given guess). Do not call them
"subgroups" — that was old vocabulary for what is now "branch."

**A longer spine is not a "nested" one.** A spine is a sequence of (guess,
pattern) pairs; how many it holds is its `guess_depth`. `SCOPE -y--- LUBES` is
a spine at guess_depth 2, not a word nested inside a spine — nothing is
contained in anything. Say "a spine of more than one guess", "a deeper spine",
or name the `guess_depth` outright.

---

## Display conventions

### Integers carry comma separators

Unless separators would mislead, every integer shown to a user is rendered with
thousands separators: `571,359`, not `571359`. This holds in the web client, the
terminal renderer, and CLI output alike.

Separators mislead when the number is an identifier rather than a quantity —
epoch numbers, branch ids, worker ids, ports, years. Those stay bare.

The web client already formats correctly wherever a number reaches `metric()`
or `labeledFacts()`, because `valueOrDash` routes integers through
`formatInteger`. The gap is string concatenation, where a raw number is glued
into a sentence:

```javascript
// Wrong: renders "Shown 1170 of 14855 matched"
"Shown "+shownRows.length+" of "+matchedRows+" matched"
// Right
"Shown "+numText(shownRows.length)+" of "+numText(matchedRows)+" matched"
```

In Python, use the `:,` format spec (`f"{count:,}"`).

### A count agrees with its noun

Never hedge a plural: `1 branch`, `3 branches`, never `branch(es)` or
`word(s)`.  The count is known when the line is printed, so print the word that
fits it, and make the verb agree too (`1 branch is`, `2 branches are`).
`wordle_ui.count_noun(count, singular, plural)` returns the count with
separators and the agreeing noun; it is importable from everywhere, since
`wordle_ui` imports nothing.  Where no count is involved, rephrase rather than
hedge: "every pattern of each word", not "all patterns for the word(s)".

### A number never wraps away from what it counts

Wherever text can wrap, a line may break between words but never between a
number and the word or unit after it: `8,671 branches evaluating` may break
after `branches`, never before it, and `845 seconds` never breaks at all.  The
space there is a no-break space (` `), not an ordinary one.

The web client's `countNoun` already joins its count to its noun that way, so
a count it renders is safe.  Text that glues a number to a word by hand must
write the ` ` itself; an ordinary space renders identically and fails only
on a narrow screen.  A duration rendered as a single token (`14m`, `1.0h`) has
no space to break.

### Dates run day, month, year

`1 Aug 2026`, never `Aug 1, 2026`. The American form orders the fields
little-endian then big-endian within one date, which reads as neither. Times go
with it on a 24-hour clock: `1 Aug 2026, 05:06:53`.

In the web client this is the `en-GB` locale — never the viewer's default,
which is American on the machines this runs on:

```javascript
new Date(seconds*1000).toLocaleString("en-GB",{dateStyle:"medium",timeStyle:"medium"})
```

A fully big-endian format is also fine where one already reads well, which is
why the terminal renderer's `%Y-%m-%d %H:%M` stays as it is. Only the mixed
ordering is ruled out.

---

## Comment style

**Describe what the code is, not how it got there.**

Do not write comments that narrate history, explain renames, or reference prior states:
```python
# Bad: was renamed from foo to bar because of X
# Bad: previously used subset_key, now branch_key
# Bad: this replaces the old approach of ...
```

Write comments that describe current behaviour and non-obvious invariants:
```python
# Good: a worker that has heartbeat within the timeout is never reclaimed
# Good: each sub-branch of size k costs >= 2 - 1/k (admissible lower bound)
```

**Migration code is the only exception.** In `_ensure_schema`, comments may
name old table/column structures because a reader needs to understand what
legacy databases look like. Even there, describe what the old structure *is*
(so a reader can recognise it), not the sequence of decisions that led to the
rename.

**Do not comment things that are obvious from the names and types.** A comment
that restates what the code clearly says adds noise without value.

Do not use meta language. Do not refer to things that a cold reader would not
presume. A cold reader does not have access to your context, so do not write
comments with references to information in your context.

---

## Errors are for the exceptional, not the routine

Do not model an expected, recurring state as an error. A raised exception, an
error return, or an HTTP error status (4xx/5xx) is a claim that something went
wrong — reserve it for cases that genuinely did. When a normal lifecycle
transition starts surfacing as an error, the fix is to make the normal path
return a normal result, not to teach the caller to treat the error as success.
Swallowing an exception or an error status to keep going on a routine path is a
red flag: it means the wrong thing is raising.

The clearest example in this codebase's history: a finalized branch could no
longer be resolved by its queue *reference* (a one-way hash the queue must
invert), so the report server answered `404` — and a first attempt "fixed" the
resulting client breakage by catching the `404` and rendering it as though it
were a normal report. That conflates a transport failure with an application
state. The real fix pinned the branch view to its *spine*, which resolves from
the answer list with no queue dependency, so finalization returns an ordinary
`200` and `404` again means only what it should: a reference that never
resolved.

Prefer designs where the common case cannot raise.

---

## Look at the repository before you start

**Run `git status` and `git branch --show-current` before making any change.**
The checkout is shared and another agent is frequently mid-task in it. Read
that state first: it is evidence about who else is working, and it costs
nothing to check before you have edits of your own tangled up in it.

Treat any of these as another agent at work:

- The current branch is not `main`.
- `git log origin/main..HEAD` lists commits, pushed or not.
- The working tree is dirty with changes you did not make.
- Recent commits carry a `Co-Authored-By` that is not yours.

**When any of them holds, work in a `git worktree` instead of the shared
checkout:**

```
git worktree add -b <your-branch> <scratchpad-path> origin/main
```

Committing onto their branch folds your change into their pull request, and
switching branches under them rewrites files their next command expects to
find. Neither failure is visible to you — only to them, and only after it has
happened. A worktree gives you a clean tree at `origin/main` and leaves theirs
untouched. Remove it once the pull request is open.

If you notice only after editing the shared checkout, no harm done: save the
diff to the scratchpad (`git diff <paths> > …patch`), restore their tree with
`git checkout -- <paths>`, then apply the patch inside the worktree.

**Remove your worktree when the pull request is open** — `git worktree remove
<path>` — and put it under the session scratchpad so an abandoned session takes
the directory with it. A session that ends first leaves one behind; that is the
accepted cost of not tripping over each other, and it is small (a worktree of
this repository is under 10 MB). `git worktree list` shows every one, and
`git worktree prune` clears registry entries whose directory is already gone.
The branch a worktree created outlives it either way, which is what you want
while a pull request points at it.

A clean tree on `main` means you are alone and can work in place — but confirm
it, do not assume it.

---

## Dangerous operations — always ask first

Never perform any of the following without explicit instruction from the user:

- **Merging a PR** — "CI is green" or "looks good" is not a merge instruction.
- **Deleting a branch**
- **Rewriting git history** — including rebase, amend, or any operation that changes existing commits.
- **Force push**

## Never commit directly to main — no exceptions

Committing to `main` is forbidden. This rule has no override: not "just do it",
not "no need for a PR", not any other phrasing. Work always goes on a branch
with a PR for the user to merge. If an instruction genuinely seems to require a
direct commit to `main`, stop and ask; do not infer permission. Honor GitHub's
warning about prohibited operations. Surface these to the user for
confirmation.

Persist source changes; do not persist one-time operations. A migration or data
movement that will only ever run once is executed here (from the scratchpad)
and never committed. Only code that must keep working in the future belongs in
the repository.

These actions are hard or impossible to reverse and affect shared state. Always
confirm before proceeding, no matter how obvious it seems.

---

## Pull request style

PR descriptions need a **Summary** section only. Do not include a "Test plan"
section.

PR descriptions describe *changes* — what is added, removed, or fixed, and why.
This is distinct from the comment style rule ("describe what the code is, not
how it got there"), which applies to inline code comments. A PR description is
inherently a description of a diff; talking about what changed is the point.

Every PR that fully implements a tracked issue must include a GitHub closing
keyword such as `Closes #192` in its Summary so the PR is linked to the issue
and merging it closes the issue automatically. If the PR is only partial work,
link the issue with `Refs #192` instead.

Always update the PR title and description when pushing new commits. Never
leave a PR state that describes only a proper subset of the commits. A PR
should always be left in a reviewable state.

**Always subscribe to a PR's activity immediately after publishing it** — no
need to ask first. This is standing authorization for that one action; it
does not extend to autofixing CI failures or replying to review comments
without checking in, which stay governed by whatever the agent's normal
watch/babysit behavior specifies.

---

## Development environment setup

Dependencies are pinned in two files:

```
pip install -r requirements-dev.txt   # runtime + test deps
pip install -r requirements.txt       # runtime only (numpy)
```

- **NumPy** is a hard runtime requirement (`pattern_matrix.py`). The suite fails
  to import `erd_swarm`/`erd_search` without it.
- **Playwright** drives the browser contract tests in
  `tests/test_report_client.py`. Install the Python package (in
  `requirements-dev.txt`) but do **not** run `playwright install` in the managed
  environment: a Chromium build is already present under
  `PLAYWRIGHT_BROWSERS_PATH`. The browser tests launch the default bundled
  revision when present and otherwise fall back to that pre-installed build by
  path (`_launch_chromium`), so any installed playwright version works without
  matching browser revisions. A browser that will not start is a **failure**,
  never a skip.

  **The suite refuses to run below Python 3.13.** `tests/__init__.py` raises on
  import, because on rocky playwright is installed only under `python3.13` (in
  `~/.local/lib/python3.13/site-packages`) while the default `python`/`python3`
  is 3.9 — which has numpy but not playwright, so the browser suites would skip
  themselves and a run that never touched the report client would still report
  OK. Run everything with `python3.13`.

  **Codex sandbox note:** Codex's default command sandbox may deny the browser
  fixture server's bind to `127.0.0.1:0` with
  `PermissionError: [Errno 1] Operation not permitted`. This is a sandbox
  networking restriction, not evidence of a product or browser-test failure.
  Rerun the same focused browser test command with approved elevated
  execution so it has loopback access, then judge the real test result. This
  note is Codex-specific; other coding harnesses may have different sandbox
  policies.

**Claude Code on the web** starts from a bare image with neither dependency
installed. `.claude/hooks/session-start.sh` installs them into `python3.13`.
Browser tests need nothing set to run; the hook only sets
`SKIP_WEBKIT_TESTS=1`, and prints that it did, when the image carries
neither podman nor docker. It no-ops on a local checkout (`CLAUDE_CODE_REMOTE`),
which keeps whatever environment the developer set up.

The hook runs asynchronously: the session starts immediately and the install
lands a few seconds later, so a `ModuleNotFoundError` for numpy or playwright
in the first moments of a session means the install is still in flight — wait
and retry rather than installing by hand. It skips the reinstall on a compact
or a clear, which keep the same container.

- **WebKit** launches two ways, tried in order by `_launch_webkit` in
  `tests/test_report_client.py`. First, Playwright's bundled native build
  (`playwright install webkit`) — this is what CI uses, and what any
  environment with a current-enough glibc can use. When that raises,
  `tests/webkit_container.py` falls back to running WebKit inside the
  official `mcr.microsoft.com/playwright` container instead, in `run-server`
  mode: only the browser process lives in the container, started with
  `--network host` so it can reach the fixture server's `127.0.0.1` binding.
  The test process itself stays local and connects over `playwright.webkit.connect()`
  via a `ws://` endpoint — no test body knows the difference. The `run-server`
  wire protocol requires the container image tag and the installed `playwright`
  package to be the exact same version, so the tag is derived from the
  installed version at run time, never pinned.

  **The engines are peers, and the test bodies belong to neither.**
  `ReportClientContract` holds the whole contract and names an engine only
  through `start_browser`; `ChromiumReportClientTest` and
  `WebKitReportClientTest` supply that and nothing else. The contract is
  deliberately not a `TestCase`, so unittest collects the two bindings and
  never it — a test body has no meaning until an engine is chosen for it. That
  is what makes a test written once run on both without either engine being the
  other's special case: an accommodation for one has somewhere to live that
  does not reach the other.

  **Each CI job names its own classes** rather than running the module and
  skipping the engine it is not. Skipping left a standing `OK (skipped=275)` on
  a fully green run — the other engine's job, readable as a suite that had not
  run — and a permanent skip count cannot report an actual skip. Both jobs now
  expect none.
  `ReportClientStaticTest.test_every_browser_test_class_is_selected_by_a_ci_job`
  keeps that enumeration honest, because a class no job names runs nowhere and
  says nothing.

  **Rocky's bundled WebKit build needs a glibc newer than the box has**, so
  native launch always fails there and every run falls through to the
  container — there is no pre-installed native fallback the way there is for
  Chromium. Rocky has `podman` (not `docker`) and the image pulled;
  `tests/webkit_container.py` tries `podman` first and falls back to `docker`.

  **WebKit runs by default, and a browser that will not start (natively or
  via the container) fails the suite.** This client is used overwhelmingly
  from WebKit — Safari and iOS Chrome — so a green run that covered only
  Chromium would leave the primary engine untested.

  Each engine has one opt-out, named for the engine and nothing else:
  `SKIP_WEBKIT_TESTS=1` for a machine that can start neither the native
  build nor the container fallback, and `SKIP_CHROMIUM_TESTS=1` for one that
  cannot start Chromium. A run covering neither sets both. Setting either is
  a deliberate statement that the run does not cover that engine — reach for
  them only when the environment genuinely cannot host the browser, never to
  get a red suite green.

## Before committing and pushing

Write tests for every new or changed executable path.  Before committing and
pushing a code change, run the specific tests that cover the changed behavior
and its related paths. Use `python3.13`; for example:

```
python3.13 -m unittest tests.test_report_model tests.test_report_terminal
```

**Bump `BUILD` in `wordle.py` whenever a change alters wordle.py's own
interactive session** — a command's output, a prompt, a status line, a new or
changed command, anything the person playing the game can see or interact
with differently. `BUILD` (e.g. `"b138"`) is the only way to tell, from the
running game itself, which code is actually in front of you: the startup
banner and every session's debug log print it.

The scope is wordle.py's session, not "anything interactive in this
codebase." `erd_search.py view` is its own interactive CLI — TTY hotkeys,
`--watch`, its own reports — with a user who never runs wordle.py to see any
of it, so a change to it carries no information for wordle.py's BUILD to
report. A change confined to `wordle_engine.py`, `cache_sqlite.py`,
`erd_queue.py`, `report_model.py`, `report_terminal.py`, `erd_search.py`,
`report_server.py`, or `report_client.html` doesn't need a bump on its own —
however visibly its own output changes — unless the change also reaches
wordle.py's session through an import wordle.py actually makes. Increment by
exactly one from the current value — never skip or reuse a number.

**Your tests should be specific, then push and open the pull request.** A local
full-suite pass can cost about twenty minutes and could spend nearly all of it
running tests your change doesn't reach. That latency is not free: it delays
the point at which CI can run the whole suite in parallel. Holding back a
change that its own focused tests have already cleared, so that unrelated tests
can be re-run locally first, is strictly worse than getting it there.

The push by itself starts nothing. `tests.yml` runs on pushes to `main` and on
pull-request events, so a feature branch pushed with no pull request open runs
no CI at all; opening the pull request is what starts it, and pushing again to
an open one restarts it. Open the pull request as soon as the change is worth
CI's time. Let CI do its job; read its result rather than pre-empting it.

**A test of a message asserts what the message is evidence of, not its
wording.** A refusal's exit code is the same for every refusal, so a test
needs the message to tell which check fired; it does not need the sentence.
`tests/test_erd_search_lifecycle.py` asserts which options an `erd_search.py`
`parser.error` names, and derives the reports a report-scoped option such as
`--epoch` names from the reports that actually accept it, so rewording a
refusal changes no test and a message that falls behind its validation fails
one.  Where a message reports that something was skipped, assert that it was
skipped (nothing written to the queue), and keep the message check to the
token that names the cause.  Tests that still pin wording exist elsewhere, so
when a change alters a user-facing string, grep `tests/` for a distinctive
fragment of the old wording -- that is cheaper and more certain than running
everything.

**Prove a new test can fail.** Disable the fix — stub the function to a no-op,
or patch the constant back — and confirm the tests that are supposed to catch
the bug do. A test that passes both ways proves nothing, and the failure mode
is quiet: a fixture that never reaches the state it asserts about will report
`0 == 0` forever. Where a guard has a second, *over-eager* way to be wrong,
check that shape too — a predicate that is necessary but not sufficient passes
every test written against the necessary half.

**Build fixtures in the shape production actually leaves behind.** Stopping a
setup helper one call short of what the code does yields a state the system
never reaches, and every assertion built on it is then testing fiction. Follow
the real call sequence when constructing "already finished" or "already
failed" states.

Run the full suite when the change carries genuine cross-layer risk — a schema
migration, or a shared helper that many modules import — or when the user asks
for it. Being unsure which tests are related is not cross-layer risk; find the
related tests instead.

```
python3.13 -m unittest discover -s tests -t . -p 'test_*.py'
```

GitHub CI enforces total coverage of at least 98%; run its coverage gate
locally when running the full suite:

```
rm -f .coverage; find . -maxdepth 1 -name '.coverage.*' -delete
python3.13 -m coverage run --parallel-mode \
    -m unittest discover -s tests -t . -p 'test_*.py'
python3.13 -m coverage combine
python3.13 -m coverage report --fail-under=98
```

**`--parallel-mode` and `combine` are required, not optional.** Without them
every process writes the single `.coverage` path, and the scaling tests fork
workers that inherit the tracer and overwrite the parent's data when they exit.
Last writer wins, so the total swings run to run — 98.0% and 93.9% from two
identical runs, the whole difference being `erd_swarm.py`, the module those
workers execute. CI already does this because it combines across its jobs; only
the local single-file invocation was exposed. (Clear the data files with `find
-delete`: under zsh a `.coverage.*` glob that matches nothing aborts the whole
command, silently skipping the run chained after it.)

### Coverage source inventory

`.coveragerc`'s `source` list is the production Python inventory admitted to
the 98% gate, not a hand-picked subset selected to preserve the percentage.
Every module that implements the game, solver/kernel, cache, swarm, operator
CLI, reporting interfaces, or a shared production utility must either be in
that list or be named in an active, staged coverage-backfill issue. A module
is not exempt because another covered module imports it: coverage only records
files named in `source`.

Test helpers, one-off dataset and diagnostic scripts, and `verify_*.py` audit
passes are outside the gate. Any other exclusion needs a comment in
`.coveragerc` explaining why it is not production code or naming its active
backfill issue. When adding, removing, or materially repurposing a top-level
Python module, review this inventory in the same change and run the combined
coverage gate. If the expanded scope falls below 98%, add tests for the missing
production behavior rather than narrowing the inventory.

Commits with failing tests must not be pushed. "Failing tests" means tests
you ran that failed: the focused tests above, on every engine they cover. It
does not mean every test in the repository must have passed locally first.
Tests the diff cannot reach are CI's to run, and a CI failure in one of them is
read and dealt with when it arrives.

The same holds for the browser suite. A change to `report_client.html` runs
the browser tests that exercise what it changed, selected with `-k`, on both
engines, plus their mutation checks. Both engines run unless their opt-out is
set: `SKIP_CHROMIUM_TESTS=1` turns off Chromium and `SKIP_WEBKIT_TESTS=1`
turns off WebKit. Check that neither is exported before calling a run green
on both; the web session hook can export the WebKit one. The
rest of `tests.test_report_client` is CI's job. "Both engines" settles which
browsers a focused run covers, not how many tests it runs; see the WebKit
notes above. A change touching shared client machinery (rendering, polling,
scroll restoration) has more related tests, so find them; it still does not
need the whole module.

A commit whose diff is entirely markdown, documentation, or other non-code
files cannot change test outcomes, so no tests need to run for it. Push it as
is; do not fix unrelated pre-existing failures to clear the gate. If the diff
touches code at all — including test files, build configuration, or a code
snippet embedded in a doc that the suite executes — run its focused tests as
described above before pushing.

**`SWARM.md`'s command examples are executable.**
`test_every_swarm_guide_command_example_parses` extracts each one and feeds it
to the CLI parser as argv, so a shell-only construct — a pipe, a redirect, a
`$(…)` — fails the suite even though the change is "just prose". Editing that
file is a code change; run
`python3.13 -m unittest tests.test_report_terminal` after touching it.

**Stage files explicitly, by path.  `git add -A`, `git add .`, `git add -u`,
and `git commit -a` are prohibited — no exceptions.**  The working tree
routinely holds untracked files that must never be committed: SQLite
databases and their WAL/shm files, logs, scratch output from ad-hoc runs.
Bulk staging sweeps them into the commit silently.  Run `git status` first,
then name every file: `git add <path> <path> ...`.

---

## A screenshot is not evidence about layout width

A full-page screenshot (`full_page=True`) sizes the image to the page's
`scrollWidth`, not to the viewport it was captured at. A page that overflows
horizontally therefore renders as a *wider image whose contents look correctly
laid out* — every row fits, nothing is clipped, and the defect is encoded in
the image's dimensions rather than anywhere in the picture. Reading that
screenshot as "the phone layout is fine" is reading the overflow as the design.

So a rendering never settles a question about width. Measure:

```python
page.evaluate("() => [document.documentElement.scrollWidth,"
              " document.documentElement.clientWidth]")
```

`scrollWidth > clientWidth` at any required width (375, 390, 480, 800, 1200) is
a horizontal-scroll regression.
`test_no_horizontal_scroll_at_required_widths` measures exactly this across
every view; run it when a change touches layout, and extend it when a view it
does not visit is added — a guard that never navigates to a view has never
covered it.

When a screenshot is still the clearest way to show a rendering, confirm its
width equals the viewport width before concluding anything from it, and say
which width it was captured at.

---

## Respond to what's actually being asked

Before acting, classify the request:
- **"What should I do / what's your recommendation / what are your thoughts?"**:
  Teason through the tradeoffs and give a recommendation in words. Do not
  write or push code. Stop there and wait for a decision.
- **"Implement X" / explicit instruction to make a change**:  code is appropriate.

A bug report or "this is wrong" is not, by itself, authorization to start
editing files. Diagnose and propose a fix in conversation first, unless the
user's phrasing already asks for the fix to be made.

When in doubt about which mode applies, ask, or default to discussion rather
than to code — reverting unwanted code is more disruptive than a follow-up
question. Writing code speculatively burns tokens unnecessarily.

**The `stop-hook-git-check.sh` Stop hook is advisory, not a directive.** It
fires on every turn end and pushes toward committing/pushing whenever the tree
is dirty, signing looks wrong, or commits are unpushed — it has no idea whether
a change was meant for discussion or was actually approved. Neither the user
nor the assistant edits this hook, so the only way to keep it from overriding
the discussion-first norm above is judgment when it fires: read its complaint,
then act on what the user actually wants in the conversation, not on the hook's
say-so by itself. Committing/pushing unapproved work just to satisfy the hook
is the wrong move — it's fine to leave changes uncommitted and explain the
tension to the user instead.

If you are in a Claude cloud session, a requested change from the user is
complete only when it is in a pull request. The user has no access to the cloud
container, so work that has yet to be pushed is invisible to them. Thus, in a
cloud session, default to treating a request to change something as a request
for its PR, unless the user has asked only for discussion, speculation,
reasoning, or an answer. Ask yourself, how would the user be able to see what
I'm contributing?

---

## Schema coordination (Linux + phone)

The cache (`runtime/wordle_cache.sqlite3`) is shared between Linux and the iOS
app. Any schema change must:
1. Be implemented as an idempotent migration in `ScoreCache._ensure_schema`,
   guarded by the `schema_migrations` table
2. Deploy new code to the phone **before** syncing a migrated Linux database to it
3. Never require manual SQL — migrations run automatically on first open

The queue (`runtime/erd_queue.sqlite3`) is Linux-only; its migrations live in
`ERDQueue._migrate()`. A queue migration needs no coordination — but workers
fork from the supervisor, so **merging does not deploy**. Stop the swarm, pull,
migrate, then start. A worker running pre-migration code against a migrated
database fails on a column that no longer exists, and the symptom is `view`
erroring on a column the migration "already ran". Stopping costs nothing here:
precache work has no deadline, `stop` drains cleanly, and in-progress claims
survive a restart.

**Only five tables cross between Linux and the phone.** `export_cache.py`'s
`EXPORT_TABLES` and `import_cache.py`'s `TABLES` both move `answer_list`,
`response_decomposition`, `branch_best_by_policy`,
`branch_best_by_policy_and_budget` and `candidate_scores`. A cache table
outside that list — the per-opener summaries, for instance — is written locally
on each machine and never travels, so changing its shape cannot produce a file
the other side fails to read.

An older export may still carry `candidate_erd_by_policy`. It is not in either
list, so it is skipped by the same path any unrecognized table takes.

`import_cache.py` migrates the target itself: `main()` calls
`_bootstrap_target_schema` before merging a single row, which opens the target
through `ScoreCache` so `_ensure_schema` runs first. A phone cache is therefore
brought current by the import, with no separate migration step to sequence. The
import is run from Pythonista with **no arguments**, so its defaults are part of
the contract: source `wordle_erd_export.sqlite3` in the working directory,
target `runtime/wordle_cache.sqlite3`, and the source file is deleted after a
successful merge unless `--keep-source` is given.

Swarm telemetry lives in a **separate** Linux-only file,
`runtime/erd_queue_telemetry.sqlite3` (`<stem>_telemetry<ext>`, computed by
`derive_telemetry_path`), which `ERDQueue` opens as an attached schema named
`telemetry`. The `worker_time`, `branch_finalize_log` and `dependency_wait`
tables are there, not
in the main queue file — `add_worker_time` and `add_branch_finalize_log` write
`telemetry.<table>`, and reads join through the `telemetry.` prefix. Because
attached-schema tables do not appear in the main file's `sqlite_master`, running
`.tables` on `runtime/erd_queue.sqlite3` shows no telemetry tables; open the
telemetry file directly (or query through a live `ERDQueue`) to inspect them. Rows
are fenced by the active telemetry epoch (`erd_search.py epoch show`).

### Disk: measure free pages before reclaiming any

Only the queue accumulates free pages, because only it deletes rows in bulk;
the telemetry and cache files are append-mostly and sit at 0%. Check before
assuming a large file has anything to give back:

```
PRAGMA page_size; PRAGMA page_count; PRAGMA freelist_count;
```

`VACUUM` rewrites the file, so it needs the swarm stopped and free space for a
full copy. Back up first. Row-count-per-table and `PRAGMA integrity_check`
before and after are what confirm it only moved bytes.

A completed branch costs almost nothing: `pending_branches` is a few thousand
rows. The queue's bulk is the append-only `branches` registry — millions of
`branch_key` blobs that everything else references by `branch_id`, so it cannot
be trimmed without breaking those references.

---

## How to interact with GitHub

### Creating a PR

When you create a PR, make sure that the title and body are always up to date
and reflect all committed changes. Whenever you push additional commits, check
again that the title and body are reflective of all the work.

If you have the ability to subscribe to GitHub events, do so and monitor the PR
for comments and activities. If you see CI failures, diagnose and push changes.

### Reviewing a PR

If you are asked to review a PR, post your findings (negative and/or positive)
as comments on the PR, either to the PR general discussion or (better) inline
comments anchored to specific files and line numbers. Post your testing methods
along with your findings. If you have recommendations about how to fix the
problems you find, provide those as well.

If you have the ability to subscribe to GitHub events, do so and monitor the PR
for new changes. If you discover new commits, review the PR again, following
the above instructions about posting your findings.


## Claude token usage

If you are a Claude agent, check remaining token budget and reset time, run:

```
claude -p /usage
```

There is no in-session tool that exposes this — it is the only way to see the limits.

There are three important lines in the usage report: current session, current
week (all models), and current week (Fable only). Take into account all of
them. If you are finding you are running short on tokens, reduce your work.

## All-model token usage

Err on the side of writing scripts to process data instead of consuming tokens
reading output files in their entirety yourself.

---

## Cross-agent memory (read-only)

If you are running on this physical machine (the "rocky" box), regardless of
which agent or tool you are (Claude Code, Codex, or otherwise), consult:

```
/home/ahern/.claude/projects/-home-ahern-work-wordle/memory/
```

`MEMORY.md` in that directory indexes topic files covering the user's setup,
standing feedback on how to work in this repo, and ongoing-project state that
is not derivable from the code or git history alone. Reading it before
starting non-trivial work will surface context you would otherwise have to
re-derive.

**That directory is read-only to every agent except Claude Code**, which owns
it as its persistent memory store. Unless you are Claude Code, do not create,
edit, or delete files there under any circumstances — treat it the same as
any other tool's private state you happen to have filesystem access to.
