#!/usr/bin/env python3.13
"""
wordle.py - Interactive Wordle solver (Pythonista on iOS, Linux-friendly).

Supports single-game and multi-game (quordle, etc.) modes.
When running a single game, redundant prompts are skipped
for a streamlined experience.
"""

import codecs
import os
import sys
import shutil
import sqlite3
import logging
import platform
import select
import threading
import time
import weakref
from collections import defaultdict
from datetime import datetime
import contextlib

try:
    import console  # Pythonista
except ImportError:
    console = None

try:
    import termios
    import tty
except ImportError:  # pragma: no cover - Pythonista and other non-POSIX consoles
    termios = None
    tty = None

import wordle_engine
import pattern_matrix as pattern_matrix_module
from cache_sqlite import ScoreCache, MemoryScoreCache
from wordle_ui import _is_gray_char, count_noun
from wordle_engine import (
    Solution, ScoringMethod, GuessUniverse, ComplianceFilter, ResponseCache,
    load_word_list, calculate_response,
    calculate_group_counts, score_groups, score_groups_multi,
    decode_response, max_entropy,
    answer_to_restriction, enumerate_branches,
    min_expected_guesses, verify_erd_cache, rank_candidates_by_max_group_size_then_entropy_gain,
    evaluate_candidate, BranchFloorTable, SOLVED, choose_under_tie_rule,
    ERD_ALL, ERD_ANSWERS, ERD_CONSTRAINED, ERD_ANSWERS_UNFILTERED,
    GAME_GUESSES,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

from runtime_paths import (
    DEFAULT_ANSWER_LIST_PATH,
    DEFAULT_CACHE_PATH,
    DEFAULT_CANDIDATE_LIST_PATH,
    DEFAULT_DEBUG_LOG_PATH,
    ensure_runtime_dir,
)

ANSWER_FILE = DEFAULT_ANSWER_LIST_PATH
WORDS_FILE = DEFAULT_CANDIDATE_LIST_PATH
ENGINE_PATH = wordle_engine.__file__
LOG_FILE = DEFAULT_DEBUG_LOG_PATH
BUILD = "b145"

# Diagnostic log for background solver threads (ERDSolver,
# BranchPrecacheSolver) — periodic progress, lifecycle events, and any
# swallowed sqlite3.OperationalError with a full traceback. main() attaches
# a FileHandler; the NullHandler keeps logging silent (no stderr noise) when
# main() hasn't run, e.g. under the test suite.
logger = logging.getLogger("wordle")
logger.addHandler(logging.NullHandler())


# ---------------------------------------------------------------------------
# Platform helpers
# ---------------------------------------------------------------------------

IS_PYTHONISTA = console is not None
IS_LINUX = sys.platform.startswith("linux")
SUPPORTS_COLOR = (
    IS_PYTHONISTA
    or (
        IS_LINUX
        and sys.stdout.isatty()
        and "NO_COLOR" not in os.environ
        and os.environ.get("TERM") != "dumb"
    )
)


def _platform_label():
    """'iPhone'/'iPad'/'macOS'/'Linux'/'Windows' + kernel release.

    iOS and macOS both report platform.system() == 'Darwin' — uname()'s
    machine field is what distinguishes them on iOS, where it's the device
    hardware identifier (e.g. 'iPhone14,2', 'iPad13,4') rather than an
    arch string like 'arm64'.
    """
    uname = platform.uname()
    if uname.system == 'Darwin':
        machine = uname.machine.lower()
        if machine.startswith('iphone'):
            return f'iPhone {uname.release}'
        if machine.startswith('ipad'):
            return f'iPad {uname.release}'
        return f'macOS {uname.release}'
    return f'{uname.system} {uname.release}'


ANSI_COLORS = {
    "red": "\033[31m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "gray": "\033[90m",
}
ANSI_RESET = "\033[0m"

PYTHONISTA_COLORS = {
    "red":    (1, 0, 0),
    "green":  (0, 0.6, 0),
    "yellow": (0.6, 0.6, 0),
    "gray":   (0.5, 0.5, 0.5),
}

if console is not None:  # pragma: no cover - Pythonista console only
    console.set_color()


def reset_color():
    if IS_PYTHONISTA and console is not None:
        console.set_color()
    elif SUPPORTS_COLOR:
        print(ANSI_RESET, end="")


def _start_color(color):
    """Switch subsequent output to `color` on the current platform."""
    if IS_PYTHONISTA and console is not None:
        console.set_color(*PYTHONISTA_COLORS[color])
    elif SUPPORTS_COLOR and color in ANSI_COLORS:
        print(ANSI_COLORS[color], end="")


_width_cache: list = [None]  # [cols] — refreshed once per REPL cycle

def get_display_width() -> int:
    """Return cached display width. Never re-detects on its own."""
    if _width_cache[0] is None:
        _width_cache[0] = _detect_display_width()
    return _width_cache[0]


def refresh_display_width() -> None:
    """Re-detect display width. Called once before each prompt."""
    _width_cache[0] = _detect_display_width()


def _detect_display_width() -> int:
    """Detect console width; called at most once per REPL cycle."""
    env = os.environ.get('COLUMNS', '').strip()
    if env:
        try:
            return int(env)
        except ValueError:
            pass

    if IS_PYTHONISTA and console is not None:  # pragma: no cover - iOS/Pythonista-only ObjC view walking
        try:
            import ui
            w_points = None

            # L1: console.get_size()
            try:
                w_points, _ = console.get_size()
            except Exception:
                pass

            # L2: os.get_terminal_size() on each fd
            if w_points is None:
                for fd in range(3):
                    try:
                        sz = os.get_terminal_size(fd)
                        if sz.columns > 10:
                            return sz.columns
                    except OSError:
                        pass

            # L3: Walk ObjC view hierarchy to find OMTextView
            if w_points is None:
                try:
                    from objc_util import ObjCClass

                    def _cls(v):
                        try:
                            return v._get_objc_classname().decode('utf-8', errors='ignore')
                        except Exception:
                            return ''

                    all_views = []
                    def _walk_all(v, depth=0):
                        if depth > 12:
                            return
                        if 'OMTextView' in _cls(v):
                            sv = v.superview()
                            all_views.append((v, _cls(sv) if sv else ''))
                        try:
                            for sv in v.subviews():
                                _walk_all(sv, depth + 1)
                        except Exception:
                            pass

                    app = ObjCClass('UIApplication').sharedApplication()
                    win = app.keyWindow()
                    kw = win.frame().size.width
                    _walk_all(win.rootViewController().view())

                    # Prefer the OMTextView whose superview is plain UIView
                    # (the console pane); among those take the tallest.
                    # Fall back to narrowest sub-window view, then first found.
                    cv = None
                    w = 0
                    if all_views:
                        console_cands = [
                            (v, v.frame().size.width, v.frame().size.height)
                            for v, svcls in all_views if svcls == 'UIView'
                        ]
                        if console_cands:
                            cv, w, _ = max(console_cands, key=lambda x: x[2])
                        else:
                            sub_cands = [
                                (v, v.frame().size.width)
                                for v, _ in all_views
                                if v.frame().size.width < kw * 0.95
                            ]
                            if sub_cands:
                                cv, w = min(sub_cands, key=lambda x: x[1])
                            else:
                                cv, _ = all_views[0]
                                w = cv.frame().size.width

                    # Subtract internal UITextView padding.
                    # Routes A and B attempt ObjC reads; c=14 is the
                    # empirically correct fallback for iPhone and iPad.
                    if cv is not None:
                        adjusted = False
                        try:  # Route A: textStorage → NSLayoutManager → NSTextContainer
                            tc_w = (cv.textStorage().layoutManagers()
                                    .firstObject().textContainers()
                                    .firstObject().size().width)
                            if 10 < tc_w < w * 0.99:
                                w = tc_w
                                adjusted = True
                        except Exception:
                            pass
                        if not adjusted:
                            try:  # Route B: adjustedContentInset
                                ins = cv.adjustedContentInset()
                                horiz = ins.left + ins.right
                                if horiz > 0.5:
                                    w -= horiz
                                    adjusted = True
                            except Exception:
                                pass
                        if not adjusted:
                            w -= 14

                    if cv is not None and w > 10:
                        w_points = w
                except Exception:
                    pass

            # L4: Key window frame
            if w_points is None:
                try:
                    from objc_util import ObjCClass
                    win = ObjCClass('UIApplication').sharedApplication().keyWindow()
                    w = win.frame().size.width
                    if w > 10:
                        w_points = w - 16
                except Exception:
                    pass

            # L5: Screen size with cap
            if w_points is None:
                sw, _ = ui.get_screen_size()
                w_points = min(sw - 16, 720)

            try:
                tw, _ = ui.measure_string('M' * 20, font=('Menlo', 14))
                cols = int(w_points / (tw / 20))
                if cols >= 20:
                    return cols
            except Exception:
                pass
        except Exception:
            pass

        return 42

    try:
        return shutil.get_terminal_size(fallback=(80, 24)).columns
    except Exception:
        return 80



@contextlib.contextmanager
def colored_text(color):
    _start_color(color)
    try:
        yield
    finally:
        reset_color()


def print_error(msg):
    with colored_text("red"):
        print(msg)


def print_success(msg):
    with colored_text("green"):
        print(msg)


# ---------------------------------------------------------------------------
# Prompts offering a default
# ---------------------------------------------------------------------------

def _ghost_default_supported():
    """True when the default can be drawn as gray placeholder text.

    Needs a POSIX tty on both ends (raw mode for character-at-a-time reads,
    cursor control to park the cursor at the start of the placeholder) plus
    ANSI color for the gray itself.
    """
    if termios is None or IS_PYTHONISTA or not SUPPORTS_COLOR:
        return False
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


def input_with_default(prompt, default):
    """Read a line, substituting `default` when the entry is empty.

    On a capable terminal the default appears in gray at the cursor and
    vanishes as soon as anything is typed; elsewhere it is offered as
    `[default]` in the prompt text.  `default` of None or '' just prompts.
    """
    if not default:
        print(prompt, end="")
        return input()
    if not _ghost_default_supported():
        print(f'{prompt}[{default}] ', end="")
        return input() or default
    return _read_line_with_ghost(prompt, default)


def _pending_key(fd, timeout=0.05):
    """The next key if one is already on its way, else ''."""
    if not select.select([fd], [], [], timeout)[0]:
        return ''
    return os.read(fd, 1).decode('utf-8', errors='ignore')


def _drain_escape(fd):
    """Swallow the bytes trailing an ESC — arrow keys, Home, function keys —
    so they are not mistaken for typed letters.

    Consumes one control sequence: an introducer (CSI '[' or SS3 'O') and
    everything up to and including a final byte in 0x40-0x7E.  Returns '',
    unless the key after the ESC was no introducer at all — a bare Escape
    keypress followed by ordinary typing — in which case that key is handed
    back for the caller to act on rather than eaten.
    """
    ch = _pending_key(fd)
    if ch not in ('[', 'O'):
        return ch
    while True:
        ch = _pending_key(fd)
        if not ch or '\x40' <= ch <= '\x7e':
            return ''


def _read_line_with_ghost(prompt, ghost):
    """Read a line in raw mode with `ghost` shown as gray placeholder text.

    The placeholder occupies the space the entry will fill, with the cursor
    on its first character; it is gone from the moment the line is non-empty
    and back again whenever editing empties it.  Enter on an empty line
    returns `ghost`.
    """
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    typed = []
    accepted = False
    decoder = codecs.getincrementaldecoder('utf-8')()

    def redraw():
        # Rewrite from column 0 rather than tracking cursor deltas: the
        # prompt and up to five five-letter words always fit one line.
        line = ['\r\033[K', prompt, ''.join(typed)]
        if not typed:
            line.append(f"{ANSI_COLORS['gray']}{ghost}{ANSI_RESET}"
                        f'\033[{len(ghost)}D')
        sys.stdout.write(''.join(line))
        sys.stdout.flush()

    try:
        # cbreak, not raw: keys arrive one at a time and unechoed, while
        # output post-processing stays on, so a background solver thread that
        # prints a heartbeat here still gets properly terminated lines.
        # TCSANOW, not tty.setcbreak's TCSAFLUSH default: a player who types
        # the whole guess ahead of the prompt keeps it, as with input().
        tty.setcbreak(fd, termios.TCSANOW)
        redraw()
        pushback = ''
        while True:
            if pushback:
                ch, pushback = pushback, ''
            else:
                # A single byte off a UTF-8 multi-byte character decodes to
                # '' too -- the same string a closed stream reads as. Read
                # raw bytes and let the incremental decoder tell them apart:
                # only a genuinely empty os.read is end of input; a '' from
                # the decoder means more bytes of this character are coming.
                raw = os.read(fd, 1)
                if not raw:
                    raise EOFError
                try:
                    ch = decoder.decode(raw)
                except UnicodeDecodeError:
                    decoder.reset()
                    continue
                if not ch:
                    continue
            if ch == '\x04' and not typed:
                raise EOFError
            if ch in ('\r', '\n'):
                accepted = True
                break
            if ch == '\x03':
                raise KeyboardInterrupt
            if ch in ('\x7f', '\x08'):
                if typed:
                    typed.pop()
                    redraw()
            elif ch == '\x15':  # ctrl-U clears the entry
                if typed:
                    del typed[:]
                    redraw()
            elif ch == '\x1b':
                pushback = _drain_escape(fd)
            elif ch.isprintable():
                typed.append(ch)
                redraw()
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        except termios.error:
            # The stream hung up mid-read (EOFError above): fd is already
            # gone, so there is no terminal mode left to restore.
            pass
        # Leave the transcript reading as though the value taken had been
        # typed — the default still gray, so it stays visible that it came
        # from the placeholder.  An abandoned line (interrupt, end of input)
        # keeps whatever was actually typed.
        entry = ''.join(typed)
        if accepted and not entry:
            entry = f"{ANSI_COLORS['gray']}{ghost}{ANSI_RESET}"
        sys.stdout.write(f'\r\033[K{prompt}{entry}\n')
        sys.stdout.flush()
    return ''.join(typed) or ghost


# ---------------------------------------------------------------------------
# Color markup
#
# `mark(color, text)` wraps text in a sentinel pair (Unicode Private-Use-Area
# characters, guaranteed not to collide with real text). `render_markup` is
# the single function that turns those sentinels into output for the current
# platform: ANSI escapes, console.set_color() calls, or nothing (sentinels
# stripped) in plain mode. Sentinels are recognized with plain `==`/`in`
# checks on individual characters -- no regex needed.
#
# Use this for one print() that mixes several colors on a line (response
# patterns, status lines). To wrap a block of code in a single color, use
# colored_text()/print_error()/print_success() instead.
# ---------------------------------------------------------------------------

MARK_RESET = ''
MARK_RED = ''
MARK_GREEN = ''
MARK_YELLOW = ''
MARK_GRAY = ''

_COLOR_MARKS = {
    "red": MARK_RED,
    "green": MARK_GREEN,
    "yellow": MARK_YELLOW,
    "gray": MARK_GRAY,
}
_MARK_COLORS = {v: k for k, v in _COLOR_MARKS.items()}


def mark(color, text):
    """Wrap `text` in a sentinel pair so render_markup() colors it."""
    return f'{_COLOR_MARKS[color]}{text}{MARK_RESET}'


def render_markup(text, end='\n'):
    """Print a string built with mark()/MARK_* sentinels."""
    if IS_PYTHONISTA and console is not None:
        for ch in text:
            if ch == MARK_RESET:
                console.set_color()
            elif ch in _MARK_COLORS:
                console.set_color(*PYTHONISTA_COLORS[_MARK_COLORS[ch]])
            else:
                print(ch, end='')
        print(end, end='')
        return
    if SUPPORTS_COLOR:
        out = []
        for ch in text:
            if ch == MARK_RESET:
                out.append(ANSI_RESET)
            elif ch in _MARK_COLORS:
                out.append(ANSI_COLORS[_MARK_COLORS[ch]])
            else:
                out.append(ch)
        print(''.join(out), end=end)
    else:
        print(''.join(ch for ch in text if ch not in _MARK_COLORS
                       and ch != MARK_RESET), end=end)


# ---------------------------------------------------------------------------
# Response formatting and parsing
# ---------------------------------------------------------------------------

RESPONSE_ABBREV = {'green': 'g', 'yellow': 'y', 'gray': '-'}


def format_response(response):
    """Format a response list into a compact -yg string."""
    return ''.join(RESPONSE_ABBREV[r] for r in response)


def _pattern_markup(response):
    """Build a -yg markup string: each square colored per its response."""
    parts = []
    for sq in response:
        ch = RESPONSE_ABBREV.get(sq, '?')
        parts.append(mark(sq, ch) if sq in _COLOR_MARKS else ch)
    return ''.join(parts)


def print_colored_pattern(response):
    """Print a -yg pattern string with colors."""
    render_markup(_pattern_markup(response), end='')


def print_line_with_pattern(prefix, response, suffix=''):
    """Print `prefix` + a colored -yg pattern + `suffix`, ending the
    line with a newline. Central helper for any line that embeds a
    response pattern (precache's "Branch ---g- |..." header, the live
    solver's "Targeted scan of WORD ---g-" title)."""
    render_markup(f'{prefix}{_pattern_markup(response)}{suffix}')


def print_colored_word(word, response):
    """Print a word with each letter colored by its response."""
    render_markup(
        ''.join(mark(color, letter.upper())
                for letter, color in zip(word, response)),
        end='')



def parse_response(response_str):
    """
    Parse a 5-character response string.

    g = green, y = yellow,
    0 / _ / x / any punctuation = gray.
    """
    if len(response_str) == 5:
        result = []
        for ch in response_str:
            if ch == 'g':
                result.append('green')
            elif ch == 'y':
                result.append('yellow')
            elif _is_gray_char(ch):
                result.append('gray')
            else:
                print_error(
                    f"Invalid '{ch}'. "
                    "g=green, y=yellow, 0/x=gray."
                )
                return None
        return result
    else:
        parts = response_str.split()
        if len(parts) == 5:
            return parts
        print_error(
            "Need 5 characters (e.g., 00yg0)."
        )
        return None


# ---------------------------------------------------------------------------
# Progress tracker (mobile-friendly)
# ---------------------------------------------------------------------------

class ProgressTracker:
    """Width-aware progress for narrow screens.

    Prints dots for each percentage point,
    milestone labels at 25% intervals, and
    inline ETA every ETA_INTERVAL seconds.
    """

    ETA_INTERVAL = 10  # seconds between ETA reports

    def __init__(self, total):
        self.count = 0
        self.total = max(total, 1)
        self.start_time = datetime.now()
        self.last_eta = self.start_time
        self.chars_printed = 0
        self.next_milestone = 25
        print('  ', end='', flush=True)
        self.chars_printed = 2

    @staticmethod
    def _fmt_eta(td):
        """Format a timedelta compactly."""
        secs = int(td.total_seconds())
        if secs < 60:
            return f'{secs}s'
        mins = secs // 60
        secs = secs % 60
        if secs == 0:
            return f'{mins}m'
        return f'{mins}m{secs:02d}s'

    def _emit(self, token):
        """Print token; pad with dots and wrap if it would overflow the margin."""
        margin = get_display_width() - 2
        if self.chars_printed + len(token) > margin:
            pad = margin - self.chars_printed
            if pad > 0:
                print('.' * pad, end='', flush=True)
            print('\n  ', end='', flush=True)
            self.chars_printed = 2
        print(token, end='', flush=True)
        self.chars_printed += len(token)
        if self.chars_printed >= margin:
            print('\n  ', end='', flush=True)
            self.chars_printed = 2

    def update(self):
        self.count += 1
        pct = (self.count * 100) // self.total
        prev = ((self.count - 1) * 100) // self.total
        if pct > prev:
            if pct >= self.next_milestone:
                self._emit(f'{self.next_milestone}%')
                self.next_milestone += 25
            else:
                self._emit('.')
        now = datetime.now()
        if ((now - self.last_eta).total_seconds()
                >= self.ETA_INTERVAL):
            self.last_eta = now
            frac = self.count / self.total
            if 0 < frac < 1:
                elapsed = now - self.start_time
                remaining = elapsed * (1 - frac) / frac
                self._emit(self._fmt_eta(remaining))

    def finish(self):
        if self.next_milestone <= 100:
            print('100%', end='', flush=True)
        print()
        elapsed = datetime.now() - self.start_time
        print(f'  Duration: {elapsed}')
        return elapsed


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

_display_answer_set = set()
_display_max_ent = 0.0


def set_display_context(soln):
    """Set the display context from a solution."""
    global _display_answer_set, _display_max_ent
    if soln is not None:
        _display_answer_set = soln.answer_set
        _display_max_ent = max_entropy(
            len(soln.current_words)
        )
    else:
        _display_answer_set = set()
        _display_max_ent = 0.0


def _has_remaining_words(soln):
    """Return False after contradictory clues leave no candidate answers."""
    if len(soln.current_words) == 0:
        print_error("No words remaining. Undo to fix feedback.")
        return False
    return True


def _mark(word):
    """Return '*' if word is in the current answer set, ' ' otherwise."""
    return '*' if word in _display_answer_set else ' '


def _is_max_ent(score):
    """True if score equals the theoretical max entropy."""
    return (_display_max_ent > 0
            and abs(score - _display_max_ent) < 1e-9)


def format_columns(strings, width=None,
                   gap="  ", prefix="    "):
    """Format strings into auto-computed columns."""
    if not strings:
        return []
    if width is None:
        width = get_display_width()
    max_len = max(len(s) for s in strings)
    cols = max(1, (width - len(prefix)) // (max_len + len(gap)))
    rows = max(1, -(-len(strings) // cols))  # ceiling
    out = []
    for row in range(rows):
        parts = strings[row::rows]
        line = prefix + gap.join(
            f'{s:{max_len}}' for s in parts
        )
        out.append(line)
    return out


def print_scored_list(pairs, method=None, limit=20):
    """Print ranked (word, score) pairs in columns.
    Words in the answer set are marked with *.
    Max-entropy scores are marked with =.
    """
    def fmt(s):
        if method:
            fs = method.format_score(s)
        else:
            fs = f'{s:0.4f}'
        if (method == ScoringMethod.ENTROPY_GAIN
                and _is_max_ent(s)):
            fs += '='
        return fs
    items = [
        f'{w}{_mark(w)}: {fmt(s)}'
        for w, s in pairs[:limit]
    ]
    if len(pairs) > limit:
        items.append('...')
    if items:
        print('\n'.join(format_columns(items)))


def print_word_list(words, limit=20):
    """Print plain words in columns.
    Words in the answer set are marked with *.
    """
    items = [f'{w}{_mark(w)}' for w in words[:limit]]
    if items:
        print('\n'.join(format_columns(items)))
    if len(words) > limit:
        print(f'    ... ({len(words)} total)')


def _fmt_size(n):
    """Format a byte count as a human-readable string (e.g. '3.7 GB')."""
    for unit in ('B', 'KB', 'MB'):
        if n < 1024:
            return f'{n:.0f} {unit}'
        n /= 1024
    return f'{n:.1f} GB' if n < 1024 else f'{n / 1024:.1f} TB'


# Short labels for scoring methods used in status lines.
_METHOD_SHORT = {
    ScoringMethod.ENTROPY_GAIN:   'ent',
    ScoringMethod.MAX_GROUP_SIZE: 'max-grp',
    ScoringMethod.WEIGHTED_AVG:   'g-wt',
    ScoringMethod.PROB_FINISH:    'p%',
}


def print_guesses(soln):
    """Print guess history with colored output."""
    reset_color()
    if not soln.guesses:
        return
    print("  Prior guesses:")
    for word, response in soln.guesses:
        print(f'    {word}  ', end='')
        print_colored_pattern(response)
        print('  ', end='')
        print_colored_word(word, response)
        print()
    reset_color()


# ---------------------------------------------------------------------------
# Pickle cache
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Game state
# ---------------------------------------------------------------------------

class GameState:
    """Shared state for all command handlers."""

    def __init__(self, all_answers, all_words):
        ensure_runtime_dir()
        self.all_answers = all_answers
        self.all_words = all_words
        self.score_cache_path = os.path.abspath(DEFAULT_CACHE_PATH)
        self.score_cache = ScoreCache(
            self.score_cache_path,
            all_answers,
        )
        self.cache = ResponseCache(all_answers, self.score_cache)
        logger.info("Score cache: %s", self.score_cache_path)
        self.pattern_matrix = pattern_matrix_module.PatternMatrix.load_or_build(
            self.score_cache_path, all_words, all_answers, self.score_cache)
        # Long-lived: hard-mode ERD results are namespaced internally by a
        # fingerprint of the eligible-guess vocabulary (see set_scope), so
        # entries from earlier positions/games simply become unreachable
        # rather than needing to be reset — and become reusable again "for
        # free" if that exact vocabulary recurs (e.g. via undo/replay).
        self.constrained_erd_cache = MemoryScoreCache()
        # Long-lived background precache thread (see BranchPrecacheSolver) —
        # not reset by _start_new_game; stopped via the position-changed
        # check in main() instead.
        self.precache_solver = None
        self._start_new_game()

    def reset_all(self):
        """Abandon every current game and start fresh — same word lists,
        same persistent caches, but every other piece of per-game state
        (solutions, mode, ERD progress/cache) goes back to its initial value.

        Centralized here and in __init__ so a freshly-started game and a
        reset game can never drift out of sync: any new per-game field only
        needs to be added in _start_new_game to be reset correctly too.
        """
        self._start_new_game()

    def _start_new_game(self):
        self.solutions = [Solution(self.all_answers,
                                   self.all_words,
                                   self.cache,
                                   self.score_cache)]
        self.columns = 1
        self.universe = GuessUniverse.ALL_WORDS
        self.compliance = ComplianceFilter.UNFILTERED
        self.last_erd_root_progress = (0, 0, None)  # (done, total, (best_guess, best_erd))
        self.solver = None  # live reference to the current ERDSolver, for cmd_help
        # constrained_erd_cache is intentionally NOT reset here — it is
        # long-lived and self-scoping (see __init__ and MemoryScoreCache).
        # precache_solver is also intentionally NOT reset here — see __init__.

    @property
    def single(self):
        return len(self.solutions) == 1


# ---------------------------------------------------------------------------
# Solution pickers
# ---------------------------------------------------------------------------

def pick_one(gs, prefix=""):
    """Pick a solution. Auto-selects when N=1."""
    if gs.single:
        return 0, gs.solutions[0]
    print(f'{prefix}Which solution? ', end='')
    try:
        sn = int(input()) - 1
        return sn, gs.solutions[sn]
    except (ValueError, IndexError):
        print_error("Invalid solution number.")
        return None


def pick_one_or_all(gs, prefix=""):
    """Pick a solution or all. Auto-selects when N=1."""
    if gs.single:
        return 0, gs.solutions[0]
    print(f'{prefix}Which solution or (a)ll? ', end='')
    ans = input().strip()
    if ans.lower() == 'a':
        return 'all', None
    try:
        sn = int(ans) - 1
        return sn, gs.solutions[sn]
    except (ValueError, IndexError):
        print_error("Invalid response.")
        return None


# ---------------------------------------------------------------------------
# Command: Guess
# ---------------------------------------------------------------------------

def cmd_guess(gs):
    if gs.single:
        local_solns = [(0, gs.solutions[0])]
    else:
        result = pick_one_or_all(gs, "Guess. ")
        if result is None:
            return
        key, val = result
        if key == 'all':
            local_solns = list(enumerate(gs.solutions))
        else:
            local_solns = [(key, val)]

    # A known best-ERD word is the guess the player is being advised to
    # play, so it is what a bare Enter plays.  Only a single solution has
    # one: across several boards the best guess differs per board, and the
    # prompt takes one word for all of them.
    default_guess = None
    if len(local_solns) == 1:
        hit = _best_erd_guess(gs, local_solns[0][1])
        if hit is not None:
            default_guess = hit[0]

    try_word = input_with_default(
        "Word to guess? ", default_guess).strip().lower()
    if len(try_word) != 5:
        print_error("Word must be 5 letters.")
        return

    for i, soln in local_solns:
        if not gs.single:
            print(f'\nSolution {i + 1}')
            col = i % gs.columns
            print(f'  Row:{(i // gs.columns) + 1} '
                  f'Col:{col + 1} ', end='')
            for c in range(gs.columns):
                print('X' if c == col else '-', end='')
            print()

        if len(soln.current_words) == 1:
            print_success(
                f'  Already solved: '
                f'{soln.current_words[0]}'
            )
            continue
        elif len(soln.current_words) == 0:
            print_error("  No remaining words!")
            continue
        else:
            n = len(soln.current_words)
            print(f'  {n} words before guess')
            print_guesses(soln)

        if soln.answer_word:
            response = calculate_response(
                try_word, soln.answer_word
            )
            print(f'  -> {try_word}  ', end='')
            print_colored_pattern(response)
            print('  ', end='')
            print_colored_word(try_word, response)
            print()
        else:
            label = ("Response" if gs.single
                     else f"Response for #{i + 1}")
            print(f"{label} to {try_word}? ", end="")
            response_str = input().strip()
            if not response_str or response_str == 'stop':
                print_error("Stopped.")
                break
            response = parse_response(response_str)
            if response is None:
                continue

        soln.apply_guess(try_word, response)
        cw = soln.current_words
        if soln.fallback_active:
            with colored_text("yellow"):
                print(f'\n  Answer list exhausted. '
                      f'Fell back to full guess '
                      f'vocabulary.')
        print(f'  {len(cw)} words remaining', end='')
        if len(cw) == 0:
            print_error(": No words remaining!")
        elif len(cw) == 1:
            print_success(f': {cw[0]}')
        else:
            print()


# ---------------------------------------------------------------------------
# Command: Solve
# ---------------------------------------------------------------------------

# Candidate-mode selection grid: which static word list a guess may be drawn
# from (GuessUniverse) is independent of whether it must satisfy every clue
# revealed so far (ComplianceFilter) — see their docstrings in wordle_engine.
# Every (universe, compliance) pair is a meaningful, selectable mode; the
# dicts below are total over all four cells, by construction, rather than
# naming three of them and leaving the fourth to be discovered later.

_CANDIDATE_LABELS = {
    (GuessUniverse.ALL_WORDS,   ComplianceFilter.UNFILTERED): "any word",
    (GuessUniverse.ALL_WORDS,   ComplianceFilter.COMPLIANT):  "hard mode",
    (GuessUniverse.ALL_ANSWERS, ComplianceFilter.COMPLIANT):  "possible answers",
    (GuessUniverse.ALL_ANSWERS, ComplianceFilter.UNFILTERED): "answer-shaped words (unfiltered)",
}


def _candidate_label(universe, compliance):
    return _CANDIDATE_LABELS[(universe, compliance)]


def _is_hard_mode(gs):
    """True for real Wordle hard mode: all words, filtered to clue-compliant.

    The only cell of the grid whose eligible-guess vocabulary is
    path-dependent (see _solver_branch_key) — the other COMPLIANT cell
    (answers-only) narrows to soln.current_words, which is already
    keyed by position and needs no extra vocabulary fingerprint.
    """
    return (gs.universe is GuessUniverse.ALL_WORDS
            and gs.compliance is ComplianceFilter.COMPLIANT)


def _is_possible_answers_mode(gs):
    """True for the (ALL_ANSWERS, COMPLIANT) cell — guesses narrowed to the
    live remaining-answer set, exactly soln.current_words."""
    return (gs.universe is GuessUniverse.ALL_ANSWERS
            and gs.compliance is ComplianceFilter.COMPLIANT)


def _input_wordlist(gs, soln, universe, compliance):
    """Resolve a (universe, compliance) grid cell to its candidate word list."""
    base = gs.all_words if universe is GuessUniverse.ALL_WORDS else gs.all_answers
    if compliance is ComplianceFilter.UNFILTERED:
        return base
    if universe is GuessUniverse.ALL_ANSWERS:
        # Not constraint_compliant_words(base): current_words is already
        # clue-compliant *and* narrowed by any manual include/exclude-letter
        # filters, which constraint_compliant_words doesn't apply.
        return soln.current_words
    return soln.constraint_compliant_words(base)


def _solved_words(gs):
    """Answers of completed sub-boards — a transient multi-board display
    filter, independent of either grid axis (it isn't a candidate-guess
    vocabulary at all, just "what's already been solved")."""
    return [s.current_words[0] for s in gs.solutions if len(s.current_words) == 1]


def _resolve_candidate_selection(gs):
    """Determine the candidate word-source for this solve/grid invocation.

    Single-board games use the persistent (gs.universe, gs.compliance)
    selection set via the 'c' command. Multi-board games prompt per
    invocation instead — there's no single "current position" for a
    persistent choice to describe — and additionally offer (s)olved, a
    transient display filter with no place on the grid (see _solved_words).

    Returns (universe, compliance, solved_only), or None on invalid input
    (the caller should treat that exactly like any other bad-input abort).
    """
    if gs.single:
        print(f'Candidates: {_candidate_label(gs.universe, gs.compliance)}')
        return gs.universe, gs.compliance, False
    print('Input words? '
          '(h)ard mode, (a)ll, (s)olved? ', end='')
    ch = input().strip().lower()
    if ch == 'h':
        return GuessUniverse.ALL_WORDS, ComplianceFilter.COMPLIANT, False
    if ch == 'a':
        return GuessUniverse.ALL_WORDS, ComplianceFilter.UNFILTERED, False
    if ch == 's':
        return None, None, True
    print_error("Invalid choice.")
    return None


def _resolve_candidate_wordlist(gs, soln):
    """Resolve this invocation's candidate word list, or None to abort.

    Wraps _resolve_candidate_selection: turns its (universe, compliance,
    solved_only) result into the actual word list and folds in the "No
    words in input set!" guard — the exact sequence both cmd_solve and
    cmd_grid need and nothing else, so they can share it verbatim.
    """
    selection = _resolve_candidate_selection(gs)
    if selection is None:
        return None
    universe, compliance, solved_only = selection
    wordlist = (_solved_words(gs) if solved_only
                else _input_wordlist(gs, soln, universe, compliance))
    if not wordlist:
        print_error("No words in input set!")
        return None
    return wordlist


class _ERDModeConfig:
    """ERD cache/policy/guess-vocabulary mapping for one grid cell.

    Single source of truth for the (universe, compliance) → (cache, policy,
    persist, guesses) relationship, referenced by _erd_cache_and_policy,
    cmd_solve, and the solver-init block in main() so that mapping lives in
    exactly one place.
    """
    __slots__ = ('policy', 'persist', 'cache_attr', 'guesses_fn')

    def __init__(self, policy, persist, cache_attr, guesses_fn):
        self.policy = policy
        self.persist = persist
        self.cache_attr = cache_attr  # 'score_cache' or 'constrained_erd_cache'
        self.guesses_fn = guesses_fn  # (gs, soln) -> guess vocabulary

    def cache(self, gs, soln):
        return (gs.constrained_erd_cache if self.cache_attr == 'constrained_erd_cache'
                else soln.score_cache)


_ERD_MODE_CONFIG = {
    (GuessUniverse.ALL_WORDS, ComplianceFilter.UNFILTERED): _ERDModeConfig(
        policy=ERD_ALL, persist=True, cache_attr='score_cache',
        guesses_fn=lambda gs, soln: gs.all_words),
    (GuessUniverse.ALL_WORDS, ComplianceFilter.COMPLIANT): _ERDModeConfig(
        policy=ERD_CONSTRAINED, persist=False, cache_attr='constrained_erd_cache',
        guesses_fn=lambda gs, soln: soln.constraint_compliant_words(gs.all_words)),
    (GuessUniverse.ALL_ANSWERS, ComplianceFilter.COMPLIANT): _ERDModeConfig(
        policy=ERD_ANSWERS, persist=True, cache_attr='score_cache',
        guesses_fn=lambda gs, soln: soln.current_words),
    (GuessUniverse.ALL_ANSWERS, ComplianceFilter.UNFILTERED): _ERDModeConfig(
        policy=ERD_ANSWERS_UNFILTERED, persist=True, cache_attr='score_cache',
        guesses_fn=lambda gs, soln: gs.all_answers),
}


def _erd_mode_config(gs):
    """ERD config for the current (universe, compliance) grid cell.

    The dict above is total over all four cells, so this is a direct
    lookup — no fallback is needed (there is no fifth combination gs.universe
    / gs.compliance could hold).
    """
    return _ERD_MODE_CONFIG[(gs.universe, gs.compliance)]


def _solver_branch_key(gs, soln, effective_guesses):
    """Identifies the (position, guess-vocabulary) a solver is working on.

    Two snapshots compare equal exactly when a running solver is still doing
    useful work for the branch the user is now looking at — i.e. when it is
    safe to just let it keep going rather than tearing it down and starting
    an identical one from scratch (which would race the old one to compute
    and announce the very same root result).

    current_words alone is not enough in hard mode: the eligible-guess
    vocabulary is path-dependent, so the same remaining-word set can arise
    from genuinely different guess histories (e.g. via undo) with different
    effective_guesses — hence the vocabulary fingerprint.
    """
    vocab_fp = (MemoryScoreCache.fingerprint_vocabulary(effective_guesses)
                if _is_hard_mode(gs) else None)
    return (tuple(sorted(soln.current_words)), (gs.universe, gs.compliance), vocab_fp)


def _erd_cache_and_policy(gs, soln):
    """Return (score_cache, policy) appropriate for the current grid cell.

    (ALL_WORDS,   UNFILTERED) → SQLite,           ERD_ALL
    (ALL_WORDS,   COMPLIANT)  → MemoryScoreCache, ERD_CONSTRAINED
    (ALL_ANSWERS, COMPLIANT)  → SQLite,           ERD_ANSWERS
    (ALL_ANSWERS, UNFILTERED) → SQLite,           ERD_ANSWERS_UNFILTERED
    """
    cfg = _erd_mode_config(gs)
    return cfg.cache(gs, soln), cfg.policy


def _current_erd_budget(soln):
    """Allowed remaining depth for soln's current branch: budget +
    guess_depth = GAME_GUESSES, and guess_depth is the number of guesses
    already played."""
    return GAME_GUESSES - len(soln.guesses)


def _best_erd_guess(gs, soln):
    """The cached (word, ERD) for a solution's current branch, or None when
    no ERD is known for it yet.

    This is the value print_status tags the status line with, the guess a
    bare Enter at the guess prompt plays, and the first word a bare Enter at
    the test prompt compares. Reads through read_for_budget at
    the branch's current budget, so a budget-specific exact result (imported
    or freshly computed under a remaining-depth cap) is visible even when no
    unrestricted result is cached.

    The word is the stored best guess after breaking ties at its ERD: a
    lower worst case first, then a possible answer over any other word.
    The tuple keeps read_for_budget's shape, (word, ERD, worst case,
    solve budget), with the worst case of the word returned.
    """
    words = soln.current_words
    if len(words) < 2:
        return None
    score_cache, policy = _erd_cache_and_policy(gs, soln)
    if score_cache is None:
        return None
    budget = _current_erd_budget(soln)
    branch_key = ScoreCache.encode_subset(words)
    hit = score_cache.read_for_budget(branch_key, policy, budget)
    if hit is None:
        return None
    choice = _tie_rule_choice(gs, soln, score_cache, policy, branch_key, hit)
    return (choice.guess, hit[1], choice.max_remaining_depth, hit[3])


# How long the guess shown for a position may wait on breaking ERD ties.
# Past it the check stops and shows the best line found so far.  Positions of
# about a hundred words or fewer finish well inside both limits; only the
# largest groups after an opener reach them.  There the worst-case check can
# need minutes, so it has its own shorter limit and leaves the rest of the time
# to the possible-answer check.
TIE_RULE_TIME_LIMIT_SECONDS = 5.0
TIE_RULE_WORST_CASE_TIME_LIMIT_SECONDS = 2.0

# Tie-rule choices already made, per score cache, keyed by the stored hit
# they were made from.  A stored exact result is never replaced, so a choice
# stays correct for the session, and the status line, the guess prompt and
# the test command all ask for it without repeating the work.
_tie_rule_choices = weakref.WeakKeyDictionary()


def _tie_rule_choice(gs, soln, score_cache, policy, branch_key, hit):
    """The guess to show for soln's branch given its stored hit, after
    breaking ERD ties by lower worst case, then by possible answer (see
    wordle_engine.choose_under_tie_rule).

    Shows progress dots once the check has run for two seconds, like any
    other slow foreground computation here.  The worst-case check stops at
    TIE_RULE_WORST_CASE_TIME_LIMIT_SECONDS and the whole check at
    TIE_RULE_TIME_LIMIT_SECONDS, each keeping the best line found by then.
    """
    best_guess, best_erd, max_remaining_depth = hit[0], hit[1], hit[2]
    choices = _tie_rule_choices.setdefault(score_cache, {})
    key = (policy, branch_key, best_guess, best_erd, max_remaining_depth)
    choice = choices.get(key)
    if choice is not None:
        return choice

    started = time.time()
    progress = {'on': False, 'next_dot': 2.0}

    def _tick():
        elapsed = time.time() - started
        if elapsed < 2.0:
            return
        if not progress['on']:
            print('  Checking tied guesses...', end='', flush=True)
            progress['on'] = True
        if elapsed >= progress['next_dot']:
            print('.', end='', flush=True)
            progress['next_dot'] += 1.0

    choice = choose_under_tie_rule(
        soln.current_words, best_guess, best_erd, max_remaining_depth,
        soln.cache, score_cache,
        guesses=_erd_mode_config(gs).guesses_fn(gs, soln), policy=policy,
        pattern_matrix=gs.pattern_matrix,
        deadline=started + TIE_RULE_TIME_LIMIT_SECONDS,
        worst_case_deadline=started + TIE_RULE_WORST_CASE_TIME_LIMIT_SECONDS,
        heartbeat=_tick)
    elapsed = time.time() - started
    if progress['on']:
        suffix = '' if choice.complete else ', cut short at the time limit'
        print(f' {elapsed:.0f}s{suffix}')
    if (choice.guess != best_guess
            or choice.max_remaining_depth != max_remaining_depth
            or not choice.complete):
        logger.info(
            "Tie rule: %s (worst case %s) -> %s (worst case %s), %s in %.1fs",
            best_guess.upper(), max_remaining_depth, choice.guess.upper(),
            choice.max_remaining_depth,
            'complete' if choice.complete else 'cut short at the time limit',
            elapsed)
    choices[key] = choice
    return choice


def _format_cache_timestamp(mtime):
    """Human-readable last-write time for a ScoreCache.stats() mtime, or
    'n/a' if the cache has never been written to."""
    if not mtime:
        return "n/a"
    return datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M:%S')


def _current_candidate_tag(score_cache, word, start_time):
    """(word, elapsed_s, hits, misses) for the in-progress root-scan
    candidate `word`, started at `start_time` — or None if no candidate is
    currently in progress.

    hits/misses are score_cache.read_hits/read_misses accumulated since the
    previous candidate finished (each candidate's start resets these
    counters), so they describe *this* candidate's cache activity so far.
    """
    if word is None or start_time is None or score_cache is None:
        return None
    return word, time.time() - start_time, score_cache.read_hits, score_cache.read_misses


def _format_scan_progress(root_done, root_total, root_best, culled,
                           current_tag, indent=0, suffix=''):
    """Lines reporting progress through one ERD root scan: candidates
    done/total (+ optional suffix, e.g. ' cands'), how many were culled by
    the admissible lower bound, the best candidate found so far, and (if
    available) the in-progress candidate's elapsed time and cache hit/miss
    counts.

    Shared by the pre-prompt status block, ERDSolver's periodic "Targeted
    scan" report, and BranchPrecacheSolver's periodic "Opener scan"
    report. current_tag is (word, elapsed_s, hits, misses) or None — see
    _current_candidate_tag. Every line is prefixed with `indent` spaces;
    the candidate line gets two more.
    """
    pad = ' ' * indent
    best_part = ''
    if root_best is not None:
        bw, bs = root_best
        best_part = f', best: {bw.upper()} {bs:.3f}'
    lines = [f'{pad}{root_done:,}/{root_total:,}{suffix}, '
             f'{culled:,} culled{best_part}']
    if current_tag is not None:
        word, elapsed, hits, misses = current_tag
        lines.append(f'{pad}  {word.upper()}: {elapsed:.0f}s, '
                      f'{hits:,} hit/{misses:,} miss')
    return lines


def _format_branch_header(words_count):
    """'N words | ERD: computing...'"""
    return f'{words_count:,} words | ERD: computing...'


def _erd_solve_scores(soln, score_cache=None, policy=ERD_ALL, guesses=None,
                       budget=None):
    """
    Rank candidates by ERD using only cached branch values.
    Returns sorted (word, erd_cost) list, lowest first, for every candidate
    whose branches are all cached. Candidates with an uncached branch
    (e.g. ERD-pruned by candidate_cost_lower_bound in min_expected_guesses,
    so never recursed into)
    are skipped rather than failing the whole ranking — the chosen ERD
    winner is always fully cached, since it can't have been pruned. Returns
    None only if not a single candidate could be scored.

    score_cache: cache to read from; defaults to soln.score_cache (SQLite).
    policy:      cache namespace (ERD_ALL, ERD_ANSWERS, ERD_CONSTRAINED).
    guesses:     candidate words to rank.  Defaults to soln.current_words
                 (answer words only).  Pass the full word list to include
                 non-answer candidates in any-word mode.
    budget:      soln's current branch budget, or None for an unrestricted
                 read. Each candidate's response subgroups are one guess
                 deeper than soln, so they are read at budget - 1 — their
                 own next remaining budget.
    """
    from wordle_engine import _encode_response
    n = len(soln.current_words)
    sc = score_cache if score_cache is not None else soln.score_cache
    cache = soln.cache
    candidates = guesses if guesses is not None else soln.current_words
    child_budget = budget - 1 if budget is not None else None
    results = []
    for word in candidates:
        if cache and word in cache.answer_words:
            groups = cache.group_words(word, soln.current_words)
        else:
            groups = defaultdict(list)
            for answer in soln.current_words:
                pat = _encode_response(calculate_response(word, answer))
                groups[pat].append(answer)
        cost = 1.0
        ok = True
        for sg in groups.values():
            k = len(sg)
            if k == 0:  # pragma: no cover - defensive: response groups are never empty
                continue
            if k == 1 and sg[0] == word:
                continue  # all-green branch: solved, 0 extra guesses
            if k == 1:
                cost += 1.0 / n  # base case: one word left = 1 more guess
                continue
            hit = sc.read_for_budget(ScoreCache.encode_subset(sg), policy,
                                      child_budget)
            if hit is None:
                ok = False
                break
            cost += (k / n) * hit[1]
        if not ok:
            continue  # uncached branch — skip this candidate, try others
        results.append((word, cost))
    if not results:
        return None
    results.sort(key=lambda x: x[1])
    return results


def cmd_solve(gs):
    if gs.single:
        soln = gs.solutions[0]
    else:
        result = pick_one_or_all(gs, "Solve. ")
        if result is None:
            return
        key, val = result
        if key == 'all':
            soln = Solution.join(gs.solutions)
        else:
            soln = val

    set_display_context(soln)
    if not _has_remaining_words(soln):
        return

    # ERD option: available when the full tree for this position is cached
    # for the current input mode, at the position's own budget — a
    # budget-specific exact result counts here too, not only an
    # unrestricted one.
    erd_root = None
    erd_budget = _current_erd_budget(soln)
    erd_sc, erd_policy = _erd_cache_and_policy(gs, soln)
    if not soln._is_full_game() and erd_sc is not None:
        root_key = ScoreCache.encode_subset(soln.current_words)
        erd_root = erd_sc.read_for_budget(root_key, erd_policy, erd_budget)

    methods = list(ScoringMethod)
    erd_idx = len(methods) + 1
    print("\nScoring method:")
    for i, m in enumerate(methods):
        arrow = "^" if m.higher_is_better else "v"
        print(f"  {i + 1}. {m.label} ({arrow})")
    if erd_root is not None:
        print(f"  {erd_idx}. ERD: expected remaining depth (v) [{erd_root[1]:.3f}]")
    else:
        root_done, root_total, root_best = gs.last_erd_root_progress
        if root_total == 0:
            prog = 'ordering candidates...'
        elif root_best is not None:
            bw, bs = root_best
            prog = f'scanning root {root_done:,}/{root_total:,} — best so far {bw.upper()} {bs:.3f}'
        else:
            prog = f'scanning root {root_done:,}/{root_total:,}'
        print(f"  {erd_idx}. ERD: expected remaining depth  ({prog})")
    print(f"Choose (1-{erd_idx})? ", end='')
    try:
        raw = int(input().strip())
    except ValueError:
        print_error("Invalid choice.")
        return

    # ERD branch: candidates come from the effective guess vocabulary.
    if raw == erd_idx:
        if erd_root is None:
            print_error("ERD tree not ready yet. Wait for the [ERD ready] notification.")
            return
        erd_guesses = _erd_mode_config(gs).guesses_fn(gs, soln)
        scores = _erd_solve_scores(soln, erd_sc, erd_policy, guesses=erd_guesses,
                                    budget=erd_budget)
        if scores is None:  # pragma: no cover - defensive: a cached root implies cached branches
            print_error("ERD cache incomplete — some branches missing.")
            return
        print("\nERD:")
        print("Best guesses:")
        print_scored_list(scores, method=None)
        print(f"({len(scores)} of {len(erd_guesses):,} candidates fully "
              f"resolved; the rest were pruned during the root scan)")
        return

    try:
        method = methods[raw - 1]
    except IndexError:
        print_error("Invalid choice.")
        return

    wordlist = _resolve_candidate_wordlist(gs, soln)
    if wordlist is None:
        return

    # Fast path: already computed this session
    if soln.scores_updated and soln.scores_method == method:
        print(f"\n{method.label} (cached):")
        if method == ScoringMethod.ENTROPY_GAIN:
            print(f"(= = max entropy {_display_max_ent:.4f})")
        print("Best guesses:")
        print_scored_list(soln.scores, method)
        return

    n_in = len(wordlist)
    n_rem = len(soln.current_words)
    print(f"\nScoring {n_in:,} guesses vs {n_rem:,} words.")
    print(f"Method: {method.label}")

    tracker = ProgressTracker(n_in)
    results = soln.compute_scores(
        wordlist, method, progress_callback=tracker.update
    )
    tracker.finish()

    print(f"\n{method.label}:")
    if method == ScoringMethod.ENTROPY_GAIN:
        print(f"(= = max entropy {_display_max_ent:.4f})")
    print("Best guesses:")
    print_scored_list(results, method)


# ---------------------------------------------------------------------------
# Command: Grid (entropy vs max group size, Pareto-filtered)
# ---------------------------------------------------------------------------

def _compute_pareto(word_ent_mx):
    """
    Return the Pareto frontier: words where no other word has both
    strictly higher entropy AND strictly smaller max group size.

    Returns list of (word, ent, mx) in ascending mx order,
    only including mx levels that are not dominated.
    """
    from collections import defaultdict as _dd
    mx_best = {}  # mx -> best entropy at that level
    for word, ent, mx in word_ent_mx:
        if mx not in mx_best or ent > mx_best[mx]:
            mx_best[mx] = ent

    frontier_mxs = []
    running_max = -1.0
    for mx in sorted(mx_best):
        if mx_best[mx] > running_max:
            frontier_mxs.append(mx)
            running_max = mx_best[mx]

    return set(frontier_mxs)


def cmd_grid(gs):
    if gs.single:
        soln = gs.solutions[0]
    else:
        result = pick_one_or_all(gs, "Grid. ")
        if result is None:
            return
        key, val = result
        if key == 'all':
            soln = Solution.join(gs.solutions)
        else:
            soln = val

    set_display_context(soln)
    if not _has_remaining_words(soln):
        return

    wordlist = _resolve_candidate_wordlist(gs, soln)
    if wordlist is None:
        return

    methods = [ScoringMethod.ENTROPY_GAIN, ScoringMethod.MAX_GROUP_SIZE]
    n_in = len(wordlist)
    n_rem = len(soln.current_words)
    print(f"\nScoring {n_in:,} guesses vs "
          f"{n_rem:,} words.")
    print("Board: Entropy vs Max Group Size (Pareto view)")

    tracker = ProgressTracker(n_in)
    results = soln.compute_scores_multi(
        wordlist, methods,
        progress_callback=tracker.update
    )
    tracker.finish()

    # Build flat list for Pareto analysis
    word_ent_mx = [
        (word, scores[ScoringMethod.ENTROPY_GAIN],
         int(scores[ScoringMethod.MAX_GROUP_SIZE]))
        for word, scores in results
    ]

    frontier_mxs = _compute_pareto(word_ent_mx)

    # Group by mx, sorted by entropy descending within each group
    from collections import defaultdict as _dd
    mx_groups = _dd(list)
    for word, ent, mx in word_ent_mx:
        mx_groups[mx].append((word, ent))
    for mx in mx_groups:
        mx_groups[mx].sort(key=lambda x: -x[1])

    NEIGHBORS_PER_LEVEL = 4

    def ent_fmt(e):
        s = ScoringMethod.ENTROPY_GAIN.format_score(e)
        if _is_max_ent(e):
            s += '='
        return s

    print(f"\n(* = in answer set)")
    print("(showing Pareto frontier + top words per group size)")

    any_shown = False
    for mx in sorted(frontier_mxs):
        entries = mx_groups[mx]
        if not entries:
            continue
        to_show = entries[:NEIGHBORS_PER_LEVEL]
        any_shown = True
        print(f"\n  Max group {mx}  "
              f"({len(entries)} words at this level)")
        items = [
            f'{w}{_mark(w)}: {ent_fmt(e)}'
            for w, e in to_show
        ]
        print('\n'.join(format_columns(items)))

    if not any_shown:
        print("  (no words to display)")


# ---------------------------------------------------------------------------
# Command: Lookahead (two-step entropy)
# ---------------------------------------------------------------------------

LOOKAHEAD_N = 20


def cmd_lookahead(gs):
    if gs.single:
        soln = gs.solutions[0]
    else:
        result = pick_one_or_all(gs, "Lookahead. ")
        if result is None:
            return
        key, val = result
        if key == 'all':
            soln = Solution.join(gs.solutions)
        else:
            soln = val

    set_display_context(soln)

    n_rem = len(soln.current_words)
    if n_rem <= 2:
        print("Two or fewer words remain, "
              "lookahead not needed.")
        return

    print(f"How many top words? ({LOOKAHEAD_N}) ", end="")
    n_input = input().strip()
    if n_input:
        try:
            count = int(n_input)
            if count < 1:
                raise ValueError
        except ValueError:
            print_error("Invalid number.")
            return
    else:
        count = LOOKAHEAD_N

    # Compute entropy ranking if needed (transparently loads/saves SQLite)
    if (not soln.scores_updated
            or soln.scores_method != ScoringMethod.ENTROPY_GAIN):
        print("Computing entropy ranking for lookahead...")
        rank_words = (soln.current_words
                      if _is_possible_answers_mode(gs)
                      else gs.all_words)
        tracker = ProgressTracker(len(rank_words))
        soln.compute_scores(
            rank_words,
            ScoringMethod.ENTROPY_GAIN,
            progress_callback=tracker.update,
        )
        tracker.finish()

    top_n = soln.scores[:count]

    # Possible-answers mode: restrict step-2 candidates to the branch
    is_possible_answers = _is_possible_answers_mode(gs)
    if is_possible_answers:
        second_step_words = None
        mode_label = "possible answers (branch)"
    else:
        step2_count = max(count * count, 100)
        second_step_words = [w for w, _s in soln.scores[:step2_count]]
        mode_label = f"top {len(second_step_words)} guesses"

    print(f"\nTwo-step lookahead on top {len(top_n)} words "
          f"vs {n_rem:,} remaining.")
    print(f"  Second step: {mode_label}")

    # Count work for progress tracker (skipping cache hits)
    total_work = 0
    for word, first_ent in top_n:
        if soln.cache:
            grouped = soln.cache.group_words(word, soln.current_words)
        else:  # pragma: no cover - defensive: callers always supply a ResponseCache
            grouped = defaultdict(list)
            for answer in soln.current_words:
                from wordle_engine import _encode_response
                pat = _encode_response(calculate_response(word, answer))
                grouped[pat].append(answer)
        policy = 'full' if second_step_words else 'hard'
        for branch_words in grouped.values():
            cnt = len(branch_words)
            if cnt <= 2:
                continue
            if soln.score_cache:
                branch_key = ScoreCache.encode_subset(branch_words)
                if soln.score_cache.read(branch_key, policy) is not None:
                    continue
            total_work += (len(second_step_words)
                           if second_step_words else cnt)

    tracker = ProgressTracker(max(total_work, 1))

    start = time.perf_counter()
    results = soln.compute_lookahead(
        top_n,
        second_step_words=second_step_words,
        progress_callback=tracker.update,
    )
    tracker.finish()
    elapsed = time.perf_counter() - start
    print(f"  Elapsed: {elapsed:.1f}s")

    print(f"\nTwo-step entropy lookahead:")
    print(f"  {'Word':<7} {'Step1':>7}  "
          f"{'Step2':>7}  {'Total':>7}")
    print(f"  {'----':<7} {'-----':>7}  "
          f"{'-----':>7}  {'-----':>7}")
    for word, s1, s2, combined in results:
        m = _mark(word)
        me_flag = '=' if _is_max_ent(s1) else ' '
        print(f"  {word}{m} "
              f"{s1:7.4f}{me_flag} "
              f"{s2:7.4f}  "
              f"{combined:7.4f}")


# ---------------------------------------------------------------------------
# Command: Display
# ---------------------------------------------------------------------------

def cmd_display(gs):
    result = pick_one(gs, "Display. ")
    if result is None:
        return
    _, soln = result

    set_display_context(soln)
    n = len(soln.current_words)
    print(f"\n{n:,} words remaining:")
    if soln.scores_updated:
        score_map = {w: s for w, s in soln.scores if w in soln.current_words}
        filtered = sorted(score_map.items())  # alphabetical
        print(f"{soln.scores_method.label}:")
        print_scored_list(filtered, soln.scores_method)
    else:
        print_word_list(soln.current_words)
    print_guesses(soln)


# ---------------------------------------------------------------------------
# Command: Test
# ---------------------------------------------------------------------------

def _explain_conflict(pos, guess_word, recorded, hypothetical):
    """Return an English explanation of a conflict."""
    letter = guess_word[pos].upper()
    rec = recorded[pos]
    hyp = hypothetical[pos]

    has_other = any(
        recorded[j] != 'gray'
        for j in range(5)
        if j != pos
        and guess_word[j] == guess_word[pos]
    )

    if rec == 'gray':
        if has_other:
            return (f"no extra {letter} beyond "
                    "those found")
        return f"{letter} is not in the answer"
    elif rec == 'green':
        return f"position {pos + 1} must be {letter}"
    elif rec == 'yellow' and hyp == 'gray':
        return f"{letter} must be in the answer"
    elif rec == 'yellow' and hyp == 'green':
        return (f"{letter} can't be at "
                f"position {pos + 1}")
    return f"{letter}: expected {rec}, got {hyp}"


def _multistep_stats(word, soln, step2_pool=None, constraint_compliant=False,
                     all_words=None, erd_cache=None):
    """
    Compute 3-step expected entropy and group stats for a single word.
    Returns a dict with keys: step1, step2, step3, max_group_size,
    wt_avg, prob_finish, buckets.

    step2_pool: candidate pool for step 2. If None and not constraint_compliant,
        uses only the branch (answers-only mode).
    constraint_compliant: if True, compute valid step-2 candidates per branch
        by applying the step-1 response constraints to all_words.  Also
        switches the ERD computation to the hard-mode guess vocabulary,
        cached under ERD_CONSTRAINED.  Those values are path-dependent and
        meaningless to other games/positions, so they must never reach the
        persisted cross-game SQLite cache — erd_cache must be a
        MemoryScoreCache (the caller's long-lived, vocabulary-scoped
        gs.constrained_erd_cache when available, else a throwaway one).
    Step 3 always uses branch candidates — sub-branches are tiny.
    """
    cache = soln.cache
    remaining = soln.current_words
    n = len(remaining)

    _step1_methods = (ScoringMethod.ENTROPY_GAIN, ScoringMethod.MAX_GROUP_SIZE,
                      ScoringMethod.WEIGHTED_AVG, ScoringMethod.PROB_FINISH)
    for m in _step1_methods:
        soln._ensure_scores_loaded(m)

    if cache:
        s1_groups = cache.group_words(word, remaining)
    else:
        # Key by the same integer response code cache.group_words uses, so the
        # constraint-compliant branch below (decode_response(pat)) works whether
        # or not a ResponseCache was supplied — a tuple key would raise there.
        from wordle_engine import _encode_response
        s1_groups = defaultdict(list)
        for answer in remaining:
            pat = _encode_response(calculate_response(word, answer))
            s1_groups[pat].append(answer)

    _cached = soln.word_scores.get(word, {})
    if all(m in _cached for m in _step1_methods):
        step1    = _cached[ScoringMethod.ENTROPY_GAIN]
        max_group_size  = int(_cached[ScoringMethod.MAX_GROUP_SIZE])
        wt_avg   = _cached[ScoringMethod.WEIGHTED_AVG]
        prob_fin = _cached[ScoringMethod.PROB_FINISH]
    else:
        group_counts = {p: len(g) for p, g in s1_groups.items()}
        step1    = score_groups(group_counts, ScoringMethod.ENTROPY_GAIN)
        wt_avg   = score_groups(group_counts, ScoringMethod.WEIGHTED_AVG)
        max_group_size  = int(score_groups(group_counts, ScoringMethod.MAX_GROUP_SIZE))
        prob_fin = score_groups(group_counts, ScoringMethod.PROB_FINISH)
        soln.word_scores.setdefault(word, {})[ScoringMethod.ENTROPY_GAIN] = step1
        soln.word_scores[word][ScoringMethod.MAX_GROUP_SIZE]      = float(max_group_size)
        soln.word_scores[word][ScoringMethod.WEIGHTED_AVG] = wt_avg
        soln.word_scores[word][ScoringMethod.PROB_FINISH]  = prob_fin

    buckets = [0, 0, 0, 0, 0]
    for g in s1_groups.values():
        k = len(g)
        if k == 1:    buckets[0] += 1
        elif k <= 4:  buckets[1] += 1
        elif k <= 9:  buckets[2] += 1
        elif k <= 49: buckets[3] += 1
        else:         buckets[4] += 1

    # For step-2 SQLite caching, hard mode can't be keyed by branch key alone
    # because cands2 depends on the specific (word, pattern) constraint set.
    lc = soln.score_cache
    policy = None if constraint_compliant else ('full' if step2_pool is not None else 'hard')

    step2 = 0.0
    step3 = 0.0

    t0 = time.time()
    _prog = {'on': False, 'step3': False}

    for pat, branch_words in s1_groups.items():
        k = len(branch_words)
        if k <= 1:
            continue

        if constraint_compliant and all_words:
            resp = decode_response(pat)
            cands2 = answer_to_restriction(word, resp).apply(all_words)
        elif step2_pool is not None:
            cands2 = step2_pool
        else:
            cands2 = branch_words

        # Check SQLite branch cache (shares entries with compute_lookahead)
        branch_key = ScoreCache.encode_subset(branch_words) if (lc and policy) else None
        cache_hit = lc.read(branch_key, policy) if branch_key else None

        if cache_hit is not None:
            best2_word, best2_ent = cache_hit
            # One group computation to get sub-branches for step 3
            if cache:
                best2_grps = cache.group_words(best2_word, branch_words)
            else:  # pragma: no cover - defensive: callers always supply a ResponseCache
                best2_grps = defaultdict(list)
                for ans in branch_words:
                    p2 = tuple(calculate_response(best2_word, ans))
                    best2_grps[p2].append(ans)
        else:
            # Announce progress only if we've been computing more than 5 seconds
            if not _prog['on'] and time.time() - t0 > 5:  # pragma: no cover - timing-only progress print
                suffix = '2, 3' if _prog['step3'] else '2'
                print(f'  Computing entropy...{suffix}', end='', flush=True)
                _prog['on'] = True

            best2_ent = 0.0
            best2_word = None
            best2_grps = None
            for c2 in cands2:
                if cache:
                    sg = cache.group_words(c2, branch_words)
                else:
                    sg = defaultdict(list)
                    for ans in branch_words:
                        p2 = tuple(calculate_response(c2, ans))
                        sg[p2].append(ans)
                ent = score_groups(
                    {p: len(g) for p, g in sg.items()},
                    ScoringMethod.ENTROPY_GAIN,
                )
                if ent > best2_ent:
                    best2_ent = ent
                    best2_word = c2
                    best2_grps = sg

            if branch_key and best2_word:
                lc.write(branch_key, policy, best2_word, best2_ent)

        step2 += (k / n) * best2_ent

        if best2_grps:
            if not _prog['step3']:
                _prog['step3'] = True
                if _prog['on']:
                    print(', 3', end='', flush=True)
            for sub_sub in best2_grps.values():
                kk = len(sub_sub)
                if kk <= 1:
                    continue
                best3_ent = 0.0
                for c3 in sub_sub:
                    if cache:
                        ssc = cache.group_counts(c3, sub_sub)
                    else:
                        ssc = calculate_group_counts(c3, sub_sub)
                    ent = score_groups(ssc, ScoringMethod.ENTROPY_GAIN)
                    if ent > best3_ent:
                        best3_ent = ent
                step3 += (kk / n) * best3_ent

    if _prog['on']:
        print()  # finish the "Computing entropy..." line

    for m in _step1_methods:
        soln._persist_scores(m)

    # ERD: exact expected guesses for the current candidates mode, surfaced
    # purely from cache — never computed here. Exact ERD search over a large
    # guess vocabulary is combinatorially expensive (a single branch can
    # take tens of seconds), and that cost belongs solely to the background
    # ERDSolver, which uses its own short deadlines to detect when it has
    # bitten off more than it can chew. The foreground must never block on
    # it: each branch is an instant cache read, exactly mirroring how
    # print_status's ERD tag already works. A miss means "not cached yet" —
    # reported as unavailable (None) — not a cue to compute it live. As the
    # solver keeps populating the cache in the background, more of these
    # lookups become hits for free.
    erd = None
    if not soln._is_full_game():
        if constraint_compliant:
            # Hard-mode ERD values are path-dependent (the eligible guess
            # vocabulary depends on the exact constraints accumulated so
            # far) and must never reach the persisted, cross-game SQLite
            # cache. erd_cache (when supplied) is the long-lived,
            # vocabulary-scoped MemoryScoreCache shared with the solver for
            # this position — surfacing from it lets try-mode see whatever
            # the solver has already found. A throwaway empty cache is the
            # fallback for callers that don't have one (e.g. tests), which
            # simply means nothing is surfaceable yet.
            erd_policy = ERD_CONSTRAINED
            erd_score_cache = erd_cache if erd_cache is not None else MemoryScoreCache()
        elif all_words:
            erd_policy = ERD_ALL
            erd_score_cache = soln.score_cache
        else:
            erd_policy = ERD_ANSWERS
            erd_score_cache = soln.score_cache
        erd_cost = 1.0
        erd_ok = True
        for branch_words in s1_groups.values():
            k = len(branch_words)
            if k == 0:
                continue
            if k == 1 and branch_words[0] == word:
                continue  # all-green branch: already solved, 0 more guesses
            if k == 1:
                sub_erd = 1.0  # singleton: exactly one more guess, always cached-equivalent
            else:
                hit = erd_score_cache.read(ScoreCache.encode_subset(branch_words), erd_policy)
                sub_erd = hit[1] if hit is not None else None
            if sub_erd is None:
                erd_ok = False
                break
            erd_cost += (k / n) * sub_erd
        if erd_ok:
            erd = erd_cost

    return {
        'step1': step1, 'step2': step2, 'step3': step3,
        'max_group_size': max_group_size,
        'wt_avg': wt_avg, 'prob_finish': prob_fin,
        'buckets': buckets,
        'erd': erd,
    }


def _live_candidate_erd(word, soln, erd_policy, erd_score_cache, guesses,
                         pattern_matrix):
    """Exact ERD for playing `word` against soln's current branch, computed
    on demand instead of read from cache.

    _multistep_stats' erd field is cache-only by design (a passive display
    must never block) — a miss there just means "not cached yet", most
    often because the background solver's admissible-bound cutoff culled
    `word` as a candidate without ever computing its exact cost. An
    explicit test of this exact word has already asked for the extra
    computation, so evaluate_candidate runs here with that cutoff disabled
    (best_erd=inf), at the position's own remaining budget — the same
    budget the background solver selects every child at (see
    _current_erd_budget) — writing every sub-branch it resolves back to
    erd_score_cache. erd_policy/erd_score_cache/guesses must be the triple
    _erd_cache_and_policy and _erd_mode_config's guesses_fn produce for the
    caller's current (universe, compliance) grid cell, so the vocabulary
    searched and the cache namespace written match what the background
    solver uses for this exact mode. The result renders exactly like a
    cache hit — this only fills the gap, it doesn't annotate it.

    pattern_matrix should be gs.pattern_matrix — the same vectorized kernel
    ERDSolver._scan passes to min_expected_guesses. A fresh BranchFloorTable
    is built from it for this one call, mirroring what min_expected_guesses
    does internally when given guesses and no explicit table (it isn't
    reused across calls because each call here is its own one-candidate
    solve, not a shared multi-candidate search). Without both, every
    recursive node in this search falls back to the pure-Python reference
    path — negligible for a small branch, but on an all-words vocabulary of
    roughly 15,000 candidates this is the difference the "Numba is
    optional" section of AGENTS.md measures at up to ~4.5x, and this call
    runs synchronously in the foreground.

    Shows the same delayed progress dots as any other slow foreground
    computation in this file (see the "Computing entropy..." dots in this
    function's own step2/step3 loop above) once the computation has been
    running long enough to be worth reporting on, ending with how long it
    took — the honest substitute for an ETA, since the search's own
    branch-and-bound pruning makes the total amount of work unknowable in
    advance.

    Returns the exact expected remaining depth, or None if `word` gives no
    information at all (every remaining word would respond identically) or
    no strategy playing it can finish within the position's remaining
    budget — the same cases _multistep_stats' cache-only path would also
    report as unavailable.
    """
    branch_words = soln.current_words
    budget = _current_erd_budget(soln)
    branch_floor_table = BranchFloorTable(
        guesses, cache=soln.cache, pattern_matrix=pattern_matrix)

    t0 = time.time()
    prog = {'on': False, 'next_dot': 2.0}

    def _tick():
        elapsed = time.time() - t0
        if elapsed < 2.0:
            return
        if not prog['on']:
            print(f'  Computing ERD for {word.upper()}...', end='', flush=True)
            prog['on'] = True
        if elapsed >= prog['next_dot']:
            print('.', end='', flush=True)
            prog['next_dot'] += 1.0

    status, cost, _max_remaining_depth, _floor = evaluate_candidate(
        branch_words, word, soln.cache, erd_score_cache,
        best_erd=float('inf'), budget=budget, policy=erd_policy,
        guesses=guesses, heartbeat=_tick, pattern_matrix=pattern_matrix,
        branch_floor_table=branch_floor_table)

    if prog['on']:
        print(f' {time.time() - t0:.0f}s')

    return cost if status == SOLVED else None


# Words the test command compares side by side.  Five columns fit the phone's
# 49-column console because every value is formatted to at most six
# characters, the labels to at most eight, and the label column is followed
# by one space rather than two.
MAX_COMPARE_WORDS = 5

# ERDs over n answers are whole multiples of 1/n, so two that differ by less
# than this are the same ERD summed in a different order.
SCORE_TIE_TOLERANCE = 1e-9


def _default_test_words(gs, soln):
    """What a bare Enter at the test prompt would compare: the recommended
    guess, then every other remaining possible answer.  Empty when no guess
    is recommended yet or the list is longer than one comparison."""
    hit = _best_erd_guess(gs, soln)
    if hit is None:
        return []
    best_guess = hit[0]
    words = [best_guess] + [w for w in soln.current_words if w != best_guess]
    return words if len(words) <= MAX_COMPARE_WORDS else []


def _compare_words(words, soln, step2_pool=None, constraint_compliant=False,
                   all_words=None, erd_cache=None, gs=None):
    """Compare 2 to MAX_COMPARE_WORDS words side by side."""
    n = len(soln.current_words)

    print(f'\n  Computing {", ".join(w.upper() for w in words)}...', flush=True)
    all_stats = []
    for i, w in enumerate(words):
        if len(words) > 1:
            print(f'  [{i + 1}/{len(words)}] {w.upper()}', flush=True)
        all_stats.append(_multistep_stats(w, soln, step2_pool, constraint_compliant,
                                           all_words, erd_cache))

    lw = 8  # "+ ent. 2" = 8

    # Build all data rows up front so we can measure max column width
    totals = [s['step1'] + s['step2'] + s['step3'] for s in all_stats]
    # Resolved independently of _multistep_stats' own erd field, exactly as
    # cmd_test's single-word path does (see _live_candidate_erd's docstring):
    # that field's policy selection only ever distinguishes hard mode from
    # everything else, so it can surface a hit from the wrong grid cell's
    # cache namespace. gs is None only for callers (tests) that don't care
    # about ERD at all; a full-game position has no meaningful branch ERD.
    erd_vals = [s.get('erd') for s in all_stats]
    if gs is not None and not soln._is_full_game():
        erd_sc, erd_policy = _erd_cache_and_policy(gs, soln)
        if erd_sc is not None:
            erd_guesses = _erd_mode_config(gs).guesses_fn(gs, soln)
            erd_vals = [
                _live_candidate_erd(w, soln, erd_policy, erd_sc, erd_guesses,
                                    gs.pattern_matrix)
                for w in words
            ]
    # (label, values, format, higher_better, mark_full_tie).  A row whose
    # words all tie marks no cell unless mark_full_tie: a full ERD tie is
    # itself the answer the comparison is read for.
    data_rows = [
        ('Wt avg',    [s['wt_avg']      for s in all_stats], '{:.1f}', False, False),
        (_METHOD_SHORT[ScoringMethod.MAX_GROUP_SIZE],
         [s['max_group_size'] for s in all_stats], '{:d}', False, False),
        ('Solve%',    [s['prob_finish'] for s in all_stats], '{:.1%}', True, False),
    ]
    if any(v is not None for v in erd_vals):
        data_rows.append(('ERD', erd_vals, '{:.3f}', False, True))
    data_rows.append(('Ent. 1', [s['step1'] for s in all_stats], '{:.3f}', True, False))
    if n > 2:
        data_rows += [
            ('+ ent. 2', [s['step2'] for s in all_stats], '{:.3f}', True, False),
            ('+ ent. 3', [s['step3'] for s in all_stats], '{:.3f}', True, False),
            ('Tot. ent', totals,                           '{:.3f}', True, False),
        ]

    bucket_labels = ['1:', '2-4:', '5-9:', '10-49:', '50+:']
    bucket_higher = [True, False, False, False, False]
    bucket_rows = []
    for bi, (lbl, hb) in enumerate(zip(bucket_labels, bucket_higher)):
        vals = [s['buckets'][bi] for s in all_stats]
        if any(vals):
            bucket_rows.append((lbl, vals, '{:d}', hb, False))

    # Column width: wide enough for word names AND every formatted value.
    # Using a consistent format per row means right-justifying to cw
    # automatically aligns decimal points within each row.
    cw = max(len(w) + 1 for w in words)  # +1 for the answer-set '*' marker
    for _, values, fmt, _, _ in data_rows + bucket_rows:
        for v in values:
            if v is not None:
                cw = max(cw, len(fmt.format(v)))

    def is_tie(a, b):
        return abs(a - b) < SCORE_TIE_TOLERANCE

    def print_row(label, values, fmt, higher_better, mark_full_tie):
        padded = [('—'.rjust(cw) if v is None else fmt.format(v).rjust(cw))
                  for v in values]
        # The best value is chosen by more precision than is printed, so a
        # cell can be green beside one that prints the same.
        valid = [v for v in values if v is not None]
        best = None
        if len(valid) >= 2:
            best = max(valid) if higher_better else min(valid)
            if not mark_full_tie and all(is_tie(v, best) for v in valid):
                best = None
        print(f'  {label:<{lw}} ', end='')
        for i, (p, v) in enumerate(zip(padded, values)):
            if i:
                print('  ', end='')
            if best is not None and v is not None and is_tie(v, best):
                with colored_text('green'):
                    print(p, end='')
            else:
                print(p, end='')
        print()

    print(f'\n  {n:,} words:')
    print(f'  {"":>{lw}} '
          + '  '.join((w.upper() + _mark(w).strip()).rjust(cw)
                      for w in words))

    for row in data_rows:
        print_row(*row)

    if bucket_rows:
        print()
        for row in bucket_rows:
            print_row(*row)


def cmd_test(gs, inline=''):
    result = pick_one(gs, "Test. ")
    if result is None:
        return
    _, soln = result

    set_display_context(soln)
    if not _has_remaining_words(soln):
        return

    if _is_hard_mode(gs):
        # Reuse the long-lived, vocabulary-scoped hard-mode ERD cache so
        # try-mode and the background solver trade sub-results for free —
        # both use the exact same eligible-guess vocabulary for this position.
        # The default below reads this cache too, so scope it first.
        eligible = soln.constraint_compliant_words(gs.all_words)
        gs.constrained_erd_cache.set_scope(
            MemoryScoreCache.fingerprint_vocabulary(eligible))

    if inline:
        line = inline
    else:
        line = input_with_default(
            "Words to test? ",
            " ".join(_default_test_words(gs, soln))).strip()

    words = line.lower().split()
    if not 1 <= len(words) <= MAX_COMPARE_WORDS:
        print_error(f"Test takes 1 to {MAX_COMPARE_WORDS} words, "
                    f"not {len(words):,}.")
        return
    wrong_length = [w for w in words if len(w) != 5]
    if wrong_length:
        print_error("Not 5 letters: "
                    + ", ".join(w.upper() for w in wrong_length) + ".")
        return

    # Derive step-2 pool and hard-mode flag from the current grid selection
    erd_cache = None
    if _is_hard_mode(gs):
        step2_pool = None
        constraint_compliant = True
        erd_cache = gs.constrained_erd_cache
    elif _is_possible_answers_mode(gs):
        step2_pool = None
        constraint_compliant = False
    else:  # unfiltered (all words, or answer-shaped words) — cap at 200
           # top-entropy; searching all 12k is ~65x slower, and even the
           # ~3,200-word answer-shaped vocabulary benefits from the cap
        constraint_compliant = False
        if (soln.scores_updated
                and soln.scores_method == ScoringMethod.ENTROPY_GAIN):
            step2_pool = [w for w, _ in soln.scores[:200]]
        else:
            step2_pool = soln.all_answers

    try:
        if len(words) > 1:
            _compare_words(words, soln, step2_pool, constraint_compliant, gs.all_words, erd_cache, gs)
            return
        word = words[0]

        # Show pattern if answer is set
        if soln.answer_word:
            resp = calculate_response(word, soln.answer_word)
            print(f'\n  vs {soln.answer_word.upper()}: ',
                  end='')
            print_colored_pattern(resp)
            print('  ', end='')
            print_colored_word(word, resp)
            print()

        # Consistency check
        if soln.guesses:
            consistent = True
            for gw, recorded in soln.guesses:
                hyp = calculate_response(gw, word)
                if hyp != recorded:
                    if consistent:
                        print("  Conflicts:")
                        consistent = False
                    print(f'    {gw.upper()}: ', end='')
                    print_colored_pattern(recorded)
                    print(' vs ', end='')
                    print_colored_pattern(hyp)
                    print()
                    for pos in range(5):
                        if recorded[pos] != hyp[pos]:
                            reason = _explain_conflict(
                                pos, gw, recorded, hyp
                            )
                            print(f'      -> {reason}')
            if consistent:
                print('  Consistent with all guesses.')
            else:
                print('  Not a valid candidate.')

        # Scores
        if soln.cache:
            groups = soln.cache.group_counts(word, soln.current_words)
        else:  # pragma: no cover - defensive: callers always supply a ResponseCache
            groups = calculate_group_counts(word, soln.current_words)
        n = len(soln.current_words)
        in_answers = _mark(word).strip()
        label = f'{word.upper()}'
        if in_answers:
            label += ' (in answer set)'
        print(f'\n  {label} vs {n} words:')
        for m in ScoringMethod:
            s = score_groups(groups, m)
            extra = ''
            if (m == ScoringMethod.ENTROPY_GAIN
                    and _is_max_ent(s)):
                extra = ' = max'
            print(f'    {m.label}: '
                  f'{m.format_score(s)}{extra}')
        print(f'    Groups: {len(groups)}')

        # Multi-step lookahead for this word
        if n > 2:
            st = _multistep_stats(word, soln, step2_pool, constraint_compliant,
                                  gs.all_words, erd_cache)
            mode = ('hard mode' if constraint_compliant
                    else (f'top {len(step2_pool)}' if step2_pool else 'possible answers'))
            print(f'\n  Multi-step lookahead ({mode}):')
            total = st['step1'] + st['step2'] + st['step3']
            # Resolved independently of st['erd']: _multistep_stats' own
            # policy selection there only ever distinguishes hard mode from
            # everything else, so for either ALL_ANSWERS grid cell it reads
            # (and would report a hit from) the unrelated ERD_ALL namespace
            # instead of ERD_ANSWERS/ERD_ANSWERS_UNFILTERED. Going through
            # _live_candidate_erd unconditionally for the actual current
            # mode sidesteps that entirely — its own cache reuse (via
            # evaluate_candidate/_solve_subset) is just as cheap as a plain
            # read when the position is already fully cached under the
            # right scope, and only computes live, with the delayed
            # progress dots, on a genuine miss.
            erd = None
            if not soln._is_full_game():
                erd_sc, erd_policy = _erd_cache_and_policy(gs, soln)
                if erd_sc is not None:
                    erd_guesses = _erd_mode_config(gs).guesses_fn(gs, soln)
                    erd = _live_candidate_erd(
                        word, soln, erd_policy, erd_sc, erd_guesses,
                        gs.pattern_matrix)
            chain_vals = [st['step1'], st['step2'], st['step3'], total]
            _vw = max(len(f'{v:.4f}') for v in chain_vals)
            _rows = []
            if erd is not None:
                _rows.append(('ERD:', f'{erd:>{_vw}.3f} exp remaining depth'))
            _rows += [
                ('Entropy 1:', f'{st["step1"]:>{_vw}.4f}'),
                ('+ ent. 2:',  f'{st["step2"]:>{_vw}.4f}'),
                ('+ ent. 3:',  f'{st["step3"]:>{_vw}.4f}'),
                ('Total:',     f'{total:>{_vw}.4f}'),
            ]
            _lw = max(len(lbl) for lbl, _ in _rows)
            for lbl, val in _rows:
                print(f'    {lbl:<{_lw}}  {val}')

        # Group size distribution
        sorted_groups = sorted(groups.items(), key=lambda x: -x[1])
        b = [0, 0, 0, 0, 0]
        for _, cnt in sorted_groups:
            if cnt == 1:
                b[0] += 1
            elif cnt <= 4:
                b[1] += 1
            elif cnt <= 9:
                b[2] += 1
            elif cnt <= 49:
                b[3] += 1
            else:
                b[4] += 1
        labels = ['1', '2-4', '5-9', '10-49', '50+']
        pairs = [f'{lbl}:{n}' for lbl, n in zip(labels, b) if n]
        prefix = '  Response group sizes: '
        width = get_display_width()
        print()
        cur = prefix
        for i, pair in enumerate(pairs):
            sep = '  ' if cur != prefix else ''
            if len(cur) + len(sep) + len(pair) <= width:
                cur += sep + pair
            else:
                print(cur)
                cur = '    ' + pair
        print(cur)

    except Exception as e:
        print_error(f"Error: {e}")
        raise


# ---------------------------------------------------------------------------
# Command: Include / Exclude
# ---------------------------------------------------------------------------

def cmd_include(gs):
    result = pick_one(gs, "Include. ")
    if result is None:
        return
    _, soln = result
    print("Letters to include? ", end="")
    soln.include_letters(input().strip().lower())


def cmd_exclude(gs):
    result = pick_one(gs, "Exclude. ")
    if result is None:
        return
    _, soln = result
    print("Letters to exclude? ", end="")
    soln.exclude_letters(input().strip().lower())


# ---------------------------------------------------------------------------
# Command: Reset
# ---------------------------------------------------------------------------

def cmd_reset(gs):
    if gs.single:
        print("Reset? (y/n) ", end="")
        if input().strip().lower() == 'y':
            gs.reset_all()
            print("Reset.")
        else:
            print("Cancelled.")
    else:
        result = pick_one_or_all(gs, "Reset. ")
        if result is None:
            return
        key, val = result
        if key == 'all':
            gs.reset_all()
            print("All reset.")
        else:
            val.reset()
            print(f"Solution {key + 1} reset.")


# ---------------------------------------------------------------------------
# Command: Undo
# ---------------------------------------------------------------------------

def cmd_undo(gs):
    if gs.single:
        soln = gs.solutions[0]
    else:
        result = pick_one(gs, "Undo. ")
        if result is None:
            return
        _, soln = result

    if not soln.guesses:
        print("  Nothing to undo.")
        return

    last_word, last_resp = soln.guesses[-1]
    if soln.undo_guess():
        n = len(soln.current_words)
        print(f"  Undid: {last_word.upper()} "
              f"({format_response(last_resp)})")
        print(f"  {n:,} words remaining.")
    else:
        print("  Nothing to undo.")


# ---------------------------------------------------------------------------
# Command: Verify ERD cache
# ---------------------------------------------------------------------------

def cmd_verify_erd(gs):
    if gs.single:
        soln = gs.solutions[0]
    else:
        result = pick_one(gs, "Verify. ")
        if result is None:
            return
        _, soln = result

    set_display_context(soln)

    if soln._is_full_game():
        print_error("No ERD entry to verify for the starting position.")
        return

    erd_sc, erd_policy = _erd_cache_and_policy(gs, soln)
    if erd_sc is None:  # pragma: no cover - defensive: every grid cell maps to a cache
        print_error("ERD not available for this mode.")
        return

    words = soln.current_words
    report = verify_erd_cache(words, soln.cache, erd_sc, erd_policy)
    root = report[0]

    print(f"\nERD cache check: {len(words)} words, policy {erd_policy}")
    if root['status'] == 'uncached':
        print("  Not cached yet.")
        return

    print(f"  root: best={root['best_guess'].upper()} {root['best_score']:.4f}  "
          f"reconstructed={root['reconstructed']:.4f}  [{root['status'].upper()}]")

    if isinstance(erd_sc, ScoreCache):
        detail = erd_sc.read_detail(ScoreCache.encode_subset(words), erd_policy)
        if detail:
            ts = datetime.fromtimestamp(detail[2]).strftime('%Y-%m-%d %H:%M:%S')
            print(f"  written: {ts} local")

    counts = {}
    for r in report:
        counts[r['status']] = counts.get(r['status'], 0) + 1
    summary = ", ".join(f"{n} {s}" for s, n in counts.items())
    print(f"  checked {count_noun(len(report), 'cached subtree node')}: "
          f"{summary}")

    mismatches = [r for r in report if r['status'] == 'mismatch']
    for r in mismatches[:5]:  # pragma: no cover - integrity report; only on a corrupted cache
        print(f"    MISMATCH: {r['n']}-word subset, best={r['best_guess'].upper()} "
              f"{r['best_score']:.4f} vs reconstructed {r['reconstructed']:.4f}")

    if root['status'] == 'mismatch' and isinstance(erd_sc, ScoreCache):  # pragma: no cover - only on a corrupted cache
        print("\n  Root entry contradicts its own cached subtree.")
        print("  d = delete it so it recomputes  (anything else = leave it)")
        if input().strip().lower() == 'd':
            erd_sc.delete(ScoreCache.encode_subset(words), erd_policy)
            print("  Deleted.")


# ---------------------------------------------------------------------------
# Command: Precache ERD for sibling branches
# ---------------------------------------------------------------------------

def cmd_precache(gs):
    if gs.precache_solver is not None and gs.precache_solver.is_alive():
        s = gs.precache_solver
        print(f"\nPrecache running for {s.guess_word.upper()}: "
              f"{s.branches_done}/{s.branches_total} branches done "
              f"({s.branches_skipped} pre-cached).")
        print("Stop it? (y/N) ", end='')
        if input().strip().lower() == 'y':
            s.stop()
            gs.precache_solver = None
            print("Stopped.")
        return

    if not gs.single:
        print_error("Precache requires a single board.")
        return
    soln = gs.solutions[0]
    if not soln._is_full_game():
        print_error("Precache search can be run only at the root with "
                     "no guesses applied. Press 'r' to reset, then "
                     "'p' again.")
        return
    set_display_context(soln)

    cfg = _erd_mode_config(gs)
    if cfg.policy != ERD_ALL or not cfg.persist:
        print_error("Precache only available in 'any word / any answer' "
                     "mode (press 'c' to switch).")
        return

    print("\nGuess word to precache branches for? ", end='')
    guess_word = input().strip().lower()
    if len(guess_word) != 5 or guess_word not in gs.all_words:
        print_error("Invalid word.")
        return

    branches = enumerate_branches(soln.current_words, guess_word)
    if not branches:
        print("Nothing to precache (no branch has 2+ words).")
        return

    # Largest (most probable) branches first: branch_words is a subset of
    # current_words, so its size is exactly that response's probability
    # under a uniform prior over the remaining answers. Cache the
    # most-likely real-game outcomes first, even though they're also the
    # slowest to compute.
    branches.sort(key=lambda b: len(b[1]), reverse=True)

    # Upfront scan so the status line is accurate immediately, rather than
    # only catching up as the background loop reaches each cached branch.
    precached_keys = {
        ScoreCache.encode_subset(words) for _, words in branches
        if gs.score_cache.read(ScoreCache.encode_subset(words), ERD_ALL) is not None
    }

    gs.precache_solver = BranchPrecacheSolver(
        guess_word, branches, gs.all_answers, gs.all_words,
        gs.score_cache_path, anchor_word_count=len(soln.current_words),
        precached_keys=precached_keys, pattern_matrix=gs.pattern_matrix)
    gs.precache_solver.start()
    print(f"Precaching ERD for {len(branches)} branches of "
          f"{guess_word.upper()} in the background "
          f"({len(precached_keys)} already cached).")


# ---------------------------------------------------------------------------
# Command: Answer (simulation mode)
# ---------------------------------------------------------------------------

def cmd_answer(gs):
    result = pick_one_or_all(gs, "Answer. ")
    if result is None:
        return
    key, val = result

    if key == 'all':
        local_solns = list(enumerate(gs.solutions))
    else:
        local_solns = [(key, val)]

    for i, soln in local_solns:
        if not gs.single:
            print(f'  Solution {i + 1}: ', end='')

        if soln.answer_word:
            print(f"{soln.answer_word.upper()}. "
                  "Clear? (y/n) ", end="")
            ans = input().strip().lower()
            if ans == 'y':
                soln.answer_word = None
                print("  Simulation off.")
            else:
                print("  New word (or blank): ", end="")
                new = input().strip().lower()
                if new and len(new) == 5:
                    soln.answer_word = new
                    print(f"  Answer: {new.upper()}")
        else:
            print("Answer word? ", end="")
            new = input().strip().lower()
            if len(new) != 5:
                print_error("Must be 5 letters.")
            else:
                soln.answer_word = new
                print(f"  Simulation on: {new.upper()}")


# ---------------------------------------------------------------------------
# Command: Wordlist count
# ---------------------------------------------------------------------------

def cmd_wordcount(gs):
    print("How many games? ", end="")
    try:
        wc = int(input().strip())
        if wc < 1:
            raise ValueError
        gs.solutions = [
            Solution(gs.all_answers, gs.all_words,
                     gs.cache, gs.score_cache)
            for _ in range(wc)
        ]
        if wc > 1:
            print("How many per row? ", end="")
            gs.columns = int(input().strip())
        else:
            gs.columns = 1
        label = "game" if wc == 1 else "games"
        print(f"Set up {wc} {label}.")
    except (ValueError, TypeError):
        print_error("Invalid number.")


# ---------------------------------------------------------------------------
# Command: Hard mode toggle
# ---------------------------------------------------------------------------

def cmd_candidates(gs):
    universe_options = [
        (GuessUniverse.ALL_WORDS,   f"all words ({len(gs.all_words):,})"),
        (GuessUniverse.ALL_ANSWERS, f"possible answers ({len(gs.all_answers):,})"),
    ]
    compliance_options = [
        (ComplianceFilter.UNFILTERED, "unfiltered"),
        (ComplianceFilter.COMPLIANT,  "must satisfy revealed clues"),
    ]
    print(f"\nCandidates mode (current: {_candidate_label(gs.universe, gs.compliance)}):")

    print("Draw candidates from:")
    for i, (_, label) in enumerate(universe_options, 1):
        print(f"  {i}. {label}")
    print("Choose (1-2)? ", end="")
    try:
        universe = universe_options[int(input().strip()) - 1][0]
    except (ValueError, IndexError):
        print_error("Invalid choice.")
        return

    print("Must they satisfy every clue revealed so far?")
    for i, (_, label) in enumerate(compliance_options, 1):
        print(f"  {i}. {label}")
    print("Choose (1-2)? ", end="")
    try:
        compliance = compliance_options[int(input().strip()) - 1][0]
    except (ValueError, IndexError):
        print_error("Invalid choice.")
        return

    gs.universe, gs.compliance = universe, compliance
    print(f"  Candidates: {_candidate_label(universe, compliance)}")


# ---------------------------------------------------------------------------
# Command: Help
# ---------------------------------------------------------------------------

def cmd_help(gs):
    cand = _candidate_label(gs.universe, gs.compliance)
    if gs.single:
        aw = gs.solutions[0].answer_word
        sim = aw.upper() if aw else "off"
        nguesses = len(gs.solutions[0].guesses)
    else:
        sim_count = sum(
            1 for s in gs.solutions if s.answer_word
        )
        sim = f"{sim_count}/{len(gs.solutions)} set"
        nguesses = "?"
    lc = gs.score_cache
    la_rows, ws_rows, rd_rows, mtime = lc.stats()
    cache_ts = _format_cache_timestamp(mtime)
    print(f"""
  g = Guess a word (Enter alone plays the best ERD word, when known)
  s = Solve (find best guess)
  b = Board (entropy vs max group size)
  l = Lookahead (two-step entropy)
  d = Display remaining words
  t = Test 1 to 5 words (Enter alone compares the best ERD word
      with the remaining answers, when they fit)
  i = Include letters (filter)
  x = eXclude letters (filter)
  u = Undo last guess  ({nguesses} guesses so far)
  v = Verify ERD cache entry for this position
  p = Precache ERD for sibling branches of a guess (only before 1st guess)
  r = Reset
  a = Answer for simulation ({sim})
  w = Game count (quordle, etc.)
  c = Candidates: {cand}
  ? = This help

  Cache: {gs.score_cache_path}
    {la_rows:,} branch picks, {ws_rows:,} word scores, {rd_rows:,} decompositions, last write {cache_ts}
""")
    solver = gs.solver
    if solver is not None and solver.word_stats:
        stats = solver.word_stats
        has_cpu = any(r[3] is not None for r in stats)
        total_wall = sum(r[2] for r in stats)
        total_cpu  = sum(r[3] for r in stats if r[3] is not None)

        def _fmt_t(secs):
            if secs < 0.001:
                return f"{secs*1000:.2f}ms"
            if secs < 10.0:
                return f"{secs*1000:.0f}ms"
            return f"{secs:.1f}s"

        if has_cpu:
            print(f"  ERD root scan: {len(stats)} words timed this pass, "
                  f"{_fmt_t(total_cpu)} cpu / {_fmt_t(total_wall)} wall  "
                  f"(cumulative: {_fmt_t(solver.cumulative_cpu_s)} cpu / "
                  f"{_fmt_t(solver.cumulative_wall_s)} wall)")
        else:
            print(f"  ERD root scan: {len(stats)} words timed this pass, "
                  f"{_fmt_t(total_wall)} wall  "
                  f"(cumulative: {_fmt_t(solver.cumulative_wall_s)} wall)")
        hdr_time = "cpu/wall" if has_cpu else "wall"
        hdr_per_miss = "cpu/miss" if has_cpu else "wall/miss"
        print(f"  {'rank':>5}  {'word':<8}  {hdr_time:>16}  {'hits':>10}  {'misses':>7}  {hdr_per_miss:>8}")
        for rank, word, wall, cpu, hits, misses in stats:
            if has_cpu and cpu is not None:
                sleep_s = wall - cpu
                sleep_tag = f"  [+{_fmt_t(sleep_s)} sleep]" if sleep_s > 5 else ""
                time_col = f"{_fmt_t(cpu)}/{_fmt_t(wall)}{sleep_tag}"
                primary_t = cpu
            else:
                time_col = _fmt_t(wall)
                primary_t = wall
            per_miss = _fmt_t(primary_t / misses) if misses else "n/a"
            print(f"  {rank:>5}  {word.upper():<8}  {time_col:>16}  {hits:>10,}  {misses:>7,}  {per_miss:>8}")
        print()


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

COMMANDS = {
    'g': cmd_guess,
    's': cmd_solve,
    'b': cmd_grid,
    'l': cmd_lookahead,
    'd': cmd_display,
    't': cmd_test,
    'i': cmd_include,
    'x': cmd_exclude,
    'u': cmd_undo,
    'v': cmd_verify_erd,
    'p': cmd_precache,
    'r': cmd_reset,
    'a': cmd_answer,
    'w': cmd_wordcount,
    'c': cmd_candidates,
    '?': cmd_help,
}


def print_status(gs, solver=None):
    """Print current game status.

    solver: the live ERDSolver for the current position, if any — read
            directly (not via a snapshot in `gs`) so a guess that just
            narrowed current_words can't show a now-superseded branch's
            progress. The word-set check below catches that: if the
            solver's word set doesn't match the position being displayed,
            its numbers aren't about this position, so there's nothing
            honest to show yet.
    """
    refresh_display_width()
    print(f'\n{"=" * get_display_width()}')
    if gs.single:
        soln = gs.solutions[0]
        set_display_context(soln)
        if soln.answer_word:
            with colored_text("yellow"):
                print(f"Sim: {soln.answer_word.upper()}")
        if soln.fallback_active:
            with colored_text("yellow"):
                print("(using full guess vocabulary)")
        words = soln.current_words
        n = len(words)
        if n == 0:
            with colored_text("red"):
                print("No words remaining!")
        elif n == 1:
            nguesses = len(soln.guesses)
            if not soln.solved:
                # Down to one candidate by deduction: it still takes one
                # more real Wordle guess to play it and see the win.
                nguesses += 1
            label = "guess" if nguesses == 1 else "guesses"
            print_success(f"Solved: {words[0]} | {nguesses} {label}")
        else:
            nguesses = len(soln.guesses)
            label = "guess" if nguesses == 1 else "guesses"
            line = f"{n:,} words left | {nguesses} {label} so far"
            scan_lines = []
            hit = _best_erd_guess(gs, soln)
            if hit is not None:
                line += f' | {hit[1]:.3f} {hit[0].upper()}{_mark(hit[0])}'
            elif solver is not None and set(solver._words) == set(words):
                if solver.root_total == 0:
                    scan_lines = ['ERD: ordering candidates...']
                else:
                    scan_lines = _format_scan_progress(
                        solver.root_done, solver.root_total,
                        solver.root_best, solver.culled,
                        solver.current_word_tag(), suffix=' cands')
            # Scoring method cache status: one LIMIT 1 probe per method.
            if soln.score_cache is not None:
                branch_key = ScoreCache.encode_subset(words)
                cached_methods = [
                    label for m in ScoringMethod
                    for label in (_METHOD_SHORT.get(m),)
                    if label is not None
                    and soln.score_cache.has_scores(
                        branch_key, m.name.lower())
                ]
                if cached_methods:
                    scan_lines.append(f'Scores ready: {" ".join(cached_methods)}')
            if gs.precache_solver is not None and gs.precache_solver.is_alive():
                scan_lines.append(gs.precache_solver.branches_line())
            print(line)
            for scan_line in scan_lines:
                print(scan_line)
    else:
        n = len(gs.solutions)
        print(f'{n} wordlists')
        for i, soln in enumerate(gs.solutions):
            words = soln.current_words
            print(f'{i + 1:3d}: ', end='')
            if len(words) == 0:
                with colored_text("red"):
                    print('0 remaining')
            elif len(words) == 1:
                print('1 remaining', end='')
                print_success(f'  {words[0]}')
            else:
                print(f'{len(words):,} remaining', end='')
                if soln.fallback_active:
                    with colored_text("yellow"):
                        print(' [fallback]', end='')
                if soln.answer_word:
                    with colored_text("yellow"):
                        print(f'  sim:{soln.answer_word}',
                              end='')
                print()


# ---------------------------------------------------------------------------
# ERD background solver
# ---------------------------------------------------------------------------

class ERDSolver(threading.Thread):
    """Daemon thread: fills the ERD cache proactively for the current position.

    Runs while the main thread blocks on input(), giving background ERD
    computation at zero latency cost to the user.

    persist=True  (ANY_WORD / POSSIBLE_ANSWERS): uses a private SQLite
                  ScoreCache connection; results survive across sessions.
    persist=False (CONSTRAINT_COMPLIANT): uses the caller-supplied
                  seed_mem_cache (a long-lived, vocabulary-scoped
                  MemoryScoreCache — see GameState.constrained_erd_cache).
                  Results are transient because the eligible guess set is
                  path-dependent, but the cache itself survives across runs:
                  its internal scoping makes stale entries unreachable and
                  recurring vocabularies reusable, with no caller bookkeeping.

    policy must be passed explicitly: ERD_ALL, ERD_ANSWERS, or ERD_CONSTRAINED.
    """

    def __init__(self, current_words, all_answers, effective_guesses,
                 score_cache_path,
                 policy=ERD_ALL, persist=True, seed_mem_cache=None,
                 last_guess=None, budget=None, pattern_matrix=None):
        super().__init__(daemon=True, name='ERDSolver')
        self._words = list(current_words)        # snapshot
        self._all_answers = all_answers
        self._effective_guesses = effective_guesses
        self._cache_path = score_cache_path
        self._rcache = None   # set in run() after opening a thread-private connection
        self._policy = policy
        self._persist = persist
        self._seed_mem_cache = seed_mem_cache
        self._pattern_matrix = pattern_matrix
        # Allowed remaining depth from this position (budget + guess_depth =
        # GAME_GUESSES). None means unconstrained ERD (legacy behaviour).
        self._budget = budget
        # (word, response) of the guess that produced _words — used only to
        # title the periodic "Targeted scan" report (see _scan). None in
        # tests that construct an ERDSolver directly without a Solution.
        self._last_guess = last_guess
        self._cancel = threading.Event()
        self._paused = threading.Event()
        self._paused.set()  # initially running (not paused)
        self.root_done = 0        # candidates fully scored so far in the root scan
        self.root_total = 0       # size of the root scan; 0 means not started yet
        self.root_best = None     # (word, erd) — best candidate found so far
        self.culled = 0           # top-level candidates pruned without recursing
        self.word_stats = []      # [(rank, word, wall_s, cpu_s, hits, misses), ...]
        # Live mid-word progress: a single opener can take far longer than
        # the gap between progress_callback firings (it recurses through its
        # whole branch tree before reporting). These let the status line
        # and the periodic report show that work is happening *during* that
        # word, not just between words. Read from the main thread; written
        # only by this thread, so plain attributes are safe under the GIL.
        self.current_word = None        # word being evaluated right now, or None
        self.current_word_start = None  # time.time() when it started
        self._score_cache = None        # set in _scan; current_word_tag's source
        # Sums of wall_elapsed/cpu_elapsed across ALL passes (while-loop
        # iterations) for this position, never reset. word_stats only holds
        # the current pass — words completed in an earlier pass replay from
        # cache near-instantly, so per-pass sums understate total work spent.
        self.cumulative_cpu_s = 0.0
        self.cumulative_wall_s = 0.0

    def stop(self):
        self._cancel.set()
        self._paused.set()  # unblock any paused wait so the thread can see _cancel

    def pause(self):
        self._paused.clear()

    def resume(self):
        self._paused.set()

    def run(self):
        if not self._words:
            # No candidates at all (e.g. a contradictory response the
            # fallback couldn't recover from) — nothing to search.
            # _solve_subset has no n==0 guard, only n==1, so falling
            # through to _scan would spin _scan's retry loop forever: every
            # min_expected_guesses([], ...) call returns None with no loss
            # ever recorded to trip the budget-floor exit.
            return
        if len(self._words) == 2:
            # A guess outside branch_words is never itself the answer, so
            # both response outcomes still cost >= 1 further guess — no
            # outside word can beat (or tie) the 1.5 average a branch word
            # achieves. Restrict the root scan to branch_words: the true
            # optimum is found (and cached) almost instantly instead of
            # scanning the full guess vocabulary for a foregone conclusion.
            self._effective_guesses = self._words
        if self._persist:
            score_cache = ScoreCache(self._cache_path, self._all_answers)
        else:
            score_cache = self._seed_mem_cache
        # The response_cache supplied at construction (gs.cache) wraps a
        # SQLite connection opened on the main thread — sqlite3 connections
        # cannot be shared across threads. Replace it with one private to
        # this thread, backed by this thread's own connection (persist=True)
        # or none at all (persist=False — hard mode's eligible-guess
        # branches are small enough that recomputing decompositions
        # in-memory costs nothing noticeable).
        self._rcache = ResponseCache(self._all_answers,
                                     score_cache if self._persist else None)
        try:
            if len(self._words) == 1:
                self._solve_singleton(score_cache)
            else:
                self._scan(score_cache)
        finally:
            if self._persist:
                score_cache.close()

    def _solve_singleton(self, score_cache):
        """Record and announce the closed-form ERD (1.0, the word itself)
        for a branch already narrowed to one answer.

        min_expected_guesses/_solve_subset short-circuits n==1 without
        touching score_cache at all — every leaf of a full solve is a
        singleton, so caching each one there would bloat the table for no
        benefit. The interactive per-position solver has the opposite
        shape (one specific singleton, visited once), so it writes the row
        itself: without it, cmd_scores' cache read for this branch would
        never succeed and its ERD option would report "not ready" forever.

        Reports cost 1.0 unconditionally, without checking self._budget: a
        singleton always takes exactly one more guess to play regardless of
        the cap, and nothing elsewhere in the CLI enforces the GAME_GUESSES
        cap either (cmd_guess only refuses a further guess once
        current_words is already down to 1, never on guess count), so
        there is no existing convention here for a budget-exhausted branch
        to match.
        """
        word = self._words[0]
        branch_key = ScoreCache.encode_subset(self._words)
        if score_cache.read(branch_key, self._policy) is None:
            score_cache.write(branch_key, self._policy, word, 1.0, max_depth=1)
        self.root_done = 1
        self.root_total = 1
        self.root_best = (word, 1.0)
        if not self._cancel.is_set():
            print(f'\n  [ERD ready: 1.000 {word.upper()}]', flush=True)
            logger.info("ERD ready: 1.000 %s", word.upper())

    def _ranked_root_guesses(self, score_cache):
        """Order root-scan candidates so a still-incomplete scan's running
        best is actually meaningful, instead of an artifact of the guess
        list's (alphabetical) file order.

        Sorted by max-group-size ascending, then entropy descending: a
        small worst-case group bounds how badly a guess can turn out, which
        is the property ERD itself is fundamentally about, so this ordering
        tracks ERD quality far more closely than alphabetical position does.
        Entropy breaks ties among equal worst-cases — a sharper distribution
        elsewhere in the partition tends to retire more words sooner. With
        this order, "best so far" early in the scan is a real signal, not
        a coin flip, and the true winner tends to surface early too.
        """
        def _cancel_check():  # pragma: no cover - cancel/pause race during ranking
            if self._cancel.is_set():
                return True
            if not self._paused.is_set():
                self._paused.wait()      # block while main thread is busy
            return self._cancel.is_set()

        if self._cancel.is_set():
            return self._effective_guesses
        return rank_candidates_by_max_group_size_then_entropy_gain(
            self._words, self._effective_guesses, self._rcache, score_cache,
            cancel_check=_cancel_check,
        )

    def _on_root_progress(self, done, total, best_guess, best_erd):
        if self._cancel.is_set():
            return
        self.root_done = done
        self.root_total = total
        self.root_best = (best_guess, best_erd)

    def _start_word(self, score_cache, ranked_guesses, done):
        """Mark the start of opener ranked_guesses[done] for live progress
        (current_word_tag below) — separate from word_stats, which only
        records *completed* words. Resets the cache's read counters so
        current_word_tag's hit/miss counts describe only this candidate."""
        self.current_word = ranked_guesses[done] if done < len(ranked_guesses) else None
        self.current_word_start = time.time()
        score_cache.reset_read_counters()

    def current_word_tag(self):
        """(word, elapsed_s, hits, misses) for the opener currently being
        evaluated, or None if nothing is in progress — see
        _current_candidate_tag."""
        return _current_candidate_tag(self._score_cache, self.current_word,
                                       self.current_word_start)

    def _scan(self, score_cache):
        policy = self._policy
        root_key = ScoreCache.encode_subset(self._words)
        try:
            if score_cache.read(root_key, policy) is not None:
                return  # already done from a prior session

            self._score_cache = score_cache
            ranked_guesses = self._ranked_root_guesses(score_cache)
            if self._cancel.is_set():
                return

            logger.info("ERDSolver scan started: %d words, policy=%s",
                         len(self._words), policy)

            # Run the root scan directly.  Uncached branches are computed
            # on-the-fly and written to the cache as a side effect (via
            # cache_all_scores), so the cache fills progressively during the
            # scan.  No pre-caching phase needed: the root scan is its own
            # bottom-up fill, and progress is visible immediately.
            #
            # The scan may be paused mid-run when the main thread starts a
            # foreground operation.  cancel_check returns True on both true
            # cancellation and on pause, causing min_expected_guesses to abort
            # and return None.  After a pause, we wait for resume and retry
            # from the top — partial results already written to score_cache
            # survive the abort, so the retry picks up from cache rather than
            # starting over.
            def _cancel_or_paused():
                return self._cancel.is_set() or not self._paused.is_set()

            # time.thread_time() measures CPU time for this thread only —
            # it doesn't advance during iOS process suspension or while the
            # main thread holds the GIL.  wall time is also recorded so the
            # gap reveals how long the phone was asleep during a word.
            _has_thread_time = hasattr(time, 'thread_time')
            _cpu_now = time.thread_time if _has_thread_time else lambda: None

            word_wall = [time.time()]
            word_cpu  = [_cpu_now()]  # None if thread_time unavailable

            # Periodic "Targeted scan" report — same shape and 30s cadence
            # as BranchPrecacheSolver's "Opener scan" report, for the one
            # position this solver is scanning. Only prints if last_guess
            # was supplied (always true from main(); some tests omit it).
            last_print = [time.time()]

            def _maybe_print():
                if self._last_guess is None:
                    return
                now = time.time()
                if now - last_print[0] < 30:
                    return
                last_print[0] = now
                last_word, last_resp = self._last_guess
                logger.info(
                    "Targeted scan of %s %s: %d/%d done, %d culled, "
                    "best=%s, candidate=%s",
                    last_word.upper(), format_response(last_resp),
                    self.root_done, self.root_total, self.culled,
                    self.root_best, self.current_word_tag())
                print()
                print_line_with_pattern(
                    f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} '
                    f'Targeted scan of {last_word.upper()} ', last_resp)
                lines = ['  ' + _format_branch_header(len(self._words))]
                lines.extend(_format_scan_progress(
                    self.root_done, self.root_total, self.root_best,
                    self.culled, self.current_word_tag(), indent=2))
                print('\n'.join(lines), flush=True)

            def _progress(done, total, best_guess, best_erd):
                wall_elapsed = time.time() - word_wall[0]
                cpu_t = _cpu_now()
                cpu_elapsed = (cpu_t - word_cpu[0]
                               if cpu_t is not None and word_cpu[0] is not None
                               else None)
                self.cumulative_wall_s += wall_elapsed
                if cpu_elapsed is not None:
                    self.cumulative_cpu_s += cpu_elapsed
                hits   = score_cache.read_hits
                misses = score_cache.read_misses
                # ranked_guesses[done-1] is the word just evaluated;
                # best_guess is the running best across all words so far.
                evaluated = ranked_guesses[done - 1]
                self.word_stats.append(
                    (done, evaluated, wall_elapsed, cpu_elapsed, hits, misses))
                # done counts every top-level candidate considered, including
                # ones ERD-pruned with no recursion at all (so no
                # _progress call); word_stats only counts ones that ran to
                # completion. The gap is candidates culled before recursing.
                self.culled = done - len(self.word_stats)
                word_wall[0] = time.time()
                word_cpu[0]  = _cpu_now()
                self._on_root_progress(done, total, best_guess, best_erd)
                self._start_word(score_cache, ranked_guesses, done)
                _maybe_print()

            # budget starts as the caller's constrained value (None = already
            # unconstrained). If a constrained search proves the position a
            # loss, it is set to None once so the loop falls back to an
            # unconstrained best-effort recommendation instead of silence.
            budget = self._budget
            while True:
                self.root_done = 0
                self.root_total = 0
                self.root_best = None
                self.culled = 0
                self.word_stats = []
                word_wall[0] = time.time()
                word_cpu[0]  = _cpu_now()
                self._start_word(score_cache, ranked_guesses, 0)
                result = min_expected_guesses(
                    self._words, self._rcache, score_cache,
                    guesses=ranked_guesses,
                    policy=policy,
                    progress_callback=_progress,
                    cancel_check=_cancel_or_paused,
                    heartbeat=_maybe_print,
                    budget=budget,
                    pattern_matrix=self._pattern_matrix,
                )
                if result is not None:
                    if not self._cancel.is_set():
                        word = self.root_best[0] if self.root_best else None
                        word_tag = f' {word.upper()}' if word else ''
                        label = ('ERD ready' if budget == self._budget
                                 else 'ERD best-effort (unconstrained)')
                        print(f'\n  [{label}: {result:.3f}{word_tag}]',
                              flush=True)
                        logger.info("%s: %.3f%s", label, result, word_tag)
                    else:
                        logger.info("ERDSolver cancelled before result delivered")
                    return
                if self._cancel.is_set():
                    logger.info("ERDSolver cancelled mid-scan")
                    return
                # A None result means either an abort (cancel/pause fired
                # cancel_check mid-search) or a genuine budget floor. The
                # main thread's pause()/resume() wrap tightly around each
                # command handler, so `self._paused` can already be set
                # again by the time we get here even after a real pause
                # aborted the search — reading it now would misclassify
                # that race as a floor. Read the persisted loss record
                # instead: write_loss for the root only ever happens when
                # the search actually exhausted every candidate without one
                # succeeding (an abort returns before reaching that code),
                # so this check is race-free ground truth.
                if budget is not None:
                    loss_budget = score_cache.read_loss(root_key, policy)
                    if loss_budget is not None and budget <= loss_budget:
                        print(f'\n  [ERD: no guaranteed finish within {budget} guesses]',
                              flush=True)
                        logger.info("ERD: no guaranteed finish within %d guesses", budget)
                        if budget == self._budget:
                            budget = None  # retry unconstrained, clearly labeled above
                            continue
                        return
                # Paused — wait for the main thread to finish its operation.
                self._paused.wait()
                if self._cancel.is_set():  # pragma: no cover - cancel-while-paused race
                    logger.info("ERDSolver cancelled while paused")
                    return
        except sqlite3.OperationalError:
            logger.exception(
                "ERDSolver scan aborted (OperationalError): %d words, "
                "policy=%s, %d/%d done, %d culled, candidate=%s",
                len(self._words), policy, self.root_done, self.root_total,
                self.culled, self.current_word_tag())
            return


# ---------------------------------------------------------------------------
# Branch precache background solver
# ---------------------------------------------------------------------------

class BranchPrecacheSolver(threading.Thread):
    """Daemon thread: fills branch_best_by_policy (ERD_ALL) for every
    not-yet-cached branch of `guess_word`, one at a time, in `branches`
    order. Always persist=True (SQLite) — precaching only makes sense for
    the persisted, universe-scoped ERD_ALL cache.

    Resumable for free: each branch is skipped if score_cache.read(root_key,
    ERD_ALL) already has an entry — whether written by an earlier precache
    run or by the live ERDSolver after the user actually played that branch.

    rcache is built once and shared across all branches in this run.
    ResponseCache._ensure caches each guess's decomposition blob after first
    load, so the first non-skipped branch loads/builds the decomposition
    blobs (mostly already in response_decomposition from prior runs), and
    every subsequent branch's group_counts/group_words calls are pure
    in-memory lookups.
    """

    def __init__(self, guess_word, branches, all_answers, all_words,
                 score_cache_path, anchor_word_count, precached_keys=frozenset(),
                 pattern_matrix=None):
        super().__init__(daemon=True, name='BranchPrecacheSolver')
        self.guess_word = guess_word
        self._branches = branches            # [(code, branch_words), ...]
        self._all_answers = all_answers
        self._all_words = all_words
        self._cache_path = score_cache_path
        self._pattern_matrix = pattern_matrix
        self.anchor_word_count = anchor_word_count
        self._cancel = threading.Event()
        self._paused = threading.Event()
        self._paused.set()
        # precached_keys: encode_subset() keys found cached by cmd_precache's
        # upfront scan, so the status line is accurate from the first
        # moment instead of only catching up as run()'s loop reaches them.
        self._precached_keys = precached_keys
        self.branches_total = len(branches)
        self.branches_done = len(precached_keys)
        self.branches_skipped = len(precached_keys)
        self.current_branch_code = None
        self.current_branch_size = None
        self.root_done = 0
        self.root_total = 0
        self.root_best = None
        self.culled = 0
        # Live mid-candidate progress, mirroring ERDSolver — see
        # _current_candidate_tag / current_word_tag.
        self.current_word = None
        self.current_word_start = None
        self._score_cache = None  # set in run(); current_word_tag's source

    def stop(self):
        self._cancel.set()
        self._paused.set()

    def pause(self):
        self._paused.clear()

    def resume(self):
        self._paused.set()

    def _start_word(self, score_cache, ranked_guesses, done):
        """Mark the start of candidate ranked_guesses[done] for live
        progress — see ERDSolver._start_word."""
        self.current_word = ranked_guesses[done] if done < len(ranked_guesses) else None
        self.current_word_start = time.time()
        score_cache.reset_read_counters()

    def current_word_tag(self):
        """(word, elapsed_s, hits, misses) for the candidate currently being
        evaluated, or None — see _current_candidate_tag."""
        return _current_candidate_tag(self._score_cache, self.current_word,
                                       self.current_word_start)

    def branches_line(self, done=False):
        """'Branches: D/T[ done], S hit/C miss' — S branches were already
        cached (a "hit" against the persisted ERD_ALL cache) and C were
        computed this run (a "miss")."""
        computed = self.branches_done - self.branches_skipped
        suffix = ' done' if done else ''
        return (f'Branches: {self.branches_done}/{self.branches_total}{suffix}, '
                f'{self.branches_skipped} hit/{computed} miss')

    def _branches_starting_line(self):
        return f'Branches: 0/{self.branches_total}, {self.branches_skipped} cached'

    def run(self):
        if self._cancel.is_set():
            return
        score_cache = ScoreCache(self._cache_path, self._all_answers)
        rcache = ResponseCache(self._all_answers, score_cache)
        self._score_cache = score_cache

        def _title():
            return (f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} '
                    f'Opener scan of {self.guess_word.upper()}')

        try:
            if self._cancel.is_set():
                return
            print(f'\n{_title()}\n{self._branches_starting_line()}', flush=True)
            logger.info("BranchPrecacheSolver started: %s, %d branches (%d pre-cached)",
                         self.guess_word.upper(), self.branches_total,
                         self.branches_skipped)
            for code, words in self._branches:
                if self._cancel.is_set():  # pragma: no cover - per-branch cancel/pause race
                    return
                if not self._paused.is_set():  # pragma: no cover - per-branch cancel/pause race
                    self._paused.wait()
                if self._cancel.is_set():  # pragma: no cover - per-branch cancel/pause race
                    return

                self.current_branch_code = code
                self.current_branch_size = len(words)
                root_key = ScoreCache.encode_subset(words)
                if root_key in self._precached_keys:
                    continue  # already counted by cmd_precache's upfront scan
                if score_cache.read(root_key, ERD_ALL) is not None:
                    self.branches_skipped += 1
                    self.branches_done += 1
                    continue

                def _ranking_cancel_check():  # pragma: no cover - cancel/pause race during ranking
                    if self._cancel.is_set():
                        return True
                    if not self._paused.is_set():
                        self._paused.wait()
                    return self._cancel.is_set()

                def _cancel_or_paused():
                    return self._cancel.is_set() or not self._paused.is_set()

                ranked = rank_candidates_by_max_group_size_then_entropy_gain(
                    words, self._all_words, rcache, score_cache,
                    cancel_check=_ranking_cancel_check)
                if self._cancel.is_set():
                    return

                response_pat = decode_response(code)
                logger.info("Branch %s (%d words) starting (%d/%d branches)",
                             format_response(response_pat), len(words),
                             self.branches_done + 1, self.branches_total)
                last_print = [time.time()]
                progress_calls = [0]

                def _maybe_print():
                    now = time.time()
                    if now - last_print[0] < 30:
                        return
                    last_print[0] = now
                    logger.info(
                        "Opener scan of %s, branch %s (%d words): "
                        "%d/%d done, %d culled, best=%s, candidate=%s",
                        self.guess_word.upper(), format_response(response_pat),
                        self.current_branch_size, self.root_done, self.root_total,
                        self.culled, self.root_best, self.current_word_tag())
                    print()
                    print(_title())
                    print(self.branches_line())
                    print_line_with_pattern(
                        '  Branch ', response_pat,
                        f' | {self.current_branch_size:,} words | '
                        f'ERD: computing...')
                    print('\n'.join(_format_scan_progress(
                        self.root_done, self.root_total, self.root_best,
                        self.culled, self.current_word_tag(), indent=2)),
                        flush=True)

                def _progress(done, total, best_guess, best_erd):
                    self.root_done = done
                    self.root_total = total
                    self.root_best = (best_guess, best_erd)
                    progress_calls[0] += 1
                    # done counts every top-level candidate considered,
                    # including ones ERD-pruned with no recursion at
                    # all; progress_calls only counts ones that ran to
                    # completion. The gap between them is candidates culled
                    # by the admissible lower bound before recursing.
                    self.culled = done - progress_calls[0]
                    self._start_word(score_cache, ranked, done)
                    _maybe_print()

                while True:
                    self.root_done = 0
                    self.root_total = len(ranked)
                    self.root_best = None
                    self.culled = 0
                    progress_calls[0] = 0
                    self._start_word(score_cache, ranked, 0)
                    result = min_expected_guesses(
                        words, rcache, score_cache,
                        guesses=ranked, policy=ERD_ALL,
                        progress_callback=_progress,
                        cancel_check=_cancel_or_paused,
                        # Fires on every recursive call, including cache
                        # hits — unlike _progress, which can go quiet for a
                        # long time while the first top-level candidate
                        # (best_erd still unbounded) recurses through its
                        # whole subtree.
                        heartbeat=_maybe_print,
                        pattern_matrix=self._pattern_matrix)
                    if result is not None:
                        break
                    if self._cancel.is_set():  # pragma: no cover - cancel/pause-retry race
                        return
                    self._paused.wait()  # pragma: no cover - cancel/pause-retry race
                    if self._cancel.is_set():  # pragma: no cover - cancel/pause-retry race
                        return

                self.branches_done += 1
                best_guess, _ = score_cache.read(root_key, ERD_ALL)
                logger.info("Branch %s done: %.3f %s (%d/%d branches, %d culled)",
                             format_response(response_pat), result, best_guess.upper(),
                             self.branches_done, self.branches_total, self.culled)
                print()
                print(_title())
                print(self.branches_line())
                print_line_with_pattern(
                    '  Branch ', response_pat,
                    f' | {self.current_branch_size:,} words | '
                    f'done: {result:.3f} {best_guess.upper()}')
                print(f'  {self.culled:,}/{self.root_total:,} culled',
                      flush=True)

            print(f'\n{_title()}\n{self.branches_line(done=True)}', flush=True)
            logger.info("BranchPrecacheSolver complete: %s, %d/%d branches (%d pre-cached)",
                         self.guess_word.upper(), self.branches_done,
                         self.branches_total, self.branches_skipped)
        except sqlite3.OperationalError:
            logger.exception(
                "BranchPrecacheSolver aborted (OperationalError): %s, "
                "branch=%s (%d/%d branches), candidate=%s",
                self.guess_word.upper(),
                format_response(decode_response(self.current_branch_code))
                    if self.current_branch_code is not None else None,
                self.branches_done, self.branches_total,
                self.current_word_tag())
            return
        finally:
            logger.info(
                "BranchPrecacheSolver exiting: %s, %d/%d branches done "
                "(%d cached), current branch=%s, candidate=%s",
                self.guess_word.upper(), self.branches_done, self.branches_total,
                self.branches_skipped,
                format_response(decode_response(self.current_branch_code))
                    if self.current_branch_code is not None else None,
                self.current_word_tag())
            score_cache.close()


def main():  # pragma: no cover - interactive REPL loop, exercised manually
    ensure_runtime_dir()
    log_path = os.path.abspath(LOG_FILE)
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s %(threadName)-20s %(levelname)-7s %(message)s"))
    logger.addHandler(file_handler)
    logger.setLevel(logging.INFO)
    logger.info("=== %s started (%s) ===", BUILD, _platform_label())

    print(f"{BUILD} {_platform_label()}")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    all_answers = load_word_list(ANSWER_FILE)
    all_words = load_word_list(WORDS_FILE)
    print(f"Loaded {len(all_answers):,} answers, "
          f"{len(all_words):,} guesses.")

    # A cold response-pattern matrix build runs inside GameState and can take
    # long enough to look like a hung startup; this line is the feedback.
    print("Opening cache...", flush=True)
    gs = GameState(all_answers, all_words)
    _size_str = _fmt_size(os.path.getsize(gs.score_cache_path))
    _db_mtime = gs.score_cache.last_write_ts()
    print(f"  {_size_str}, last write {_format_cache_timestamp(_db_mtime)}")
    _root_hit = gs.score_cache.read(
        ScoreCache.encode_subset(all_answers), ERD_ALL)
    if _root_hit is not None:
        print(f"  Opening ERD: solved · {_root_hit[0].upper()} {_root_hit[1]:.3f}")
    else:
        print(f"  Opening ERD: in progress")

    print_status(gs)
    _solver = None
    _solver_key = None
    while True:
        # Precache and the live branch ERDSolver must never run concurrently
        # (see BranchPrecacheSolver) — stop precache the moment the position
        # changes: a guess, an include/exclude filter, or leaving single-board
        # mode. It does not auto-resume; the user must press 'p' again.
        if gs.precache_solver is not None and gs.precache_solver.is_alive():
            soln0 = gs.solutions[0] if gs.single else None
            if (soln0 is None
                    or not soln0._is_full_game()
                    or len(soln0.current_words) != gs.precache_solver.anchor_word_count):
                gs.precache_solver.stop()
                gs.precache_solver = None
        elif gs.precache_solver is not None and not gs.precache_solver.is_alive():
            gs.precache_solver = None

        # Keep a solver running for the current game position across REPL
        # turns — tearing it down and rebuilding it on every keystroke (even
        # when the branch hasn't changed) starves it of the very thing that
        # makes it useful: minutes of uninterrupted background time to build
        # out the ERD cache.  It also raced a fresh solver against the old
        # one's still-finishing root computation, producing duplicate
        # "[ERD ready]" announcements for the same value.  Replace it only
        # when the branch actually changes (or the game ends); otherwise let
        # it keep going while input() blocks.
        if gs.single and not gs.solutions[0]._is_full_game():
            soln0 = gs.solutions[0]
            cfg = _erd_mode_config(gs)
            effective_guesses = cfg.guesses_fn(gs, soln0)
            branch_key = _solver_branch_key(gs, soln0, effective_guesses)
            if _solver is None or not _solver.is_alive() or branch_key != _solver_key:
                if _solver is not None:
                    _solver.stop()
                seed_cache = None
                if _is_hard_mode(gs):
                    # Hard-mode ERD results are valid only for the exact
                    # eligible-guess vocabulary that produced them.  Scope the
                    # long-lived cache to that vocabulary's fingerprint:
                    # entries from other vocabularies become invisible (no
                    # false hits across undo / reset / replay), while a
                    # recurring vocabulary's entries become reusable again
                    # automatically — no eviction needed.
                    gs.constrained_erd_cache.set_scope(branch_key[2])
                    seed_cache = gs.constrained_erd_cache
                _solver = ERDSolver(
                    soln0.current_words,
                    gs.all_answers,
                    effective_guesses,
                    gs.score_cache_path,
                    policy=cfg.policy,
                    persist=cfg.persist,
                    seed_mem_cache=seed_cache,
                    last_guess=tuple(soln0.guesses[-1]),
                    budget=GAME_GUESSES - len(soln0.guesses),
                    pattern_matrix=gs.pattern_matrix,
                )
                _solver.start()
                _solver_key = branch_key
        elif _solver is not None:
            _solver.stop()
            _solver = None
            _solver_key = None

        print(datetime.now().strftime('%H:%M:%S'))
        print(f"Command (gsbldtixurawcvp?)? ", end="")
        try:
            cmd = input().strip()
        except EOFError:
            if _solver is not None:
                _solver.stop()
            if gs.precache_solver is not None:
                gs.precache_solver.stop()
            print()
            print("Exiting.")
            break
        except KeyboardInterrupt:
            if _solver is not None:
                _solver.stop()
            if gs.precache_solver is not None:
                gs.precache_solver.stop()
            print()
            print("Interrupted.")
            break

        if _solver is not None:
            gs.last_erd_root_progress = (_solver.root_done, _solver.root_total,
                                         _solver.root_best)
        gs.solver = _solver

        if not cmd:
            print_status(gs, _solver)
            continue
        handler = COMMANDS.get(cmd[0])
        if handler:
            try:
                inline = cmd[1:].strip()
                if _solver is not None:
                    _solver.pause()
                if gs.precache_solver is not None:
                    gs.precache_solver.pause()
                try:
                    if inline and handler is cmd_test:
                        cmd_test(gs, inline)
                    else:
                        handler(gs)
                finally:
                    if _solver is not None:
                        _solver.resume()
                    if gs.precache_solver is not None:
                        gs.precache_solver.resume()
            except Exception as e:
                print_error(f"Error: {e}")
                raise
        else:
            print_error(f"Unknown: {cmd}")
        print_status(gs, _solver)


if __name__ == '__main__':
    main()
