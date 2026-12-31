"""Browser contract tests for the self-contained report client."""

from contextlib import contextmanager
import collections
import copy
import itertools
import json
import math
from http.server import ThreadingHTTPServer
from html.parser import HTMLParser
import os
import re
import shutil
import subprocess
import tempfile
from threading import Event, Thread
import unittest
from unittest import mock
from urllib.parse import unquote

import report_model
from report_model import ReportOpeners
from report_server import ServerConfiguration, load_fixtures, make_handler
from tests.webkit_container import WebKitContainerUnavailable, start_webkit_server

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


ROOT = os.path.dirname(os.path.dirname(__file__))
FIXTURE_DIRECTORY = os.path.join(ROOT, "tests", "fixtures", "reports")
# The client's DEFAULT_POLL; a re-render lands on every one of these.
CLIENT_POLL_INTERVAL_MILLIS = 2000
CLIENT_PATH = os.path.join(ROOT, "report_client.html")
# Read from the client itself, so a test using it cannot drift from it.
with open(CLIENT_PATH) as _client:
    STUCK_REQUEST_TIMEOUT_MILLIS = int(re.search(
        r"STUCK_REQUEST_TIMEOUT_MILLIS=(\d+)", _client.read()).group(1))
# The sweep strip arrives as a base64 bitset, one bit per candidate, sized by
# the whole candidate list rather than by how far the sweep has reached.  A
# test therefore states both numbers: how many candidates the branch holds and
# how many of them are swept.
SWEEP_BITMAP_JS = (
    "const sweepBitmap=(sweptCount,candidateCount)=>{"
    "const bytes=new Uint8Array(Math.ceil(candidateCount/8));"
    "for(let index=0;index<sweptCount;index++)bytes[index>>3]|=1<<(index&7);"
    "let binary='';"
    "for(const byte of bytes)binary+=String.fromCharCode(byte);"
    "return btoa(binary);};"
)
# The leaderboard ships its ranking as parallel arrays rather than one object
# per row, so a test that wants N ranked openers states the count and gets the
# columns.  ERDs are laid on the lattice the denominator defines, which is what
# the cards render as exact fractions; `perNumerator` openers share each ERD,
# which is how a test packs a histogram bin past the length of a listed range.
# Words count up in base 26 from AAAAA, so each is five letters and the
# server will answer a breakdown request for it.
LEADERBOARD_COLUMNS_JS = (
    "const leaderboardColumns=(rowCount,denominator,perNumerator=1)=>{"
    "const bytes=new Uint8Array(Math.ceil(rowCount/8));"
    "let words='';"
    "for(let index=0;index<rowCount;index++)"
    "words+=Array.from({length:5},(_,place)=>"
    "String.fromCharCode(97+Math.floor(index/26**(4-place))%26)).join('');"
    "let binary='';"
    "for(const byte of bytes)binary+=String.fromCharCode(byte);"
    "return {word_width:5,words,erd_denominator:denominator,"
    "erd_numerator:Array.from({length:rowCount},(_,index)=>"
    "Math.round(3.5*denominator)+Math.floor(index/perNumerator)),"
    "max_remaining_depth:Array.from({length:rowCount},()=>6),"
    "word_is_answer_bitmap:btoa(binary)};};"
)
# A card fetches its response groups as it nears the viewport, so a test that
# measures positions waits for every breakdown in reach to land first; a
# measurement taken mid-arrival describes a page that is still moving.
BREAKDOWNS_SETTLED_JS = (
    "() => ![...document.querySelectorAll('.leaderboard-breakdown:not(.drawn)')]"
    ".some(node => { const box = node.getBoundingClientRect();"
    " return box.bottom > -400 && box.top < innerHeight + 400; })"
)
SETTLE_BREAKDOWNS_JS = (
    "const settleBreakdowns = async () => {"
    "for (let attempt = 0; attempt < 400 && !(" + BREAKDOWNS_SETTLED_JS + ")();"
    " attempt++) await new Promise(resolve => setTimeout(resolve, 25));"
    "for (let frame = 0; frame < 3; frame++)"
    " await new Promise(requestAnimationFrame);};"
)
# Both browser suites run by default, and a browser that will not start is a
# failure rather than a skip.  This client is used overwhelmingly from WebKit
# (Safari and iOS Chrome), so a run that quietly covered only Chromium would
# report green while leaving the primary engine untested.
#
# Each engine has one opt-out, for an environment that genuinely cannot host
# it — no playwright, or for WebKit neither a native build nor a container
# runtime to fall back to.  Setting one is a deliberate statement that this
# run does not cover that engine; a run covering neither sets both.
SKIP_CHROMIUM_TESTS = os.environ.get("SKIP_CHROMIUM_TESTS") == "1"
SKIP_WEBKIT_TESTS = os.environ.get("SKIP_WEBKIT_TESTS") == "1"

# Longer than the grid choreography, so a report applied before this has elapsed
# is one the transition has already finished with.
GRID_TRANSITION_DURATION_MILLIS = 1700

# Helpers for the grid-transition tests, prepended to their page scripts.
#
# parkThePoll matters more than it looks: these tests sample across more than a
# poll interval, and a refresh landing mid-sample re-renders the report
# underneath the measurement.  The result reads as a phantom jump in the numbers.
GRID_SCRIPT_HELPERS = """
  const parkThePoll=()=>{window.fetch=()=>new Promise(()=>{});};
  // Parked before the fixture is fetched, not after: a poll issued while the
  // fixture request is still open would land mid-measurement and re-render the
  // report underneath it.  The fixture is then fetched through the saved real
  // fetch, and kept, because parking took the global one with it.
  const overviewReport=async()=>{
    if(!window.__overviewFixture){
      const realFetch=window.fetch.bind(window);
      parkThePoll();
      window.__overviewFixture=await (await realFetch('/api/view')).json();
    }
    return window.__overviewFixture;
  };
  const settled=()=>new Promise(resolve=>setTimeout(resolve,%d));
  const namedBranches=(base,names)=>{
    const report=structuredClone(base);
    report.data.branches=names.map((name,index)=>{
      const row=structuredClone(base.data.branches[index%%base.data.branches.length]);
      row.branch_key_hex=name;row.branch_reference=name;return row;
    });
    // An unpaged page matches exactly the branches it carries.
    report.data.matched_branch_count=names.length;
    return report;
  };
  // Every card's (row, column) read off the laid-out grid rather than from the
  // DOM order, so the assertions describe what is on screen.
  const gridCells=()=>{
    const grid=document.querySelector('.grid'),box=grid.getBoundingClientRect();
    const cards=[...grid.querySelectorAll(':scope > [data-identity]')];
    const axis=values=>[...new Set(values)].sort((left,right)=>left-right);
    const offset=node=>{
      const rect=node.getBoundingClientRect();
      return [Math.round(rect.top-box.top),Math.round(rect.left-box.left)];
    };
    const tops=axis(cards.map(node=>offset(node)[0])),lefts=axis(cards.map(node=>offset(node)[1]));
    return Object.fromEntries(cards.map(node=>
      [node.dataset.identity,[tops.indexOf(offset(node)[0]),lefts.indexOf(offset(node)[1])]]));
  };
  const workersHeading=()=>[...document.querySelectorAll('#report h2')]
    .find(node=>node.textContent==='Workers');
  const sampleEveryFrame=async collect=>{
    const samples=[],start=performance.now();
    await new Promise(resolve=>{
      const tick=()=>{
        samples.push([Math.round(performance.now()-start),...collect()]);
        if(performance.now()-start<%d)requestAnimationFrame(tick);else resolve();
      };
      requestAnimationFrame(tick);
    });
    return samples;
  };
""" % (GRID_TRANSITION_DURATION_MILLIS, GRID_TRANSITION_DURATION_MILLIS)


def _preinstalled_chromium():
    """Path to a Chromium shipped under PLAYWRIGHT_BROWSERS_PATH, if any.

    The managed environment provides a Chromium build whose revision need not
    match the installed playwright package, so `playwright install` is neither
    available nor wanted.  Launching that build by path decouples the browser
    tests from the package's bundled-browser revision.
    """
    import glob
    base = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if not base or not os.path.isdir(base):
        return None
    for pattern in (
        "chromium-*/chrome-linux/chrome",
        "chromium_headless_shell-*/chrome-linux/headless_shell",
        "chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell",
    ):
        matches = sorted(glob.glob(os.path.join(base, pattern)))
        if matches:
            return matches[-1]
    return None


def _launch_chromium(playwright):
    """Launch headless Chromium, falling back to a pre-installed build.

    The default launch uses the revision bundled with the playwright package;
    when that is absent (the common case in the managed environment) it retries
    with the Chromium already present under PLAYWRIGHT_BROWSERS_PATH.
    """
    try:
        return playwright.chromium.launch(headless=True)
    except Exception:
        executable = _preinstalled_chromium()
        if executable is None:
            raise
        return playwright.chromium.launch(
            headless=True, executable_path=executable
        )


def _launch_webkit(playwright):
    """Launch WebKit, preferring Playwright's bundled native build and
    falling back to the containerized run-server when that fails.

    Native launch is what every environment with a current-enough glibc and
    `playwright install webkit` supports directly -- no network dependency
    beyond the one-time browser download. The container fallback (see
    tests/webkit_container.py) exists for rocky, whose glibc is too old for
    Playwright's bundled WebKit build to run at all.

    Returns (browser, container); container is None on the native path and
    must be stopped by the caller once the browser is closed.
    """
    try:
        return playwright.webkit.launch(headless=True), None
    except Exception:
        pass
    container = start_webkit_server()
    return playwright.webkit.connect(container.ws_endpoint), container


class _ResourceParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.resources = []

    def handle_starttag(self, _tag, attributes):
        for name, value in attributes:
            if name in ("src", "href"):
                self.resources.append(value)


class ReportClientStaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(CLIENT_PATH, encoding="utf-8") as client_file:
            cls.html = client_file.read()

    def test_client_is_self_contained_and_exports_test_layers(self):
        parser = _ResourceParser()
        parser.feed(self.html)
        self.assertEqual(parser.resources, [])
        for export in ("window.parsePageState", "window.buildAPIURL", "window.applyReport"):
            self.assertIn(export, self.html)

    def _menu_values(self, name):
        """The option values of one of the client's `const NAME=[[value,label]…]`
        menus, as a list."""
        match = re.search(
            re.escape("const " + name + "=") + r"(\[.*?\]);", self.html, re.DOTALL)
        self.assertIsNotNone(match, f"{name} is not a literal menu table")
        return [value for value, _label in json.loads(match.group(1))]

    def test_every_opener_sort_option_names_a_server_sort(self):
        # An unrecognized sort raises nothing: `_sorted_openers` reads the
        # dispatch table with `.get`, and `collect_opener_report` turns a
        # falsy sort into "completed".  A menu value the server does not know
        # therefore renders a successful report in some other order, with
        # nothing anywhere to say the choice was dropped — so the menu's
        # agreement with the dispatch table has to be asserted directly.
        values = self._menu_values("SORT_OPTIONS_OPENERS")
        self.assertEqual([value for value in values if not value], [])
        self.assertLessEqual(set(values), set(report_model._OPENER_SORT_KEYS))
        self.assertLessEqual(set(values), set(report_model.OPENER_SORT_FIELDS))

    def test_every_opener_group_by_option_names_a_server_strategy(self):
        values = self._menu_values("GROUP_BY_OPTIONS_OPENERS")
        self.assertEqual([value for value in values if not value], [])
        self.assertLessEqual(
            set(values), set(report_model.OPENER_GROUP_BY_STRATEGIES))

    def test_word_report_sort_options_name_server_sorts(self):
        # validate_report_request rejects any other value for a word report,
        # so an unlisted option here is a 4xx the reader cannot act on.
        self.assertLessEqual(
            set(self._menu_values("SORT_OPTIONS_WORD")),
            {"default", "size", "workers", "priority"})

    def test_every_server_opener_sort_is_reachable_from_the_menu(self):
        # The converse direction: a sort the server implements and no menu
        # can request is dead code that no client test would ever exercise.
        # "default" is the server's own fallback spelling, never a menu value.
        reachable = set(self._menu_values("SORT_OPTIONS_OPENERS"))
        self.assertEqual(
            set(report_model._OPENER_SORT_KEYS) - reachable - {"default"}, set())

    def test_every_server_opener_group_by_is_reachable_from_the_menu(self):
        reachable = set(self._menu_values("GROUP_BY_OPTIONS_OPENERS"))
        self.assertEqual(
            set(report_model.OPENER_GROUP_BY_STRATEGIES) - reachable, set())

    def test_word_progress_sort_options_name_server_sorts(self):
        # The panel reorders rows it already holds rather than refetching, so
        # the comparators live in both languages.  Nothing at runtime compares
        # them, which makes the option values the one place the two halves can
        # be held to the same vocabulary.
        values = self._menu_values("WORD_PROGRESS_SORT_OPTIONS")
        self.assertEqual(values, list(report_model.WORD_PROGRESS_SORT_FIELDS))
        self.assertEqual(values[0], report_model.WORD_PROGRESS_DEFAULT_SORT)
        keys = re.search(r"const WORD_PROGRESS_SORT_KEYS=\{(.*?)\};",
                         self.html, re.DOTALL).group(1)
        for field in report_model.WORD_PROGRESS_SORT_FIELDS:
            self.assertIn(field + ":", keys)

    def test_inline_javascript_parses(self):
        node_path = shutil.which("node")
        if node_path is None:
            self.skipTest("Node.js is unavailable")
        script = re.search(r"<script>(.*)</script>", self.html, re.DOTALL).group(1)
        result = subprocess.run(
            [node_path, "--check", "-"], input=script, text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_every_browser_test_class_is_selected_by_a_ci_job(self):
        """A class no job names is a class CI never runs.

        The engine jobs name their own classes rather than running the module
        and skipping the engine they are not, so that a skip count means an
        actual skip.  That makes the selection an enumeration, and an
        enumeration goes stale silently: a class added here would run in no job
        and report nothing -- the same hole a green suite that never started a
        browser would have.
        """
        with open(os.path.join(ROOT, ".github", "workflows", "tests.yml"),
                  encoding="utf-8") as workflow_file:
            workflow = workflow_file.read()
        selected = set(re.findall(r"tests\.test_report_client\.(\w+)",
                                  workflow))
        defined = {
            name for name, value in globals().items()
            if isinstance(value, type)
            and issubclass(value, unittest.TestCase)
            and value.__module__ == __name__
        }
        self.assertTrue(selected, "no CI job names a class in this module")
        self.assertEqual(defined - selected, set(),
                         "these classes are run by no CI job")


class LaunchWebKitTest(unittest.TestCase):
    """_launch_webkit's native-first, container-fallback dispatch, exercised
    against a fake playwright object so it needs neither a real browser nor
    a container runtime."""

    def test_native_launch_succeeds_container_is_not_consulted(self):
        playwright = mock.Mock()
        native_browser = object()
        playwright.webkit.launch.return_value = native_browser
        with mock.patch(
                "tests.test_report_client.start_webkit_server") as start:
            browser, container = _launch_webkit(playwright)
        self.assertIs(browser, native_browser)
        self.assertIsNone(container)
        playwright.webkit.launch.assert_called_once_with(headless=True)
        start.assert_not_called()

    def test_native_launch_fails_falls_back_to_container(self):
        playwright = mock.Mock()
        playwright.webkit.launch.side_effect = Exception("no native build")
        container_browser = object()
        fake_container = mock.Mock(ws_endpoint="ws://127.0.0.1:1/")
        playwright.webkit.connect.return_value = container_browser
        with mock.patch(
                "tests.test_report_client.start_webkit_server",
                return_value=fake_container) as start:
            browser, container = _launch_webkit(playwright)
        self.assertIs(browser, container_browser)
        self.assertIs(container, fake_container)
        start.assert_called_once_with()
        playwright.webkit.connect.assert_called_once_with(
            fake_container.ws_endpoint)

    def test_native_launch_fails_and_container_unavailable_propagates(self):
        playwright = mock.Mock()
        playwright.webkit.launch.side_effect = Exception("no native build")
        with mock.patch(
                "tests.test_report_client.start_webkit_server",
                side_effect=WebKitContainerUnavailable("no runtime")):
            with self.assertRaises(WebKitContainerUnavailable):
                _launch_webkit(playwright)


@contextmanager
def fixture_server():
    configuration = ServerConfiguration(
        ReportOpeners("unused", "unused", "unused", "unused"),
        CLIENT_PATH,
        FIXTURE_DIRECTORY,
        load_fixtures(FIXTURE_DIRECTORY),
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(configuration))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class ReportClientContract:
    """Every assertion about the browser client, bound to no engine.

    The client is one program and the engines are peers, so the assertions
    belong to neither of them.  This holds the whole contract and names the
    engine only through `start_browser`; the two bindings below supply that and
    nothing else, which is what makes a test written for one of them run on
    both without either being the other's special case.

    Deliberately not a `TestCase`, so unittest collects the bindings and never
    this: a test body has no meaning until an engine is chosen for it.
    """

    #: Named in the message a failed launch raises, so it says which engine.
    engine_name = None
    #: How to run without this engine, for a machine that cannot host it.
    opt_out_hint = None
    #: What to try when the engine is installed but will not start.
    launch_failure_hint = None

    @classmethod
    def start_browser(cls, playwright):
        """Launch this engine and return its browser."""
        raise NotImplementedError

    @classmethod
    def release_engine(cls):
        """Release whatever `start_browser` took besides the browser."""

    @classmethod
    def setUpClass(cls):
        if sync_playwright is None:
            raise RuntimeError(
                "playwright is not installed (it is in requirements-dev.txt); "
                f"install it, or {cls.opt_out_hint}"
            )
        cls.server_context = fixture_server()
        cls.base_url = cls.server_context.__enter__()
        cls.playwright = sync_playwright().start()
        try:
            cls.browser = cls.start_browser(cls.playwright)
        except Exception as error:
            cls.playwright.stop()
            cls.server_context.__exit__(None, None, None)
            raise RuntimeError(cls.launch_failure_hint) from error

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.playwright.stop()
        cls.release_engine()
        cls.server_context.__exit__(None, None, None)

    def answer_notch(self, word):
        """Whether a word carries the answer-set notch.

        Reads only whether the marker is drawn, never what color it is: a
        change to the palette must not fail a test about answer-set membership.
        """
        return word.evaluate("""(node) => {
          const last = node.querySelector('.letter:nth-child(5)');
          const after = getComputedStyle(last, '::after');
          return after.content !== 'none' && parseFloat(after.borderTopWidth) > 0;
        }""")

    def setUp(self):
        self.page = self.browser.new_page(viewport={"width": 1200, "height": 800})
        self.page.goto(self.base_url)
        self.page.wait_for_selector("h1")

    def tearDown(self):
        self.page.close()

    def apply_branch_target(self, branch_target):
        self.page.locator("#branch-target-input").fill(branch_target)
        self.page.locator("#apply").click()

    def test_branch_target_inference_has_no_type_chooser(self):
        self.apply_branch_target("CRANE")
        self.page.wait_for_selector("text=word report")
        self.apply_branch_target("CRANE .y..g")
        self.page.wait_for_selector("text=branch report")
        self.assertEqual(self.page.locator("[data-kind]").count(), 10)
        self.assertEqual(self.page.locator("text=Choose word or branch").count(), 0)

    def test_overview_nav_highlight_tracks_root_not_auto_kind(self):
        overview_button = self.page.locator("[data-overview]")
        self.assertEqual(overview_button.get_attribute("aria-current"), "page")
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("text=branch report")
        self.assertEqual(overview_button.get_attribute("aria-current"), "false")
        self.apply_branch_target("")
        self.page.wait_for_selector("text=overview report")
        self.assertEqual(overview_button.get_attribute("aria-current"), "page")

    def current_tabs(self):
        return [button.get_attribute("data-kind")
                for button in self.page.locator('[data-kind][aria-current="page"]').all()]

    def test_word_and_branch_tabs_are_always_present_and_track_the_report(self):
        word_tab = self.page.locator('[data-kind="word"]')
        branch_tab = self.page.locator('[data-kind="branch"]')
        self.assertTrue(word_tab.is_visible())
        self.assertTrue(branch_tab.is_visible())
        self.assertEqual(self.current_tabs(), ["auto"])
        self.apply_branch_target("CRANE")
        self.page.wait_for_selector("text=word report")
        self.assertEqual(self.current_tabs(), ["word"])
        self.page.locator("#layout-tree").click()
        self.page.wait_for_selector("ul.tree > li")
        self.assertEqual(self.current_tabs(), ["word"])
        self.page.locator("#layout-flat").click()
        self.apply_branch_target("CRANE .y..g")
        self.page.wait_for_selector("text=branch report")
        self.assertEqual(self.current_tabs(), ["branch"])
        # The Word tab reads the box: a branch's word is the guess that
        # reached it.
        word_tab.click()
        self.page.wait_for_selector("text=word report")
        self.assertEqual(
            self.page.evaluate("() => __reportClient.getState()"),
            {**self.page.evaluate("() => __reportClient.getState()"),
             "kind": "auto", "branch_target": "CRANE"})
        self.assertEqual(self.current_tabs(), ["word"])
        branch_tab.click()
        self.page.wait_for_selector(".target-prompt")
        self.assertIn("CRANE ends in a word, not a response",
                      self.page.locator(".target-prompt").inner_text())
        self.assertEqual(self.current_tabs(), ["branch"])
        self.page.locator('[data-kind="openers"]').click()
        self.page.wait_for_selector("text=openers report")
        self.assertEqual(self.current_tabs(), ["openers"])
        self.assertTrue(word_tab.is_visible())
        self.assertTrue(branch_tab.is_visible())
        self.page.locator("[data-overview]").click()
        self.page.wait_for_selector("text=overview report")
        word_tab.click()
        self.page.wait_for_selector(".target-prompt")
        self.assertIn("Enter a word", self.page.locator(".target-prompt").inner_text())
        self.assertEqual(self.current_tabs(), ["word"])
        self.assertIn("kind=word", self.page.url)
        branch_tab.click()
        self.page.wait_for_selector("text=Enter a spine ending in a response")
        self.assertEqual(self.current_tabs(), ["branch"])
        self.apply_branch_target("CRANE .y..g")
        self.page.wait_for_selector(".target-prompt", state="detached")
        self.page.wait_for_selector("text=branch report")
        self.assertEqual(self.current_tabs(), ["branch"])

    def test_word_and_branch_tabs_take_a_target_typed_but_not_applied(self):
        self.page.locator("#branch-target-input").fill("CRANE .y..g")
        self.page.locator('[data-kind="branch"]').click()
        self.page.wait_for_selector("text=branch report")
        self.assertEqual(self.current_tabs(), ["branch"])
        self.page.locator("#branch-target-input").fill("RAISE")
        self.page.locator('[data-kind="word"]').click()
        self.page.wait_for_function(
            "() => __reportClient.getState().branch_target === 'RAISE'")
        self.page.wait_for_selector("text=word report")
        self.assertEqual(self.current_tabs(), ["word"])

    def test_a_tab_prompt_returns_after_a_failed_request(self):
        self.page.goto(self.base_url + "?kind=word")
        self.page.wait_for_selector(".target-prompt")
        self.page.route(
            "**/api/view**",
            lambda route: route.fulfill(
                status=400, content_type="application/json",
                body='{"error":{"kind":"invalid","message":"not a word"}}'))
        self.apply_branch_target("ZZZZZ")
        self.page.wait_for_selector("#report p.error")
        self.page.go_back()
        self.page.wait_for_selector(".target-prompt")
        self.assertEqual(self.page.locator("#report p.error").count(), 0)

    def test_word_and_branch_tabs_read_their_target_from_the_box(self):
        result = self.page.evaluate("""() => {
          const resolve=(kind,target)=>{
            const state=parsePageState({search:'?'+new URLSearchParams({kind,branch_target:target})});
            return [state.kind,state.branch_target];};
          return {
            wordOfWord: resolve('word','CRANE'),
            wordOfBranch: resolve('word','CRANE .y..g'),
            wordOfDeeperBranch: resolve('word','CRANE .y..g RAISE .....'),
            wordOfDeeperWord: resolve('word','CRANE .y..g RAISE'),
            wordOfReference: resolve('word','@abcd1234'),
            wordOfNothing: resolve('word',''),
            branchOfBranch: resolve('branch','CRANE .y..g'),
            branchOfReference: resolve('branch','@abcd1234'),
            branchOfWord: resolve('branch','CRANE'),
            branchOfNothing: resolve('branch',''),
          };
        }""")
        self.assertEqual(result, {
            "wordOfWord": ["auto", "CRANE"],
            "wordOfBranch": ["auto", "CRANE"],
            "wordOfDeeperBranch": ["auto", "CRANE .y..g RAISE"],
            "wordOfDeeperWord": ["auto", "CRANE .y..g RAISE"],
            "wordOfReference": ["word", "@abcd1234"],
            "wordOfNothing": ["word", ""],
            "branchOfBranch": ["auto", "CRANE .y..g"],
            "branchOfReference": ["auto", "@abcd1234"],
            "branchOfWord": ["branch", "CRANE"],
            "branchOfNothing": ["branch", ""],
        })

    def test_positional_cache_queue_and_explicit_navigation_urls(self):
        result = self.page.evaluate("""() => ({
          inferredCache: buildAPIURL(parsePageState({search:'?branch_target=CACHE'})),
          inferredQueue: buildAPIURL(parsePageState({search:'?branch_target=QUEUE'})),
          explicitCache: buildAPIURL(parsePageState({search:'?kind=cache'})),
          explicitQueue: buildAPIURL(parsePageState({search:'?kind=queue'})),
          defaultOverview: buildAPIURL(parsePageState({search:''})),
          allOverview: buildAPIURL(parsePageState({search:'?branch_worker_status=all'}))
        })""")
        self.assertTrue(result["inferredCache"].startswith("/api/view?"))
        self.assertTrue(result["inferredQueue"].startswith("/api/view?"))
        self.assertEqual(result["explicitCache"], "/api/view/cache")
        self.assertEqual(result["explicitQueue"], "/api/view/queue")
        self.assertEqual(result["defaultOverview"], "/api/view")
        self.assertEqual(result["allOverview"], "/api/view?branch_worker_status=all")

    def test_tree_of_a_branch_is_a_layout_the_server_never_sees(self):
        report_queries = []
        self.page.on("request", lambda request: report_queries.append(request.url)
                     if "/api/view?" in request.url else None)
        self.apply_branch_target("RAISE .....")
        self.page.locator("#layout-tree").click()
        self.page.wait_for_selector("ul.response-tree > li")
        self.assertIn("tree=1", self.page.url)
        self.assertNotIn("branch_worker_status", self.page.url)
        self.assertTrue(report_queries)
        self.assertFalse([url for url in report_queries if "tree=1" in url])

    def test_tree_groups_patterns_under_their_word_at_every_level(self):
        self.page.locator("[data-kind=queue]").click()
        self.page.locator("#layout-tree").click()
        self.page.wait_for_selector("ul.tree > li.word-group")
        group = self.page.locator("ul.tree > li.word-group")
        self.assertEqual(group.count(), 1)
        self.assertIsNone(group.locator("> details").get_attribute("open"))
        self.assertEqual(
            " ".join(group.locator("> details > summary").inner_text().split()),
            "RAISE 1 branch · 0 workers",
        )
        rows = group.locator("> details > .tree-pattern-page > ul.patterns > li")
        self.assertEqual(rows.count(), 1)
        # The group heads the word unplayed; each row beneath draws that same
        # word wearing its own response, so the two read as one object in two
        # states rather than a word and a detached pattern.
        row_summary = rows.locator("> .clickable")
        self.assertEqual(row_summary.locator(".word").count(), 1)
        self.assertEqual(
            row_summary.locator(".word").get_attribute("data-spine"), "RAISE -----")

    def test_tree_root_response_branches_align_as_siblings(self):
        self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view/queue?tree=1')).json();
          const first=report.data.nodes[0];
          const second={
            ...first,
            node_id:'raise:--g--',
            spine:'RAISE --g--',
            branch_reference:'222222222222',
            step:{...first.step,pattern:'--g--'}
          };
          report.data.nodes=[first,second];
          report.data.paging={parent_spine:'',cursor:null,page_size:10,
            returned_group_count:1,total_group_count:1,next_cursor:null};
          applyReport(report,null,parsePageState({search:'?kind=queue&tree=1'}));
        }""")
        group = self.page.locator("ul.tree > li.word-group")
        group.locator("> details > summary").click()
        rows = group.locator("> details > .tree-pattern-page > ul.patterns > li")
        self.assertEqual(rows.count(), 2)
        first_x = rows.nth(0).bounding_box()["x"]
        second_x = rows.nth(1).bounding_box()["x"]
        self.assertEqual(first_x, second_x)

    def test_tree_pages_response_patterns_inside_a_word_group(self):
        self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view/queue?tree=1')).json();
          const template=report.data.nodes[0];
          report.data.nodes=Array.from({length:30},(_,index)=>({
            ...template,node_id:'raise:pattern-'+index,branch_reference:'1111111111'+String(index).padStart(2,'0')
          }));
          report.data.paging={parent_spine:'',cursor:null,page_size:10,returned_group_count:1,total_group_count:1,next_cursor:null};
          applyReport(report,null,parsePageState({search:'?kind=queue&tree=1&limit=10'}));
        }""")
        group = self.page.locator("ul.tree > li.word-group")
        page_size_select = group.locator(".tree-pager .tree-page-size")
        self.assertEqual(page_size_select.input_value(), "10")
        self.assertEqual(
            page_size_select.locator("option").all_text_contents(),
            ["10", "25", "50", "100"],
        )
        self.assertIsNone(group.locator("> details").get_attribute("open"))
        group.locator("> details > summary").click()
        rows = group.locator("> details > .tree-pattern-page > ul.patterns > li")
        self.page.wait_for_selector(
            "ul.tree > li.word-group > details > .tree-pattern-page > ul.patterns > li"
        )
        self.assertEqual(rows.count(), 10, self.page.locator("#report").inner_html())
        self.assertIn("Showing 1–10 of 30 branches", group.inner_text())
        group.locator(".tree-pager button", has_text="Next").click()
        self.assertEqual(rows.count(), 10)
        self.assertIn("Showing 11–20 of 30 branches", group.inner_text())
        page_size_select.select_option("25")
        self.assertIn("limit=25", self.page.url)
        self.assertEqual(self.page.evaluate("__reportClient.getState().limit"), 25)

    def test_entering_tree_uses_ten_items_per_page(self):
        state = self.page.evaluate("""() => {
          __reportClient.setState({...__reportClient.getState(),kind:'queue',limit:25});
          document.querySelector('#layout-tree').click();
          return __reportClient.getState();
        }""")
        self.assertTrue(state["tree"])
        self.assertEqual(state["limit"], 10)

    def test_tree_row_facts_never_split_a_number_from_its_noun(self):
        self.page.locator("[data-kind=queue]").click()
        self.page.locator("#layout-tree").click()
        group = self.page.locator("ul.tree > li.word-group").first
        group.locator("> details > summary").click()
        self.page.wait_for_selector("ul.tree .inline-facts")
        facts = self.page.locator("ul.tree li:not(.word-group) > .clickable .inline-facts").first
        self.assertEqual(
            [" ".join(text.split()) for text in facts.locator("> span").all_inner_texts()],
            ["d1", "evaluating / active", "8 answers", "2 workers", "20/50",
             "not split into sub-branches", "@22222222"],
        )
        self.assertTrue(all(
            style == "nowrap" for style in facts.locator("> span").evaluate_all(
                "spans => spans.map(span => getComputedStyle(span).whiteSpace)"
            )
        ))
        # Facts kept whole are only half the contract: the container must still
        # break *between* them, or a row cannot fit a narrow screen at all.
        self.page.set_viewport_size({"width": 375, "height": 800})
        self.assertGreater(
            len(set(facts.locator("> span").evaluate_all(
                "spans => spans.map(span => span.getBoundingClientRect().top)"
            ))),
            1,
        )
        self.assertLessEqual(*self.page.evaluate(
            "() => [document.documentElement.scrollWidth,"
            " document.documentElement.clientWidth]"
        ))

    def test_tree_row_facts_agree_with_a_count_of_one(self):
        self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view/queue?tree=1')).json();
          report.data.nodes=[{...report.data.nodes[0],answer_count:1,worker_count:1,
            has_children:true,child_count:1,subtree_worker_count:1}];
          report.data.paging={parent_spine:'',cursor:null,page_size:10,
            returned_group_count:1,total_group_count:1,next_cursor:null};
          applyReport(report,null,parsePageState({search:'?kind=queue&tree=1'}));
        }""")
        group = self.page.locator("ul.tree > li.word-group").first
        group.locator("> details > summary").click()
        facts = group.locator("ul.patterns > li .inline-facts").first
        texts = [" ".join(text.split())
                 for text in facts.locator("> span").all_inner_texts()]
        for fact in ("1 answer", "1 worker", "1 child branch",
                     "1 worker in subtree"):
            self.assertIn(fact, texts)

    def _show_tree_rows(self, *rows):
        self.page.evaluate("""async rows => {
          const report=await (await fetch('/api/view/queue?tree=1')).json();
          const template=report.data.nodes[0];
          report.data.nodes=rows.map((row,index)=>({...template,
            node_id:'salet:'+row.pattern,spine:'SALET '+row.pattern,
            step:{...template.step,word:'salet',pattern:row.pattern},
            branch_reference:String(index+1).repeat(12),...row}));
          report.data.paging={parent_spine:'',cursor:null,page_size:10,
            returned_group_count:1,total_group_count:1,next_cursor:null};
          applyReport(report,null,parsePageState({search:'?kind=queue&tree=1'}));
        }""", list(rows))
        group = self.page.locator("ul.tree > li.word-group").first
        group.locator("> details > summary").click()
        return group.locator("ul.patterns > li")

    def test_tree_row_tiles_open_the_branch_and_leave_the_row_folded(self):
        rows = self._show_tree_rows(
            {"pattern": "-----", "has_children": True, "child_count": 2})
        self.assertEqual(
            self.page.locator("ul.tree button", has_text="Open").count(), 0)
        row = rows.first
        self.assertFalse(row.locator("> details").evaluate("d => d.open"))
        row.locator(".tile-button").click()
        self.page.wait_for_selector("text=branch report")
        self.assertEqual(
            self.page.locator("#branch-target-input").input_value(),
            "SALET -----")

    def test_tree_leaves_say_why_they_do_not_expand(self):
        rows = self._show_tree_rows(
            {"pattern": "-----", "has_children": False,
             "branch_status": "evaluating"},
            {"pattern": "----y", "has_children": False,
             "branch_status": "done"},
            {"pattern": "---y-", "has_children": False,
             "branch_status": "queued"},
            {"pattern": "--y--", "has_children": True, "child_count": 1,
             "branch_status": "evaluating"})
        notes = [" ".join(row.locator(".inline-facts").first.inner_text().split())
                 for row in rows.all()]
        self.assertIn("not split into sub-branches", notes[0])
        self.assertIn("solved", notes[1])
        for note in notes[2:]:
            self.assertNotIn("not split", note)
            self.assertNotIn("solved", note)

    def test_word_tree_draws_its_groups_through_each_best_guess(self):
        requested = []
        self.page.on("request", lambda request: requested.append(request.url))
        self.apply_branch_target("QUEUE")
        self.page.wait_for_selector("text=word report")
        flat_sections = self.page.locator(".response-group-breakdown").count()
        self.page.locator("#layout-tree").click()
        rows = self.page.locator("#report ul.response-tree > li")
        rows.first.wait_for()
        self.assertEqual(
            self.page.locator(".response-group-breakdown").count(), flat_sections)
        self.assertEqual(self.page.locator("#report article.card").count(), 0)
        # The group with an exact best opens onto that guess's own groups; a
        # lone answer is solved and has nothing below it.
        solved = rows.filter(has=self.page.locator("> details"))
        self.assertEqual(solved.count(), 1)
        self.assertEqual(
            rows.nth(3).locator(".inline-facts > span").last.inner_text(), "solved")
        solved.locator("> details > summary").click()
        solved.locator(".tree-children ul.response-tree > li").first.wait_for()
        self.assertTrue(any(
            "branch_target=QUEUE+-----+CRANE" in url
            or "branch_target=QUEUE%20-----%20CRANE" in url for url in requested))

    def test_word_tree_follows_a_live_best_as_provisional(self):
        def live_best(route):
            report = route.fetch().json()
            for row in report["data"]["response_groups"]:
                if row["pattern"] == "-y---":
                    row.update(live_best_guess="abbey", live_best_erd=1.5,
                               live_best_guess_is_answer=True,
                               branch_status="evaluating",
                               branch_worker_status="active", worker_count=1)
            route.fulfill(json=report)

        self.page.route("**/api/view?*branch_target=*", live_best)
        self.apply_branch_target("QUEUE")
        self.page.locator("#layout-tree").click()
        rows = self.page.locator("#report ul.response-tree > li")
        rows.first.wait_for()
        live = rows.filter(has_text="best so far")
        self.assertEqual(live.count(), 1)
        self.assertEqual(live.locator("> details").count(), 1)
        # Each row ends with one word saying whether its line is finished.
        self.assertEqual(
            [" ".join(row.locator(".inline-facts > span").last.inner_text().split())
             for row in rows.all()],
            ["solved", "no solution within budget", "in progress", "solved"])
        # A group with no best of either kind has nothing to open.
        self.assertEqual(rows.nth(1).locator("details").count(), 0)

    def test_branch_best_guess_is_exact_from_the_cache_or_provisional_from_the_swarm(self):
        self.apply_branch_target("RAISE .....")
        section = self.page.locator("section", has=self.page.locator("h2", has_text="Best guess"))
        section.locator("ul.response-tree > li").first.wait_for()
        self.assertEqual(
            section.locator("p .word").first.get_attribute("data-spine"), "CRANE")
        self.assertEqual(section.locator(".chip", has_text="provisional").count(), 0)
        # In the flat layout the rows are a list: nothing opens.
        self.assertEqual(section.locator("details").count(), 0)

        requested = []
        self.page.on("request", lambda request: requested.append(request.url))

        def unsolved(route):
            report = route.fetch().json()
            report["data"]["cache"].update(cache_state="missing", best_guess=None)
            report["data"]["queue"].update(best_guess="slate", best_erd=2.1,
                                           best_guess_is_answer=True, status="open")
            route.fulfill(json=report)

        self.page.route("**/api/view?*branch_target=RAISE*.....*", unsolved)
        self.page.evaluate("__reportClient.fetchReport()")
        section.locator("p .word[data-spine=SLATE]").wait_for()
        self.assertEqual(section.locator(".chip", has_text="provisional").count(), 1)
        self.page.wait_for_timeout(200)
        self.assertTrue(any("RAISE" in url and "SLATE" in url for url in requested))

    def _show_branch_report(self, edit):
        def edited(route):
            report = route.fetch().json()
            edit(report["data"])
            route.fulfill(json=report)

        self.page.route("**/api/view?*branch_target=RAISE*.....*", edited)
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("section:has-text('Identity')")
        return self.page.locator(
            "section", has=self.page.locator("h2", has_text="Best guess"))

    def test_a_one_answer_branch_is_solved_by_the_answer(self):
        def one_answer(pattern):
            def edit(data):
                data["branch"].update(answer_count=1, spine=[
                    {"word": "raise", "pattern": "-----", "word_is_answer": False},
                    {"word": "vowed", "pattern": pattern, "word_is_answer": True}])
                data["cache"].update(cache_state="not_applicable", best_guess=None,
                                     best_erd=None, max_remaining_depth=None)
                data["queue"] = None
            return edit

        section = self._show_branch_report(one_answer("ggggg"))
        self.assertEqual(" ".join(section.locator("p").inner_text().split()),
                         "solved · won on guess 2")
        self.page.unroute("**/api/view?*branch_target=RAISE*.....*")
        section = self._show_branch_report(one_answer("-gggg"))
        self.page.evaluate("__reportClient.fetchReport()")
        section.locator("p", has_text="one answer left").wait_for()

    def test_branch_best_guess_names_its_state_and_depth(self):
        section = self._show_branch_report(lambda data: None)
        line = " ".join(section.locator("p").first.inner_text().split())
        self.assertTrue(line.startswith("CRANE"))
        self.assertTrue(line.endswith("· solved"))

    def test_a_finalized_branch_reports_no_live_best_in_its_queue_facts(self):
        queue = self.page.locator(
            "section", has=self.page.locator("h2", has_text="Queue"))
        self._show_branch_report(lambda data: data["queue"].update(active_status=None))
        text = " ".join(queue.inner_text().split())
        self.assertIn("status done", text)
        self.assertNotIn("best", text)
        self.assertNotIn("nodes", text)
        self.page.unroute("**/api/view?*branch_target=RAISE*.....*")
        self._show_branch_report(lambda data: data["queue"].update(active_status="open"))
        self.page.evaluate("__reportClient.fetchReport()")
        queue.locator("text=nodes").wait_for()
        self.assertIn("12,000", queue.inner_text())

    def test_branch_report_header_names_no_sort(self):
        self._show_branch_report(lambda data: None)
        self.assertNotIn("sorted by", self.page.locator(".report-meta").inner_text())

    def test_finalization_counts_agree_with_their_noun(self):
        def one_first(data):
            for row in data["recent_finalizations"]:
                row.update(winner_best_first_rank=2,
                           candidates_completed_before_winner=1)
        self._show_branch_report(one_first)
        text = " ".join(self.page.locator("#report").inner_text().split())
        self.assertIn("1 candidate completed first", text)
        self.assertNotIn("1 candidates", text)

    def test_best_guess_list_pages_by_the_report_limit(self):
        self.page.goto(self.base_url + "?branch_target=RAISE%20-----&limit=2")
        section = self.page.locator(
            "section", has=self.page.locator("h2", has_text="Best guess"))
        section.locator("ul.response-tree > li").first.wait_for()
        self.assertEqual(section.locator("ul.response-tree > li").count(), 2)
        self.assertEqual(section.locator("button", has_text="Show all").count(), 1)

    def test_word_group_click_builds_full_branch_spine(self):
        self.apply_branch_target("CACHE")
        self.page.wait_for_selector("text=word report")
        self.page.locator("article.card.clickable").first.click()
        self.assertIn("branch_target=CACHE+-----", self.page.url)

    def test_word_view_shows_pending_erd_while_a_group_is_unsolved(self):
        text = self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view?branch_target=SALET')).json();
          report.data.erd_summary={state:'pending',erd:null,max_remaining_depth:null,
            resolved_group_count:2,infeasible_group_count:0,response_group_count:4};
          applyReport(report,null,{...__reportClient.getState(),branch_target:'SALET'});
          return document.querySelector('#report').innerText;
        }""")
        self.assertIn("2 of 4 response groups solved", text)

    def test_word_view_shows_erd_and_max_depth_when_solved(self):
        text = self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view?branch_target=SALET')).json();
          report.data.erd_summary={state:'complete',erd:3.564102564102564,
            max_remaining_depth:6,resolved_group_count:4,infeasible_group_count:0,
            response_group_count:4};
          applyReport(report,null,{...__reportClient.getState(),branch_target:'SALET'});
          return document.querySelector('#report').innerText;
        }""")
        self.assertIn("3.564", text)
        self.assertNotIn("3.564102564102564", text)
        self.assertIn("max remaining depth", text)

    def test_word_progress_panel_loads_after_the_word_report_renders(self):
        # The rollup behind the panel is a seconds-scale scan, so the word
        # report must render without waiting on it: hold the panel's response
        # open and assert the groups are already on screen behind a
        # progress notice.
        # Held in the page rather than by a Playwright route handler: a
        # handler that blocks holds the dispatcher, so the page's own waits
        # queue behind it and the assertion runs only once the response has
        # already landed and the panel has rendered.
        self.page.evaluate("""() => {
          const original = window.fetch;
          window.__heldWordProgress = [];
          window.fetch = (input, init) => String(input).includes("/api/view/word-progress")
            ? new Promise(resolve => window.__heldWordProgress.push(
                () => resolve(original(input, init))))
            : original(input, init);
        }""")
        try:
            self.apply_branch_target("SALET")
            self.page.wait_for_selector("text=word report")
            self.page.wait_for_selector("article.card.clickable")
            self.page.wait_for_function(
                "() => window.__heldWordProgress.length > 0")
            self.assertIn("Computing word progress",
                          self.page.locator("#report").inner_text())
        finally:
            self.page.evaluate(
                "() => window.__heldWordProgress.splice(0).forEach(r => r())")
        self.page.wait_for_selector("table.word-progress")

    def test_word_progress_panel_separates_elapsed_from_worker_time(self):
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        headers = self.page.eval_on_selector_all(
            "table.word-progress th", "cells => cells.map(c => c.textContent)")
        # The branch columns are named for the lifecycle phases the report
        # already shows elsewhere: queued -> evaluating -> finalizing -> done.
        self.assertEqual(
            headers,
            ["Response", "State", "Answers", "Done", "Eval.", "Nodes",
             "Share", "Elapsed", "Workers", "Paid by"])

    def test_word_progress_table_keeps_its_scroll_position_across_polls(self):
        # Every poll rebuilds the word report, so the scroller is a fresh
        # element each cycle.  Without carrying its offsets the table snaps
        # back to the top-left every couple of seconds while being read.
        # Phone width, where the table overflows on both axes: a wide viewport
        # exercises only the vertical one.
        self.page.set_viewport_size({"width": 390, "height": 800})
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        scrolled = self.page.evaluate("""() => {
          const box = document.querySelector('.word-progress-scroll');
          box.scrollLeft = box.scrollWidth - box.clientWidth;
          box.scrollTop = box.scrollHeight - box.clientHeight;
          box.dispatchEvent(new Event('scroll'));
          return [box.scrollLeft, box.scrollTop];
        }""")
        self.assertGreater(scrolled[0], 0, "table must overflow horizontally")
        self.assertGreater(scrolled[1], 0, "table must overflow vertically")
        self.page.wait_for_timeout(2 * CLIENT_POLL_INTERVAL_MILLIS)
        after = self.page.evaluate("""() => {
          const box = document.querySelector('.word-progress-scroll');
          return [box.scrollLeft, box.scrollTop];
        }""")
        self.assertEqual(after, scrolled)

    def test_word_progress_table_header_stays_visible_while_scrolling(self):
        # The table is longer than a phone screen; a header that scrolls away
        # leaves the columns unidentifiable exactly where the reading happens.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        overlap = self.page.evaluate("""() => {
          const box = document.querySelector('.word-progress-scroll');
          box.scrollTop = box.scrollHeight - box.clientHeight;
          const header = box.querySelector('thead th').getBoundingClientRect();
          const frame = box.getBoundingClientRect();
          return {scrolled: box.scrollTop, headerTop: header.top,
                  frameTop: frame.top, frameBottom: frame.bottom};
        }""")
        self.assertGreater(overlap["scrolled"], 0,
                           "fixture table must overflow vertically")
        self.assertLess(overlap["headerTop"], overlap["frameBottom"])
        self.assertAlmostEqual(overlap["headerTop"], overlap["frameTop"],
                               delta=2)

    def test_word_progress_estimate_shows_with_the_panel_collapsed(self):
        # The remaining-time estimate is the number worth a glance; burying it
        # behind a disclosure puts it out of reach on a phone.  So are the
        # group counts it sits under.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        self.page.evaluate(
            "() => document.querySelector('details.word-progress-panel')"
            ".open = false")
        estimate = self.page.locator(".word-estimate-host").inner_text()
        self.assertIn("remaining", estimate)
        self.assertTrue(self.page.locator(".word-estimate-host").is_visible())
        self.assertIn("working", self.page.locator(".word-summary").inner_text())
        self.assertEqual(self.page.locator(
            "details.word-progress-panel .word-estimate").count(), 0)

    def test_word_progress_estimate_marks_a_warm_up_estimate_provisional(self):
        text = self.page.evaluate("""() => renderWordEstimate({
          estimate:{estimated_seconds:3600, provisional:true, estimated_branch_count:1,
                    open_branch_count:1, learning_branch_count:0,
                    unworked_branch_count:0, candidates_done_branch_count:0,
                    required_sample_seconds:180,
                    longest_branch:{spine:"SALET -y---", spine_steps:[],
                      remaining_candidate_count:3, live_worker_count:1,
                      worker_count:1, unworked_seconds:null}},
        }).innerText""")

        self.assertIn("~1.0h remaining", text)
        self.assertNotIn("(provisional)", text)
        self.assertIn("provisional", text)

    def test_word_progress_estimate_names_no_time_without_a_sampled_branch(self):
        text = self.page.evaluate("""() => renderWordEstimate({
          estimate:{estimated_seconds:null, provisional:false,
                    longest_branch:null, open_branch_count:1,
                    learning_branch_count:1, learning_remaining_candidate_count:4,
                    learning_sample_seconds:20, required_sample_seconds:180,
                    unworked_branch_count:0, candidates_done_branch_count:0},
        }).innerText""")

        self.assertNotIn("remaining", text)
        self.assertIn("No estimate yet after 20s", text)

    def test_word_progress_estimate_counts_agree_with_their_nouns(self):
        def one_of_each(route):
            response = route.fetch()
            progress = response.json()
            data = progress["data"]
            data["totals"]["display_state_counts"] = {"waiting": 1}
            data["estimate"].update({
                "estimated_branch_count": 1,
                "open_branch_count": 4,
                "learning_branch_count": 1,
                "learning_remaining_candidate_count": 1,
                "unworked_branch_count": 2,
                "unworked_remaining_candidate_count": 43249,
                "candidates_done_branch_count": 0})
            data["estimate"]["longest_branch"].update({
                "remaining_candidate_count": 1, "live_worker_count": 1,
                "worker_count": 1, "unworked_seconds": None})
            route.fulfill(response=response, json=progress)

        self.page.route("**/api/view/word-progress**", one_of_each)
        try:
            self.apply_branch_target("SALET")
            self.page.wait_for_selector("table.word-progress")
            text = self.page.locator(".word-estimate-host").inner_text()
        finally:
            self.page.unroute("**/api/view/word-progress**")

        # One timed branch is named without being compared with anything.
        self.assertIn(" (1\u00a0candidate left, 1\u00a0worker)", text)
        self.assertNotIn("the last of", text)
        self.assertNotIn("longest", text)
        self.assertIn(
            "4\u00a0open branches: 1\u00a0timed, 1\u00a0still sampling"
            " (1\u00a0candidate), 2\u00a0with no worker"
            " (43,249\u00a0candidates)", text)
        # The waiting group is counted in the summary row, not repeated here.
        self.assertNotIn("waiting", text)
        self.assertIn("waiting", self.page.locator(".word-summary").inner_text())

    def test_word_progress_estimate_never_breaks_after_a_number(self):
        # The estimate's facts wrap between words on a phone, but a number is
        # never separated from what it counts: every space after a digit is a
        # no-break space.
        def every_fact(route):
            response = route.fetch()
            progress = response.json()
            progress["data"]["totals"]["display_state_counts"] = {"waiting": 79}
            progress["data"]["estimate"].update({
                "provisional": True, "estimated_branch_count": 10,
                "open_branch_count": 16,
                "learning_branch_count": 2,
                "learning_remaining_candidate_count": 8671,
                "unworked_branch_count": 3,
                "unworked_remaining_candidate_count": 845,
                "candidates_done_branch_count": 1})
            progress["data"]["estimate"]["longest_branch"].update({
                "spine": "BAYOU -y--- CAROB ----- MINTY -----",
                "remaining_candidate_count": 8561, "live_worker_count": 2})
            route.fulfill(response=response, json=progress)

        self.page.route("**/api/view/word-progress**", every_fact)
        try:
            self.apply_branch_target("SALET")
            self.page.wait_for_selector("table.word-progress")
            text = self.page.locator(
                ".word-estimate-host .word-estimate").text_content()
        finally:
            self.page.unroute("**/api/view/word-progress**")

        self.assertIn("8,561\u00a0candidates", text)
        self.assertIn("845\u00a0candidates", text)
        self.assertIsNone(re.search(r"\d ", text), text)

    def test_word_progress_without_a_sampled_branch_says_so(self):
        def unsampled(route):
            response = route.fetch()
            progress = response.json()
            progress["data"]["estimate"].update({
                "estimated_seconds": None, "estimated_branch_count": 0,
                "longest_branch": None, "open_branch_count": 1,
                "learning_branch_count": 1,
                "learning_remaining_candidate_count": 5,
                "learning_sample_seconds": 95,
                "unworked_branch_count": 0,
                "candidates_done_branch_count": 0})
            route.fulfill(response=response, json=progress)

        self.page.route("**/api/view/word-progress**", unsampled)
        try:
            self.apply_branch_target("SALET")
            self.page.wait_for_selector("table.word-progress")
            text = self.page.locator(".word-estimate-host").inner_text()
        finally:
            self.page.unroute("**/api/view/word-progress**")

        # The reader cannot know what sample a price needs, so it is named.
        self.assertIn(
            "No estimate yet after 1m 35s: 1\u00a0branch is still"
            " sampling to gather 3\u00a0minutes of data", text)
        self.assertNotIn("open branch:", text)

    def _word_progress_panel_with(self, adjust):
        def adjusted(route):
            response = route.fetch()
            progress = response.json()
            adjust(progress["data"])
            route.fulfill(response=response, json=progress)

        self.page.route("**/api/view/word-progress**", adjusted)
        try:
            self.apply_branch_target("SALET")
            self.page.wait_for_selector("table.word-progress")
        finally:
            self.page.unroute("**/api/view/word-progress**")

    def _strong_styles(self, host):
        # The estimate's figure beside a metric's: colour, size and weight.
        return self.page.evaluate("""host => {
          const style=node=>{const computed=getComputedStyle(node);
            return [computed.color,computed.fontSize,computed.fontWeight];};
          return [style(document.querySelector(host+' strong')),
                  style(document.querySelector('.word-progress-panel .metric strong'))];
        }""", host)

    def test_word_progress_time_remaining_is_bold(self):
        # It stands out the way the page's other figures do: bold, at a
        # metric's size and full strength.
        self._word_progress_panel_with(lambda data: None)
        host = ".word-estimate-host .word-estimate-primary"
        strong = self.page.locator(host + " strong").first.inner_text()
        self.assertRegex(strong, r"^~\d")
        estimate_style, metric_style = self._strong_styles(host)
        self.assertEqual(estimate_style, metric_style)

    def test_word_progress_secondary_facts_stay_dim(self):
        def mixed(data):
            data["estimate"].update({"open_branch_count": 3,
                                     "unworked_branch_count": 2,
                                     "unworked_remaining_candidate_count": 9})

        self._word_progress_panel_with(mixed)
        secondary = self.page.locator(
            ".word-estimate-host .word-estimate .stat-line")
        self.assertIn("3\u00a0open branches:", secondary.inner_text())
        self.assertIn("dim", secondary.get_attribute("class"))
        self.assertEqual(self.page.locator(
            ".word-estimate-host .word-estimate-primary").count(), 1)

    def test_word_progress_absent_estimate_is_bold(self):
        def unsampled(data):
            data["estimate"].update({
                "estimated_seconds": None, "estimated_branch_count": 0,
                "longest_branch": None, "learning_branch_count": 2,
                "learning_remaining_candidate_count": 30,
                "learning_sample_seconds": 42})

        self._word_progress_panel_with(unsampled)
        host = ".word-estimate-host .word-estimate-primary"
        self.assertEqual(self.page.locator(host + " strong").first.inner_text(),
                         "No estimate yet")
        estimate_style, metric_style = self._strong_styles(host)
        self.assertEqual(estimate_style, metric_style)
        # The time sampled so far is the data's, not a fixed phrase.
        self.assertIn("No estimate yet after 42s:",
                      self.page.locator(host).inner_text())

    def test_word_progress_estimate_draws_its_branch_as_tiles(self):
        steps = [{"word": "bayou", "pattern": "-y---", "word_is_answer": True},
                 {"word": "carob", "pattern": "-----", "word_is_answer": False}]

        def two_step_spine(data):
            data["estimate"]["longest_branch"].update({
                "spine": "BAYOU -y--- CAROB -----", "spine_steps": steps})

        self._word_progress_panel_with(two_step_spine)
        facts = self.page.locator(".word-estimate-host .word-estimate")
        tiles = facts.locator(".inline-spine .word.word-sm")
        self.assertEqual(tiles.count(), 2)
        self.assertEqual(
            [tiles.nth(index).get_attribute("data-spine") for index in range(2)],
            ["BAYOU -y---", "CAROB -----"])
        self.assertIn("is-answer", tiles.nth(0).get_attribute("class"))
        # Drawn, not written: the spine's text appears nowhere bare.
        self.assertNotIn("-y---", facts.text_content())

    def test_word_progress_estimate_says_how_long_a_branch_has_had_no_worker(self):
        def departed(data):
            data["estimate"]["longest_branch"].update({
                "live_worker_count": 0, "worker_count": 1,
                "unworked_seconds": 40})

        self._word_progress_panel_with(departed)
        text = self.page.locator(".word-estimate-host").inner_text()
        self.assertIn("no worker for 40s)", text)

    def test_word_summary_divides_the_groups_by_work_once_progress_arrives(self):
        # Until the panel's data lands the groups are divided by what the
        # cache holds; the work states then divide the same groups more
        # finely, and replace them rather than repeat them.
        def summary_report(route):
            response = route.fetch()
            report = response.json()
            if report.get("report_kind") == "word":
                report["data"]["response_group_summary"] = {
                    "branch_count": 81, "answer_count": 3209,
                    "trivial_count": 24, "exact_count": 52, "loss_count": 0,
                    "missing_count": 5}
            route.fulfill(response=response, json=report)

        self.page.route("**/api/view?**", summary_report)
        # The panel's request is held in the page until released, so the
        # summary can be read as it stands before the data arrives.
        self.page.evaluate("""() => { window.__holdProgress=true;
          const original=window.fetch;
          window.fetch=(url,...rest)=>String(url).includes('/api/view/word-progress')
            ?new Promise(resolve=>{const wait=()=>window.__holdProgress
                ?setTimeout(wait,50):resolve(original(url,...rest));wait();})
            :original(url,...rest); }""")
        try:
            self.apply_branch_target("SALET")
            self.page.wait_for_selector(".word-summary")
            before = self.page.locator(".word-summary").inner_text()
            self.assertIn("not cached", before)
            self.assertIn("81", before)
            self.page.evaluate("() => { window.__holdProgress=false; }")
            self.page.wait_for_selector("table.word-progress")
            after = self.page.locator(".word-summary").inner_text()
        finally:
            self.page.unroute("**/api/view?**")
        self.assertNotIn("not cached", after)
        self.assertNotIn("exact", after)
        self.assertIn("working", after)
        self.assertIn("81", after)

    def test_word_progress_panel_is_a_work_breakdown_once_the_word_is_complete(self):
        summary = "details.word-progress-panel > summary"
        self._word_progress_panel_with(lambda data: None)
        self.assertEqual(self.page.locator(summary).inner_text(),
                         "Word progress")

        def completed(route):
            response = route.fetch()
            progress = response.json()
            progress["data"]["estimate"] = None
            progress["data"]["completed_at"] = 1785575213
            route.fulfill(response=response, json=progress)

        # The panel is already drawn, so the route stays until a poll has
        # carried the completed data to it.
        self.page.route("**/api/view/word-progress**", completed)
        try:
            self.page.wait_for_function(
                f"() => document.querySelector({summary!r}).innerText"
                " === 'Work breakdown'")
        finally:
            self.page.unroute("**/api/view/word-progress**")

    def test_completed_word_progress_replaces_an_inapplicable_estimate(self):
        def completed_progress(route):
            response = route.fetch()
            progress = response.json()
            progress["data"]["estimate"] = None
            progress["data"]["completed_at"] = 1785575213
            route.fulfill(response=response, json=progress)

        self.page.route("**/api/view/word-progress**", completed_progress)
        try:
            self.apply_branch_target("SALET")
            self.page.wait_for_selector("table.word-progress")
            text = self.page.locator(".word-estimate-host").inner_text()
        finally:
            self.page.unroute("**/api/view/word-progress**")

        self.assertIn("Completed", text)
        self.assertNotIn("No completion estimate", text)

    def _word_progress_without_estimate(self, open_branch_count, waiting):
        def adjust(data):
            data["estimate"] = None
            data["totals"]["open_branch_count"] = open_branch_count
            data["totals"]["display_state_counts"]["waiting"] = waiting

        self._word_progress_panel_with(adjust)
        return self.page.locator(".word-estimate-host").inner_text()

    def test_word_progress_with_no_open_branch_names_its_waiting_groups(self):
        self.assertEqual(
            self._word_progress_without_estimate(0, 48),
            "No completion estimate: no branch is open; 48\u00a0groups waiting")

    def test_word_progress_with_every_candidate_done_says_so(self):
        self.assertEqual(
            self._word_progress_without_estimate(2, 0),
            "No completion estimate: no open branch has candidates left")

    def test_word_progress_estimate_states_no_coverage_percentage(self):
        # Cost concentrates so hard that breadth of coverage reads as
        # percent-complete: 98.8% of answers reached beside ~12d remaining
        # after 11 days of work invites exactly the wrong conclusion.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        estimate = self.page.locator(".word-estimate-host").inner_text()
        self.assertNotIn("%", estimate)

    def test_word_summary_counts_groups_by_work_state(self):
        def states(data):
            data["totals"]["display_state_counts"] = {
                "waiting": 34, "working": 45, "solved": 38}

        self._word_progress_panel_with(states)
        metrics = self.page.eval_on_selector_all(
            ".word-summary .word-group-states .metric",
            "nodes => nodes.map(n => [n.querySelector('strong').textContent,"
            " n.querySelector('span').textContent])")
        self.assertEqual(metrics, [["34", "waiting"], ["45", "working"],
                                   ["38", "solved"]])

    def test_word_summary_omits_states_with_no_groups(self):
        # A zero is noise on a phone, and its absence already says the state is
        # empty.
        def states(data):
            data["totals"]["display_state_counts"] = {"working": 79,
                                                      "solved": 38}

        self._word_progress_panel_with(states)
        text = self.page.locator(".word-summary").inner_text()
        self.assertIn("79", text)
        self.assertNotIn("waiting", text)

    def test_word_progress_table_states_which_patterns_are_finished(self):
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        states = self.page.eval_on_selector_all(
            "table.word-progress tbody tr td:nth-child(2)",
            "cells => cells.map(c => c.textContent)")
        # Anchored to the server's vocabulary rather than a transcribed
        # literal, so a state added there cannot pass unnoticed here.
        self.assertLessEqual(
            set(states), set(report_model.WORD_PROGRESS_DISPLAY_STATES))
        self.assertLessEqual({"waiting", "working", "loss"}, set(states))

    def test_word_progress_table_renders_each_response_as_letter_tiles(self):
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        self.page.wait_for_selector("table.word-progress tbody tr")
        table = self.page.locator("table.word-progress")
        self.assertEqual(
            table.locator("thead th").first.inner_text(), "Response")
        responses = table.locator("tbody tr > td:nth-child(1) .word")
        self.assertGreater(responses.count(), 0)
        self.assertTrue(all(
            re.fullmatch(r"[A-Z]{5} [gy-]{5}",
                         response.get_attribute("data-spine"))
            for response in responses.all()))
        self.assertTrue(all(
            response.locator(".letter").count() == 5
            for response in responses.all()))

    def test_word_progress_response_tiles_open_the_branch_report(self):
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress tbody tr")
        tile = self.page.locator("table.word-progress .tile-button").first
        branch_target = tile.get_attribute("aria-label").removeprefix("Open ").removesuffix(" branch report")
        tile.click()
        self.page.wait_for_selector("text=branch report")
        self.assertEqual(
            self.page.locator("#branch-target-input").input_value(), branch_target)

    def test_word_progress_response_tiles_preserve_a_deeper_spine(self):
        def deeper_progress(route):
            response = route.fetch()
            progress = response.json()
            progress["data"]["spine_prefix"] = "SALET ----- CRANE"
            progress["data"]["word"] = "crane"
            route.fulfill(response=response, json=progress)

        self.page.route("**/api/view/word-progress**", deeper_progress)
        try:
            self.apply_branch_target("SALET ----- CRANE")
            self.page.wait_for_selector("table.word-progress tbody tr")
            tile = self.page.locator("table.word-progress .tile-button").first
            branch_target = (
                tile.get_attribute("aria-label")
                .removeprefix("Open ").removesuffix(" branch report"))
            self.assertRegex(branch_target, r"^SALET ----- CRANE [gy-]{5}$")
            tile.click()
            self.page.wait_for_selector("text=branch report")
            self.assertEqual(
                self.page.locator("#branch-target-input").input_value(),
                branch_target)
        finally:
            self.page.unroute("**/api/view/word-progress**")

    def test_a_request_that_never_answers_is_abandoned_and_replaced(self):
        # Nothing else would ever ask again: every poll finds the URL in
        # flight.  The first request hangs until aborted; once it is older
        # than the stuck-request limit, a poll replaces it.
        self.page.evaluate("""() => {
          const original = window.fetch, realNow = Date.now;
          Object.assign(window, {__progressCalls: 0, __progressAborted: false,
                                 __clockAhead: 0});
          Date.now = () => realNow() + window.__clockAhead;
          window.fetch = (input, init) => {
            if (!String(input).includes("/api/view/word-progress"))
              return original(input, init);
            window.__progressCalls++;
            // The replacement takes a while, so an error shown for the
            // abandoned request would still be on screen while it runs.
            if (window.__progressCalls > 1)
              return new Promise(resolve => setTimeout(resolve, 5000))
                .then(() => original(input, init));
            return new Promise((resolve, reject) => {
              init.signal.addEventListener("abort", () => {
                window.__progressAborted = true;
                reject(new DOMException("aborted", "AbortError"));
              });
            });
          };
        }""")
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("text=Computing word progress")
        self.page.wait_for_timeout(2 * CLIENT_POLL_INTERVAL_MILLIS)
        # Within the limit, polls wait on the request already out.
        self.assertEqual(self.page.evaluate("window.__progressCalls"), 1)
        self.page.evaluate(
            f"window.__clockAhead = {STUCK_REQUEST_TIMEOUT_MILLIS + 1000}")
        self.page.wait_for_function("() => window.__progressAborted")
        # While the replacement runs, polls go on rendering the panel; the
        # abandoned request's rejection is not shown as an error on any of
        # them, since the replacement owns the panel.
        self.page.wait_for_timeout(int(1.5 * CLIENT_POLL_INTERVAL_MILLIS))
        self.assertEqual(
            self.page.locator(".word-progress-host p.error").count(), 0)
        self.page.wait_for_selector("table.word-progress")

    def test_a_failure_stays_steady_while_polls_retry_and_clears_on_success(self):
        # Retrying is cheap, but the computing notice and the error wrap to
        # different heights on a phone: alternating between them would shift
        # the whole page below the panel on every poll.  Each failure takes
        # most of a poll to arrive, as a slow one would, so a notice shown
        # while a retry is in flight stays up long enough to be seen.
        self.page.evaluate("""delay => {
          const original = window.fetch;
          Object.assign(window, {__progressFailing: true, __progressCalls: 0});
          window.fetch = async (input, init) => {
            if (!String(input).includes("/api/view/word-progress"))
              return original(input, init);
            window.__progressCalls++;
            if (!window.__progressFailing) return original(input, init);
            await new Promise(resolve => setTimeout(resolve, delay));
            return new Response('{"error": {"message": "bad target"}}',
                                {status: 400,
                                 headers: {"Content-Type": "application/json"}});
          };
        }""", CLIENT_POLL_INTERVAL_MILLIS * 2 // 3)
        self.apply_branch_target("SALET")
        self.page.wait_for_selector(".word-progress-host p.error")
        seen = set()
        for _ in range(12):
            seen.add(self.page.locator(".word-progress-host").inner_text())
            self.page.wait_for_timeout(CLIENT_POLL_INTERVAL_MILLIS // 4)
        self.assertGreater(self.page.evaluate("window.__progressCalls"), 1)
        self.assertFalse(any("Computing" in text for text in seen), seen)
        self.page.evaluate("window.__progressFailing = false")
        self.page.wait_for_selector("table.word-progress")
        self.assertEqual(
            self.page.locator(".word-progress-host p.error").count(), 0)

    def test_word_progress_dates_are_day_month_year(self):
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        times = self.page.locator("details.word-progress-panel").inner_text()
        self.assertRegex(times, r"work began \d{1,2} [A-Z][a-z]{2} \d{4}")
        self.assertNotRegex(times, r"[A-Z][a-z]{2} \d{1,2}, \d{4}")

    def test_word_progress_omits_the_cumulative_branch_total(self):
        # Carving work into a sub-branch raises the count without any answer
        # being closer to solved, so the absolute total tracks scheduling as
        # much as progress.  Per-pattern values stay, where the comparison
        # between patterns is the point.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        metrics = "\n".join(self.page.locator(
            "details.word-progress-panel .metrics").all_inner_texts())
        self.assertNotIn("564,186", metrics)
        cells = self.page.eval_on_selector_all(
            "table.word-progress tbody tr td:nth-child(4)",
            "cells => cells.map(c => c.textContent)")
        self.assertIn("538,391", cells)

    def test_word_progress_counts_carry_thousands_separators(self):
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        text = self.page.locator("details.word-progress-panel").inner_text()
        self.assertIn("538,391", text)
        self.assertNotIn("538391", text)

    def test_word_progress_response_column_stays_put_while_the_rest_scrolls(self):
        """The tiles name the row, so they must not scroll away from it.

        The table is wider than the panel by design — eleven columns of
        measurements — so a reader scrolling right to reach `Inherited` would
        otherwise lose which branch the numbers belong to.
        """
        # A phone-width viewport, because the sticky column only matters once
        # the table is wider than the panel holding it.
        self.page.set_viewport_size({"width": 480, "height": 800})
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        overflow = self.page.eval_on_selector(
            ".word-progress-scroll",
            "node => [node.scrollWidth, node.clientWidth]")
        self.assertGreater(overflow[0], overflow[1],
                           "table does not overflow, so nothing is pinned")
        sticky = self.page.eval_on_selector(
            "table.word-progress tbody tr td:first-child",
            "cell => {const s = getComputedStyle(cell);"
            " return {position: s.position, left: s.left,"
            "         opaque: s.backgroundColor};}")
        self.assertEqual(sticky["position"], "sticky")
        self.assertEqual(sticky["left"], "0px")
        # A transparent sticky cell lets the scrolled columns show through it.
        self.assertNotIn(sticky["opaque"], ("transparent", "rgba(0, 0, 0, 0)"))
        # It has to actually hold position: scroll the container and check the
        # cell has not moved relative to the viewport.
        scroller = self.page.locator(".word-progress-scroll")
        before = self.page.eval_on_selector(
            "table.word-progress tbody tr td:first-child",
            "cell => cell.getBoundingClientRect().left")
        scroller.evaluate("node => node.scrollLeft = node.scrollWidth")
        self.page.wait_for_function(
            "() => document.querySelector('.word-progress-scroll').scrollLeft > 0")
        after = self.page.eval_on_selector(
            "table.word-progress tbody tr td:first-child",
            "cell => cell.getBoundingClientRect().left")
        self.assertAlmostEqual(before, after, delta=1)

    def test_word_progress_state_column_names_inherited_and_trivial_groups(self):
        # "solved" says least about the two cases a reader most wants to pick
        # out, so the column carries the folded state rather than the cache's.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        states = self.page.eval_on_selector_all(
            "table.word-progress tbody tr td:nth-child(2)",
            "cells => cells.map(c => c.textContent)")
        self.assertIn("inherited", states)
        self.assertLessEqual(
            set(states),
            {"waiting", "working", "solved", "inherited", "trivial", "loss"})
        # The summary above the table uses the same vocabulary.
        metrics = "\n".join(self.page.locator(
            "details.word-progress-panel .metrics").all_inner_texts())
        self.assertIn("inherited", metrics)
        self.assertNotIn("worked", metrics)

    def test_payer_column_puts_both_of_its_forms_on_one_axis(self):
        """The column answers "who", in tiles or as the word "self".

        Everything else in the table is a measurement and right-aligns; this
        column is not, and letting `self` inherit that alignment while the
        tiles took their own left it with the two forms of one answer at
        opposite edges of the cell.
        """
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        alignments = self.page.eval_on_selector_all(
            "table.word-progress tr > *:last-child",
            "cells => [...new Set(cells.map(c => getComputedStyle(c).textAlign))]")
        self.assertEqual(alignments, ["center"])
        # The measurements beside it keep the numeric alignment.
        self.assertEqual(
            self.page.eval_on_selector(
                "table.word-progress tbody tr td:nth-child(6)",
                "cell => getComputedStyle(cell).textAlign"),
            "right")

    def test_word_progress_legend_defines_the_columns_it_shows(self):
        # Four different units live in this table — branches, search nodes,
        # wall-clock and worker-time — and no header says which is which.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        terms = self.page.eval_on_selector_all(
            "dl.word-progress-legend dt", "nodes => nodes.map(n => n.textContent)")
        headers = self.page.eval_on_selector_all(
            "table.word-progress th", "cells => cells.map(c => c.textContent)")
        # Every column a reader can see is defined, Response aside: its tiles
        # are the row's name rather than a measurement.
        self.assertEqual(set(headers) - set(terms), {"Response"})
        self.page.locator("details.word-progress-legend-panel").evaluate(
            "node => node.open = true")
        legend = self.page.locator("dl.word-progress-legend").inner_text()
        self.assertIn("Branches finalized beneath the group", legend)
        # An inherited row's costs are the payer's, which only Paid by says.
        self.assertIn("its costs fill the row", legend)
        # Each definition says what the column is.  Saying what it is not
        # doubled their length without telling a reader anything to act on.
        for phrase in ("not a count", "not answers", "not the same as",
                       "rather than a"):
            self.assertNotIn(phrase, legend)

    def test_inherited_row_carries_the_payer_figures_in_its_own_cells(self):
        """A group is worked or inherited, never both.

        An inherited group has no work of this opener's to report, so its
        cost cells are empty rather than occupied — filling them with the
        payer's branches, nodes and times displaces nothing, and `Paid by` on
        the same row says whose they are.  `Evaluating` is the exception: open
        branches are this opener's own, and the rollup counts only finalized
        ones, so the payer's in-flight state is not something we know.
        """
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        self.page.wait_for_function(
            "() => document.querySelector('details.word-progress-panel')"
            "        .innerText.includes(' inherited)')")
        with open(os.path.join(FIXTURE_DIRECTORY,
                               "word_progress-inherited.json")) as fixture_file:
            rows = {row["pattern"]: row for row
                    in json.load(fixture_file)["data"]["response_groups"]}
        cells = self.page.eval_on_selector_all(
            "table.word-progress tbody tr",
            "rows => rows.map(r => [...r.querySelectorAll('td')]"
            "                        .map(c => c.textContent))")
        patterns = self.page.eval_on_selector_all(
            "table.word-progress tbody tr td:first-child .tile-button",
            "buttons => buttons.map(b => b.getAttribute('aria-label').split(' ')[2])")
        by_pattern = dict(zip(patterns, cells))
        inherited = [p for p in patterns if rows[p]["provenance"] == "inherited"]
        self.assertTrue(inherited)
        for pattern in inherited:
            row, cell = rows[pattern], by_pattern[pattern]
            with self.subTest(pattern=pattern):
                self.assertEqual(cell[3], f"{row['inherited_branch_count']:,}")
                self.assertNotIn(cell[5], ("—", "…", "0"))
                # Names the payer; how it is drawn — the response, or the
                # depth it took to get there — is pinned by the payer tests.
                self.assertIn(row["paid_by"], cell[9])
                # Open branches stay this opener's, so there are none here.
                self.assertEqual(cell[4], "—")
        worked = next(p for p in patterns
                      if rows[p]["provenance"] == "worked" and rows[p]["started"])
        self.assertEqual(by_pattern[worked][3],
                         f"{rows[worked]['branch_count']:,}")
        # An affirmative answer, not the dash an unstarted group carries.
        self.assertEqual(by_pattern[worked][9], "self")

    def _paid_by_rows(self):
        with open(os.path.join(FIXTURE_DIRECTORY,
                               "word_progress-inherited.json")) as fixture_file:
            rows = [row for row in
                    json.load(fixture_file)["data"]["response_groups"]
                    if row["provenance"] == "inherited"]
        drawn = self.page.eval_on_selector_all(
            "table.word-progress td.paid-by-inherited .word",
            "nodes => nodes.map(n => n.dataset.spine)")
        return rows, drawn

    def _payer_button(self, spine_text):
        return self.page.locator(
            f"table.word-progress td.paid-by-inherited"
            f" .word[data-spine='{spine_text}']").first.locator(
                "xpath=ancestor::button")

    def test_a_group_this_opener_solved_says_so_rather_than_showing_a_dash(self):
        # A dash is what an unstarted group carries, so a dash on a group this
        # opener searched itself makes "I paid for this" and "nobody has paid
        # for this yet" the same cell.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        cells = self.page.eval_on_selector_all(
            "table.word-progress tbody tr",
            "rows => rows.map(r => [r.querySelectorAll('td')[1].textContent,"
            "                       r.querySelectorAll('td')[9].textContent])")
        by_state = collections.defaultdict(set)
        for state, payer in cells:
            by_state[state].add(payer)
        self.assertEqual(by_state["solved"], {"self"})
        self.assertNotIn("self", by_state["waiting"])
        self.assertEqual(by_state["waiting"], {"—"})

    def test_a_payer_that_opened_onto_the_branch_is_drawn_with_its_response(self):
        """A one-guess payer is named by the pair.

        Its finalize row was written at that node, so the branch is that
        opener's response group and the response colours the tiles.
        """
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        rows, _ = self._paid_by_rows()
        row = next(r for r in rows if r["paid_by_guess_depth"] == 1)
        expected = f"{row['paid_by']} {row['paid_by_pattern']}"
        coloured = self.page.eval_on_selector(
            f"table.word-progress td.paid-by-inherited"
            f" .word[data-spine='{expected}']",
            "node => node.querySelectorAll('.letter.g, .letter.y').length")
        self.assertGreater(coloured, 0)
        button = self._payer_button(expected)
        # One guess, so no depth marker: the pair says everything.
        self.assertEqual(button.locator(".payer-depth").count(), 0)
        self.assertEqual(button.get_attribute("title"), expected)
        button.click()
        self.page.wait_for_function(
            "target => __reportClient.getState().branch_target === target",
            arg=expected)

    def test_a_deeper_payer_carries_its_depth_and_opens_the_exact_branch(self):
        """A payer that needed more than one guess is drawn as its opener.

        No single guess of that opener isolates this answer set, so nothing
        colours the tiles — but the opener alone would read as though it had,
        which is what the depth marker prevents.  The cell stays two guesses
        wide whatever the depth, and the whole spine is on the tooltip and is
        what the cell opens.
        """
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        rows, _ = self._paid_by_rows()
        row = next(r for r in rows if r["paid_by_guess_depth"] > 1)
        opener = row["paid_by"]
        spine = " ".join(f"{step['word'].upper()} {step['pattern']}"
                         for step in row["paid_by_spine"])
        button = self._payer_button(opener)
        letters = button.locator(".word .letter")
        self.assertEqual(letters.count(), 5)
        self.assertEqual(
            button.locator(".word .letter.g, .word .letter.y").count(), 0)
        self.assertEqual(button.locator(".payer-depth").inner_text(),
                         "\u00b7" + str(row["paid_by_guess_depth"]))
        # The spine is not spent on column width, but it is not lost either.
        self.assertEqual(button.get_attribute("title"), spine)
        button.click()
        self.page.wait_for_function(
            "target => __reportClient.getState().branch_target === target",
            arg=spine)

    def test_word_progress_names_who_paid_for_an_inherited_group(self):
        # A branch is its answer set, so the opener that reaches it first pays
        # and every later one reads the certificate.  Those groups are solved
        # with no work of their own recorded, which the table showed as an
        # empty row indistinguishable from one nobody has touched.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        payers = self.page.eval_on_selector_all(
            "table.word-progress tbody tr td:nth-child(10)",
            "cells => cells.map(c => c.textContent)")
        self.assertIn("TARSE", payers)
        text = self.page.locator("details.word-progress-panel").inner_text()
        self.assertIn("inherited", text)
        # An inherited row is not dimmed: it is finished work, not absent work.
        self.assertEqual(
            self.page.locator("table.word-progress tbody tr.dim td.paid-by-inherited").count(),
            0)

    def test_word_progress_asks_for_inherited_cost_in_its_one_request(self):
        # What other openers spent on the groups this one inherited costs
        # milliseconds, so it comes with the rest: never a cheap first answer
        # waiting on a second request.
        requested = []
        self.page.route("**/api/view/word-progress**", lambda route: (
            requested.append(route.request.url), route.continue_())[-1])
        try:
            self.apply_branch_target("SALET")
            self.page.wait_for_selector("table.word-progress")
            text = self.page.locator("details.word-progress-panel").inner_text()
            # Each total says how much of it other openers paid for.
            self.assertIn("nodes (", text)
            self.assertIn(" inherited)", text)
            self.assertNotIn("Measuring what other openers spent", text)
            self.assertTrue(requested)
            self.assertTrue(all("inherited_cost=1" in url for url in requested))
        finally:
            self.page.unroute("**/api/view/word-progress**")

    def test_the_panel_follows_each_poll_without_being_asked(self):
        # A panel held from an earlier poll went on calling a group working
        # after the header above it had it solved.  The first answer is
        # doctored here; a later poll's must replace it with nothing clicked.
        self.page.evaluate("""() => {
          const original = window.fetch;
          window.__progressCalls = 0;
          window.fetch = async (input, init) => {
            if (!String(input).includes("/api/view/word-progress"))
              return original(input, init);
            window.__progressCalls++;
            const response = await original(input, init);
            if (window.__progressCalls > 1) return response;
            const payload = await response.json();
            payload.data.totals.inherited_search_node_count = 987654321;
            return new Response(JSON.stringify(payload),
                                {headers: {"Content-Type": "application/json"}});
          };
        }""")
        self.apply_branch_target("SALET")
        self.page.wait_for_function(
            "() => document.querySelector('details.word-progress-panel')"
            "        ?.innerText.includes('987.7M')")
        self.page.wait_for_function(
            "() => window.__progressCalls > 1 && !document.querySelector("
            "'details.word-progress-panel').innerText.includes('987.7M')")
        self.assertIn("5.0M", self.page.locator(
            "details.word-progress-panel").inner_text())
        self.assertEqual(self.page.locator(
            "details.word-progress-panel button.refresh").count(), 0)

    def _word_progress_patterns(self):
        """Row order, read as response patterns.

        The Response cell renders word tiles rather than text, so the pattern
        is taken from the button's label — the same string the branch link
        navigates to.
        """
        return self.page.eval_on_selector_all(
            "table.word-progress tbody tr td:first-child .tile-button",
            "buttons => buttons.map(b => b.getAttribute('aria-label').split(' ')[2])")

    def test_word_progress_sorts_by_tree_cost_or_by_this_opener_alone(self):
        """Both orders are needed and they are not the same question.

        Ranking on the tree's cost surfaces the groups worth the most work,
        whoever paid.  Ranking on this opener's own nodes answers what its
        request cost — and ties every inherited group at zero, which is why it
        cannot be the only order offered.
        """
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        self.page.wait_for_function(
            "() => document.querySelector('details.word-progress-panel')"
            "        .innerText.includes(' inherited)')")
        self.assertEqual(
            self.page.eval_on_selector_all(
                "#word-progress-sort option", "options => options.map(o => o.value)"),
            ["tree_nodes", "own_nodes"])

        by_tree = self._word_progress_patterns()
        self.page.select_option("#word-progress-sort", "own_nodes")
        self.page.wait_for_function(
            "() => document.querySelector('#word-progress-sort').value === 'own_nodes'")
        by_own = self._word_progress_patterns()

        self.assertNotEqual(by_tree, by_own)
        self.assertEqual(sorted(by_tree), sorted(by_own))
        with open(os.path.join(FIXTURE_DIRECTORY,
                               "word_progress-inherited.json")) as fixture_file:
            fixture = json.load(fixture_file)
        rows = {row["pattern"]: row
                for row in fixture["data"]["response_groups"]}
        def tree_cost(pattern):
            row = rows[pattern]
            return row["search_node_count"] + row["inherited_search_node_count"]
        self.assertEqual([tree_cost(p) for p in by_tree],
                         sorted((tree_cost(p) for p in by_tree), reverse=True))
        self.assertEqual([rows[p]["search_node_count"] for p in by_own],
                         sorted((rows[p]["search_node_count"] for p in by_own),
                                reverse=True))
        # The point of the second order: an inherited group carries real cost
        # under the tree ranking and none of its own, so it rises when the
        # tree is ranked and sits with the untouched groups when this opener's
        # work is.  Every inherited group ties at zero own nodes, so under
        # `own_nodes` none of them can outrank a group that was worked.
        inherited = [pattern for pattern in by_tree
                     if rows[pattern]["provenance"] == "inherited"]
        self.assertTrue(inherited)
        for pattern in inherited:
            self.assertLess(by_tree.index(pattern), by_own.index(pattern), pattern)
        worked_with_nodes = [pattern for pattern in by_own
                             if rows[pattern]["search_node_count"]]
        self.assertTrue(worked_with_nodes)
        self.assertLess(max(by_own.index(p) for p in worked_with_nodes),
                        min(by_own.index(p) for p in inherited))

    def test_word_progress_sort_does_not_refetch_the_expensive_rollup(self):
        # The rollup is a scan of the finalize log.  Reordering rows already
        # rendered must not pay for it again.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        self.page.wait_for_function(
            "() => document.querySelector('details.word-progress-panel')"
            "        .innerText.includes(' inherited)')")
        requests = []
        self.page.on("request", lambda request: (
            requests.append(request.url)
            if "/api/view/word-progress" in request.url else None))
        self.page.select_option("#word-progress-sort", "own_nodes")
        self.page.wait_for_function(
            "() => document.querySelector('#word-progress-sort').value === 'own_nodes'")
        self.page.wait_for_timeout(300)
        self.assertEqual(requests, [])

    def test_word_progress_omits_a_request_time_the_queue_cannot_vouch_for(self):
        # The fixture carries no request time: the queue rebuild that restamped
        # opener_work destroyed it.  Rendering a placeholder would read as a
        # measurement.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        text = self.page.locator("details.word-progress-panel").inner_text()
        self.assertNotIn("requested", text)
        self.assertIn("work began", text)
        self.assertIn("nothing recorded yet", text)
        self.assertIn("swarm now in epoch", text)

    def test_word_progress_says_when_figures_were_recorded_and_the_epoch_now(self):
        def earlier_epochs(data):
            data.update(epoch=27, telemetry_epochs=[17, 25],
                        selected_telemetry_epoch=None)
        self._word_progress_panel_with(earlier_epochs)
        text = self.page.locator("details.word-progress-panel").inner_text()
        self.assertIn("recorded in epochs 17, 25", text)
        self.assertIn("swarm now in epoch 27", text)

    def test_word_progress_names_the_epoch_now_only_when_not_recorded_in(self):
        def current_epoch(data):
            data.update(epoch=26, telemetry_epochs=[25, 26],
                        selected_telemetry_epoch=None)
        self._word_progress_panel_with(current_epoch)
        text = self.page.locator("details.word-progress-panel").inner_text()
        self.assertIn("recorded in epochs 25, 26", text)
        self.assertNotIn("swarm now", text)
        self.assertNotIn("active epoch", text)

    def test_word_progress_subsecond_worker_time_keeps_its_unit(self):
        # Seven small inherited branches cost 55 ms between them.  Rounded to
        # whole seconds that reads as "cost nothing".
        def small_inheritance(data):
            data["totals"].update(
                provenance_counts={**data["totals"].get("provenance_counts", {}),
                                   "inherited": 7},
                inherited_cost_known=True, inherited_search_node_count=111,
                inherited_wall_time_millis=55)
        self._word_progress_panel_with(small_inheritance)
        text = self.page.locator("details.word-progress-panel").inner_text()
        self.assertIn("55ms inherited", text)
        self.assertNotIn("0s inherited", text)

    def test_word_report_sort_label_sits_above_the_list_it_orders(self):
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        self.assertNotIn("sorted by", self.page.locator(".report-meta").inner_text())
        placement = self.page.evaluate("""() => {
          const notes=[...document.querySelectorAll('#report .sort-note')];
          return notes.map(note=>[note.textContent,
            note.nextElementSibling?.dataset.gridKey
            ?? note.nextElementSibling?.className]);
        }""")
        self.assertEqual(placement,
                         [["sorted by # of answers (default)", "response-groups"]])

    def test_word_progress_url_carries_only_parameters_the_report_accepts(self):
        # The word view's own display state — group_by, sort, limit, branch
        # filters — is rejected outright by the word-progress report, not
        # ignored, so copying the whole state query 400s the panel. The
        # fixture server ignores query parameters, so this asserts on the URL
        # the client builds; test_report_server pins the server side.
        url = self.page.evaluate("""() => wordProgressURL({
          branch_target:'SCOPE', kind:'auto', tree:false,
          group_by:'worker_presence', sort:'size', limit:25,
          branch_status:['evaluating'], branch_worker_status:['active'],
          minimum_answer_count:5, maximum_answer_count:500, budget:5,
          priority:998, by:'nodes', since_seconds:900, sample_size:100,
          worker_id:'worker-1', finalization_cursor:'abc', tree_cursor:'def',
          answers:true, claims:true, epoch:null,
        })""")
        self.assertEqual(
            url, "/api/view/word-progress?branch_target=SCOPE&inherited_cost=1")

    def test_word_progress_panel_shows_open_groups_as_started(self):
        # A group whose first branch is still open is being worked right now.
        # Dimming it as unstarted would hide the live state.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        started_without_finalizations = self.page.eval_on_selector_all(
            "table.word-progress tbody tr:not(.dim)",
            """rows => rows
                 .map(r => [...r.cells].map(c => c.textContent))
                 .filter(cells => cells[3] === '0')""")
        self.assertTrue(started_without_finalizations)
        cells = started_without_finalizations[0]
        self.assertNotEqual(cells[4], "—")   # open count is known
        self.assertEqual(cells[8], "—")      # worker-time only exists at finalize

    def test_word_progress_panel_marks_unstarted_groups_without_zero_costs(self):
        # An unstarted group has no cost to report; showing 0 would read as
        # "measured zero" rather than "not begun".
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        dimmed = self.page.eval_on_selector_all(
            "table.word-progress tbody tr.dim td",
            "cells => cells.map(c => c.textContent)")
        self.assertIn("—", dimmed)
        self.assertNotIn("0.0%", dimmed)

    def test_word_progress_is_fetched_with_every_poll_one_at_a_time(self):
        # It costs milliseconds, so it keeps pace with the report around it;
        # but a poll never starts a second request while one is in flight.
        # Each answer takes longer than a poll, so polls do arrive while one
        # is still in flight.
        self.page.evaluate("""delay => {
          const original = window.fetch;
          Object.assign(window, {__progressCalls: 0, __progressInFlight: 0,
                                 __progressMostInFlight: 0});
          window.fetch = async (input, init) => {
            if (!String(input).includes("/api/view/word-progress"))
              return original(input, init);
            window.__progressCalls++;
            window.__progressInFlight++;
            window.__progressMostInFlight = Math.max(
              window.__progressMostInFlight, window.__progressInFlight);
            try {
              await new Promise(resolve => setTimeout(resolve, delay));
              return await original(input, init);
            } finally { window.__progressInFlight--; }
          };
        }""", CLIENT_POLL_INTERVAL_MILLIS * 3 // 2)
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("table.word-progress")
        first = self.page.evaluate("window.__progressCalls")
        self.page.wait_for_timeout(5 * CLIENT_POLL_INTERVAL_MILLIS)
        self.assertGreater(self.page.evaluate("window.__progressCalls"), first)
        self.assertEqual(self.page.evaluate("window.__progressMostInFlight"), 1)

    def test_word_report_card_shows_one_status_chip_without_worker(self):
        # The fixture's four groups are branch_status done/done/done/unqueued
        # with no worker status recorded, so each card shows exactly one chip.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("text=word report")
        chip_counts = self.page.eval_on_selector_all(
            "article.card.clickable",
            "cards => cards.map(c => c.querySelectorAll('.chip').length)",
        )
        self.assertEqual(chip_counts, [1, 1, 1, 1])

    def _apply_grouped_salet_report(self):
        # A live background poll re-renders the root overview it's still
        # tracking (this helper injects report state directly, bypassing
        # __reportClient.setState, so currentState never points at SALET) and
        # would wipe the injected DOM mid-test — block it, and load the
        # fixture directly rather than fetching, so nothing here depends on
        # the poll being blocked before an in-page fetch resolves.
        self.page.route("**/api/view**", lambda route: route.abort())
        report = copy.deepcopy(load_fixtures(FIXTURE_DIRECTORY)["word.json"])
        response_groups = report["data"]["response_groups"]
        report["data"]["response_group_summary"] = {"branch_count": 4,
            "answer_count": 17, "trivial_count": 1, "exact_count": 1,
            "loss_count": 1, "missing_count": 1}
        report["data"]["response_group_groups"] = [
            {"label": "done", "rollup": {"branch_count": 3, "answer_count": 14,
                "trivial_count": 1, "exact_count": 1, "loss_count": 1, "missing_count": 0},
                "rows": [row for row in response_groups if row["branch_status"] == "done"]},
            {"label": "unqueued", "rollup": {"branch_count": 1, "answer_count": 3,
                "trivial_count": 0, "exact_count": 0, "loss_count": 0, "missing_count": 1},
                "rows": [row for row in response_groups if row["branch_status"] == "unqueued"]},
        ]
        return self.page.evaluate("""(report) => {
          window.__groupedTestReport = report;
          applyReport(report, null,
            {...__reportClient.getState(), branch_target:'SALET', group_by:'status'});
          return document.querySelectorAll('details.response-group').length;
        }""", report)

    def test_word_report_renders_groups_with_rollup(self):
        group_count = self._apply_grouped_salet_report()
        self.assertEqual(group_count, 2)
        text = self.page.locator("#report").inner_text()
        # 14 of 17 answers is 82%, rounded from 82.35...
        self.assertIn("3 branches", text)
        self.assertIn("(82%)", text)

    def test_word_report_group_collapse_survives_poll(self):
        self._apply_grouped_salet_report()
        details = self.page.locator("details.response-group").first
        details.locator("summary").click()
        # <details> dispatches "toggle" as a queued task, not synchronously
        # with the click, so the listener that records the collapse hasn't
        # necessarily run yet the instant the click returns — the tree-view
        # collapse test waits for the same reason.
        self.page.wait_for_timeout(100)
        self.assertIsNone(details.get_attribute("open"))
        self.page.evaluate("""() => {
          applyReport(window.__groupedTestReport, window.__groupedTestReport,
            {...__reportClient.getState(), branch_target:'SALET', group_by:'status'});
        }""")
        self.assertIsNone(
            self.page.locator("details.response-group").first.get_attribute("open")
        )

    def test_word_report_draws_the_group_breakdown_above_the_detail(self):
        self.apply_branch_target("SALET")
        self.page.wait_for_selector(".response-group-breakdown")
        breakdown = self.page.locator(".response-group-breakdown")
        self.assertIn("4 answer groups (more groups = better)",
                      breakdown.inner_text())
        self.assertEqual(breakdown.locator(".response-visual-key").count(), 1)
        self.assertEqual(breakdown.locator(".response-count-track").count(), 1)
        segments = breakdown.locator(".answer-segment")
        self.assertEqual(segments.count(), 4)
        widths = [segments.nth(index).bounding_box()["width"]
                  for index in range(4)]
        self.assertAlmostEqual(widths[0] / widths[1], 8 / 5, delta=0.02)
        self.assertAlmostEqual(widths[3] / widths[0], 1 / 8, delta=0.02)
        # High up: above the word-progress panel and the per-group cards.
        top = breakdown.bounding_box()["y"]
        self.assertLess(
            top, self.page.locator(".word-progress-panel").bounding_box()["y"])
        self.assertLess(
            top,
            self.page.locator(".grid > [data-identity]").first.bounding_box()["y"])

    # Renders a breakdown into a 1,000px host and reports each bar's
    # segments once both have fitted their labels: the text each shows, and
    # whether that text overflows the segment.
    _FITTED_BREAKDOWN_JS = """async row => {
      const host = document.createElement('div');
      host.style.width = '1000px';
      host.append(renderResponseGroupBreakdown(row));
      document.body.append(host);
      await new Promise(requestAnimationFrame);
      await new Promise(requestAnimationFrame);
      const describe = selector => [...host.querySelectorAll(selector)].map(segment => ({
        title: segment.title,
        lines: [...segment.querySelectorAll('span')].map(label => label.innerText),
        overflows: segment.firstElementChild
          ? segment.firstElementChild.scrollWidth > segment.clientWidth : false,
        afterContent: getComputedStyle(segment, '::after').content,
      }));
      const result = {
        answers: describe('.answer-segment'),
        counts: describe('.response-count-segment'),
      };
      host.remove();
      return result;
    }"""

    @staticmethod
    def _breakdown_row(answer_counts):
        return {
            "word": "payee", "available": True, "word_is_answer": False,
            "answer_count": sum(answer_counts),
            "response_groups": [
                {"pattern": "p" + str(index), "answer_count": answer_count}
                for index, answer_count in enumerate(answer_counts)
            ],
        }

    def test_answer_strip_labels_every_segment_its_label_fits(self):
        # 186 of 3,209 answers is 5.8%: wide enough at 1,000px for its two
        # lines, under any cutoff by share that would leave it bare.
        answer_counts = [513, 353, 287, 233, 186, 154, 129, 115] + [40] * 30 + [1] * 39
        fitted = self.page.evaluate(
            self._FITTED_BREAKDOWN_JS, self._breakdown_row(answer_counts))
        labels = {segment["title"].split(" · ")[0]: segment["lines"]
                  for segment in fitted["answers"]}
        for index, answer_count in enumerate([186, 154, 129, 115]):
            self.assertEqual(labels["p" + str(index + 4)],
                             [str(answer_count) + "\nwords"], labels)
        self.assertEqual(labels["p8"], [], labels)
        self.assertEqual(labels["p76"], [], labels)
        self.assertEqual(
            [segment for segment in fitted["answers"] + fitted["counts"]
             if segment["overflows"]], [])

    def test_answer_strip_names_a_single_answer_in_the_singular(self):
        fitted = self.page.evaluate(
            self._FITTED_BREAKDOWN_JS, self._breakdown_row([1, 1]))
        self.assertEqual([segment["lines"] for segment in fitted["answers"]],
                         [["1\nword"], ["1\nword"]])

    def test_count_bar_falls_back_to_a_bare_count_where_only_that_fits(self):
        # 2 groups of 100 across 1,000px: room for "2", not for "groups".
        answer_counts = [3, 3] + [1] * 98
        fitted = self.page.evaluate(
            self._FITTED_BREAKDOWN_JS, self._breakdown_row(answer_counts))
        counts = {segment["title"].split(" · ")[0]: segment["lines"]
                  for segment in fitted["counts"]}
        self.assertEqual(counts["2–4 answers"], ["2"], counts)
        self.assertEqual(counts["1 answer"], ["1 word:\n98 groups"], counts)

    def test_bars_refit_their_labels_when_the_page_narrows_and_widens(self):
        self.page.evaluate("""row => {
          const host = document.createElement('div');
          host.id = 'refit-host';
          host.append(renderResponseGroupBreakdown(row));
          document.body.append(host);
        }""", self._breakdown_row([513, 353, 287, 233, 186] + [1] * 60))
        read = """async () => {
          await new Promise(requestAnimationFrame);
          await new Promise(requestAnimationFrame);
          const host = document.getElementById('refit-host');
          const segments = [...host.querySelectorAll(
            '.answer-segment, .response-count-segment')];
          return {
            first: host.querySelector('.answer-segment').innerText,
            overflowing: segments.filter(segment => segment.firstElementChild
              && segment.firstElementChild.scrollWidth > segment.clientWidth).length,
            legend: [...host.querySelectorAll('.response-bucket-legend > span')]
              .map(item => item.textContent),
          };
        }"""
        wide = self.page.evaluate(read)
        self.assertEqual(wide["first"], "513\nwords", wide)
        self.page.set_viewport_size({"width": 375, "height": 800})
        narrow = self.page.evaluate(read)
        self.assertEqual(narrow["first"], "513", narrow)
        self.assertEqual(narrow["overflowing"], 0, narrow)
        self.assertGreater(len(narrow["legend"]), len(wide["legend"]), narrow)
        self.page.set_viewport_size({"width": 1200, "height": 800})
        self.assertEqual(self.page.evaluate(read), wide)

    def test_narrow_bars_show_only_counts_that_fit(self):
        self.page.set_viewport_size({"width": 375, "height": 800})
        answer_counts = [513, 353, 287, 233, 186] + [1] * 60
        fitted = self.page.evaluate(
            self._FITTED_BREAKDOWN_JS, self._breakdown_row(answer_counts))
        answers = [segment["lines"] for segment in fitted["answers"]]
        self.assertEqual(answers[:2], [["513"], ["353"]], answers)
        self.assertEqual(answers[-1], [], answers)
        for segment in fitted["answers"] + fitted["counts"]:
            self.assertFalse(segment["overflows"], segment)
            self.assertEqual(segment["afterContent"], "none", segment)

    def _menu(self):
        return self.page.locator(".group-menu")

    def _leaderboard_breakdown(self, index=0):
        """Bring a ranked card on screen and wait for its response groups.

        The ranking carries no breakdowns: the groups are 5.9 KB apiece
        against the 20 bytes that rank an opener, so each card fetches its own
        as it nears the viewport.  Every assertion about segments, legends or
        group menus therefore waits for that fetch to land.
        """
        card = self.page.locator(
            ".grid.leaderboard > .leaderboard-card").nth(index)
        card.scroll_into_view_if_needed()
        card.locator(".answer-segment").first.wait_for()
        return card

    def test_word_report_breakdown_group_opens_a_menu_naming_the_group(self):
        # Which group a tap landed on is a guess until the menu names it, so
        # the title draws the guess and the response it caught.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector(".response-group-breakdown .answer-segment")
        self.page.locator(
            ".response-group-breakdown .answer-segment").first.click()
        self.page.wait_for_selector(".group-menu")
        tiles = self._menu().locator(".group-menu-title .word")
        self.assertEqual(tiles.count(), 1)
        self.assertEqual(tiles.get_attribute("data-spine"), "QUEUE -----")
        self.assertEqual(tiles.locator(".letter").count(), 5)
        facts = self._menu().locator(".group-menu-facts").inner_text()
        self.assertIn("8 answers", facts)
        self.assertIn("solved", facts)

    def test_word_report_breakdown_menu_opens_the_branch_report(self):
        self.apply_branch_target("SALET")
        self.page.wait_for_selector(".response-group-breakdown .answer-segment")
        self.page.locator(
            ".response-group-breakdown .answer-segment").first.click()
        self.page.wait_for_selector(".group-menu")
        self._menu().locator("button", has_text="Open branch report").click()
        self.page.wait_for_selector("text=branch report")
        self.assertEqual(
            self.page.locator("#branch-target-input").input_value(), "SALET -----")
        self.assertEqual(self._menu().count(), 0)

    def test_word_report_breakdown_menu_dismisses_without_navigating(self):
        # A tap that caught the wrong sliver costs one dismissal, not a trip to
        # a branch the reader never chose.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector(".response-group-breakdown .answer-segment")
        segments = self.page.locator(".response-group-breakdown .answer-segment")
        segments.first.click()
        self.page.wait_for_selector(".group-menu")
        self.page.locator("h2").first.click()
        self.page.wait_for_selector(".group-menu", state="detached")
        self.assertEqual(
            self.page.locator("#branch-target-input").input_value(), "SALET")
        segments.first.click()
        self.page.wait_for_selector(".group-menu")
        self.page.keyboard.press("Escape")
        self.page.wait_for_selector(".group-menu", state="detached")
        self.assertEqual(
            self.page.locator("#branch-target-input").input_value(), "SALET")

    def test_word_report_group_menu_survives_a_poll(self):
        # The menu lives inside the report, so a refresh that re-rendered would
        # delete it out from under the finger reaching for it.  Every other
        # menu test acts within milliseconds and never sees a poll land.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector(".response-group-breakdown .answer-segment")
        self.page.locator(
            ".response-group-breakdown .answer-segment").first.click()
        self.page.wait_for_selector(".group-menu")
        self.page.wait_for_timeout(int(CLIENT_POLL_INTERVAL_MILLIS * 2.5))
        self.assertEqual(self._menu().count(), 1,
                         "a poll took the menu away")
        # Still wired to its group, not merely still on screen.
        self._menu().locator("button", has_text="Open branch report").click()
        self.page.wait_for_selector("text=branch report")
        self.assertEqual(
            self.page.locator("#branch-target-input").input_value(), "SALET -----")

    def test_word_report_keeps_refreshing_once_the_menu_closes(self):
        # The guard must lift with the menu: a report frozen by a dismissed
        # menu would look identical to a dead connection.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector(".response-group-breakdown .answer-segment")
        self.page.locator(
            ".response-group-breakdown .answer-segment").first.click()
        self.page.wait_for_selector(".group-menu")
        self.page.keyboard.press("Escape")
        self.page.wait_for_selector(".group-menu", state="detached")
        rendered = self.page.evaluate("""() => new Promise(resolve => {
          const root = document.querySelector('#report');
          const observer = new MutationObserver(() => {
            observer.disconnect(); resolve(true);
          });
          observer.observe(root, {childList: true});
          setTimeout(() => { observer.disconnect(); resolve(false); }, 6000);
        })""")
        self.assertTrue(rendered, "the report stopped refreshing after a dismissal")

    def _apply_word_breakdown(self, groups):
        """Show the word report with `groups` as its response-group breakdown.

        Each group is (answer_count, work_state), largest first, and is solved
        when it is finished unless a third element says otherwise.
        """
        self.page.route("**/api/view**", lambda route: route.abort())
        report = copy.deepcopy(load_fixtures(FIXTURE_DIRECTORY)["word.json"])
        patterns = ["".join(letters)
                    for letters in itertools.product("gy-", repeat=5)]
        report["data"]["response_group_breakdown"] = [
            {"pattern": pattern, "answer_count": group[0],
             "solved": group[2] if len(group) > 2 else group[1] == "finished",
             "work_state": group[1]}
            for pattern, group in zip(patterns, groups)
        ]
        report["data"]["total_rows"] = len(groups)
        self.page.evaluate("""(report) => {
          applyReport(report, null,
            {...__reportClient.getState(), branch_target:'SALET'});
        }""", report)
        self.page.wait_for_selector(".response-group-breakdown .answer-segment")

    _WORK_STATES = ("finished", "working", "queued", "unqueued")

    def _apply_many_group_word_report(self):
        # A word that splits its branch 201 ways: every segment but the first
        # is a couple of pixels wide at any viewport this suite uses, and the
        # slivers cycle through every work state.
        self._apply_word_breakdown(
            [(400, "finished")]
            + [(1, self._WORK_STATES[index % 4]) for index in range(1, 201)])

    def test_word_report_breakdown_menu_reaches_a_two_pixel_group(self):
        # The reason every group opens a menu rather than only the wide ones:
        # a sliver is impossible to identify by sight, and a dead tap on one
        # reads as the page being broken.
        self._apply_many_group_word_report()
        segments = self.page.locator(".response-group-breakdown .answer-segment")
        self.assertEqual(segments.count(), 201)
        narrow = segments.last
        self.assertLess(narrow.bounding_box()["width"], 5)
        narrow.click(force=True)
        self.page.wait_for_selector(".group-menu")
        last_pattern = "".join(
            list(itertools.product("gy-", repeat=5))[200])
        self.assertEqual(
            self._menu().locator(".group-menu-title .word").get_attribute(
                "data-spine"),
            "QUEUE " + last_pattern)
        self.assertIn("1 answer", self._menu().locator(
            ".group-menu-facts").inner_text())

    def test_word_report_breakdown_strip_is_one_tab_stop(self):
        # 201 groups would otherwise be 201 stops between a reader and the rest
        # of the page; the arrow keys move within the strip instead.
        self._apply_many_group_word_report()
        stops = self.page.eval_on_selector_all(
            ".response-group-breakdown .answer-segment",
            "nodes => nodes.map(node => node.tabIndex)")
        self.assertEqual(stops.count(0), 1)
        self.assertEqual(stops[0], 0)
        self.page.locator(".response-group-breakdown .answer-segment").first.focus()
        self.page.keyboard.press("ArrowRight")
        moved = self.page.eval_on_selector_all(
            ".response-group-breakdown .answer-segment",
            "nodes => nodes.map(node => node.tabIndex)")
        self.assertEqual(moved.count(0), 1)
        self.assertEqual(moved[1], 0)
        self.assertEqual(
            self.page.evaluate(
                "() => document.activeElement.getAttribute('aria-label')"),
            self.page.locator(
                ".response-group-breakdown .answer-segment").nth(1)
            .get_attribute("aria-label"))

    def test_word_report_group_menu_stays_in_the_viewport_after_a_resize(self):
        # The menu's position is written as pixels against the strip it was
        # opened on.  A menu placed at a desktop width and then carried to a
        # phone would keep that offset and widen the document -- the exact
        # regression test_no_horizontal_scroll_at_required_widths guards
        # against, which never sees it because it opens no menu.
        self._apply_many_group_word_report()
        self.page.locator(
            ".response-group-breakdown .answer-segment").last.click(force=True)
        self.page.wait_for_selector(".group-menu")
        for width in (375, 390, 480, 800, 1200):
            with self.subTest(width=width):
                self.page.set_viewport_size({"width": width, "height": 800})
                self.page.wait_for_timeout(150)
                box = self._menu().bounding_box()
                self.assertGreaterEqual(box["x"], 0)
                self.assertLessEqual(box["x"] + box["width"], width)
                scroll, client = self.page.evaluate(
                    "() => [document.documentElement.scrollWidth,"
                    " document.documentElement.clientWidth]")
                self.assertLessEqual(scroll, client, f"document widened at {width}px")

    def _work_bar_against_strip(self):
        return self.page.evaluate("""() => {
          const breakdown = document.querySelector('.response-group-breakdown');
          const parts = [...breakdown.querySelectorAll('.answer-work-bar > span')];
          const segments = [...breakdown.querySelectorAll('.answer-segment')];
          return parts.map((part, index) => {
            const partBox = part.getBoundingClientRect(),
                  segmentBox = segments[index].getBoundingClientRect();
            return {state: part.className, left: partBox.left,
                    width: partBox.width, segmentLeft: segmentBox.left,
                    segmentWidth: segmentBox.width,
                    color: getComputedStyle(part).backgroundColor};
          });
        }""")

    def test_word_report_work_bar_marks_every_group_on_the_strips_scale(self):
        # The point of a bar over an outline: a two-pixel group still shows
        # its state, at every width the client supports.
        self._apply_many_group_word_report()
        for width in (375, 1200):
            with self.subTest(width=width):
                self.page.set_viewport_size({"width": width, "height": 800})
                parts = self._work_bar_against_strip()
                self.assertEqual(len(parts), 201)
                self.assertEqual(parts[0]["state"], "work-finished")
                for index, part in enumerate(parts[1:], start=1):
                    self.assertEqual(
                        part["state"], "work-" + self._WORK_STATES[index % 4])
                for part in parts:
                    self.assertAlmostEqual(part["left"], part["segmentLeft"],
                                           delta=0.5)
                    self.assertAlmostEqual(part["width"], part["segmentWidth"],
                                           delta=0.5)
                slivers = [part for part in parts[1:]
                           if part["state"] in ("work-working", "work-queued")]
                self.assertLess(max(part["width"] for part in slivers), 5)
                for part in slivers:
                    self.assertNotEqual(part["color"], "rgba(0, 0, 0, 0)")

    def test_word_report_work_bar_touches_the_strip(self):
        self._apply_word_breakdown([(40, "finished"), (30, "working"),
                                    (20, "queued"), (10, "unqueued")])
        gap = self.page.evaluate("""() => {
          const breakdown = document.querySelector('.response-group-breakdown');
          return breakdown.querySelector('.answer-strip').getBoundingClientRect().top
            - breakdown.querySelector('.answer-work-bar').getBoundingClientRect().bottom;
        }""")
        self.assertEqual(gap, 0)

    def test_word_report_work_bar_fills_only_work_in_hand(self):
        # A finished group drops out of the bar, so the bar empties as the
        # word's work completes; working and queued keep fills of their own.
        self._apply_word_breakdown([(40, "finished"), (30, "working"),
                                    (20, "queued"), (10, "unqueued")])
        colors = {part["state"]: part["color"]
                  for part in self._work_bar_against_strip()}
        self.assertEqual(colors["work-finished"], "rgba(0, 0, 0, 0)")
        self.assertEqual(colors["work-unqueued"], "rgba(0, 0, 0, 0)")
        self.assertNotEqual(colors["work-working"], "rgba(0, 0, 0, 0)")
        self.assertNotEqual(colors["work-queued"], "rgba(0, 0, 0, 0)")
        self.assertNotEqual(colors["work-working"], colors["work-queued"])

    def test_word_report_work_bar_states_hold_two_to_one_against_the_page(self):
        self._apply_word_breakdown([(40, "finished"), (30, "working"),
                                    (20, "queued"), (10, "unqueued")])

        def luminance(color):
            channels = [int(value) / 255
                        for value in re.findall(r"\d+", color)[:3]]
            linear = [value / 12.92 if value <= 0.04045
                      else ((value + 0.055) / 1.055) ** 2.4
                      for value in channels]
            return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

        def contrast(first, second):
            lighter, darker = sorted((luminance(first), luminance(second)),
                                     reverse=True)
            return (lighter + 0.05) / (darker + 0.05)

        try:
            for scheme in ("light", "dark"):
                with self.subTest(scheme=scheme):
                    self.page.emulate_media(color_scheme=scheme)
                    colors = {part["state"]: part["color"]
                              for part in self._work_bar_against_strip()}
                    page = self.page.evaluate(
                        "() => getComputedStyle(document.body).backgroundColor")
                    self.assertGreaterEqual(
                        contrast(colors["work-working"], page), 2)
                    self.assertGreaterEqual(
                        contrast(colors["work-queued"], page), 2)
        finally:
            self.page.emulate_media(color_scheme="light")

    def test_word_report_work_bar_stands_working_taller_than_queued(self):
        # Height tells a sliver's state where its fill is too thin to read,
        # so every working part, even a two-pixel one, rises above every
        # queued part while all of them stand on the strip.
        self._apply_many_group_word_report()
        parts = self.page.evaluate("""() => [...document.querySelectorAll(
            '.response-group-breakdown .answer-work-bar > span')].map(part => {
              const box = part.getBoundingClientRect();
              return {state: part.className, height: box.height,
                      bottom: box.bottom};
            })""")
        working = [part for part in parts if part["state"] == "work-working"]
        queued = [part for part in parts if part["state"] == "work-queued"]
        self.assertTrue(working and queued)
        self.assertGreater(min(part["height"] for part in working),
                           max(part["height"] for part in queued))
        bottoms = {round(part["bottom"], 1) for part in working + queued}
        self.assertEqual(len(bottoms), 1)

    def test_word_report_work_bar_keeps_each_part_over_its_group_once_finished(self):
        # A finished group leaves its slot empty rather than closing it up, so
        # the parts still unfinished stay over their own segments.
        self._apply_word_breakdown([(40, "queued"), (30, "finished"),
                                    (20, "working"), (10, "finished")])
        for part in self._work_bar_against_strip():
            self.assertAlmostEqual(part["left"], part["segmentLeft"], delta=0.5)
            self.assertAlmostEqual(part["width"], part["segmentWidth"], delta=0.5)

    def test_a_finished_word_draws_no_work_bar(self):
        self._apply_word_breakdown([(40, "finished"), (10, "finished")])
        self.assertEqual(self.page.locator(
            ".response-group-breakdown .answer-segment").count(), 2)
        self.assertEqual(self.page.locator(".answer-work-bar").count(), 0)

    def test_word_report_group_names_its_work_state(self):
        # A sliver's fill is too small to read reliably, so its title and its
        # menu say the same thing in words; a finished group was either solved
        # or proven lost.
        self._apply_word_breakdown([(40, "finished"), (30, "working"),
                                    (20, "queued"), (10, "unqueued")])
        segments = self.page.locator(".response-group-breakdown .answer-segment")
        for index, stated in enumerate(
                ["solved", "being worked on", "queued", "not queued"]):
            with self.subTest(stated=stated):
                self.assertTrue(segments.nth(index).get_attribute("title")
                                .endswith(" · " + stated))
                segments.nth(index).click()
                self.page.wait_for_selector(".group-menu")
                self.assertTrue(self._menu().locator(".group-menu-facts")
                                .inner_text().endswith(" · " + stated))
                self.page.keyboard.press("Escape")
        self._apply_word_breakdown([(40, "working"), (10, "finished", False)])
        lost = self.page.locator(".response-group-breakdown .answer-segment").nth(1)
        self.assertTrue(lost.get_attribute("title").endswith(" · lost"))

    def test_word_report_histogram_scales_against_the_branch_best(self):
        # Without a scale the fill spans the track and says nothing about how
        # good the split is; with one it is this word's groups against the most
        # any guess achieves on the same branch.
        self.page.route("**/api/view**", lambda route: route.abort())
        base = copy.deepcopy(load_fixtures(FIXTURE_DIRECTORY)["word.json"])

        def apply(scale):
            payload = copy.deepcopy(base)
            if scale is not None:
                payload["data"]["maximum_response_group_count"] = scale
            self.page.evaluate("""(payload) => {
              applyReport(payload, null,
                {...__reportClient.getState(), branch_target:'SALET'});
            }""", payload)
            self.page.wait_for_selector(".response-group-breakdown")
            return self.page.evaluate(
                """() => {
                  const track = document.querySelector(
                    '.response-group-breakdown .response-count-track');
                  return track.querySelector(
                    '.response-count-fill').getBoundingClientRect().width
                    / track.getBoundingClientRect().width;
                }""")

        # The fixture's word splits its branch four ways.
        self.assertAlmostEqual(apply(None), 1.0, delta=0.02)
        self.assertAlmostEqual(apply(4), 1.0, delta=0.02)
        self.assertAlmostEqual(apply(8), 0.5, delta=0.02)
        self.assertEqual(
            self.page.locator(
                ".response-group-breakdown .response-count-track"
            ).get_attribute("aria-label"),
            "4 response groups for QUEUE out of the 8 the best guess splits"
            " this branch into")

    def test_leaderboard_breakdown_group_opens_a_menu_then_the_branch(self):
        # The same interaction in both views: a group is never a direct jump in
        # one place and a menu in the other.
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector(".grid.leaderboard > .leaderboard-card")
        self._leaderboard_breakdown(0)
        self.page.locator(".leaderboard-card .answer-segment").first.click()
        self.page.wait_for_selector(".group-menu")
        self.assertEqual(
            self._menu().locator(".group-menu-title .word").get_attribute(
                "data-spine"),
            "SALET -----")
        self._menu().locator("button", has_text="Open branch report").click()
        self.page.wait_for_selector("text=branch report")
        self.assertEqual(
            self.page.locator("#branch-target-input").input_value(), "SALET -----")

    def test_leaderboard_breakdown_draws_no_work_bar(self):
        # Every ranked opener is finished, and the leaderboard sends no state.
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector(".grid.leaderboard > .leaderboard-card")
        self._leaderboard_breakdown(0)
        self.page.wait_for_selector(".leaderboard-card .answer-segment")
        self.assertEqual(
            self.page.locator(".leaderboard-card .answer-work-bar").count(), 0)

    def test_leaderboard_tab_drops_an_opener_only_sort(self):
        self.page.locator("[data-kind=openers]").click()
        # The caption itself, not the "Computing openers report" status, which
        # shows while the previous report's caption is still on screen.
        self.page.wait_for_selector('.report-meta h1:text-is("openers report")')
        self.assertEqual(self.page.locator("#sort").input_value(), "default")
        # The list of every opener names no target, so its caption names none.
        caption = " ".join(self.page.locator(".report-meta").first.inner_text().split())
        self.assertNotIn("root", caption)
        # The order is named beside the list it orders, not in the caption.
        self.assertNotIn("sorted by", caption)
        self.assertEqual(
            self.page.locator("#report .sort-note").inner_text(),
            "sorted by state (default)")
        self.page.evaluate(
            "__reportClient.setState({...__reportClient.getState(), sort: 'default'})")
        self.assertIn("sort=default", self.page.url)
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector("text=Opener leaderboard")
        self.assertEqual(self.page.evaluate("__reportClient.getState().sort"), "")
        self.assertNotIn("sort=default", self.page.url)

    def test_leaderboard_tab_ranks_openers_and_rounds_erd(self):
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector("text=Opener leaderboard")
        text = self.page.locator("#report").inner_text()
        self.assertIn("SALET", text)
        # Every exact ERD is a whole number of guesses over the answer
        # count, so every card states its fraction.
        self.assertIn("3.560 356/100", text)
        self.assertIn("3.710 371/100", text)
        # The word and its ERD are joined by a space: a slash beside the
        # fraction would read as a second division.
        entries = self.page.locator(".leaderboard-card .word-erd-pair").all_inner_texts()
        self.assertIn("SALET 3.560", entries)
        self.assertNotIn("/3.", text)
        self.assertIn("Worst-case solve: 6 guesses", text)
        self.assertNotIn("max remaining depth", text)
        self.assertNotIn("expected guesses remaining", text)
        self.assertIn("CRANE", text)
        self.assertTrue(self.answer_notch(
            self.page.locator(".card", has_text="CRANE").first.locator(".word")))
        cards = self.page.locator(".grid.leaderboard > .leaderboard-card")
        self.assertEqual(cards.count(), 2)
        first_box = cards.nth(0).bounding_box()
        second_box = cards.nth(1).bounding_box()
        self.assertGreaterEqual(second_box["y"], first_box["y"] + first_box["height"])
        rank = cards.nth(0).locator(".leaderboard-rank")
        self.assertEqual(rank.inner_text(), "#1")
        self.assertNotIn("chip", rank.get_attribute("class").split())
        # Nobody opens a card: its groups arrive because it is on screen.
        card = self._leaderboard_breakdown(0)
        self.assertIn("5 answer groups (more groups = better)", card.inner_text())
        self.assertEqual(card.locator("summary").count(), 0)
        answer_strip = card.locator(".answer-strip")
        segments = answer_strip.locator(".answer-segment")
        self.assertEqual(segments.count(), 5)
        first_box = segments.nth(0).bounding_box()
        second_box = segments.nth(1).bounding_box()
        last_box = segments.nth(4).bounding_box()
        self.assertAlmostEqual(first_box["width"] / second_box["width"],
                               31 / 24, delta=0.02)
        self.assertAlmostEqual(last_box["width"] / first_box["width"],
                               10 / 31, delta=0.02)
        self.assertIn("31", segments.nth(0).inner_text())

    def test_opener_tab_notches_summary_and_ownership_cards(self):
        # SALET is queued but is not itself a possible answer; RAISE and
        # CRANE both are.  The Openers tab must notch each card by its own
        # opener_is_answer, not uniformly.
        self.page.locator("[data-kind=openers]").click()
        self.page.wait_for_selector("text=openers report")
        self.assertFalse(self.answer_notch(
            self.page.locator(".card.source-word", has_text="SALET")
                .first.locator(".word").first))
        self.assertTrue(self.answer_notch(
            self.page.locator(".card.source-word", has_text="RAISE")
                .first.locator(".word").first))
        self.assertTrue(self.answer_notch(
            self.page.locator(".card.source-word", has_text="CRANE")
                .first.locator(".word").first))
        # Naming SALET opens its branch ownership; those cards draw the
        # opener word twice (the root-step spine tile and the "opener" fact),
        # and both must notch by the branch's own opener.
        self.page.locator(".card.source-word", has_text="SALET").first.locator(
            "button", has_text="Branches").click()
        self.page.wait_for_selector("text=Branch ownership")
        ownership_cards = self.page.locator(
            '.grid[data-grid-key="source-memberships"] > .card')
        self.assertEqual(ownership_cards.count(), 4)
        salet_owned = ownership_cards.filter(has_text="SALET")
        raise_owned = ownership_cards.filter(has_text="RAISE")
        self.assertEqual(salet_owned.count(), 2)
        self.assertEqual(raise_owned.count(), 2)
        for index in range(salet_owned.count()):
            words = salet_owned.nth(index).locator(".word")
            for word_index in range(words.count()):
                self.assertFalse(self.answer_notch(words.nth(word_index)))
        for index in range(raise_owned.count()):
            words = raise_owned.nth(index).locator(".word")
            for word_index in range(words.count()):
                self.assertTrue(self.answer_notch(words.nth(word_index)))

    def _open_long_leaderboard(self, row_count, per_numerator=1, query="",
                               unavailable_word="", numerators=None):
        """Load the leaderboard with a ranking long enough to need a histogram.

        Every ranking request is answered with `row_count` openers over the
        fixture's denominator of 100, and the page counts its ranking and
        breakdown requests in `__rankingFetches` and `__detailFetches`.
        `unavailable_word`'s breakdown answers that it has no complete tree,
        which draws far shorter than a placeholder.  `numerators`, sorted,
        replaces the evenly spread ERDs when a test needs an uneven field.
        Installed before the page loads, because the first cards fetch their
        breakdowns as soon as they draw.
        """
        self.page.add_init_script("""(() => {
          """ + LEADERBOARD_COLUMNS_JS + """
          const realFetch = window.fetch.bind(window);
          window.__rankingFetches = 0;
          window.__detailFetches = 0;
          window.fetch = (url, options) => {
            if (!String(url).includes('/leaderboard')) return realFetch(url, options);
            if (String(url).includes('branch_target=')) {
              window.__detailFetches += 1;
              if (!String(url).includes('branch_target=%s')) return realFetch(url, options);
              return realFetch(url, options).then(response => response.json()).then(body => {
                body.data.detail = {word: 'x', available: false, response_groups: []};
                return new Response(JSON.stringify(body), {
                  status: 200, headers: {'Content-Type': 'application/json'},
                });
              });
            }
            window.__rankingFetches += 1;
            return realFetch(url, options).then(response => response.json()).then(report => {
              report.data.columns = leaderboardColumns(%d, 100, %d);
              const numerators = %s;
              if (numerators) report.data.columns.erd_numerator = numerators;
              report.data.total_rows = %d;
              return new Response(JSON.stringify(report), {
                status: 200, headers: {'Content-Type': 'application/json'},
              });
            });
          };
        })();""" % (unavailable_word.upper() or "-", row_count, per_numerator,
                    json.dumps(numerators), row_count))
        self.page.goto(self.base_url + "?kind=leaderboard" + query)
        self.page.wait_for_selector(".leaderboard-caption")

    def _settle_breakdowns(self):
        self.page.wait_for_function(BREAKDOWNS_SETTLED_JS)
        self.page.evaluate(
            "async () => { for (let frame = 0; frame < 3; frame++)"
            " await new Promise(requestAnimationFrame); }")

    def _caption(self):
        return self.page.locator(".leaderboard-caption").inner_text()

    def _zoom_trail(self):
        """The ranges the zoom trail climbs through, outermost first, and
        which of its steps is the range shown.  A step that is not shown is a
        button, since its whole purpose is to be returned to."""
        return self.page.evaluate("""() => [...document.querySelectorAll(
            '.erd-zoom-trail [data-erd-numerator-range]')].map(step => ({
              range: step.dataset.erdNumeratorRange,
              current: step.getAttribute('aria-current') === 'true',
              button: step.tagName === 'BUTTON'}))""")

    def _assert_zoom_trail(self, *ranges):
        """The trail climbs through `ranges` to the last, which is shown."""
        self.assertEqual(self._zoom_trail(), [
            {"range": range, "current": index == len(ranges) - 1,
             "button": index != len(ranges) - 1}
            for index, range in enumerate(ranges)])

    def test_a_long_leaderboard_opens_on_its_distribution(self):
        """Overview first: the field's shape, then its first page.

        300 openers on consecutive numerators 350..649 bin five to a bar, the
        narrowest width within the 60-bar budget, and the cards below are the
        first page of 25.
        """
        self._open_long_leaderboard(300)
        bars = self.page.locator(".erd-histogram-bar")
        self.assertEqual(bars.count(), 60)
        self.assertEqual(bars.first.get_attribute("data-erd-numerator-range"),
                         "350-354")
        self.assertEqual(bars.last.get_attribute("data-erd-numerator-range"),
                         "645-649")
        self.assertIn("1–25 of 300 complete", self._caption())
        cards = self.page.locator(".grid.leaderboard > .leaderboard-card")
        self.assertEqual(cards.count(), 25)
        self.assertEqual(cards.first.locator(".leaderboard-rank").inner_text(), "#1")
        axis = self.page.locator(".erd-histogram-axis").inner_text()
        self.assertIn("3.5000", axis)
        self.assertIn("6.4900", axis)
        self.assertIn("tallest bar 5 openers", axis)
        # Green at the best end of the field, red at the worst.
        first, last = self.page.evaluate("""() => {
          const fills = [...document.querySelectorAll('.erd-histogram-fill')];
          const rgb = node => getComputedStyle(node).backgroundColor.match(/\\d+/g).map(Number);
          return [rgb(fills[0]), rgb(fills[fills.length - 1])];
        }""")
        self.assertGreater(first[1], first[0])
        self.assertGreater(last[0], last[1])
        for width in (375, 390, 480, 800, 1200):
            with self.subTest(width=width):
                self.page.set_viewport_size({"width": width, "height": 800})
                measured = self.page.evaluate(
                    "() => ({scroll: document.documentElement.scrollWidth,"
                    " client: document.documentElement.clientWidth})")
                self.assertLessEqual(measured["scroll"], measured["client"])

    def test_a_looked_up_opener_is_marked_on_its_histogram_bar(self):
        """The rank also reads as a place in the field.

        The fixture's lookup answers SALET at 356/100.  Twenty openers sit
        one to a numerator on 350..369 and 280 more ten to a numerator on
        500..527, so bars are five numerators wide and SALET's, 355..359,
        holds five against the tallest's fifty: a short bar, so an arrow
        standing on its fill is far below one at the top of the chart.  The histogram sits above the
        lookup, so the bar it marks is in view above the answer.  The poll is
        parked: it redraws the lookup, which would re-mark whatever histogram
        is on screen and hide a histogram that failed to mark itself.
        """
        numerators = ([350 + index for index in range(20)]
                      + [500 + index // 10 for index in range(280)])
        self._open_long_leaderboard(300, numerators=numerators,
                                    query="&poll=600000")
        box = self.page.locator(".opener-lookup-form input")
        box.fill("salet")
        box.press("Enter")
        marked = self.page.locator(".erd-histogram-bar.looked-up")
        marked.wait_for()
        self.assertEqual(self.page.locator(".erd-histogram-bar.looked-up").count(), 1)
        self.assertEqual(marked.get_attribute("data-erd-numerator-range"), "355-359")
        self.assertEqual(marked.locator(".erd-histogram-marker-word").inner_text(), "SALET #1")
        # The arrow points at the bar: centred over it, standing on its fill.
        # The word sits above the chart, where no bar can be drawn over it.
        placed = marked.evaluate("""bar => {
          const arrow = bar.querySelector('.erd-histogram-marker-arrow').getBoundingClientRect();
          const word = bar.querySelector('.erd-histogram-marker-word').getBoundingClientRect();
          const fill = bar.querySelector('.erd-histogram-fill').getBoundingClientRect();
          const column = bar.getBoundingClientRect();
          return {centre: arrow.left + arrow.width / 2, left: column.left,
                  right: column.right, arrowBottom: arrow.bottom, fillTop: fill.top,
                  wordBottom: word.bottom, chartTop: column.top};
        }""")
        self.assertLessEqual(placed["wordBottom"], placed["chartTop"])
        self.assertGreaterEqual(placed["centre"], placed["left"])
        self.assertLessEqual(placed["centre"], placed["right"])
        self.assertLessEqual(placed["arrowBottom"], placed["fillTop"])
        self.assertGreater(placed["arrowBottom"], placed["fillTop"] - 6)
        self.assertLess(
            self.page.locator(".erd-histogram").bounding_box()["y"],
            self.page.locator(".opener-lookup").bounding_box()["y"])
        # Zooming into the bar keeps the mark; zooming away from it has no
        # bar to mark.
        marked.click()
        self.page.wait_for_function(
            "() => document.querySelector('.erd-histogram-bar.looked-up')"
            "?.dataset.erdNumeratorRange === '356-356'")
        self.page.locator(".erd-zoom-trail button", has_text="All openers").click()
        self.page.locator("button.erd-histogram-bar").last.click()
        self.assertIn("erd_numerator_range=525-527", self.page.url)
        self.assertEqual(self.page.locator(".erd-histogram-bar.looked-up").count(), 0)
        # Clearing the lookup clears the mark.
        self.page.locator(".erd-zoom-trail button", has_text="All openers").click()
        self.page.locator(".erd-histogram-bar.looked-up").wait_for()
        self.page.locator(".opener-lookup-form button", has_text="Clear").click()
        self.assertEqual(self.page.locator(".erd-histogram-bar.looked-up").count(), 0)

    def test_a_zoomed_range_short_enough_to_list_keeps_its_histogram(self):
        """Choosing a bar never takes the histogram away.

        A range of five openers lists all of them, and still draws its own
        bars so a neighbouring one can be chosen without zooming back out.
        """
        self._open_long_leaderboard(300)
        self.page.locator("button.erd-histogram-bar").first.click()
        self.assertEqual(self._caption(), "Ranked by ERD · 5 openers with ERD 3.5000–3.5400")
        self.assertEqual(self.page.locator(".erd-histogram-bar").count(), 5)
        self.assertEqual(
            self.page.locator(".grid.leaderboard > .leaderboard-card").count(), 5)

    def test_a_row_limit_never_reaches_the_leaderboard(self):
        """The histogram is the whole field, so the ranking is never cut.

        A limit in the URL -- or one carried from another report's filters --
        would have the server send only the leading rows, and the histogram
        would present that slice as every complete opener.
        """
        self._open_long_leaderboard(300, query="&limit=25")
        state = self.page.evaluate("() => window.__reportClient.getState()")
        self.assertIsNone(state["limit"])
        self.assertNotIn("limit", self.page.evaluate(
            "() => window.buildAPIURL(window.__reportClient.getState())"))
        self.assertIn("1–25 of 300 complete", self._caption())

    def test_a_breakdown_that_failed_to_load_is_retried_on_a_tap(self):
        """A failure is not the card's last word, and not a retry loop.

        The first request for every breakdown fails, as it would while the
        report server restarts.  The card says so and waits: a card on
        screen retrying by itself would ask again as fast as it was refused.
        Tapping the message asks once more.
        """
        self.page.add_init_script("""(() => {
          const realFetch = window.fetch.bind(window);
          const refused = new Set();
          window.__refusals = 0;
          window.fetch = (url, options) => {
            const text = String(url);
            if (!text.includes('branch_target=') || refused.has(text))
              return realFetch(url, options);
            refused.add(text);
            window.__refusals += 1;
            return Promise.resolve(new Response('{}', {status: 503}));
          };
        })();""")
        self._open_long_leaderboard(300, query="&poll=600000")
        card = self.page.locator(".grid.leaderboard > .leaderboard-card").first
        retry = card.locator(".leaderboard-breakdown-retry")
        retry.wait_for()
        self.assertIn("tap to retry", retry.inner_text())
        refusals = self.page.evaluate("() => window.__refusals")
        self.page.wait_for_timeout(300)
        self.assertEqual(self.page.evaluate("() => window.__refusals"), refusals)
        self.assertEqual(card.locator(".answer-segment").count(), 0)
        retry.click()
        card.locator(".answer-segment").first.wait_for()

    def test_a_lookup_draws_its_card_from_its_own_answer(self):
        """The lookup's answer already holds the opener's response groups.

        Asking the same endpoint again for the card would partition the
        answers twice, and could fail after the lookup succeeded.
        """
        self.page.add_init_script("""(() => {
          const realFetch = window.fetch.bind(window);
          window.__cardFetches = 0;
          window.fetch = (url, options) => {
            if (String(url).includes('branch_target=SALET')
                && new Error().stack.includes('fetchOpenerBreakdown'))
              window.__cardFetches += 1;
            return realFetch(url, options);
          };
        })();""")
        self._open_long_leaderboard(300, query="&poll=600000")
        box = self.page.locator(".opener-lookup-form input")
        box.fill("salet")
        box.press("Enter")
        card = self.page.locator(".opener-lookup-answer .leaderboard-card.looked-up")
        card.locator(".answer-segment").first.wait_for()
        self.assertEqual(self.page.evaluate("() => window.__cardFetches"), 0)

    def test_an_opened_neighbour_folds_from_the_keyboard(self):
        """What a key opened, a key can close."""
        self._look_up_opener("salet")
        answer = self.page.locator(".opener-lookup-answer")
        row = answer.locator(".leaderboard-neighbour[data-identity=crane]")
        self.assertEqual(row.get_attribute("aria-expanded"), "false")
        row.focus()
        self.page.keyboard.press("Enter")
        title = answer.locator(".leaderboard-card[data-identity=crane] .card-title")
        title.wait_for()
        self.assertEqual(title.get_attribute("role"), "button")
        self.assertEqual(title.get_attribute("aria-expanded"), "true")
        title.focus()
        self.page.keyboard.press(" ")
        answer.locator(".leaderboard-neighbour[data-identity=crane]").wait_for()

    def test_a_card_title_opens_the_word_report(self):
        """Tapping a ranked word goes to its report, from the tiles or by key.

        The title is the link: a tap on the breakdown beneath it stays on the
        leaderboard.
        """
        self._open_long_leaderboard(300, query="&poll=600000")
        card = self.page.locator(".grid.leaderboard > .leaderboard-card").nth(2)
        word = card.get_attribute("data-identity").upper()
        card.locator(".answer-segment").first.wait_for()
        card.locator(".leaderboard-breakdown").click()
        self.assertIn("kind=leaderboard", self.page.url)
        card.locator(".card-title .letter").first.click()
        self.page.wait_for_function(
            "() => !location.search.includes('kind=leaderboard')")
        self.assertIn("branch_target=" + word, self.page.url)
        self.page.go_back()
        self.page.wait_for_selector(".leaderboard-caption")
        title = self.page.locator(
            ".grid.leaderboard > .leaderboard-card .card-title").first
        title.focus()
        self.page.keyboard.press("Enter")
        self.page.wait_for_function(
            "() => !location.search.includes('kind=leaderboard')")
        self.assertIn("branch_target=AAAAA", self.page.url)

    def test_the_looked_up_opener_title_opens_its_word_report(self):
        self._look_up_opener("salet")
        self.page.locator(".opener-lookup-answer .leaderboard-card.looked-up .card-title").click()
        self.page.wait_for_function(
            "() => !location.search.includes('kind=leaderboard')")
        self.assertIn("branch_target=SALET", self.page.url)

    def test_the_ranking_is_paged_to_its_last_opener(self):
        """Every page of the ranking is reachable, the worst included.

        Last is one tap from the field, a typed page goes straight there,
        Back retraces pages, and a page past the end shows the last.
        """
        self._open_long_leaderboard(300, query="&poll=600000")
        cards = self.page.locator(".grid.leaderboard > .leaderboard-card")
        ranks = lambda: (cards.first.locator(".leaderboard-rank").inner_text(),
                         cards.last.locator(".leaderboard-rank").inner_text())
        self.assertEqual(self.page.locator(".leaderboard-pager").count(), 2)
        self.page.locator(".leaderboard-pager").first.get_by_role(
            "button", name="Last page").click()
        self.assertIn("276–300 of 300 complete", self._caption())
        self.assertEqual(ranks(), ("#276", "#300"))
        self.assertIn("leaderboard_page=12", self.page.url)
        self.assertTrue(self.page.locator(".leaderboard-pager").first.get_by_role(
            "button", name="Next page").is_disabled())

        box = self.page.locator(".leaderboard-pager").last.locator("input")
        box.fill("2")
        box.press("Enter")
        self.assertIn("26–50 of 300 complete", self._caption())
        self.assertEqual(ranks(), ("#26", "#50"))
        self.assertEqual(
            self.page.locator(".leaderboard-pager").first.locator("input").input_value(), "2")

        self.page.go_back()
        self.page.wait_for_function(
            "() => document.querySelector('.leaderboard-caption')"
            ".textContent.includes('276–300 of 300')")
        self.page.go_back()
        self.page.wait_for_function(
            "() => document.querySelector('.leaderboard-caption')"
            ".textContent.includes('1–25 of 300')")
        self.assertNotIn("leaderboard_page", self.page.url)

        self.page.goto(self.base_url + "?kind=leaderboard&poll=600000&leaderboard_page=99")
        self.page.wait_for_selector(".leaderboard-caption")
        self.assertIn("276–300 of 300 complete", self._caption())

    def _open_dense_leaderboard(self, query):
        """6,000 openers, 60 to each numerator from 350 to 449.

        Rank r sits on 350 + (r - 1) // 60, and each of the field's 50 bars
        holds two numerators: 120 openers, five pages of them.
        """
        self._open_long_leaderboard(
            6000, per_numerator=60, query="&poll=600000" + query)
        return self.page.locator(".grid.leaderboard > .leaderboard-card")

    def _ranks(self, cards):
        return cards.locator(".leaderboard-rank").all_inner_texts()

    def test_a_bar_opens_on_the_page_holding_the_first_opener_shown(self):
        """Page 7 opens on #151, the 31st of the bar 352..353: its page 2."""
        cards = self._open_dense_leaderboard("&leaderboard_page=7")
        self.assertIn("151–175 of 6,000 complete", self._caption())
        self.page.locator(".erd-histogram-bar[data-erd-numerator-range='352-353']").click()
        self.assertIn("26–50 of 120 with ERD 3.5200–3.5300", self._caption())
        self.assertIn("#151", self._ranks(cards))
        self.assertIn("leaderboard_page=2", self.page.url)

    def test_the_whole_field_opens_on_the_page_holding_the_first_opener_shown(self):
        """Page 3 of 352..353 opens on #171, which is on the field's page 7."""
        cards = self._open_dense_leaderboard(
            "&erd_numerator_range=352-353&leaderboard_page=3")
        self.assertEqual(self._ranks(cards)[0], "#171")
        self.page.locator(".erd-zoom-trail button", has_text="All openers").click()
        self.assertIn("151–175 of 6,000 complete", self._caption())
        self.assertIn("#171", self._ranks(cards))
        self.assertIn("leaderboard_page=7", self.page.url)

    def test_a_range_left_below_the_opener_shown_opens_on_its_last_page(self):
        """#151 is worse than all of 350..351, so the nearest end is the last."""
        self._open_dense_leaderboard("&leaderboard_page=7")
        self.page.locator(".erd-histogram-bar[data-erd-numerator-range='350-351']").click()
        self.assertIn("101–120 of 120 with ERD 3.5000–3.5100", self._caption())
        self.assertIn("leaderboard_page=5", self.page.url)

    def test_a_range_left_above_the_opener_shown_opens_on_its_first_page(self):
        """#151 is better than all of 354..355, so the nearest end is the first."""
        self._open_dense_leaderboard("&leaderboard_page=7")
        self.page.locator(".erd-histogram-bar[data-erd-numerator-range='354-355']").click()
        self.assertIn("1–25 of 120 with ERD 3.5400–3.5500", self._caption())
        self.assertNotIn("leaderboard_page", self.page.url)

    def test_the_first_page_stays_at_the_top_of_a_new_range(self):
        """Page 1 is the top of whatever range is shown, not an anchored place.

        The whole field still holds #121, the first opener of 352..353, on its
        page 5, but the field opens at its own top.
        """
        self._open_dense_leaderboard("&erd_numerator_range=352-353")
        self.page.locator(".erd-zoom-trail button", has_text="All openers").click()
        self.assertIn("1–25 of 6,000 complete", self._caption())
        self.assertNotIn("leaderboard_page", self.page.url)

    def test_a_range_short_enough_to_list_whole_is_one_page(self):
        """One ERD lists whole, so a page carries nowhere, and there is no
        pager to page with -- though the range can still be widened."""
        cards = self._open_dense_leaderboard(
            "&erd_numerator_range=352-353&leaderboard_page=3")
        self.page.locator(".erd-histogram-bar[data-erd-numerator-range='352-352']").click()
        self.assertEqual(self._caption(), "Ranked by ERD · 60 openers with ERD 3.5200")
        self.assertEqual(cards.count(), 60)
        self.assertNotIn("leaderboard_page", self.page.url)
        self.assertEqual(self.page.locator(".leaderboard-pager").count(), 0)
        self.assertEqual(self.page.locator(".erd-zoom-trail .leaderboard-widen").count(), 2)

    def _widen(self, end):
        self.page.locator(".erd-zoom-trail").get_by_role(
            "button", name="Include 10 %s openers" % end).click()

    def test_a_short_range_widens_by_ten_openers_at_either_end(self):
        """Five openers on 425..429, #76 to #80, grow ten at a time.

        Ten worse reaches #90 on 439, then ten better reaches #66 on 415.
        Each step redraws the histogram over the new range, and Back undoes it.
        """
        self._open_long_leaderboard(
            300, query="&poll=600000&erd_numerator_range=425-429")
        self._widen("worse")
        self.assertEqual(self._caption(), "Ranked by ERD · 15 openers with ERD 4.2500–4.3900")
        self.assertIn("erd_numerator_range=425-439", self.page.url)
        bars = self.page.locator(".erd-histogram-bar")
        self.assertTrue(bars.first.get_attribute("data-erd-numerator-range").startswith("425-"))
        self.assertTrue(bars.last.get_attribute("data-erd-numerator-range").endswith("-439"))
        self._widen("better")
        self.assertEqual(self._caption(), "Ranked by ERD · 25 openers with ERD 4.1500–4.3900")
        self.assertEqual(self.page.locator(
            ".grid.leaderboard > .leaderboard-card .leaderboard-rank").first.inner_text(), "#66")
        self.page.go_back()
        self.page.wait_for_function(
            "() => location.search.includes('erd_numerator_range=425-439')")
        self.assertEqual(self._caption(), "Ranked by ERD · 15 openers with ERD 4.2500–4.3900")

    def test_widening_sits_with_the_range_and_never_with_the_pager(self):
        """Widening changes the range and paging moves through it, so the two
        are never in one row.  The widening buttons stand in the zoom trail
        beside the range they change, at every width without overflow; the
        pagers hold paging alone; and the whole field, which has no range to
        widen, shows no widening at all."""
        cards = self._open_dense_leaderboard("&erd_numerator_range=352-353")
        self.assertEqual(cards.count(), 25)
        self.assertEqual(self.page.locator(".leaderboard-pager").count(), 2)
        self.assertEqual(self.page.locator(".leaderboard-pager .leaderboard-widen").count(), 0)
        trail = self.page.locator(".erd-zoom-trail")
        for end in ("better", "worse"):
            self.assertTrue(trail.get_by_role(
                "button", name="Include 10 %s openers" % end).is_enabled())
        for width in (375, 390, 800, 1200):
            with self.subTest(width=width):
                self.page.set_viewport_size({"width": width, "height": 800})
                scroll, client = self.page.evaluate(
                    "() => [document.documentElement.scrollWidth,"
                    " document.documentElement.clientWidth]")
                self.assertLessEqual(scroll, client)
        self.page.locator(".erd-zoom-trail button", has_text="All openers").click()
        self.page.wait_for_function("() => !location.search.includes('erd_numerator_range')")
        self.assertEqual(self.page.locator(".leaderboard-pager").count(), 2)
        self.assertEqual(self.page.locator(".leaderboard-widen").count(), 0)

    def test_widening_takes_every_opener_tied_at_the_new_end(self):
        """Ten better than #121 is #111 on 351, and all 60 on 351 come in."""
        self._open_dense_leaderboard("&erd_numerator_range=352-353")
        self._widen("better")
        self.assertIn("erd_numerator_range=351-353", self.page.url)
        self.assertIn("1–25 of 180 with ERD 3.5100–3.5300", self._caption())

    def test_an_end_of_the_field_cannot_widen(self):
        cards = self._open_dense_leaderboard("")
        self.page.locator(".erd-histogram-bar[data-erd-numerator-range='350-351']").click()
        trail = self.page.locator(".erd-zoom-trail")
        self.assertTrue(trail.get_by_role("button", name="Include 10 better openers").is_disabled())
        self.assertFalse(trail.get_by_role("button", name="Include 10 worse openers").is_disabled())

    def test_widening_to_the_whole_field_zooms_out(self):
        """350..644 is all but the last five; ten worse is the whole field."""
        self._open_long_leaderboard(
            300, query="&poll=600000&erd_numerator_range=350-644")
        self._widen("worse")
        self.assertNotIn("erd_numerator_range", self.page.url)
        self.assertIn("1–25 of 300 complete", self._caption())
        self.assertEqual(self.page.locator(".erd-zoom-trail").count(), 0)

    def test_widening_keeps_the_page_holding_the_first_opener_shown(self):
        """#171 opens page 3 of 352..353; with 351 added it is on page 5."""
        cards = self._open_dense_leaderboard(
            "&erd_numerator_range=352-353&leaderboard_page=3")
        self._widen("better")
        self.assertIn("101–125 of 180", self._caption())
        self.assertIn("#171", self._ranks(cards))

    @staticmethod
    def _fixture_word(rank):
        """The word `leaderboardColumns` puts at `rank`: its index in base 26."""
        index = rank - 1
        return "".join(chr(97 + index // 26 ** (4 - place) % 26) for place in range(5))

    def _stub_lookup_standing(self):
        """Answer every lookup from `window.__standing`, set per lookup.

        The fixture's ranking is synthetic, so the server's own standing names
        words it does not hold; the stub places the looked-up word where the
        synthetic ranking has it.
        """
        self.page.evaluate("""() => {
          const fixtureFetch = window.fetch;
          window.fetch = (url, options) => {
            if (!String(url).includes('branch_target=')) return fixtureFetch(url, options);
            return fixtureFetch(url, options).then(response => response.json()).then(body => {
              const {word, rank, numerator} = window.__standing;
              body.data.standing = {
                word, available: true, state: 'complete', word_is_answer: false,
                erd_numerator: numerator, erd_denominator: 100, max_remaining_depth: 6,
                rank, ranked_total: window.__rankedTotal, percentile: 50, position: 0,
                neighbourhood: {word_width: 5, words: word, erd_denominator: 100,
                  erd_numerator: [numerator], max_remaining_depth: [6],
                  first_rank: rank, word_is_answer_bitmap: 'AA=='},
              };
              return new Response(JSON.stringify(body), {
                status: 200, headers: {'Content-Type': 'application/json'},
              });
            });
          };
        }""")

    def _look_up_ranked(self, rank, numerator, ranked_total):
        word = self._fixture_word(rank)
        self.page.evaluate(
            "([word, rank, numerator, total]) => {"
            " window.__standing = {word, rank, numerator};"
            " window.__rankedTotal = total; }",
            [word, rank, numerator, ranked_total])
        box = self.page.locator(".opener-lookup-form input")
        box.fill(word)
        box.press("Enter")
        self.page.locator(
            ".opener-lookup-answer .leaderboard-card.looked-up[data-identity=%s]" % word
        ).wait_for()
        return word

    def _ranking_marked(self):
        return self.page.locator(
            ".leaderboard-ranking > .leaderboard-card.looked-up")

    def _ranking_ranks(self):
        """The first and last rank of the ranking's page on screen."""
        ranks = self.page.locator(".leaderboard-ranking > .leaderboard-card .leaderboard-rank")
        return ranks.first.inner_text(), ranks.last.inner_text()

    def _wait_for_page(self, page):
        if page == 1:
            self.page.wait_for_function(
                "() => !location.search.includes('leaderboard_page')")
        else:
            self.page.wait_for_function(
                "page => new URLSearchParams(location.search).get('leaderboard_page') === page",
                arg=str(page))

    def test_a_lookup_pages_the_ranking_to_the_looked_up_opener(self):
        """#60 is on page 3 of 300, so a lookup of it pages the ranking there
        and marks it in place, and Prev moves on to the openers better than
        it.  The answer stays, and Back returns to the page the lookup left."""
        self._open_long_leaderboard(300, query="&poll=600000")
        self._stub_lookup_standing()
        word = self._look_up_ranked(60, 409, 300)
        self._wait_for_page(3)
        self.assertEqual(self._ranking_ranks(), ("#51", "#75"))
        self.assertEqual(self._ranking_marked().count(), 1)
        self.assertEqual(self._ranking_marked().get_attribute("data-identity"), word)
        self.assertEqual(self._ranking_marked().locator(".leaderboard-rank").inner_text(), "#60")
        self.assertEqual(self.page.locator(
            ".opener-lookup-answer .leaderboard-card.looked-up").get_attribute("data-identity"), word)
        self.page.locator(".leaderboard-pager").first.get_by_role(
            "button", name="Previous page").click()
        self._wait_for_page(2)
        self.assertEqual(self._ranking_ranks(), ("#26", "#50"))
        self.assertEqual(self._ranking_marked().count(), 0)
        self.page.go_back()
        self._wait_for_page(3)
        self.assertEqual(self._ranking_ranks(), ("#51", "#75"))
        self.page.go_back()
        self._wait_for_page(1)
        self.assertEqual(self._ranking_ranks(), ("#1", "#25"))

    def test_a_lookup_pages_within_the_range_shown(self):
        """In 352..353 -- #121 to #240 -- #200 is the 80th opener, on page 4.
        #60 sits on 350, outside the range, so its lookup leaves the ranking
        on the page it was on rather than leaving the range."""
        self._open_dense_leaderboard("&erd_numerator_range=352-353")
        self._stub_lookup_standing()
        self._look_up_ranked(60, 350, 6000)
        self.assertNotIn("leaderboard_page", self.page.url)
        self.assertIn("erd_numerator_range=352-353", self.page.url)
        self.assertEqual(self._ranking_ranks(), ("#121", "#145"))
        self.assertEqual(self._ranking_marked().count(), 0)
        word = self._look_up_ranked(200, 353, 6000)
        self._wait_for_page(4)
        self.assertIn("erd_numerator_range=352-353", self.page.url)
        self.assertEqual(self._ranking_ranks(), ("#196", "#220"))
        self.assertEqual(self._ranking_marked().get_attribute("data-identity"), word)

    def test_a_repeated_lookup_leaves_the_page_the_reader_chose(self):
        """A new ranking makes the lookup ask again, and that answer must not
        drag the reader back to the looked-up word's page after paging away."""
        self._open_long_leaderboard(300, query="&poll=600000")
        self._stub_lookup_standing()
        self._look_up_ranked(60, 409, 300)
        self._wait_for_page(3)
        self.page.locator(".leaderboard-pager").first.get_by_role(
            "button", name="First page").click()
        self._wait_for_page(1)
        self.page.evaluate("""() => {
          const stubbedFetch = window.fetch;
          let generation = 0;
          window.__repeatedLookups = 0;
          window.fetch = (url, options) => {
            if (String(url).includes('branch_target=')) {
              return stubbedFetch(url, options).then(response => {
                window.__repeatedLookups += 1;
                return response;
              });
            }
            return stubbedFetch(url, options).then(async response => {
              if (!String(url).includes('/leaderboard')) return response;
              generation += 1;
              return new Response(await response.text(), {
                status: 200,
                headers: {'Content-Type': 'application/json',
                          'ETag': '"ranking-' + generation + '"'},
              });
            });
          };
        }""")
        for _ in range(2):
            self.page.evaluate(
                "async () => { await window.__reportClient.fetchReport(); }")
        self.page.wait_for_function("() => window.__repeatedLookups >= 1")
        self.page.locator(".opener-lookup-answer .leaderboard-card.looked-up").wait_for()
        self.assertNotIn("leaderboard_page", self.page.url)
        self.assertEqual(self._ranking_ranks(), ("#1", "#25"))

    def test_cards_fetch_their_breakdowns_as_they_come_on_screen(self):
        """A card costs a request only once the reader nears it.

        Jumping from the top of a page of cards to the last passes the middle
        ones without bringing them near the screen, so they are still unasked
        until the reader goes back to them.
        """
        self.page.set_viewport_size({"width": 1200, "height": 800})
        self._open_long_leaderboard(300)
        cards = self.page.locator(".grid.leaderboard > .leaderboard-card")
        cards.first.locator(".answer-segment").first.wait_for()
        on_arrival = self.page.evaluate("() => window.__detailFetches")
        self.assertLess(on_arrival, 10)
        cards.last.scroll_into_view_if_needed()
        cards.last.locator(".answer-segment").first.wait_for()
        middle = cards.nth(on_arrival + 2)
        self.assertEqual(middle.locator(".answer-segment").count(), 0)
        self.assertLess(self.page.evaluate("() => window.__detailFetches"), 20)
        middle.scroll_into_view_if_needed()
        middle.locator(".answer-segment").first.wait_for()

    def test_a_breakdown_landing_above_the_reader_moves_nothing_they_see(self):
        """A card above the viewport changing height keeps the page still.

        Jumping to the bottom leaves the middle cards unfetched; scrolling
        back up brings one into the margin above the viewport, where it
        fetches and draws.  Its breakdown is far shorter than its placeholder,
        so without the page scrolling with it everything on screen would jump
        up by the difference.
        """
        self.page.set_viewport_size({"width": 1200, "height": 800})
        self._open_long_leaderboard(300, unavailable_word="aaaam")
        cards = self.page.locator(".grid.leaderboard > .leaderboard-card")
        cards.first.locator(".answer-segment").first.wait_for()
        cards.last.scroll_into_view_if_needed()
        self._settle_breakdowns()
        target = self.page.locator(".leaderboard-card[data-identity=aaaam]")
        self.assertEqual(target.locator(".leaderboard-breakdown.drawn").count(), 0)
        reference = cards.last
        before = target.evaluate("""node => {
          scrollBy(0, node.getBoundingClientRect().bottom + 100);
          return document.querySelector(
            '.grid.leaderboard > .leaderboard-card:last-child').getBoundingClientRect().top;
        }""")
        target.locator(".leaderboard-breakdown.drawn").wait_for(state="attached")
        self._settle_breakdowns()
        self.assertIn("No complete tree", target.inner_text())
        self.assertLess(target.evaluate("node => node.getBoundingClientRect().bottom"), 0)
        self.assertAlmostEqual(
            reference.evaluate("node => node.getBoundingClientRect().top"),
            before, delta=1)

    def test_choosing_a_bar_zooms_into_it_without_asking_the_server(self):
        """Each bar is a range of the ranking the client already holds.

        6,000 openers sixty to a numerator over 350..449 bin two numerators
        (120 openers) to a bar: too many to list, so the first bar opens on
        its own histogram, whose bars of 60 are listed in full.  Every step
        is a history entry, none of them is a request, and none of them
        leaves the reader without a histogram.  The poll is
        parked so that every ranking request counted is one a zoom made.
        """
        self._open_long_leaderboard(6000, per_numerator=60, query="&poll=600000")
        self.assertEqual(self.page.locator(".erd-histogram-bar").count(), 50)
        rankings = self.page.evaluate("() => window.__rankingFetches")

        self.page.locator("button.erd-histogram-bar").first.click()
        self.assertIn("erd_numerator_range=350-351", self.page.url)
        self.assertIn("1–25 of 120 with ERD 3.5000–3.5100", self._caption())
        self.assertEqual(self.page.locator(".erd-histogram-bar").count(), 2)
        self._assert_zoom_trail("350-351")

        self.page.locator("button.erd-histogram-bar").nth(1).click()
        self.assertIn("erd_numerator_range=351-351", self.page.url)
        self.assertEqual(self._caption(),
                         "Ranked by ERD · 60 openers with ERD 3.5100")
        # One ERD has one bar of its own, so the histogram it was chosen from
        # stays, with its bar marked as the one listed below.
        self.assertEqual(self.page.locator(".erd-histogram-bar").count(), 2)
        self.assertEqual(
            self.page.locator(".erd-histogram-bar[aria-current=true]").get_attribute(
                "data-erd-numerator-range"),
            "351-351")
        cards = self.page.locator(".grid.leaderboard > .leaderboard-card")
        self.assertEqual(cards.count(), 60)
        # A zoomed card keeps its place in the whole ranking.
        self.assertEqual(cards.first.locator(".leaderboard-rank").inner_text(), "#61")
        self._assert_zoom_trail("350-351", "351-351")

        # The trail climbs; Back retraces.
        self.page.locator(".erd-zoom-trail button[data-erd-numerator-range='350-351']").click()
        self.assertIn("erd_numerator_range=350-351", self.page.url)
        self._assert_zoom_trail("350-351")
        self.assertIn("1–25 of 120", self._caption())
        self.assertEqual(self.page.evaluate("() => window.__rankingFetches"),
                         rankings)
        self.page.go_back()
        self.page.wait_for_function(
            "() => document.querySelector('.leaderboard-caption')"
            ".textContent.includes('60 openers with ERD 3.5100')")
        self.page.go_back()
        self.page.go_back()
        self.page.wait_for_function(
            "() => document.querySelector('.leaderboard-caption')"
            ".textContent.includes('1–25 of 6,000 complete')")
        self.assertNotIn("erd_numerator_range", self.page.url)

    def test_a_zoom_animates_from_where_the_chosen_bar_was(self):
        """The new histogram starts in the old one's coordinates.

        Of 300 openers on 350..649, the eleventh bar holds 400..404: one
        sixtieth of the field's width, a sixth of the way along.  The zoomed
        chart is first drawn squeezed into exactly that slot, so the reader
        sees the bar they chose grow into the chart, while the old chart is
        carried by the inverse mapping until its bar fills the width.
        Zooming back out runs
        the same mapping the other way.  A redraw that is not a zoom does not
        move, even when the field under it widened: a poll bringing a new
        worst opener redraws the chart over a new range in place.
        """
        self._open_long_leaderboard(300, query="&poll=600000")
        # Where the new chart starts and where the old one ends, as fractions
        # of the chart's width: the two are one mapping and its inverse.
        frames = """() => {
          const bars = document.querySelector('.erd-histogram-bars');
          const picture = document.querySelector('.erd-histogram-departing');
          const read = transform => {
            const [offset, scale, rise] = transform.match(/-?[\\d.]+(?:e-?\\d+)?/g).map(Number);
            return {offset: offset / bars.clientWidth, scale, rise};
          };
          const keyframes = node => node.getAnimations()[0].effect.getKeyframes();
          const result = {
            arriving: read(keyframes(bars)[0].transform),
            departing: read(keyframes(picture).at(-1).transform),
            departingBars: picture.querySelectorAll('.erd-histogram-departing-bar').length,
          };
          for (const node of [bars, picture])
            node.getAnimations().forEach(animation => animation.finish());
          return result;
        }"""
        both_moving = (
            "() => document.querySelector('.erd-histogram-bars').getAnimations().length === 1"
            " && document.querySelector('.erd-histogram-departing')?.getAnimations().length === 1")
        self.page.locator("button.erd-histogram-bar").nth(10).click()
        self.assertIn("erd_numerator_range=400-404", self.page.url)
        # The old chart stays, as a picture with nothing in it to click or
        # count, so the bars a test or a reader finds are the new chart's.
        self.assertEqual(self.page.locator(".erd-histogram-bar").count(), 5)
        self.page.wait_for_function(both_moving)
        zoomed_in = self.page.evaluate(frames)
        self.assertEqual(zoomed_in["departingBars"], 60)
        self.assertAlmostEqual(zoomed_in["arriving"]["offset"], 50 / 300, places=3)
        self.assertAlmostEqual(zoomed_in["arriving"]["scale"], 5 / 300, places=4)
        self.assertAlmostEqual(zoomed_in["departing"]["offset"], -50 / 5, places=3)
        self.assertAlmostEqual(zoomed_in["departing"]["scale"], 300 / 5, places=3)
        # The chosen bar is as tall as the chart, so the chart starts full height.
        self.assertAlmostEqual(zoomed_in["arriving"]["rise"], 1, places=4)
        self.page.wait_for_function(
            "() => !document.querySelector('.erd-histogram-departing')")

        self.page.locator(".erd-zoom-trail button", has_text="All openers").click()
        self.page.wait_for_function(both_moving)
        zoomed_out = self.page.evaluate(frames)
        self.assertEqual(zoomed_out["departingBars"], 5)
        self.assertAlmostEqual(zoomed_out["arriving"]["offset"], -50 / 5, places=3)
        self.assertAlmostEqual(zoomed_out["arriving"]["scale"], 300 / 5, places=3)
        self.assertAlmostEqual(zoomed_out["departing"]["offset"], 50 / 300, places=3)
        self.assertAlmostEqual(zoomed_out["departing"]["scale"], 5 / 300, places=4)
        self.page.wait_for_function(
            "() => !document.querySelector('.erd-histogram-departing')")

        self.page.evaluate("""async () => {
          const report = await (await fetch('/api/view/leaderboard')).json();
          report.data.columns.erd_numerator[299] += 1;
          window.applyReport(report, null, window.__reportClient.getState());
          for (let frame = 0; frame < 2; frame++) await new Promise(requestAnimationFrame);
        }""")
        self.assertEqual(self.page.evaluate(
            "() => document.querySelector('.erd-histogram-bars').getAnimations().length"), 0)
        self.assertIn("6.5000", self.page.locator(".erd-histogram-axis").inner_text())

    def test_a_zoomed_chart_starts_at_the_height_of_its_bar(self):
        """The new chart grows out of the bar it was chosen from.

        200 openers sit forty to a numerator on 350..354 and 100 more one to
        each third numerator from 355, so the field's bars are ten numerators
        wide, the first holds 202 -- the tallest -- and the second, 360..369,
        holds 3.  Zoomed into the second, the new chart's full height starts
        at that bar's, 3/202 of the chart; zooming back out, the field starts
        202/3 as tall, so the range left is the height the chart had.  The old
        chart is carried by the inverse, and both scale from the baseline.
        """
        numerators = ([350 + index // 40 for index in range(200)]
                      + [355 + 3 * index for index in range(100)])
        self._open_long_leaderboard(300, numerators=numerators,
                                    query="&poll=600000")
        second = self.page.locator("button.erd-histogram-bar").nth(1)
        self.assertEqual(second.get_attribute("data-erd-numerator-range"), "360-369")
        second.click()
        self.page.wait_for_function(
            "() => document.querySelector('.erd-histogram-bars').getAnimations().length === 1"
            " && document.querySelector('.erd-histogram-departing')?.getAnimations().length === 1")
        rise_of = """() => {
          const rise = node => Number(node.getAnimations()[0].effect.getKeyframes()
            .find(frame => frame.transform && frame.transform !== 'none')
            .transform.match(/scale\\([^,]+,\\s*([^)]+)\\)/)[1]);
          return [rise(document.querySelector('.erd-histogram-bars')),
                  rise(document.querySelector('.erd-histogram-departing')),
                  getComputedStyle(document.querySelector('.erd-histogram-bars')).transformOrigin,
                  document.querySelector('.erd-histogram-bars').offsetHeight];
        }"""
        both_moving = (
            "() => document.querySelector('.erd-histogram-bars').getAnimations().length === 1"
            " && document.querySelector('.erd-histogram-departing')?.getAnimations().length === 1")
        rises = self.page.evaluate(rise_of)
        self.assertAlmostEqual(rises[0], 3 / 202, places=4)
        self.assertAlmostEqual(rises[1], 202 / 3, places=4)
        # Scaled from the baseline, so a bar grows up from where it stands.
        self.assertEqual(rises[2], "0px %dpx" % rises[3])
        self.page.evaluate(
            "() => document.getAnimations().forEach(animation => animation.finish())")
        self.page.wait_for_function(
            "() => !document.querySelector('.erd-histogram-departing')")

        self.page.locator(".erd-zoom-trail button", has_text="All openers").click()
        self.page.wait_for_function(both_moving)
        rises = self.page.evaluate(rise_of)
        self.assertAlmostEqual(rises[0], 202 / 3, places=3)
        self.assertAlmostEqual(rises[1], 3 / 202, places=4)

    # Two touch pointers on the histogram, put down at `start` and moved to
    # `end` (fractions of the chart's width), then lifted unless `lift` is
    # false.  Returns the chart's transform while the fingers were down.
    PINCH_JS = """([start, end, lift]) => {
      const bars = document.querySelector('.erd-histogram-bars');
      const rect = bars.getBoundingClientRect(), y = rect.top + rect.height / 2;
      const fire = (type, id, fraction) => bars.dispatchEvent(new PointerEvent(type, {
        pointerId: id, pointerType: 'touch', isPrimary: id === 1, bubbles: true,
        clientX: rect.left + fraction * rect.width, clientY: y,
      }));
      fire('pointerdown', 1, start[0]); fire('pointerdown', 2, start[1]);
      fire('pointermove', 1, end[0]); fire('pointermove', 2, end[1]);
      const transform = bars.style.transform;
      if (lift) {
        fire('pointerup', 1, end[0]); fire('pointerup', 2, end[1]);
        // The tap a browser fires where the last finger left.
        document.elementFromPoint(rect.left + end[1] * rect.width - 2, rect.bottom - 2)
          ?.closest('button')?.click();
      }
      return transform;
    }"""

    def test_a_pinch_zooms_to_the_range_between_the_fingers(self):
        """The values under each finger stay under it, then become the range.

        300 openers, one to each numerator on 350..649.  Fingers a quarter
        and three quarters of the way along sit on 425 and 575; spread to the
        chart's edges, the chart doubles and moves left by half its width
        while they are down, and lifting them zooms to 425..574 without a
        request.  The zoom starts where the pinch left the old chart, so the
        new chart arrives already in place and the old one leaves from under
        the fingers.  Its height starts at its own: every bar it covers holds
        as many openers as the tallest.  The lifted fingers are not a tap.
        """
        self._open_long_leaderboard(300, query="&poll=600000")
        rankings = self.page.evaluate("() => window.__rankingFetches")
        entries = self.page.evaluate("() => history.length")
        self.assertEqual(self.page.locator(".erd-histogram-bars").evaluate(
            "node => getComputedStyle(node).touchAction"), "pan-y")

        during = self.page.evaluate(self.PINCH_JS, [[0.25, 0.75], [0, 1], True])
        width = self.page.evaluate(
            "() => document.querySelector('.erd-histogram-bars').clientWidth")
        offset, scale, rise = map(float, re.findall(r"-?[\d.]+", during))
        self.assertAlmostEqual(offset, -width / 2, places=1)
        self.assertEqual((scale, rise), (2, 1))
        self.assertIn("erd_numerator_range=425-574", self.page.url)
        self.assertIn("1–25 of 150 with ERD 4.2500–5.7400", self._caption())
        self._assert_zoom_trail("425-574")
        self.assertEqual(self.page.evaluate("() => window.__rankingFetches"), rankings)

        self.page.wait_for_function(
            "() => document.querySelector('.erd-histogram-bars').getAnimations().length === 1"
            " && document.querySelector('.erd-histogram-departing')?.getAnimations().length === 1")
        frames = self.page.evaluate("""() => {
          const width = document.querySelector('.erd-histogram-bars').clientWidth;
          const read = node => node.getAnimations()[0].effect.getKeyframes()
            .map(frame => frame.transform).filter(Boolean)
            .map(transform => transform === 'none' ? null
              : transform.match(/-?[\\d.]+(?:e-?\\d+)?/g).map(Number)
                .map((value, index) => index ? value : value / width));
          const result = [read(document.querySelector('.erd-histogram-bars'))[0],
                          read(document.querySelector('.erd-histogram-departing'))[0]];
          document.getAnimations().forEach(animation => animation.finish());
          return result;
        }""")
        arriving, departing = frames
        self.assertAlmostEqual(arriving[0], 0, places=3)
        self.assertAlmostEqual(arriving[1], 1, places=4)
        self.assertAlmostEqual(arriving[2], 1, places=4)
        self.assertAlmostEqual(departing[0], -0.5, places=3)
        self.assertAlmostEqual(departing[1], 2, places=4)

        # The tap that followed the lift did not choose the bar under it,
        # and a tap once the fingers are well away does.
        self.assertEqual(self.page.evaluate("() => history.length"), entries + 1)
        self.page.wait_for_timeout(600)
        self.page.locator("button.erd-histogram-bar").first.click()
        self.assertIn("erd_numerator_range=425-429", self.page.url)

    def test_a_pinch_out_past_the_field_returns_to_all_openers(self):
        """A pinch is clamped to the field, and the whole field is no range.

        From 425..574, fingers drawn in from a quarter and three quarters to
        three eighths and five eighths halve the chart around its middle:
        the chart would span 350..649, which is every opener.  Pinched in
        further, the whole field is still the range, so the chart settles
        back where it was.
        """
        self._open_long_leaderboard(300, query="&poll=600000&erd_numerator_range=425-574")
        self.page.evaluate(self.PINCH_JS, [[0.25, 0.75], [0.375, 0.625], True])
        self.page.wait_for_function(
            "() => !location.search.includes('erd_numerator_range')")
        self.assertIn("1–25 of 300 complete", self._caption())
        self.assertFalse(self.page.locator(".erd-zoom-trail").count())

        self.page.evaluate(self.PINCH_JS, [[0.25, 0.75], [0.3, 0.7], True])
        self.assertNotIn("erd_numerator_range", self.page.url)
        self.assertEqual(self.page.evaluate(
            "() => document.querySelector('.erd-histogram-bars').style.transform"), "")

    def test_a_pinched_range_keeps_the_trail_that_holds_it(self):
        """A range that is no bin sits beneath the narrowest bin holding it.

        From the field's bar 400..404, fingers a fifth and four fifths of
        the way along spread to the edges choose 401..403, a range no bar
        of that chart is, so the trail still climbs through the bar.
        """
        self._open_long_leaderboard(300, query="&poll=600000&erd_numerator_range=400-404")
        self.page.evaluate(self.PINCH_JS, [[0.2, 0.8], [0, 1], True])
        self.assertIn("erd_numerator_range=401-403", self.page.url)
        self._assert_zoom_trail("400-404", "401-403")

    # Touch pointers on the histogram, one event per step: [type, pointer,
    # fraction of the chart's width, pixels below the chart's middle].  A
    # "read" step records the chart's transform.  Returns those readings.
    TOUCHES_JS = """(steps) => {
      // The chart's box at rest: a chart mid-zoom is drawn elsewhere.
      const chart = document.querySelector('.erd-histogram-bars'), box = chart.parentElement.getBoundingClientRect();
      const rect = {left: box.left + chart.parentElement.clientLeft + chart.offsetLeft,
                    top: box.top + chart.parentElement.clientTop + chart.offsetTop,
                    width: chart.clientWidth, height: chart.clientHeight};
      const readings = [];
      for (const [type, id, fraction, below = 0] of steps) {
        const bars = document.querySelector('.erd-histogram-bars');
        if (type === 'read') { readings.push(bars.style.transform); continue; }
        bars.dispatchEvent(new PointerEvent(type, {
          pointerId: id, pointerType: 'touch', isPrimary: id === 1, bubbles: true,
          clientX: rect.left + fraction * rect.width, clientY: rect.top + rect.height / 2 + below,
        }));
      }
      return readings;
    }"""

    def test_one_finger_dragged_sideways_pans_the_chart(self):
        """A drag keeps its range's width and moves it with the finger.

        On 425..574, a finger dragged from 0.6 to 0.4 of the chart's width
        moves the chart a fifth of its width left while it is down, and
        lifting it shows the 150 numerators a fifth further on, 455..604.
        Dragged far past the field's end, the range stops against it
        rather than narrowing.
        """
        self._open_long_leaderboard(300, query="&poll=600000&erd_numerator_range=425-574")
        width = self.page.evaluate(
            "() => document.querySelector('.erd-histogram-bars').clientWidth")
        readings = self.page.evaluate(self.TOUCHES_JS, [
            ["pointerdown", 1, 0.6], ["pointermove", 1, 0.5], ["pointermove", 1, 0.4],
            ["read"], ["pointerup", 1, 0.4]])
        offset, scale, rise = map(float, re.findall(r"-?[\d.]+", readings[0]))
        self.assertAlmostEqual(offset, -width / 5, places=1)
        self.assertEqual((scale, rise), (1, 1))
        self.assertIn("erd_numerator_range=455-604", self.page.url)

        self.page.evaluate(self.TOUCHES_JS, [
            ["pointerdown", 1, 0.1], ["pointermove", 1, 0.9], ["pointerup", 1, 0.9]])
        self.assertIn("erd_numerator_range=350-499", self.page.url)

    def test_a_finger_that_barely_moves_or_moves_up_is_not_a_drag(self):
        """A tap that wobbles still chooses a bar, and a scroll is the page's.

        A finger moving a few pixels sideways leaves the chart where it is;
        so does one moving further up the page than across it.
        """
        self._open_long_leaderboard(300, query="&poll=600000")
        readings = self.page.evaluate(self.TOUCHES_JS, [
            ["pointerdown", 1, 0.5], ["pointermove", 1, 0.5 + 3 / 1000], ["read"],
            ["pointermove", 1, 0.53, -60], ["read"], ["pointerup", 1, 0.53, -60]])
        self.assertEqual(readings, ["", ""])
        self.assertNotIn("erd_numerator_range", self.page.url)
        self.page.locator("button.erd-histogram-bar").nth(10).click()
        self.assertIn("erd_numerator_range=400-404", self.page.url)

    def test_a_second_finger_joining_a_drag_pinches_from_where_it_is(self):
        """A finger put down on a moved chart holds the value drawn under it.

        On 425..574, one finger drags from 0.5 to 0.3, sliding the chart a
        fifth left; a second, put down at 0.7, lands on the value at 0.9 of
        the chart at rest.  Moved to 0.9 it spreads 0.5..0.9 at rest over
        0.3..0.9, so the chart spans 470..569 when they lift.
        """
        self._open_long_leaderboard(300, query="&poll=600000&erd_numerator_range=425-574")
        self.page.evaluate(self.TOUCHES_JS, [
            ["pointerdown", 1, 0.5], ["pointermove", 1, 0.3],
            ["pointerdown", 2, 0.7], ["pointermove", 2, 0.9],
            ["pointerup", 1, 0.3], ["pointerup", 2, 0.9]])
        self.assertIn("erd_numerator_range=470-569", self.page.url)

    def test_fingers_brought_together_at_an_edge_leave_the_whole_field(self):
        """Two fingers meeting shrink the chart to a sliver, not to nothing.

        Brought together on the chart's right edge, the fingers would put the
        chart at zero width, a range with no bounds.  Held at a hundredth of
        the width, the range runs a hundred times past the field, which is
        the field itself.
        """
        self._open_long_leaderboard(300, query="&poll=600000&erd_numerator_range=425-574")
        self.page.evaluate(self.PINCH_JS, [[0.25, 0.75], [1, 1], True])
        self.page.wait_for_function(
            "() => !location.search.includes('erd_numerator_range')")
        self.assertIn("1–25 of 300 complete", self._caption())

    def test_a_pinch_that_changes_nothing_settles_without_moving_under_reduced_motion(self):
        """Settling back is motion like any other."""
        self.page.emulate_media(reduced_motion="reduce")
        self._open_long_leaderboard(300, query="&poll=600000")
        self.page.evaluate(self.PINCH_JS, [[0.25, 0.75], [0.3, 0.7], True])
        self.assertEqual(self.page.evaluate(
            "() => document.querySelector('.erd-histogram-bars').getAnimations().length"), 0)
        self.page.emulate_media(reduced_motion="no-preference")
        self.page.evaluate(self.PINCH_JS, [[0.25, 0.75], [0.3, 0.7], True])
        self.assertEqual(self.page.evaluate(
            "() => document.querySelector('.erd-histogram-bars').getAnimations().length"), 1)

    def test_a_finger_on_a_chart_still_zooming_holds_it_where_it_is_drawn(self):
        """The values a finger lands on are the ones it is seen to land on.

        A bar tap starts the chart zooming into 400..404; held halfway, the
        chart is drawn part-way between the field's slot for that bar and
        rest.  A finger landing there stops the zoom with the chart where it
        is, and a drag from there moves that chart: lifted, the range is
        the one drawn across the chart, worked out here from the transform
        the finger found.  A tap on a held chart lets it go back to rest.
        """
        self._open_long_leaderboard(300, query="&poll=600000")
        hold = """() => {
          const bars = document.querySelector('.erd-histogram-bars');
          const [animation] = bars.getAnimations();
          animation.pause(); animation.currentTime = 200;
          const drawn = new DOMMatrixReadOnly(getComputedStyle(bars).transform);
          return [drawn.e / bars.clientWidth, drawn.a];
        }"""
        moving = "() => document.querySelector('.erd-histogram-bars').getAnimations().length === 1"
        self.page.locator("button.erd-histogram-bar").nth(10).click()
        self.page.wait_for_function(moving)
        offset, scale = self.page.evaluate(hold)
        self.assertLess(scale, 0.9)
        self.page.evaluate(self.TOUCHES_JS, [["pointerdown", 1, 0.5]])
        held = self.page.evaluate("""() => {
          const bars = document.querySelector('.erd-histogram-bars');
          return [bars.getAnimations().length, !!document.querySelector('.erd-histogram-departing'),
                  new DOMMatrixReadOnly(getComputedStyle(bars).transform).e / bars.clientWidth];
        }""")
        self.assertEqual(held[:2], [0, False])
        self.assertAlmostEqual(held[2], offset, places=3)

        self.page.evaluate(self.TOUCHES_JS, [["pointermove", 1, 0.6], ["pointerup", 1, 0.6]])
        js_round = lambda value: math.floor(value + 0.5)
        moved = offset + 0.1
        lowest = js_round(400 + (-moved / scale) * 5)
        highest = max(lowest, js_round(400 + ((1 - moved) / scale) * 5) - 1)
        self.assertNotEqual((lowest, highest), (400, 404))
        self.assertIn("erd_numerator_range=%d-%d" % (lowest, highest), self.page.url)

        self.page.locator("button.erd-histogram-bar").first.click()
        self.page.wait_for_function(moving)
        self.page.evaluate(hold)
        self.page.evaluate(self.TOUCHES_JS, [["pointerdown", 1, 0.5], ["pointerup", 1, 0.5]])
        self.assertEqual(self.page.evaluate(
            "() => document.querySelector('.erd-histogram-bars').style.transform"), "")

    def test_a_third_finger_takes_no_part_in_a_pinch(self):
        """Only the first two fingers move the chart, and only they end it."""
        self._open_long_leaderboard(300, query="&poll=600000")
        self.page.evaluate(self.TOUCHES_JS, [
            ["pointerdown", 1, 0.25], ["pointerdown", 2, 0.75],
            ["pointerdown", 3, 0.5], ["pointermove", 3, 0.1], ["pointerup", 3, 0.1],
            ["pointermove", 1, 0], ["pointermove", 2, 1],
            ["pointerup", 1, 0], ["pointerup", 2, 1]])
        self.assertIn("erd_numerator_range=425-574", self.page.url)

    def test_a_pinch_lifted_off_the_chart_by_the_browser_puts_it_back(self):
        """A pinch the browser takes over leaves the chart where it was."""
        self._open_long_leaderboard(300, query="&poll=600000")
        self.page.evaluate(self.PINCH_JS, [[0.25, 0.75], [0, 1], False])
        self.page.evaluate("""() => {
          const bars = document.querySelector('.erd-histogram-bars');
          for (const id of [1, 2])
            bars.dispatchEvent(new PointerEvent('pointercancel', {
              pointerId: id, pointerType: 'touch', bubbles: true}));
          return bars.style.transform;
        }""")
        self.assertEqual(self.page.evaluate(
            "() => document.querySelector('.erd-histogram-bars').style.transform"), "")
        self.assertNotIn("erd_numerator_range", self.page.url)

    def test_a_zoomed_leaderboard_url_opens_on_its_range(self):
        """The range is in the page URL, so a zoomed view can be shared."""
        self._open_long_leaderboard(
            6000, per_numerator=60, query="&erd_numerator_range=350-351")
        self.assertIn("1–25 of 120 with ERD 3.5000–3.5100", self._caption())
        self.assertNotIn(
            "erd_numerator_range",
            self.page.evaluate(
                "() => window.buildAPIURL(window.__reportClient.getState())"))

    def test_leaderboard_poll_renders_changed_data(self):
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector("text=Opener leaderboard")
        self.page.evaluate("""() => {
          const realFetch = window.fetch.bind(window);
          window.fetch = (url, options) => realFetch(url, options).then(async response => {
            if (!String(url).includes('/leaderboard') || String(url).includes('branch_target=')) return response;
            const report = await response.json();
            report.data.columns.erd_numerator[0] = 987;
            return new Response(JSON.stringify(report), {
              status: 200,
              headers: {'Content-Type': 'application/json'},
            });
          });
        }""")
        self.page.evaluate("async () => { await window.__reportClient.fetchReport(); }")
        self.assertIn("9.870 987/100", self.page.locator("#report").inner_text())

    def _look_up_opener(self, word):
        """Open the leaderboard and ask where one opener stands."""
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector(".grid.leaderboard > .leaderboard-card")
        box = self.page.locator(".opener-lookup-form input")
        box.fill(word)
        box.press("Enter")

    def test_the_leaderboard_lookup_answers_where_one_opener_stands(self):
        """Naming a word answers its place without the ranking being read.

        The question the lookup exists for is "where does this opener stand",
        and the whole answer is the rank, the field it is ranked in, the share
        it beats, and the openers either side of it -- drawn as the same cards
        the ranking draws, with the looked-up one marked in place.
        """
        self._look_up_opener("salet")
        self.page.wait_for_selector(".leaderboard-card.looked-up")
        answer = self.page.locator(".opener-lookup-answer")
        text = answer.inner_text()
        self.assertIn("Rank 1 of 2", text)
        self.assertIn("better than 50.0%", text)
        # The answer has a heading of its own, so its cards cannot be read
        # as the ranking's.
        self.assertEqual(answer.locator(".leaderboard-list-heading").inner_text(),
                         "Around SALET · #1–#2")
        # The looked-up opener is drawn in full; its neighbour is one line.
        entries = answer.locator(".grid.leaderboard > *")
        self.assertEqual(entries.count(), 2)
        salet, crane = entries.nth(0), entries.nth(1)
        self.assertEqual(salet.locator(".leaderboard-rank").inner_text(), "#1")
        self.assertEqual(crane.locator(".leaderboard-rank").inner_text(), "#2")
        self.assertIn("looked-up", salet.get_attribute("class").split())
        salet.locator(".answer-segment").first.wait_for()
        self.assertIn("leaderboard-neighbour", crane.get_attribute("class").split())
        self.assertEqual(crane.locator(".answer-segment").count(), 0)
        # A tap anywhere on the line opens it -- here its empty right end.
        box = crane.bounding_box()
        self.page.mouse.click(box["x"] + box["width"] - 10, box["y"] + box["height"] / 2)
        crane = answer.locator(".leaderboard-card[data-identity=crane]")
        crane.locator(".answer-segment").first.wait_for()
        self.assertNotIn("looked-up", crane.get_attribute("class").split())
        # Its title folds it back, and does not leave for the word report.
        crane.locator(".card-title").click()
        answer.locator(".leaderboard-neighbour[data-identity=crane]").wait_for()
        self.assertIn("kind=leaderboard", self.page.url)
        self.assertEqual(
            " ".join(self.page.locator(".opener-lookup-form").inner_text().split()),
            "Look up Search Clear")
        # The ranking is still below its own heading, not replaced by the
        # answer to a question about one row of it.
        self.assertEqual(
            self.page.locator(".grid.leaderboard").count(), 2)

    def _answer_lookups_with(self, standing_fields):
        """Merge `standing_fields` into every opener lookup's standing."""
        self.page.evaluate("""fields => {
          const realFetch = window.fetch.bind(window);
          window.fetch = (url, options) => realFetch(url, options).then(async response => {
            if (!String(url).includes('branch_target=')) return response;
            const report = await response.json();
            if (report.data.standing) Object.assign(report.data.standing, fields);
            return new Response(JSON.stringify(report), {
              status: 200, headers: {'Content-Type': 'application/json'}});
          });
        }""", standing_fields)

    _HISTORY = [
        {"completed_at": 1_789_000_000, "erd_numerator": 360,
         "erd_denominator": 100, "max_remaining_depth": 5,
         "telemetry_epochs": [26], "total_guesses_change": None,
         "max_remaining_depth_change": None},
        {"completed_at": 1_800_000_000, "erd_numerator": 355,
         "erd_denominator": 100, "max_remaining_depth": 4,
         "telemetry_epochs": [27], "total_guesses_change": -5,
         "max_remaining_depth_change": -1},
    ]

    def test_a_lookup_lists_each_completion_of_the_opener(self):
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector(".grid.leaderboard > .leaderboard-card")
        self._answer_lookups_with({"history": self._HISTORY})
        box = self.page.locator(".opener-lookup-form input")
        box.fill("salet")
        box.press("Enter")
        self.page.wait_for_selector(".leaderboard-card.looked-up")
        rows = self.page.locator(".opener-lookup-answer .opener-history-row")
        self.assertEqual(rows.count(), len(self._HISTORY))
        # The first completion has nothing to differ from; the second does.
        self.assertNotEqual(rows.nth(0).inner_text(), rows.nth(1).inner_text())
        self.page.evaluate("() => document.activeElement.blur()")
        for width in (375, 390, 480, 800, 1200):
            with self.subTest(width=width):
                self.page.set_viewport_size({"width": width, "height": 800})
                scroll_width, client_width = self.page.evaluate(
                    "() => [document.documentElement.scrollWidth,"
                    " document.documentElement.clientWidth]")
                self.assertLessEqual(scroll_width, client_width)

    def test_an_unfinished_opener_still_lists_its_history(self):
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector(".grid.leaderboard > .leaderboard-card")
        self._answer_lookups_with({
            "available": False, "state": "pending", "history": self._HISTORY})
        box = self.page.locator(".opener-lookup-form input")
        box.fill("salet")
        box.press("Enter")
        rows = self.page.locator(".opener-lookup-answer .opener-history-row")
        rows.first.wait_for()
        self.assertEqual(rows.count(), len(self._HISTORY))
        self.assertEqual(
            self.page.locator(".opener-lookup-answer .leaderboard-card").count(), 0)

    def test_a_lookup_with_no_history_draws_no_history(self):
        self._look_up_opener("salet")
        self.page.wait_for_selector(".leaderboard-card.looked-up")
        self.assertEqual(
            self.page.locator(".opener-lookup-answer .opener-history").count(), 0)

    def test_the_ranking_counts_changed_openers_only_when_there_are_some(self):
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector(".grid.leaderboard > .leaderboard-card")
        metrics = self.page.locator("#report h2 + .metrics .metric")
        unchanged = metrics.count()
        self.page.evaluate("""() => {
          const realFetch = window.fetch.bind(window);
          window.fetch = (url, options) => realFetch(url, options).then(async response => {
            if (!String(url).includes('/leaderboard') || String(url).includes('branch_target=')) return response;
            const report = await response.json();
            report.data.changed_opener_count = 3;
            report.data.columns.erd_numerator[0] -= 1;
            return new Response(JSON.stringify(report), {
              status: 200, headers: {'Content-Type': 'application/json'}});
          });
        }""")
        self.page.evaluate("async () => { await window.__reportClient.fetchReport(); }")
        self.page.wait_for_function(
            "n => document.querySelectorAll('#report h2 + .metrics .metric').length > n",
            arg=unchanged)
        self.assertEqual(metrics.count(), unchanged + 1)

    def test_a_new_lookup_folds_the_neighbours_back(self):
        """Neighbours opened belong to the word they were neighbours of."""
        self._look_up_opener("salet")
        answer = self.page.locator(".opener-lookup-answer")
        answer.locator(".leaderboard-neighbour[data-identity=crane]").click()
        answer.locator(".leaderboard-card[data-identity=crane]").wait_for()
        box = self.page.locator(".opener-lookup-form input")
        box.fill("crane")
        box.press("Enter")
        answer.locator(".leaderboard-neighbour[data-identity=crane]").wait_for()
        self.assertEqual(answer.locator(".leaderboard-card").count(), 1)

    def test_each_leaderboard_list_keeps_its_heading_in_view(self):
        """A heading stays put while its cards scroll under it.

        On a wide screen the page header is itself sticky, so a heading sticks
        just below it; the lookup sits on a tint of its own, so a card cut by
        the screen's edge still shows which list it belongs to.
        """
        self._open_long_leaderboard(300, query="&poll=600000")
        box = self.page.locator(".opener-lookup-form input")
        box.fill("salet")
        box.press("Enter")
        self.page.locator(".opener-lookup-answer .leaderboard-list-heading").wait_for()
        colors = self.page.evaluate("""() => [
          getComputedStyle(document.querySelector('.opener-lookup')).backgroundColor,
          getComputedStyle(document.body).backgroundColor]""")
        self.assertNotIn(colors[0], ("rgba(0, 0, 0, 0)", "transparent"))
        self.assertNotEqual(colors[0], colors[1])
        placed = self.page.evaluate("""async () => {
          const heading = document.querySelector('.leaderboard-caption');
          scrollTo(0, heading.getBoundingClientRect().top + scrollY + 900);
          await new Promise(requestAnimationFrame);
          return {top: heading.getBoundingClientRect().top,
                  header: document.querySelector('header').getBoundingClientRect().height,
                  headerPosition: getComputedStyle(document.querySelector('header')).position};
        }""")
        self.assertEqual(placed["headerPosition"], "sticky")
        self.assertAlmostEqual(placed["top"], placed["header"], delta=1)

    def test_a_lookup_window_is_numbered_from_where_it_was_cut(self):
        """A window out of the middle of the ranking carries its real ranks.

        Rank is the position in the columns, so a window has to say what its
        order counts from.  A reader that numbered every window from 1 would
        put the openers around rank 42 at ranks 1 to 5 and still look right,
        which is why the ranks are asserted and not just the order.
        """
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector(".grid.leaderboard > .leaderboard-card")
        self.page.evaluate("""() => {
          const realFetch = window.fetch.bind(window);
          window.fetch = (url, options) => {
            if (!String(url).includes('branch_target=')) return realFetch(url, options);
            return realFetch(url, options).then(response => response.json()).then(body => {
              body.data.standing = {
                word: 'tarse', available: true, state: 'complete',
                word_is_answer: false, erd_numerator: 356,
                erd_denominator: 100, max_remaining_depth: 5,
                rank: 42, ranked_total: 958, percentile: 95.6,
                position: 2,
                neighbourhood: {
                  word_width: 5, words: 'alphabravotarsedeltagamma',
                  erd_denominator: 100,
                  erd_numerator: [354, 355, 356, 357, 358],
                  max_remaining_depth: [5, 5, 5, 5, 6],
                  first_rank: 40, word_is_answer_bitmap: 'AA==',
                },
              };
              return new Response(JSON.stringify(body), {
                status: 200,
                headers: {'Content-Type': 'application/json'},
              });
            });
          };
        }""")
        box = self.page.locator(".opener-lookup-form input")
        box.fill("tarse")
        box.press("Enter")
        self.page.wait_for_selector(".leaderboard-card.looked-up")
        answer = self.page.locator(".opener-lookup-answer")
        self.assertIn("Rank 42 of 958", answer.inner_text())
        self.assertIn("better than 95.6%", answer.inner_text())
        entries = answer.locator(".grid.leaderboard > *")
        self.assertEqual(
            [entries.nth(index).locator(".leaderboard-rank").inner_text()
             for index in range(entries.count())],
            ["#40", "#41", "#42", "#43", "#44"])
        self.assertEqual(answer.locator(".leaderboard-list-heading").inner_text(),
                         "Around TARSE · #40–#44")
        marked = answer.locator(".leaderboard-card.looked-up")
        self.assertEqual(marked.count(), 1)
        self.assertEqual(marked.locator(".leaderboard-rank").inner_text(), "#42")
        self.assertIn("TARSE", marked.inner_text())

    def test_the_leaderboard_lookup_asks_for_five_letters_without_a_request(self):
        # A box that forwards anything typed would spend a request to be told
        # the obvious, so the shape of an opener is checked before asking.
        # The ranked cards fetch their breakdowns from the same endpoint, so
        # only the lookup's own requests are counted.
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector(".grid.leaderboard > .leaderboard-card")
        self.page.evaluate("""() => {
          const realFetch = window.fetch.bind(window);
          window.__detailFetches = 0;
          window.fetch = (url, options) => {
            if (String(url).includes('branch_target=')
                && new Error().stack.includes('lookUpOpener')) window.__detailFetches += 1;
            return realFetch(url, options);
          };
        }""")
        box = self.page.locator(".opener-lookup-form input")
        box.fill("sal")
        box.press("Enter")
        self.page.wait_for_selector(".opener-lookup-answer .error")
        self.assertIn("An opener is five letters",
                      self.page.locator(".opener-lookup-answer").inner_text())
        self.assertEqual(self.page.evaluate("() => window.__detailFetches"), 0)

    def test_a_lookup_answer_does_not_overflow_a_phone(self):
        """The answer panel is a view state the standing width guard misses.

        `test_no_horizontal_scroll_at_required_widths` loads the leaderboard
        but never asks a question of it, so the panel it draws in reply has
        never been measured there.  A full-page screenshot cannot settle this
        either -- it sizes itself to `scrollWidth`, so an overflowing page
        renders as a wider image that looks correctly laid out.
        """
        self._look_up_opener("salet")
        self.page.wait_for_selector(".leaderboard-card.looked-up")
        self.page.evaluate("() => document.activeElement.blur()")
        for width in (375, 390, 480, 800, 1200):
            with self.subTest(width=width):
                self.page.set_viewport_size({"width": width, "height": 800})
                scroll_width, client_width = self.page.evaluate(
                    "() => [document.documentElement.scrollWidth,"
                    " document.documentElement.clientWidth]")
                self.assertLessEqual(scroll_width, client_width)

    def test_a_lookup_answer_outlives_the_poll_that_redraws_the_ranking(self):
        """The answer is state, not markup, so a redraw does not take it.

        The report is replaced wholesale every two seconds.  An answer held in
        the DOM would last one poll, which is less than it takes to read.
        """
        self._look_up_opener("salet")
        self.page.wait_for_selector(".leaderboard-card.looked-up")
        self.page.evaluate(
            "async () => { await window.__reportClient.fetchReport(); }")
        self.assertIn("Rank 1 of 2",
                      self.page.locator(".opener-lookup-answer").inner_text())
        self.assertEqual(self.page.locator(
            ".opener-lookup-answer .leaderboard-card.looked-up").count(), 1)
        # And the box still holds what was typed, so a redraw landing between
        # typing and submitting does not empty it.
        self.assertEqual(
            self.page.locator(".opener-lookup-form input").input_value(),
            "salet")

    def test_a_first_lookup_is_asked_for_once(self):
        """Nothing is stale before there is an answer to go stale.

        The first load of a view has no stored entity tag to match, so the
        ranking reads as changed.  Marking the standing stale on that would
        leave the mark waiting for the reader's first lookup, whose own draw
        would then send the very request that just answered it.
        """
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector(".grid.leaderboard > .leaderboard-card")
        # The fixture server serves the leaderboard without an entity tag, so
        # the first poll to carry one has to be arranged -- which is the state
        # the real server puts a freshly opened page in.  The neighbourhood's
        # cards fetch their breakdowns from the same endpoint, so only the
        # lookup's own requests are counted.
        self.page.evaluate("""() => {
          const realFetch = window.fetch.bind(window);
          window.__detailFetches = 0;
          window.fetch = (url, options) => {
            if (String(url).includes('branch_target=')) {
              if (new Error().stack.includes('lookUpOpener')) window.__detailFetches += 1;
              return realFetch(url, options);
            }
            return realFetch(url, options).then(async response => {
              if (!String(url).includes('/leaderboard')) return response;
              return new Response(await response.text(), {
                status: 200,
                headers: {'Content-Type': 'application/json', 'ETag': '"first"'},
              });
            });
          };
        }""")
        self.page.evaluate(
            "async () => { await window.__reportClient.fetchReport(); }")
        box = self.page.locator(".opener-lookup-form input")
        box.fill("salet")
        box.press("Enter")
        self.page.wait_for_selector(".leaderboard-card.looked-up")
        self.assertEqual(self.page.evaluate("() => window.__detailFetches"), 1)

    def test_a_lookup_asks_again_when_only_the_metrics_refresh(self):
        """A poll that redraws nothing still settles the lookup.

        An unchanged ranking leaves the cards alone and refreshes the metrics
        only, so no redraw happens -- but the field behind the cards can still
        have moved.  A repair that reorders openers outside the displayed slice
        changes neither the columns nor the total, and the lookup is about one
        word anywhere in that field, so a rank left over from the previous one
        would otherwise stand indefinitely: later 304 polls draw nothing
        either.
        """
        self._look_up_opener("salet")
        self.page.wait_for_selector(".leaderboard-card.looked-up")
        self.page.evaluate("() => document.activeElement.blur()")
        self.page.evaluate("""() => {
          const realFetch = window.fetch.bind(window);
          window.__detailFetches = 0;
          window.fetch = (url, options) => {
            if (String(url).includes('branch_target=')) {
              window.__detailFetches += 1;
              return realFetch(url, options);
            }
            return realFetch(url, options).then(async response => {
              if (!String(url).includes('/leaderboard')) return response;
              // A new entity tag over an identical ranking: the rows and the
              // total match, so the client takes the metrics-only path.
              return new Response(await response.text(), {
                status: 200,
                headers: {'Content-Type': 'application/json',
                          'ETag': '"metrics-only"'},
              });
            });
          };
        }""")
        self.page.evaluate(
            "async () => { await window.__reportClient.fetchReport(); }")
        self.page.wait_for_function("() => window.__detailFetches === 1")
        # The count rises when the lookup is sent; its answer lands later.
        self.page.wait_for_function(
            "() => document.querySelector('.opener-lookup-answer')"
            "?.innerText.includes('Rank 1 of 2')")

    def test_a_lookup_answers_the_panel_that_is_mounted_when_it_finishes(self):
        """A redraw mid-flight must not strand the answer in a dead node.

        The panel is rebuilt by every redraw, so an answer that reaches the
        panel which asked for it can reach a node already detached.  The
        visible panel then reads "Looking up…" with nothing left to finish it.

        The polls after the redraw answer 304 here, which draws nothing at all.
        Without that the metrics-only path would redraw the mounted panel
        within one poll and repair the symptom, so the test would pass against
        a lookup that still answers into a dead node.
        """
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector(".grid.leaderboard > .leaderboard-card")
        # The detail request waits on a gate this test opens, so the redraw
        # below lands while the lookup is genuinely in flight.
        self.page.evaluate("""() => {
          const realFetch = window.fetch.bind(window);
          window.__gate = {};
          window.__gate.open = new Promise(resolve => {
            window.__gate.release = resolve;
          });
          window.__settled = false;
          window.fetch = (url, options) => {
            if (String(url).includes('branch_target=')) {
              return window.__gate.open.then(() => realFetch(url, options));
            }
            if (!String(url).includes('/leaderboard')) {
              return realFetch(url, options);
            }
            if (window.__settled) {
              return Promise.resolve(new Response(null, {
                status: 304, headers: {'ETag': '"moved"'},
              }));
            }
            return realFetch(url, options).then(async response => {
              const report = await response.json();
              report.data.columns.erd_numerator[0] = 987;
              return new Response(JSON.stringify(report), {
                status: 200,
                headers: {'Content-Type': 'application/json',
                          'ETag': '"moved"'},
              });
            });
          };
        }""")
        box = self.page.locator(".opener-lookup-form input")
        box.fill("salet")
        box.press("Enter")
        self.page.wait_for_selector(".opener-lookup-answer .dim")
        self.page.evaluate("() => document.activeElement.blur()")
        # A changed ranking, so the report is redrawn and the panel holding the
        # request is replaced while the request is still open.
        self.page.evaluate(
            "async () => { await window.__reportClient.fetchReport(); }")
        self.assertIn("9.870 987/100", self.page.locator("#report").inner_text())
        self.assertIn("Looking up SALET",
                      self.page.locator(".opener-lookup-answer").inner_text())

        # From here every poll answers 304, so nothing else will redraw the
        # panel: the answer has to find it on its own.
        self.page.evaluate("() => { window.__settled = true; }")
        self.page.evaluate("() => window.__gate.release()")
        self.page.wait_for_selector(".leaderboard-card.looked-up")
        self.assertIn("Rank 1 of 2",
                      self.page.locator(".opener-lookup-answer").inner_text())

    def test_a_lookup_asks_again_once_the_ranking_has_moved(self):
        """A rank describes the ranking it was counted in, and that moves.

        An opener completing reorders the field, so an answer already on screen
        is a place in the previous one.  It is asked for again rather than
        dropped: emptying the panel every time the sweep finishes an opener
        would take the answer away from a reader mid-sentence.
        """
        self._look_up_opener("salet")
        self.page.wait_for_selector(".leaderboard-card.looked-up")
        # The answer is asked for again as the panel redraws, and the box still
        # has focus from submitting, which is one of the interactions that
        # defers a redraw.  Letting go of it is what a reader does to read the
        # answer.
        self.page.evaluate("() => document.activeElement.blur()")
        # The ranked cards fetch their breakdowns afresh under a new ranking
        # from the same endpoint, so only the lookup's own requests are counted.
        self.page.evaluate("""() => {
          const realFetch = window.fetch.bind(window);
          window.__detailFetches = 0;
          window.fetch = (url, options) => {
            if (String(url).includes('branch_target=')) {
              if (new Error().stack.includes('lookUpOpener')) window.__detailFetches += 1;
              return realFetch(url, options);
            }
            return realFetch(url, options).then(async response => {
              if (!String(url).includes('/leaderboard')) return response;
              const report = await response.json();
              report.data.columns.erd_numerator[0] = 987;
              return new Response(JSON.stringify(report), {
                status: 200,
                headers: {'Content-Type': 'application/json', 'ETag': '"moved"'},
              });
            });
          };
        }""")
        self.page.evaluate(
            "async () => { await window.__reportClient.fetchReport(); }")
        self.page.wait_for_function("() => window.__detailFetches === 1")
        # Asked once, not once per redraw: the mark is cleared before the
        # request, so neither this draw nor the one the answer triggers repeats
        # it.
        self.page.evaluate(
            "async () => { await window.__reportClient.fetchReport(); }")
        self.assertEqual(self.page.evaluate("() => window.__detailFetches"), 1)

    def test_an_unfinished_breakdown_is_asked_for_again(self):
        """"Not finished yet" describes this instant, not the opener.

        An opener a repair has just invalidated answers unavailable.  Keeping
        that answer would hand it to every later card for the opener, so it
        would read as unfinished for the life of the page even after its tree
        completed again.
        """
        # Installed before the page loads: a card on screen fetches its
        # breakdown as soon as it is drawn.
        self.page.add_init_script("""(() => {
          const realFetch = window.fetch.bind(window);
          window.__detailFetches = 0;
          window.__detailAvailable = false;
          window.__moveRanking = false;
          window.fetch = (url, options) => {
            if (!String(url).includes('/leaderboard')) return realFetch(url, options);
            if (!String(url).includes('branch_target=')) {
              if (!window.__moveRanking) return realFetch(url, options);
              return realFetch(url, options).then(response => response.json()).then(report => {
                report.data.columns.erd_numerator[1] += 1;
                return new Response(JSON.stringify(report), {
                  status: 200, headers: {'Content-Type': 'application/json'},
                });
              });
            }
            if (!String(url).includes('SALET')) return realFetch(url, options);
            window.__detailFetches += 1;
            return realFetch(url, options).then(response => response.json()).then(body => {
              body.data.detail = window.__detailAvailable
                ? {word: 'salet', available: true, word_is_answer: false,
                   answer_count: 2,
                   response_groups: [{pattern: '-----', answer_count: 1},
                                     {pattern: 'ggggg', answer_count: 1}]}
                : {word: 'salet', available: false, response_groups: []};
              return new Response(JSON.stringify(body), {
                status: 200, headers: {'Content-Type': 'application/json'},
              });
            });
          };
        })();""")
        self.page.goto(self.base_url + "?kind=leaderboard")
        self.page.wait_for_selector("text=No complete tree for this opener yet")

        # The sweep finished it, and the ranking moved, so the card is drawn
        # afresh; the new card must ask rather than answer from what was kept.
        self.page.evaluate(
            "() => { window.__detailAvailable = true; window.__moveRanking = true; }")
        self.page.evaluate(
            "async () => { await window.__reportClient.fetchReport(); }")
        self.page.wait_for_selector(
            ".leaderboard-card[data-identity=salet] .answer-segment")
        self.assertEqual(self.page.evaluate("() => window.__detailFetches"), 2)

    def test_a_leaderboard_poll_sends_back_the_tag_it_was_given(self):
        """A conditional poll is what makes an unchanged ranking free.

        The server answers 304 when the opener-completion signal has not
        moved, which it does not for about 27 minutes at a time, so the
        request has to carry the tag or every poll pays for a body the client
        already holds.
        """
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector("text=Opener leaderboard")
        sent = self.page.evaluate("""async () => {
          const realFetch = window.fetch.bind(window);
          const seen = [];
          window.fetch = (url, options) => {
            if (String(url).includes('/leaderboard') && !String(url).includes('branch_target')) {
              seen.push((options && options.headers || {})['If-None-Match'] || null);
              return Promise.resolve(new Response(JSON.stringify({}), {
                status: 304, headers: {'ETag': '"signal-1"'},
              }));
            }
            return realFetch(url, options);
          };
          // First poll teaches the client the tag, second must send it back.
          window.fetch = ((inner) => (url, options) => {
            if (String(url).includes('/leaderboard') && !String(url).includes('branch_target')) {
              seen.push((options && options.headers || {})['If-None-Match'] || null);
              return realFetch(url, options).then(response => response.json()).then(body =>
                new Response(JSON.stringify(body), {
                  status: 200,
                  headers: {'Content-Type': 'application/json', 'ETag': '"signal-1"'},
                }));
            }
            return inner(url, options);
          })(window.fetch);
          await window.__reportClient.fetchReport();
          await window.__reportClient.fetchReport();
          return seen;
        }""")
        self.assertIsNone(sent[0], "the first poll had no tag to send")
        self.assertEqual(sent[1], '"signal-1"',
                         "the second poll did not carry the tag back")

    def test_returning_to_the_leaderboard_never_revalidates(self):
        """A 304 sends no body, so it can only ever mean "keep what is up".

        The client holds one rendered report and deliberately leaves the
        previous view on screen while the next is fetched.  Revalidating the
        view being *entered* would answer 304 for it and leave the other view's
        report sitting under its tab -- for up to REPORT_CACHE_MAX_AGE_SECONDS,
        or until the bytes happened to change.
        """
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector("text=Opener leaderboard")
        sent = self.page.evaluate("""() => {
          const realFetch = window.fetch.bind(window);
          const seen = [];
          window.fetch = (url, options) => {
            if (String(url).includes('/leaderboard') && !String(url).includes('branch_target')) {
              seen.push((options && options.headers || {})['If-None-Match'] || null);
              return realFetch(url, options).then(response => response.json()).then(body =>
                new Response(JSON.stringify(body), {
                  status: 200,
                  headers: {'Content-Type': 'application/json', 'ETag': '"signal-1"'},
                }));
            }
            return realFetch(url, options);
          };
          window.__seen = seen;
          return seen;
        }""")
        # Learn a tag on the view we are already on.
        self.page.evaluate("async () => { await window.__reportClient.fetchReport(); }")
        self.page.locator("[data-kind=queue]").click()
        self.page.wait_for_selector("text=queue report")
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector("text=Opener leaderboard")

        sent = self.page.evaluate("() => window.__seen")
        self.assertIsNone(
            sent[-1],
            "returning to the leaderboard revalidated it, so a 304 could have "
            "left the other view on screen")
        self.assertIn("Opener leaderboard",
                      self.page.locator("#report").inner_text())

    def _defer_a_ranking_behind_an_open_card(self):
        """Suppress one changed ranking behind an open group menu, and return.

        A poll that replaced the report would delete the menu out from under
        the reader, so the client declines to draw -- while still banking the
        report and its entity tag, because those describe what the server
        holds.
        """
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector(".grid.leaderboard > .leaderboard-card")
        self._leaderboard_breakdown()
        self.page.locator(".leaderboard-card .answer-segment").first.click()
        self.page.wait_for_selector(".group-menu")
        self.page.evaluate("""() => {
          const realFetch = window.fetch.bind(window);
          window.__polls = 0;
          window.fetch = (url, options) => {
            if (!String(url).includes('/leaderboard')
                || String(url).includes('branch_target')) return realFetch(url, options);
            window.__polls += 1;
            if (window.__polls > 1 && window.__still304)
              return Promise.resolve(new Response(null, {status: 304, headers: {'ETag': '"x"'}}));
            return realFetch(url, options).then(async response => {
              const report = await response.json();
              report.data.columns.erd_numerator[0] = 987;
              return new Response(JSON.stringify(report), {
                status: 200,
                headers: {'Content-Type': 'application/json', 'ETag': '"moved"'},
              });
            });
          };
        }""")
        self.page.evaluate("async () => { await window.__reportClient.fetchReport(); }")
        self.assertNotIn("987/100", self.page.locator("#report").inner_text())

    def test_a_ranking_deferred_behind_an_open_card_is_drawn_after_a_304(self):
        """The poll that reports no change is what pays the owed render.

        A ranking that moved while a card held focus is banked undrawn, so the
        next poll is answered 304 and carries nothing to render from.  Without
        somewhere to record the debt the reader keeps the superseded ranking
        until some later opener completes -- forever, with the swarm stopped.
        """
        self._defer_a_ranking_behind_an_open_card()
        self.page.evaluate("() => { window.__still304 = true; }")
        self.page.keyboard.press("Escape")
        self.page.evaluate("async () => { await window.__reportClient.fetchReport(); }")
        self.assertIn("9.870 987/100", self.page.locator("#report").inner_text())

    def test_a_ranking_deferred_behind_an_open_card_is_drawn_on_an_unchanged_poll(self):
        """A repeat of the banked body compares equal and renders nothing new.

        `leaderboardRowsChanged` measures the arriving report against the
        banked one, which is the undrawn ranking -- so the comparison that
        normally means "the screen is current" means the opposite here.
        """
        self._defer_a_ranking_behind_an_open_card()
        self.page.keyboard.press("Escape")
        self.page.evaluate("async () => { await window.__reportClient.fetchReport(); }")
        self.assertIn("9.870 987/100", self.page.locator("#report").inner_text())

    def test_a_304_leaderboard_poll_leaves_the_rendered_cards_alone(self):
        # Nothing arrives to render, and the client must treat that as the
        # ranking standing still rather than as a failure.
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector(".grid.leaderboard > .leaderboard-card")
        self._settle_breakdowns()
        before = self.page.locator("#report").inner_text()
        self.page.evaluate("""() => {
          const realFetch = window.fetch.bind(window);
          window.fetch = (url, options) =>
            String(url).includes('/leaderboard') && !String(url).includes('branch_target')
              ? Promise.resolve(new Response(null, {status: 304, headers: {'ETag': '"x"'}}))
              : realFetch(url, options);
        }""")
        self.page.evaluate("async () => { await window.__reportClient.fetchReport(); }")
        self.assertEqual(self.page.locator("#report").inner_text(), before)
        self.assertEqual(
            self.page.locator(".grid.leaderboard > .leaderboard-card").count(), 2)
        self.assertNotIn("error", self.page.locator("#connection").inner_text().lower())

    def test_word_report_poll_keeps_the_reading_position_below_the_legend(self):
        # Wide, the response-count legend drops the entries its bar already
        # labels, so it is shorter once fitted than as first drawn.  Native
        # scroll anchoring would absorb a fit that landed after the reading
        # position was restored, and Safari has none, so it is turned off: the
        # restore alone must hold the reader in place, poll after poll.
        self.page.set_viewport_size({"width": 1200, "height": 800})
        self.apply_branch_target("SALET")
        self.page.wait_for_selector(".response-bucket-legend", state="attached")
        self.page.add_style_tag(content=(
            "* { overflow-anchor: none !important; }"
            " #report { padding-bottom: 4000px; }"))
        self.page.evaluate("""() => {
          const realFetch = window.fetch.bind(window);
          let poll = 0;
          window.fetch = (url, options) => realFetch(url, options).then(async response => {
            if (!String(url).includes('/api/view?')) return response;
            const report = await response.json();
            poll += 1;
            report.data.response_group_breakdown[0].answer_count += poll;
            return new Response(JSON.stringify(report), {
              status: 200, headers: {'Content-Type': 'application/json'},
            });
          });
        }""")
        self.page.evaluate("async () => { await window.__reportClient.fetchReport(); }")
        legend = self.page.locator(".response-bucket-legend")
        drawn = legend.evaluate("(node) => node.closest('#report').querySelectorAll('.response-count-segment').length")
        self.assertLess(legend.evaluate("(node) => node.children.length"), drawn)
        reading = self.page.locator("#report [data-identity]").first
        self.assertGreater(
            reading.evaluate("(node) => node.getBoundingClientRect().top"),
            self.page.locator(".response-count-track").evaluate(
                "(node) => node.getBoundingClientRect().bottom"))
        reading.evaluate("(node) => window.scrollTo(0, window.scrollY + node.getBoundingClientRect().top - 100)")
        before = self.page.evaluate("() => window.scrollY")
        for _ in range(3):
            self.page.evaluate("() => document.querySelector('#report').firstElementChild.dataset.testMarker = 'old'")
            self.page.evaluate("async () => { await window.__reportClient.fetchReport(); }")
            self.page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
            self.assertEqual(self.page.locator("#report [data-test-marker]").count(), 0)
        self.assertEqual(self.page.evaluate("() => window.scrollY"), before)

    def test_unchanged_leaderboard_poll_keeps_the_reading_position(self):
        self.page.set_viewport_size({"width": 834, "height": 1112})
        self.page.evaluate("""() => {
          """ + LEADERBOARD_COLUMNS_JS + """
          const realFetch = window.fetch.bind(window);
          let leaderboard;
          window.fetch = (url, options) => realFetch(url, options).then(async response => {
            if (!String(url).includes('/leaderboard') || String(url).includes('branch_target=')) return response;
            if (!leaderboard) {
              leaderboard = await response.json();
              leaderboard.data.columns = leaderboardColumns(12, leaderboard.data.answer_count);
              leaderboard.data.total_rows = 12;
              leaderboard.data.counts.complete = 12;
            }
            return new Response(JSON.stringify(leaderboard), {
              status: 200, headers: {'Content-Type': 'application/json'},
            });
          });
        }""")
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector(".leaderboard-card")
        cards = self.page.locator(".leaderboard-card")
        self.assertEqual(cards.count(), 12)
        card = cards.nth(8)
        card.scroll_into_view_if_needed()
        self._settle_breakdowns()
        before = card.evaluate("(node) => { window.scrollBy(0, 40); return node.getBoundingClientRect().top; }")
        card.evaluate("(node) => node.dataset.testMarker = 'still-here'")
        self.page.evaluate("async () => { await window.__reportClient.fetchReport(); }")
        self.assertEqual(card.get_attribute("data-test-marker"), "still-here")
        self.assertAlmostEqual(
            card.evaluate("(node) => node.getBoundingClientRect().top"), before, delta=1
        )

    def test_leaderboard_count_only_poll_keeps_its_cards(self):
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector(".leaderboard-card")
        card = self.page.locator(".leaderboard-card").first
        card.evaluate("(node) => node.dataset.testMarker = 'still-here'")
        self.page.evaluate("""() => {
          const realFetch = window.fetch.bind(window);
          window.fetch = (url, options) => realFetch(url, options).then(async response => {
            if (!String(url).includes('/leaderboard') || String(url).includes('branch_target=')) return response;
            const report = await response.json();
            report.data.counts.pending = 123;
            return new Response(JSON.stringify(report), {
              status: 200, headers: {'Content-Type': 'application/json'},
            });
          });
        }""")
        self.page.evaluate("async () => { await window.__reportClient.fetchReport(); }")
        self.assertEqual(card.get_attribute("data-test-marker"), "still-here")
        self.assertEqual(
            self.page.locator("h2 + .metrics .metric", has_text="pending").locator("strong").inner_text(),
            "123",
        )

    def test_changed_leaderboard_poll_keeps_the_visible_word_in_place(self):
        self.page.set_viewport_size({"width": 834, "height": 1112})
        self.page.evaluate("""() => {
          """ + LEADERBOARD_COLUMNS_JS + """
          const realFetch = window.fetch.bind(window);
          let leaderboard, allowChangedReport = false;
          window.__changeLeaderboardReport = () => { allowChangedReport = true; };
          window.fetch = (url, options) => realFetch(url, options).then(async response => {
            if (!String(url).includes('/leaderboard') || String(url).includes('branch_target=')) return response;
            if (!leaderboard) {
              leaderboard = await response.json();
              leaderboard.data.columns = leaderboardColumns(12, leaderboard.data.answer_count);
              leaderboard.data.total_rows = 12;
              leaderboard.data.counts.complete = 12;
            }
            const report = structuredClone(leaderboard);
            if (allowChangedReport) report.data.columns.erd_numerator[0] = 987;
            return new Response(JSON.stringify(report), {
              status: 200, headers: {'Content-Type': 'application/json'},
            });
          });
        }""")
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector(".leaderboard-card")
        cards = self.page.locator(".leaderboard-card")
        self.assertEqual(cards.count(), 12)
        card = cards.nth(8)
        card.scroll_into_view_if_needed()
        self._settle_breakdowns()
        before = card.evaluate("(node) => { window.scrollBy(0, 40); return node.getBoundingClientRect().top; }")
        self.page.evaluate("async () => { window.__changeLeaderboardReport(); await window.__reportClient.fetchReport(); await new Promise(requestAnimationFrame); }")
        # The poll has to have changed something, or holding the reader's
        # position is not being tested -- a mutation the renderer never sees
        # leaves the page identical and every assertion below passes for the
        # wrong reason.
        self.assertIn("9.870 987/100",
                      self.page.locator("#report").inner_text(),
                      "the changed poll never reached the page")
        self.assertAlmostEqual(
            card.evaluate("(node) => node.getBoundingClientRect().top"), before, delta=1
        )

    def test_changed_leaderboard_poll_keeps_the_reader_at_the_bottom(self):
        # The reports below are drawn by hand, so a live poll redrawing the
        # page between them would measure a different view; it is parked.
        self.page.goto(self.base_url + "?kind=leaderboard&poll=600000")
        self.page.wait_for_selector(".grid.leaderboard > .leaderboard-card")
        self.page.set_viewport_size({"width": 834, "height": 1112})
        distances = self.page.evaluate("""async () => {
          """ + LEADERBOARD_COLUMNS_JS + """
          // Each applyReport schedules its scroll restore in a frame of its
          // own, so a measurement taken after a single frame can read a
          // position the client is still adjusting.  Settling first measures
          // where the reader was actually left.
          const settle = async () => {
            for (let frame = 0; frame < 3; frame++) {
              await new Promise(requestAnimationFrame);
            }
          };
          """ + SETTLE_BREAKDOWNS_JS + """
          const base = await (await fetch('/api/view/leaderboard')).json();
          const state = {...__reportClient.getState(), kind: 'leaderboard'};
          const leaderboard = count => {
            const report = structuredClone(base);
            report.data.columns = leaderboardColumns(count, report.data.answer_count);
            report.data.total_rows = count;
            report.data.counts.complete = count;
            return report;
          };
          const before = leaderboard(12), after = leaderboard(15), later = leaderboard(18);
          applyReport(before, null, state);
          await settleBreakdowns();
          // Breakdowns landing below the reader lengthen the page under
          // them, so the bottom is only the bottom once they have all landed.
          scrollTo(0, document.documentElement.scrollHeight);
          await settleBreakdowns();
          scrollTo(0, document.documentElement.scrollHeight);
          applyReport(after, before, state);
          await settle();
          const bottomDistance = document.documentElement.scrollHeight - (scrollY + innerHeight);
          scrollBy(0, -160);
          const nearBottomDistance = document.documentElement.scrollHeight - (scrollY + innerHeight);
          applyReport(later, after, state);
          await settle();
          return {bottomDistance, nearBottomDistance,
                  restoredNearBottomDistance: document.documentElement.scrollHeight - (scrollY + innerHeight)};
        }""")
        self.assertLessEqual(distances["bottomDistance"], 1)
        self.assertAlmostEqual(
            distances["restoredNearBottomDistance"], distances["nearBottomDistance"], delta=1
        )

    def test_leaderboard_selection_survives_a_changed_poll(self):
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector(".leaderboard-card")
        card = self.page.locator(".leaderboard-card").first
        card.evaluate("(node) => node.dataset.testMarker = 'still-here'")
        self.page.evaluate("""() => {
          const realFetch = window.fetch.bind(window);
          window.fetch = (url, options) => realFetch(url, options).then(async response => {
            if (!String(url).includes('/leaderboard') || String(url).includes('branch_target=')) return response;
            const report = await response.json();
            report.data.columns.erd_numerator[0] = window.__numerator;
            return new Response(JSON.stringify(report), {
              status: 200, headers: {'Content-Type': 'application/json'},
            });
          });
          window.__numerator = 987;
          const range = document.createRange();
          range.selectNodeContents(document.querySelector('.leaderboard-card .word'));
          const selection = getSelection();
          selection.removeAllRanges(); selection.addRange(range);
        }""")
        self.page.evaluate("async () => { await window.__reportClient.fetchReport(); }")
        self.assertEqual(card.get_attribute("data-test-marker"), "still-here")
        self.assertFalse(self.page.evaluate("() => getSelection().isCollapsed"))

        # The selection is what held the render back, not an inert poll.  The
        # next value has to differ from the one the suppressed poll already
        # banked as the comparison baseline, or the client reads the ranking as
        # unchanged and the screen would stay put for that reason instead.
        self.page.evaluate(
            "async () => { getSelection().removeAllRanges();"
            " window.__numerator = 988;"
            " await window.__reportClient.fetchReport(); }")
        self.assertIn("9.880 988/100",
                      self.page.locator("#report").inner_text(),
                      "the mutation never reached the renderer")

    def test_slow_view_switch_shows_a_computing_notice(self):
        # Delay only the leaderboard fetch on the client so the slow-request
        # timer fires on the view switch (the reduction can take several seconds).
        # The fetch still resolves, so nothing is left pending — unlike a hung
        # route, which is cancelled at teardown and logs an asyncio error.
        self.page.evaluate(
            "() => { const real = window.fetch.bind(window);"
            " window.fetch = (url, opts) => String(url).includes('/leaderboard')"
            " ? new Promise(r => setTimeout(() => r(real(url, opts)), 4000))"
            " : real(url, opts); }"
        )
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_selector("text=Computing leaderboard…", timeout=5000)

    def test_tree_branch_click_opens_detail(self):
        self.page.locator("[data-kind=queue]").click()
        self.page.locator("#layout-tree").click()
        self.page.locator("ul.tree > li.word-group > details > summary").first.click()
        self.page.wait_for_selector(".tree button")
        tiles = self.page.locator(".tree .tile-button").first
        branch_target = (tiles.get_attribute("aria-label")
                         .removeprefix("Open ").removesuffix(" branch report"))
        tiles.click()
        self.page.wait_for_selector("text=branch report")
        self.assertEqual(
            self.page.locator("#branch-target-input").input_value(), branch_target)

    def test_overview_renders_branch_status_and_workers(self):
        text = self.page.locator("#report").inner_text()
        self.assertIn("filesystem used", text)
        self.assertIn("12.5%", text)
        self.assertIn("queue WAL", text)
        self.assertIn("active", text)
        self.assertIn("evaluating", text)
        self.assertIn("finalizing", text)
        self.assertIn("w0", text)
        self.assertIn("w4", text)
        self.assertNotIn("worker-0", text)
        self.assertGreater(self.page.locator(".card.dead").count(), 0)

    def test_queue_view_draws_its_spine_as_colored_squares(self):
        # The queue report's rows carry a spine as flat "WORD pattern WORD
        # pattern" text (see the queue.json fixture), not the structured
        # {word,pattern} steps the overview/branch reports use. cardForBranch
        # must still render tiles for it, not fall back to dim raw text.
        self.page.locator("[data-kind=queue]").click()
        self.page.wait_for_selector(".card .tiles")
        card = self.page.locator(".card", has_text="RAISE").first
        counts = card.evaluate("""(node) => ({
          words: node.querySelectorAll('.word').length,
          letters: node.querySelectorAll('.word > .letter').length,
          dimmed: [...node.querySelectorAll('.dim')]
            .filter(item => item.textContent.includes('RAISE')).length,
        })""")
        self.assertGreater(counts["words"], 0)
        # Every guess on the flat spine became five tiles, none left as text.
        self.assertEqual(counts["letters"], 5 * counts["words"], counts)
        self.assertEqual(counts["dimmed"], 0, counts)

    def test_spine_words_carry_the_answer_notch(self):
        self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.branch.spine=[{word:'raise',pattern:'-----',word_is_answer:true}];
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
        }""")
        reached = self.page.locator("section:has-text('Reached via')").first
        self.assertIn("RAISE", reached.inner_text())
        self.assertTrue(self.answer_notch(reached.locator(".word").first))

    def test_worker_on_removed_branch_renders_as_transitioning(self):
        result = self.page.evaluate("""async () => {
          const state=__reportClient.getState();
          const overview=await (await fetch('/api/view')).json();
          const stray={...overview.data.workers[0],worker_id:'worker-9',worker_number:'9',
            branch_key_hex:'ff',branch_reference:'ffffffffffff',state:'transitioning'};
          const next=structuredClone(overview);next.data.workers=[...overview.data.workers,stray];
          applyReport(next,overview,state);
          const card=document.querySelector('[data-identity="worker-9"]');
          return {className:card.className,text:card.innerText};
        }""")
        self.assertIn("transitioning", result["className"])
        self.assertIn("transitioning", result["text"])
        self.assertNotIn("working", result["text"])

    def test_worker_on_active_branch_without_candidate_renders_as_coordinating(self):
        result = self.page.evaluate("""async () => {
          const state=__reportClient.getState();
          const overview=await (await fetch('/api/view')).json();
          const base=overview.data.workers[0];
          const working={...base,worker_id:'worker-8',worker_number:'8',
            state:'working',current_candidate:'crane',current_candidate_is_answer:false};
          const coordinating={...base,worker_id:'worker-9',worker_number:'9',
            state:'coordinating',current_candidate:null,current_candidate_is_answer:false};
          const next=structuredClone(overview);
          next.data.workers=[working,coordinating];
          applyReport(next,overview,state);
          const read=id=>document.querySelector(`[data-identity="${id}"]`).innerText;
          return {working:read('worker-8'),coordinating:read('worker-9')};
        }""")
        self.assertIn("working", result["working"])
        self.assertIn("CRANE", result["working"])
        self.assertIn("coordinating", result["coordinating"])
        self.assertNotIn("working", result["coordinating"])
        self.assertIn("—", result["coordinating"])

    def test_workers_tab_renders_removed_branch_worker_as_transitioning(self):
        result = self.page.evaluate("""async () => {
          const state={...__reportClient.getState(),kind:'workers'};
          const workers=await (await fetch('/api/view/workers')).json();
          const stray={...workers.data.rows[0],worker_id:'worker-9',worker_number:'9',
            branch_key_hex:'ff',branch_reference:'ffffffffffff',is_live:true,
            on_active_branch:false,state:'transitioning'};
          const next=structuredClone(workers);next.data.rows=[...workers.data.rows,stray];
          applyReport(next,workers,state);
          const card=document.querySelector('[data-identity="worker-9"]');
          return {className:card.className,text:card.innerText};
        }""")
        self.assertIn("transitioning", result["className"])
        self.assertIn("transitioning", result["text"])

    def test_worker_card_opens_detail_route_with_live_heartbeat_fields(self):
        card = self.page.locator('[data-identity="worker-0"]')
        self.assertIn("900 nodes", card.inner_text())

        with self.page.expect_response(
            lambda response: (
                "/api/view/workers" in response.url
                and "worker=worker-0" in response.url
            )
        ) as worker_response:
            card.click()
        self.assertTrue(worker_response.value.ok)
        self.page.wait_for_selector("text=Worker w0")
        self.assertIn("kind=workers", self.page.url)
        self.assertIn("worker=worker-0", self.page.url)
        self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view/workers?worker=worker-0')).json();
          report.data.rows[0].answer_count=8;
          report.data.rows[0].current_candidate_is_answer=true;
          report.data.rows[0].best_guess_is_answer=true;
          applyReport(report,null,{...__reportClient.getState(),kind:'workers',worker_id:'worker-0'});
        }""")

        text = self.page.locator("#report").inner_text()
        for expected in (
            "Current work", "current-claim nodes 900", "nodes/s 46",
            "candidate index 7", "claim started", "Search state",
            "candidate NURDY", "best CRANE 2.250 18/8",
            "effective bound 2.500 20/8", "cache hits 50",
            "cache misses 10",
            "Open branch",
        ):
            self.assertIn(expected, text)
        self.assertEqual(
            self.page.locator("#report > .section > h2").all_inner_texts(),
            [
                "Identity", "Current branch", "Current work",
                "Search state", "Cumulative worker counters",
            ],
        )
        # The marker moved from the text into the tile, so it is asserted as
        # drawn rather than spelled.
        for word in ("NURDY", "CRANE"):
            self.assertTrue(
                self.answer_notch(
                    self.page.locator(f'.word[data-spine="{word}"]').first),
                word,
            )
        self.page.get_by_role("button", name="Open branch").click()
        self.assertIn("branch_target=", self.page.url)

    def test_worker_card_title_keeps_answer_marker_on_its_line(self):
        self.page.set_viewport_size({"width": 375, "height": 800})
        result = self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view/workers')).json();
          report.data.rows=report.data.rows.slice(0,2).map((worker,index)=>({
            ...worker, worker_id:'worker-'+index, worker_number:String(index),
            state:'working', current_candidate:'enols',
            current_candidate_is_answer:index===1,
          }));
          applyReport(report,null,{...__reportClient.getState(),kind:'workers'});
          return [...document.querySelectorAll('.worker .card-title')].map(title=>({
            titleHeight:title.getBoundingClientRect().height,
            childHeights:[...title.children].map(child=>child.getBoundingClientRect().height),
            childWhiteSpace:[...title.children].map(child=>getComputedStyle(child).whiteSpace),
          }));
        }""")
        # One line: the title is no taller than its tallest child.  Its
        # children have different heights now, so their tops legitimately
        # differ while still sharing the line.
        self.assertTrue(
            all(
                card["titleHeight"] <= max(card["childHeights"]) + 1
                for card in result
            ),
            result,
        )
        self.assertTrue(
            all(height < 30 for card in result for height in card["childHeights"]),
            result,
        )
        self.assertTrue(
            all(
                white_space == "nowrap"
                for card in result for white_space in card["childWhiteSpace"]
            ),
            result,
        )

    def test_worker_card_title_wraps_a_long_state_instead_of_clipping(self):
        self.page.set_viewport_size({"width": 700, "height": 800})
        result = self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view/workers')).json();
          report.data.rows[0]={...report.data.rows[0],state:'transitioning'};
          applyReport(report,null,{...__reportClient.getState(),kind:'workers'});
          const card=document.querySelector('.worker');
          const title=card.querySelector('.card-title');
          const chip=title.querySelector('.chip');
          const word=title.querySelector('.word');
          const cardRect=card.getBoundingClientRect();
          const wordRect=word.getBoundingClientRect();
          return {
            chipText:chip.textContent,
            chipHeight:chip.getBoundingClientRect().height,
            titleHeight:title.getBoundingClientRect().height,
            letters:[...word.querySelectorAll('.letter')].map(letter=>letter.textContent),
            wordFitsWithinCard:wordRect.right<=cardRect.right+1&&wordRect.left>=cardRect.left-1,
          };
        }""")
        # The state text arrives and renders whole -- overflow-wrap:anywhere
        # on the ancestor .card must not be allowed to slice it mid-word.
        self.assertEqual(result["chipText"], "transitioning")
        self.assertLess(result["chipHeight"], 20, result)
        # Too wide for one line at this width, so the candidate tiles drop to
        # a line of their own rather than being clipped or spilling past the
        # card: all five letters render, and the tiles land inside the card.
        self.assertGreater(result["titleHeight"], result["chipHeight"] + 5, result)
        self.assertEqual(result["letters"], ["N", "U", "R", "D", "Y"])
        self.assertTrue(result["wordFitsWithinCard"], result)

    def test_candidates_panel_is_a_bounded_summary_not_per_candidate_rows(self):
        requested = []
        self.page.on("request", lambda request: requested.append(request.url))
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("section:has-text('Candidates')")
        text = self.page.locator("section:has-text('Candidates')").first.inner_text()
        # A summary of provenance and per-worker contribution, never a row per
        # candidate — the branch holds far more claims than a browser can render.
        self.assertNotIn("12,819 done", text)
        self.assertNotIn("= + evaluated", text)
        self.assertIn("evaluated 11,200", text)
        self.assertNotIn("1,500 one-level ERD prunes", text)
        self.assertNotIn("119 two-level ERD prunes", text)
        self.assertIn("in flight 5", text)
        self.assertIn("worker evals w0:6,484 w2:6,335", text)
        # Nothing fetches the raw per-candidate list, and no per-candidate rows
        # are rendered.
        self.assertFalse(any("claims=1" in url for url in requested))
        self.assertLess(self.page.locator("section:has-text('Candidates') .card").count(), 1)

    def test_branch_ownership_stays_visible_and_names_off_branch_claim_holders(self):
        text = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.workers=[];
          branch.data.branch_ownership={
            live_workers:[],
            claim_holders_off_branch:[{
              worker_id:'worker-5',
              worker_number:'5',
              branch_reference:'eb81eb81eb81',
              branch_context:[{word:'salet',pattern:'---g-',word_is_answer:true}],
            }],
          };
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          const context=document.querySelector('.status-line .word');
          return {text:document.querySelector('#report').innerText,
                  contextIsAWord:!!context,
                  contextSpine:context&&context.dataset.spine};
        }""")
        self.assertEqual(text["contextIsAWord"], True)
        self.assertEqual(text["contextSpine"], "SALET ---g-")
        text = text["text"]
        self.assertIn("Branch ownership", text)
        self.assertIn("Live workers", text)
        self.assertIn("None", text)
        self.assertIn("Claim holders off-branch", text)
        self.assertIn("w5", text)
        self.assertIn("SALET", text)

    def test_branch_surfaces_missing_best_and_rounds_bounds(self):
        text = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.queue.best_guess=null;branch.data.queue.best_erd=null;
          branch.data.queue.ceiling=2.793103449275866;
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          return document.querySelector('#report').innerText;
        }""")
        self.assertIn("none yet", text)
        self.assertIn("2.793", text)
        self.assertNotIn("2.793103449275866", text)

    def test_branch_erd_values_show_unreduced_lattice_rationals(self):
        text = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          const eighths=numerator=>({numerator,denominator:8});
          const exact=(field,value,{numerator,denominator})=>({
            [field]:value,[field+'_numerator']:numerator,[field+'_denominator']:denominator,
          });
          Object.assign(branch.data.queue,
            exact('best_erd',17/8,eighths(17)),exact('ceiling',18/8+1e-9,eighths(18)));
          Object.assign(branch.data.cache,exact('best_erd',17/8,eighths(17)));
          branch.data.recent_finalizations[0]={
            ...branch.data.recent_finalizations[0],best_guess:'cigar',
            ...exact('best_erd',15/8,eighths(15)),
          };
          branch.data.recent_finalizations[1]={
            ...branch.data.recent_finalizations[1],...exact('ceiling',18/8+1e-9,eighths(18)),
          };
          branch.data.cut_reuse_misses[0]={
            ...branch.data.cut_reuse_misses[0],
            ...exact('wanted_ceiling',17/8+1e-9,eighths(17)),
            ...exact('available_bound',18/8+1e-9,eighths(18)),
          };
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          return document.querySelector('#report').innerText;
        }""")
        self.assertIn("best CRANE 2.125 17/8", text)
        self.assertIn("best guess CRANE 2.125 17/8", text)
        self.assertIn("2.250 18/8", text)
        self.assertIn("solved CIGAR 1.875 15/8", text)
        self.assertIn("wanted ERD ceiling 2.125 17/8", text)
        self.assertIn("available ERD bound 2.250 18/8", text)
        self.assertNotIn("3/2", text)

    def test_word_erd_and_its_groups_show_fractions_over_their_own_answers(self):
        # The word's ERD is over the branch it is played from, and each
        # response group's over that group's own answers.  Neither is reduced:
        # 54/18 names eighteen answers and fifty-four guesses across them.
        text = self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view?branch_target=SALET')).json();
          Object.assign(report.data.erd_summary,{state:'complete',erd:54/18,
            max_remaining_depth:4,erd_numerator:54,erd_denominator:18});
          Object.assign(report.data.response_groups[0],{best_guess:'crane',
            best_erd:18/8,best_erd_numerator:18,best_erd_denominator:8});
          applyReport(report,null,{...__reportClient.getState(),branch_target:'SALET'});
          return document.querySelector('#report').innerText;
        }""")
        self.assertIn("3.000 54/18", text)
        self.assertNotIn("3/1", text)
        self.assertIn("CRANE 2.250 18/8", text)

    def test_an_erd_fraction_is_never_a_fact_of_its_own(self):
        # The pair renders beside its decimal, so a card that lists a row's
        # fields does not list the numerator and denominator again.
        text = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          Object.assign(branch.data.cache,{best_erd:17/8,best_erd_numerator:17,best_erd_denominator:8});
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          return document.querySelector('#report').innerText;
        }""")
        self.assertIn("best guess CRANE 2.125 17/8", text)
        self.assertNotIn("numerator", text)
        self.assertNotIn("denominator", text)

    def test_branch_erd_shows_the_fraction_the_report_carries_and_no_other(self):
        # The report decides whether a value is on its branch's lattice.  The
        # client renders the pair it was given, and a value the report left
        # without one -- off the lattice, or with no known answer count --
        # shows its decimal alone, however close it sits to a lattice point.
        texts = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          const render=queue=>{
            const report=structuredClone(branch);
            Object.assign(report.data.queue,queue);
            applyReport(report,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
            return document.querySelector('#report').innerText;
          };
          return [
            render({ceiling:3/3209+1e-9,ceiling_numerator:3,ceiling_denominator:3209}),
            render({ceiling:18/8,ceiling_numerator:null,ceiling_denominator:null}),
          ];
        }""")
        self.assertIn("ERD ceiling 0.001 3/3,209", texts[0])
        self.assertIn("ERD ceiling 2.250\n", texts[1])
        self.assertNotIn("18/8", texts[1])

    def test_cut_reuse_facts_wrap_between_complete_metrics(self):
        self.page.set_viewport_size({"width": 375, "height": 800})
        self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.cut_reuse_misses[0]={
            ...branch.data.cut_reuse_misses[0],answer_count:19,
            available_bound:47/19+1e-9,available_bound_numerator:47,
            available_bound_denominator:19,available_budget:5,
          };
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
        }""")
        card = self.page.locator("section:has-text('Cut-reuse misses') article.card")
        facts = card.locator(".stat-line > span")
        self.assertIn("available ERD bound 2.474 47/19", facts.all_inner_texts())
        self.assertIn("at budget 5", facts.all_inner_texts())
        self.assertTrue(all(
            style == "nowrap" for style in facts.evaluate_all(
                "spans => spans.map(span => getComputedStyle(span).whiteSpace)"
            )
        ))
        self.assertLessEqual(*card.evaluate(
            "card => [card.scrollWidth, card.clientWidth]"
        ))

    def test_branch_cache_updated_at_is_human_readable(self):
        self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.cache.updated_at=990;
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
        }""")
        text = self.page.locator("section.section").filter(
            has=self.page.locator("h2", has_text="Cache")
        ).inner_text()
        self.assertIn("updated", text)
        self.assertNotIn("updated at", text)
        self.assertIn("10s ago", text)
        self.assertNotIn("990", text)

    def test_cache_view_updated_at_is_human_readable(self):
        self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view/cache')).json();
          report.data.recent_rows[0].updated_at=990;
          applyReport(report,null,{...__reportClient.getState(),kind:'cache'});
        }""")
        text = self.page.locator("#report").inner_text()
        self.assertIn("updated", text)
        self.assertNotIn("updated at", text)
        self.assertIn("10s ago", text)
        self.assertNotIn("990", text)

    def test_finalizations_show_both_erd_prune_metrics(self):
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("text=Recent finalizations")
        text = self.page.locator("section:has-text('Recent finalizations')").inner_text()
        self.assertIn("one-level ERD prunes", text)
        self.assertIn("two-level ERD prunes", text)

    def test_branch_queue_shows_both_erd_prune_metrics(self):
        self.apply_branch_target("RAISE .....")
        facts = self.page.locator(
            "section:has-text('Candidates') .labeled-facts").first
        text = facts.inner_text()
        self.assertIn("one-level ERD prunes", text)
        self.assertIn("two-level ERD prunes", text)

    def test_candidate_eta_labels_projected_work_as_remaining(self):
        text = self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          report.data.candidate_eta={state:'rough',sample_duration_seconds:300,
            estimated_seconds:13,remaining_inspection_count:0,
            expected_full_evaluation_count:8393,worker_count_changed:false};
          applyReport(report,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          const section=[...document.querySelectorAll('section')].find(
            section=>section.querySelector('h2')?.textContent==='Candidates'
          );
          return [...section.querySelectorAll('.labeled-facts')].map(
            facts=>facts.innerText
          );
        }""")
        rough_eta = next(line for line in text if line.startswith("Rough ETA"))
        self.assertNotIn("ETA work", rough_eta)
        eta_work = next(line for line in text if line.startswith("ETA work remaining"))
        self.assertIn("checks 0 · full evals ~8,393", eta_work)

    def test_candidate_eta_names_the_sample_worker_count_it_scaled_from(self):
        lines = self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          const etaLine=sampleWorkerCount=>{
            report.data.candidate_eta={state:'rough',sample_duration_seconds:300,
              estimated_seconds:13,remaining_inspection_count:0,
              expected_full_evaluation_count:8393,worker_count_changed:true,
              sample_worker_count:sampleWorkerCount,current_worker_count:1};
            applyReport(report,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
            const section=[...document.querySelectorAll('section')].find(
              section=>section.querySelector('h2')?.textContent==='Candidates'
            );
            return [...section.querySelectorAll('.labeled-facts')].map(
              facts=>facts.innerText
            ).find(line=>line.startsWith('Rough ETA'));
          };
          return [etaLine(1.3), etaLine(2)];
        }""")
        self.assertIn("scaling 1.30→1 workers", lines[0])
        self.assertIn("scaling 2→1 workers", lines[1])

    def test_ceiling_proven_loss_explains_its_proof(self):
        facts = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.recent_finalizations[0]={
            ...branch.data.recent_finalizations[0],outcome:'loss',loss_proof:'ceiling_above_budget',budget:3,ceiling:3.25,
            ceiling_numerator:26,ceiling_denominator:8,wall_time_millis:374529,
          };
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          const card=document.querySelector('[data-grid-key="finalizations"] .card');
          return [...card.querySelectorAll('.stat-line > span')].map(span=>span.innerText);
        }""")
        self.assertIn("ERD lower bound 3.250 26/8", facts)
        self.assertIn("exceeds budget 3", facts)
        self.assertIn("6m", facts)
        self.assertNotIn("374,529 ms", facts)
        self.page.set_viewport_size({"width": 375, "height": 800})
        self.assertLessEqual(*self.page.evaluate(
            "() => [document.documentElement.scrollWidth,"
            "document.documentElement.clientWidth]"))

    def test_exact_finalization_shows_recorded_solution(self):
        text = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.recent_finalizations[0]={
            ...branch.data.recent_finalizations[0],
            best_guess:'cigar',
            best_erd:1.875,
          };
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          return document.querySelector('#report').innerText;
        }""")
        self.assertIn("solved CIGAR 1.875", text)
        self.assertNotIn("solution not recorded", text)

    def test_finalization_shows_best_first_scheduling_evidence(self):
        text = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.recent_finalizations[0]={
            ...branch.data.recent_finalizations[0],
            winner_best_first_rank:46,
            winner_republish_count:1,
            candidates_completed_before_winner:4900,
            weakest_best_first_rank_before_winner:7795,
            republished_candidate_count:5305,
            max_candidate_republish_count:3,
          };
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          return document.querySelector('#report').innerText;
        }""")
        self.assertIn("winner ranked 46", text)
        self.assertIn("4,900\u00a0candidates completed first", text)
        self.assertIn("weakest of them ranked 7,795", text)
        self.assertIn("winner republished 1\u00d7", text)
        self.assertIn("5,305 (up to 3\u00d7 each)", text)

    def test_finalization_omits_scheduling_evidence_when_unrecorded(self):
        text = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.recent_finalizations[0]={
            ...branch.data.recent_finalizations[0],
            winner_best_first_rank:null,
            republished_candidate_count:0,
          };
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          return document.querySelector('#report').innerText;
        }""")
        self.assertNotIn("winner ranked", text)

    def test_finalization_omits_comparisons_without_a_winner_rank(self):
        text = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.recent_finalizations[0]={
            ...branch.data.recent_finalizations[0],
            winner_best_first_rank:null,
            candidates_completed_before_winner:4900,
            weakest_best_first_rank_before_winner:7795,
            republished_candidate_count:12,
            max_candidate_republish_count:2,
          };
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          return document.querySelector('#report').innerText;
        }""")
        self.assertIn("12 (up to", text)
        self.assertNotIn("candidates completed first", text)
        self.assertNotIn("weakest of them ranked", text)

    def test_finalization_spine_and_solved_word_agree_on_the_answer_notch(self):
        # A structured spine (what collect_branch_report now emits) must mark
        # the same word the "solved" line marks -- not one marked and the other
        # bare, which is the inconsistency a flat-string spine caused.
        self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.recent_finalizations[0]={
            ...branch.data.recent_finalizations[0],
            spine:[{word:'slate',pattern:'g----',word_is_answer:false},
                   {word:'crane',pattern:'-----',word_is_answer:true}],
            best_guess:'crane',
            best_guess_is_answer:true,
            best_erd:1.875,
          };
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
        }""")
        card = self.page.locator(
            "section:has-text('Recent finalizations') .card"
        ).first
        self.assertIn("SLATE", card.inner_text())
        self.assertIn("solved CRANE 1.875", card.inner_text())
        # The spine's CRANE and the solved CRANE are both marked; SLATE, which
        # is not in the answer set, is not.
        words = card.locator(".word")
        self.assertEqual(
            [self.answer_notch(words.nth(index)) for index in range(words.count())],
            [False, True, True],
        )

    def test_queue_card_omits_the_spine_block_for_a_root_branch(self):
        # A root-level branch (no source word/pattern, no stored spine) now
        # gets spine: [] from the backend instead of spine: null -- an empty
        # array is truthy, so the card must check length, not presence, or
        # it appends a childless, still-margined .tiles div.
        tiles_count = self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view/queue')).json();
          report.data.rows=[{...report.data.rows[0],spine:[]}];
          applyReport(report,null,{...__reportClient.getState(),kind:'queue'});
          return document.querySelectorAll('.card .tiles').length;
        }""")
        self.assertEqual(tiles_count, 0)

    def test_old_epoch_finalizations_are_marked_historical(self):
        self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          const activeEpoch=branch.sources.queue.epoch;
          branch.data.recent_finalizations=[
            {...branch.data.recent_finalizations[0], epoch:activeEpoch},
            {...branch.data.recent_finalizations[1], epoch:activeEpoch-1},
          ];
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
        }""")
        cards = self.page.locator("section:has-text('Recent finalizations') .card")
        self.assertNotIn("Historical", cards.nth(0).inner_text())
        self.assertNotIn("historical", cards.nth(0).get_attribute("class"))
        self.assertIn("Historical", cards.nth(1).inner_text())
        self.assertIn("historical", cards.nth(1).get_attribute("class"))

    def test_branch_identity_is_content_and_spine_is_reached_via(self):
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("section:has-text('Identity')")
        identity = self.page.locator(
            "section:has-text('Identity')"
        ).first.inner_text()
        # Identity is the content branch: its @-reference and word count.
        # Budget is not part of branch_key, so it does not appear here.
        self.assertIn("@1111", identity)
        self.assertIn("words", identity)
        self.assertIn("8", identity)
        self.assertNotIn("budget", identity)
        # The spine is not the identity: absent from the top meta line, shown
        # only under "Reached via".
        meta_spans = self.page.locator(".report-meta > span").all_inner_texts()
        self.assertFalse(any("RAISE" in text for text in meta_spans))
        reached = self.page.locator(
            "section:has-text('Reached via')"
        ).inner_text()
        self.assertIn("RAISE", reached)
        copy_button = self.page.locator(
            "section:has-text('Reached via') button:has-text('Copy spine')"
        )
        self.assertTrue(copy_button.is_visible())
        self.page.evaluate("""() => {
          Object.defineProperty(navigator, 'clipboard', {
            configurable: true, value: undefined,
          });
          if (navigator.clipboard !== undefined)
            throw new Error('clipboard stub did not take effect');
          window.__copiedText = null;
          document.execCommand = command => {
            if (command !== 'copy') return false;
            window.__copiedText = document.activeElement.value;
            return true;
          };
        }""")
        copy_button.click()
        self.page.wait_for_selector(
            "section:has-text('Reached via') button:has-text('Copied')"
        )
        copied_text = self.page.evaluate("() => window.__copiedText")
        self.assertEqual(copied_text, "RAISE -----")

    def test_copy_spine_falls_back_when_clipboard_rejects(self):
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("section:has-text('Reached via')")
        copy_button = self.page.locator(
            "section:has-text('Reached via') button:has-text('Copy spine')"
        )
        self.page.evaluate("""() => {
          Object.defineProperty(navigator, 'clipboard', {
            configurable: true,
            value: { writeText: () => Promise.reject(new Error('denied')) },
          });
          window.__copiedText = null;
          document.execCommand = command => {
            if (command !== 'copy') return false;
            window.__copiedText = document.activeElement.value;
            return true;
          };
        }""")
        copy_button.click()
        self.page.wait_for_selector(
            "section:has-text('Reached via') button:has-text('Copied')"
        )
        copied_text = self.page.evaluate("() => window.__copiedText")
        self.assertEqual(copied_text, "RAISE -----")

    def test_branch_reference_matches_hide_filters_and_view(self):
        self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          applyReport({
            ...report,
            report_kind:'branch_reference_matches',
            data:{branch_reference:'aaaa',candidates:[
              {branch_reference:'aaaa3c008711',answer_count:3,
               answer_preview:['audio','avoid','among'],spine:null},
            ]},
          },null,{...__reportClient.getState(),branch_target:'@aaaa'});
        }""")
        self.assertTrue(self.page.locator("details.filters").is_hidden())

    def test_matching_branches_draw_their_answer_preview_as_words(self):
        """The preview names answer words, and a word is drawn rather than
        spelled -- unpatterned, since none of them was ever played."""
        result = self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          applyReport({
            ...report,
            report_kind:'branch_reference_matches',
            data:{branch_reference:'aaaa',candidates:[
              {branch_reference:'aaaa3c008711',answer_count:9,
               answer_preview:['audio','avoid','among'],
               spine:[{word:'raise',pattern:'-----'}]},
            ]},
          },null,{...__reportClient.getState(),branch_target:'@aaaa'});
          const card=document.querySelector('#report .card');
          const marks=node=>{const text=node.cloneNode(true);
            text.querySelectorAll('.word').forEach(word=>word.remove());
            return text.textContent;};
          return {words:[...card.querySelectorAll('.stat-line .word')]
                          .map(node=>node.dataset.spine),
                  blankTiles:card.querySelectorAll('.stat-line .letter.blank').length,
                  notched:card.querySelectorAll('.stat-line .word.is-answer').length,
                  marks:[...card.querySelectorAll('.word-list > span')].map(marks)};
        }""")
        # Drawn rather than spelled: each previewed word is a tile element,
        # which is what a text list would have none of.
        self.assertEqual(result["words"], ["AUDIO", "AVOID", "AMONG"])
        self.assertEqual(result["blankTiles"], 15)
        # Every word a preview names is one of the branch's own answers, so
        # every one of them carries the answer notch.
        self.assertEqual(result["notched"], 3)
        # Punctuated as a list: a gap alone is how a spine separates its
        # guesses, and these words are a set, not a line of play.  Three shown
        # of nine, so the last one trails the ellipsis that says so.
        self.assertEqual(result["marks"], [",", ",", "\u2026"])

    def test_a_branch_report_has_the_same_sections_in_either_layout(self):
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("section:has-text('Identity')")
        flat = self.page.locator("section > h2").all_inner_texts()
        self.page.locator("#layout-tree").click()
        self.page.wait_for_selector("ul.response-tree > li > details")
        self.assertEqual(self.page.locator("section > h2").all_inner_texts(), flat)
        # The Identity section names the branch, so the meta subtitle omits it.
        self.assertEqual(self.page.locator(".report-meta .word").count(), 0)

    def test_finalization_spines_and_pager_range_render(self):
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("text=Recent finalizations")
        section = self.page.locator("section:has-text('Recent finalizations')")
        text = section.inner_text()
        # Each finalization discloses the spine that reached this answer set.
        self.assertIn("CRIMP", text)
        self.assertIn("DUCHY", text)
        self.assertIn("WRUNG", text)
        # 3 shown, fewer than a full (default 10) page -> both Prev and Next
        # are dead ends; the total is an exact COUNT(*) at query time.
        self.assertIn("Showing 3 of 3 total", text)
        self.assertTrue(section.locator("button:has-text('Prev')").is_disabled())
        self.assertTrue(section.locator("button:has-text('Next')").is_disabled())

    def test_finalization_pager_enables_next_when_a_full_page_is_returned(self):
        # Next's enabled state is a "did a full page come back" heuristic,
        # not a comparison against finalization_total_count: that count is
        # itself a live, moving target (see the cursor-stability queue-layer
        # tests), so it can't be trusted to say whether more rows exist.
        self.apply_branch_target("RAISE .....")
        self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          const base=branch.data.recent_finalizations[0];
          branch.data.recent_finalizations=Array.from({length:10},(_,i)=>({
            ...base, finalization_id:100+i, recorded_at:1000-i,
          }));
          branch.data.finalization_total_count=17;
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
        }""")
        section = self.page.locator("section:has-text('Recent finalizations')")
        self.assertIn("Showing 10 of 17 total", section.inner_text())
        self.assertTrue(section.locator("button:has-text('Prev')").is_disabled())
        self.assertFalse(section.locator("button:has-text('Next')").is_disabled())

    def test_finalization_pager_next_advances_cursor_and_url(self):
        self.apply_branch_target("RAISE .....")
        self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          const base=branch.data.recent_finalizations[0];
          branch.data.recent_finalizations=Array.from({length:10},(_,i)=>({
            ...base, finalization_id:100+i, recorded_at:1000-i,
          }));
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
        }""")
        section = self.page.locator("section:has-text('Recent finalizations')")
        section.locator("button:has-text('Next')").click()
        # The cursor is anchored to the last row actually shown (recorded_at
        # 991, finalization_id 109), not a row count -- that's what keeps a
        # page stable while the swarm keeps appending finalizations.
        self.assertIn("finalization_cursor=after:991:109", unquote(self.page.url))
        # The click's own state update lands synchronously (asserted above);
        # the re-render only lands once the follow-up fetch resolves.  The
        # fixture server ignores query params, so its response reverts the
        # patched 10 rows back to the 3-row fixture: wait on the whole
        # post-fetch sentence, not a fragment like "of 3" that the patched
        # "Showing 10 of 3 total" already satisfies before the fetch lands.
        self.page.wait_for_function(
            "() => document.querySelector('#report')"
            ".innerText.includes('Showing 3 of 3 total')"
        )
        self.assertFalse(section.locator("button:has-text('Prev')").is_disabled())

    def test_erd_and_bounds_round_in_cache_and_hotspot_views(self):
        result = self.page.evaluate("""async () => {
          const out={};
          const cache=await (await fetch('/api/view/cache')).json();
          cache.data.recent_rows[0].best_erd=2.793103449275866;cache.data.recent_rows[0].ceiling=2.0000000009999996;
          applyReport(cache,null,{...__reportClient.getState(),kind:'cache'});
          out.cache=document.querySelector('#report').innerText;
          const hot=await (await fetch('/api/view/hotspots')).json();
          hot.data.rows=[{row_id:'r1',branch_reference:'abcd1234ef00',best_erd:2.517241380310347,answer_count:33}];
          applyReport(hot,null,{...__reportClient.getState(),kind:'hotspots'});
          out.hotspot=document.querySelector('#report').innerText;
          return out;
        }""")
        self.assertIn("2.793", result["cache"])
        self.assertNotIn("2.793103449275866", result["cache"])
        self.assertIn("2.000", result["cache"])
        self.assertIn("2.517", result["hotspot"])
        self.assertNotIn("2.517241380310347", result["hotspot"])

    def test_finalization_outcomes_and_cut_reuse_are_distinct(self):
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("text=Recent finalizations")
        self.assertEqual(self.page.locator(".outcome-exact").count(), 1)
        self.assertEqual(self.page.locator(".outcome-cut").count(), 2)
        self.assertEqual(self.page.locator(".outcome-loss").count(), 1)
        self.assertIn("Cut-reuse misses", self.page.locator("#report").inner_text())

    def test_cut_reuse_miss_card_shows_the_full_record(self):
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("text=Cut-reuse misses")
        text = self.page.locator("section:has-text('Cut-reuse misses')").inner_text()
        # The fixture row has budget 5, wanted_ceiling null (an exact-required
        # caller), available_bound 2.2 at budget 4, and epoch 4 -- all of it
        # should render, not just available_bound/available_budget.
        self.assertIn("budget 5", text)
        self.assertIn("wanted exact", text)
        self.assertIn("available ERD bound 2.200", text)
        self.assertIn("at budget 4", text)
        self.assertIn("epoch 4", text)

    def test_focused_page_size_select_survives_a_poll_refresh(self):
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("text=Recent finalizations")
        select = self.page.locator("section:has-text('Recent finalizations') select")
        select.click()
        select.evaluate("(el) => el.dataset.testMarker = 'still-here'")
        # A poll refresh while the select has focus must not tear out and
        # rebuild the branch section -- there is no DOM state that lets a
        # native <select>'s open dropdown survive its element being replaced.
        self.page.evaluate("async () => { await window.__reportClient.fetchReport(); }")
        self.assertEqual(select.get_attribute("data-test-marker"), "still-here")
        self.assertTrue(select.evaluate("(el) => el === document.activeElement"))

    def test_focused_tree_summary_survives_a_poll_refresh(self):
        self.page.locator("[data-kind=queue]").click()
        self.page.locator("#layout-tree").click()
        self.page.wait_for_selector(".tree details summary")
        summary = self.page.locator(".tree details summary").first
        summary.click()
        self.assertTrue(summary.evaluate("(el) => el === document.activeElement"))
        summary.evaluate("(el) => el.dataset.testMarker = 'still-here'")
        self.page.evaluate("async () => { await window.__reportClient.fetchReport(); }")
        self.assertEqual(summary.get_attribute("data-test-marker"), "still-here")
        self.assertTrue(summary.evaluate("(el) => el === document.activeElement"))

    def test_navigation_rerenders_even_with_a_stale_focused_control(self):
        # sameView polls skip their visual apply while focus sits on a
        # select/input/textarea/summary (verified above); a real navigation
        # must always render regardless, since replacing the old view is the
        # point.  Drive it through setState directly rather than a Playwright
        # click, which would itself move focus off the summary and mask the
        # bug this guards against.
        self.page.locator("[data-kind=queue]").click()
        self.page.locator("#layout-tree").click()
        self.page.wait_for_selector(".tree details summary")
        summary = self.page.locator(".tree details summary").first
        summary.click()
        self.assertTrue(summary.evaluate("(el) => el === document.activeElement"))
        self.page.evaluate(
            "() => __reportClient.setState({...__reportClient.getState(), kind:'workers', tree:false})"
        )
        self.page.wait_for_selector("text=workers report")

    def test_active_text_selection_survives_a_poll_refresh(self):
        # A poll refresh must not collapse a selection in progress: on
        # iPhone, a long-press selection has to survive until the Copy tap
        # lands, and replaceChildren silently drops it if the report
        # re-renders underneath the user's finger.
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("section:has-text('Reached via') .word")
        section = self.page.locator("section:has-text('Reached via')").first
        section.evaluate("(el) => el.dataset.testMarker = 'still-here'")
        self.page.evaluate("""() => {
          const word = document.querySelector("section .tiles .word");
          const range = document.createRange();
          range.selectNodeContents(word);
          const selection = getSelection();
          selection.removeAllRanges(); selection.addRange(range);
        }""")
        self.page.evaluate("async () => { await window.__reportClient.fetchReport(); }")
        self.assertEqual(section.get_attribute("data-test-marker"), "still-here")
        self.assertFalse(self.page.evaluate("() => getSelection().isCollapsed"))

    def test_finalization_page_size_selector_changes_limit_and_resets_cursor(self):
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("text=Recent finalizations")
        section = self.page.locator("section:has-text('Recent finalizations')")
        section.locator("select").select_option("25")
        self.assertIn("limit=25", self.page.url)
        self.assertNotIn("finalization_cursor=", self.page.url)

    def test_semantic_change_highlights_matching_identity_only(self):
        classes = self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view/queue')).json();
          applyReport(report,null,{...__reportClient.getState(),kind:'queue'});
          const changed=structuredClone(report);changed.data.rows[1].completed_candidate_count++;
          applyReport(changed,report,{...__reportClient.getState(),kind:'queue'});
          return [...document.querySelectorAll('[data-identity]')].map(n=>[n.dataset.identity,n.className]);
        }""")
        highlighted = [identity for identity, class_name in classes if "flash-improved" in class_name]
        self.assertEqual(highlighted, ["02"])

    def test_semantic_change_highlights_tree_branch_cache_and_hotspot_identities(self):
        classes = self.page.evaluate("""async () => {
          const state=__reportClient.getState(),result={};
          const tree=await (await fetch('/api/view?tree=1')).json(),changedTree=structuredClone(tree);
          changedTree.data.nodes[1].completed_candidate_count++;
          applyReport(changedTree,tree,{...state,tree:true});
          result.tree=document.querySelector('[data-identity="raise:-----/alibi:y----"]').className;

          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.workers=[{worker_id:'worker-12',updated_at:990,is_live:true,branch_key_hex:'01',branch_reference:'111111111111',current_candidate:'crane',current_max_guess_depth:2,nodes_per_second:10}];
          const changedBranch=structuredClone(branch);changedBranch.data.workers[0].current_candidate='slate';
          applyReport(changedBranch,branch,{...state,branch_target:'RAISE .....'});
          result.branch=document.querySelector('[data-identity="worker-12"]').className;
          const deadBranch=structuredClone(branch);deadBranch.data.workers[0].is_live=false;
          applyReport(deadBranch,branch,{...state,branch_target:'RAISE .....'});
          result.deadWorker=document.querySelector('[data-identity="worker-12"]').className;
          const heartbeatOnly=structuredClone(branch);heartbeatOnly.data.workers[0].updated_at=995;heartbeatOnly.data.workers[0].nodes_per_second=99;
          applyReport(heartbeatOnly,branch,{...state,branch_target:'RAISE .....'});
          result.heartbeatWorker=document.querySelector('[data-identity="worker-12"]').className;
          const switchedBranch=structuredClone(branch);switchedBranch.data.workers[0].branch_key_hex='02';switchedBranch.data.workers[0].branch_reference='222222222222';
          applyReport(switchedBranch,branch,{...state,branch_target:'RAISE .....'});
          result.switchedWorker=document.querySelector('[data-identity="worker-12"]').className;

          const cache=await (await fetch('/api/view/cache')).json(),changedCache=structuredClone(cache);
          cache.data.recent_rows[0].cache_state='missing';changedCache.data.recent_rows[0].cache_state='exact';
          applyReport(changedCache,cache,{...state,kind:'cache'});
          result.cache=document.querySelector('[data-identity="01"]').className;

          const hotspots=await (await fetch('/api/view/hotspots')).json(),changedHotspots=structuredClone(hotspots);
          changedHotspots.data.rows[0].cut_reuse_miss_count++;
          applyReport(changedHotspots,hotspots,{...state,kind:'hotspots'});
          result.hotspot=document.querySelector('[data-identity="cut-reuse:0a1b"]').className;
          return result;
        }""")
        self.assertIn("flash-improved", classes["tree"])
        self.assertIn("flash-improved", classes["branch"])
        self.assertIn("flash-changed", classes["deadWorker"])
        self.assertNotIn("flash", classes["heartbeatWorker"])
        self.assertIn("flash-improved", classes["switchedWorker"])
        self.assertNotIn("flash-changed", classes["switchedWorker"])
        self.assertIn("flash-improved", classes["cache"])
        self.assertIn("flash-changed", classes["hotspot"])

    def test_generated_time_tick_does_not_flash(self):
        count = self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view/queue')).json();
          const tick=structuredClone(report);tick.generated_at++;
          applyReport(tick,report,{...__reportClient.getState(),kind:'queue'});
          return document.querySelectorAll('.flash-changed,.flash-improved').length;
        }""")
        self.assertEqual(count, 0)

    def test_sticky_order_survives_reordering_and_finalizing_state(self):
        identities = self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view/queue')).json();
          applyReport(report,null,{...__reportClient.getState(),kind:'queue'});
          const reordered=structuredClone(report);reordered.data.rows.reverse();reordered.data.rows[2].branch_status='finalizing';
          applyReport(reordered,report,{...__reportClient.getState(),kind:'queue'});
          return [...document.querySelectorAll('[data-identity]')].map(n=>n.dataset.identity);
        }""")
        self.assertEqual(identities, ["01", "02", "03", "04"])

    def test_tree_collapse_and_browser_back_survive_poll(self):
        self.page.locator("[data-kind=queue]").click()
        self.page.locator("#layout-tree").click()
        details = self.page.locator(".tree > li.word-group > details").first
        details.locator("summary").click()
        self.assertIsNotNone(details.get_attribute("open"))
        details.locator("summary").click()
        self.assertIsNone(details.get_attribute("open"))
        self.page.evaluate("__reportClient.fetchReport()")
        self.page.wait_for_timeout(100)
        self.assertIsNone(self.page.locator(".tree > li.word-group > details").first.get_attribute("open"))
        self.page.go_back()
        self.assertIn("kind=queue", self.page.url)

    def test_tree_open_rows_survive_a_reload(self):
        def with_children(route):
            report = route.fetch().json()
            if report["data"].get("nodes"):
                report["data"]["nodes"][0].update(has_children=True, child_count=1)
            route.fulfill(json=report)

        self.page.route("**/api/view/queue?*tree=1*", with_children)
        self.page.locator("[data-kind=queue]").click()
        self.page.locator("#layout-tree").click()
        group = self.page.locator(".tree > li.word-group > details").first
        group.locator("> summary").click()
        branch = group.locator("details.tree-branch").first
        branch.locator("> summary").click()
        self.page.wait_for_timeout(100)
        self.page.reload()
        group = self.page.locator(".tree > li.word-group > details").first
        group.wait_for()
        self.assertIsNotNone(group.get_attribute("open"))
        branch = group.locator("details.tree-branch").first
        self.assertIsNotNone(branch.get_attribute("open"))
        # Folding a row is remembered as well: it must not reopen.
        group.locator("> summary").click()
        self.page.wait_for_timeout(100)
        self.page.reload()
        group = self.page.locator(".tree > li.word-group > details").first
        group.wait_for(state="attached")
        self.assertIsNone(group.get_attribute("open"))

    def test_disconnect_preserves_data_and_recovers(self):
        original = self.page.locator("#report").inner_text()
        self.page.route("**/api/view**", lambda route: route.abort())
        self.page.evaluate("__reportClient.fetchReport()")
        self.page.evaluate("__reportClient.fetchReport()")
        self.page.wait_for_timeout(100)
        chip = self.page.locator("#connection")
        self.assertIn("disconnected", chip.get_attribute("class") or "")
        self.assertIn("offline", chip.inner_text())
        self.assertEqual(self.page.locator("#report").inner_text(), original)
        self.page.unroute("**/api/view**")
        self.page.evaluate("__reportClient.fetchReport()")
        self.page.wait_for_timeout(100)
        self.assertNotIn("disconnected", chip.get_attribute("class") or "")
        self.assertEqual(chip.inner_text(), "●")

    def test_poll_retries_a_stalled_request_after_timeout(self):
        result = self.page.evaluate("""async () => {
          const realFetch = window.fetch;
          const report = await (await realFetch('/api/view')).json();
          const realNow = Date.now;
          const resolutions = [];
          let calls = 0;
          let firstRequestAborted = false;
          window.fetch = (_url, options) => new Promise(resolve => {
            calls += 1;
            resolutions.push(resolve);
            if (calls === 1) {
              options.signal.addEventListener('abort', () => {
                firstRequestAborted = true;
              });
            }
          });
          const first = __reportClient.fetchReport();
          await Promise.resolve();
          Date.now = () => realNow() + 61000;
          const second = __reportClient.fetchReport();
          const callsBeforeResolution = calls;
          for (const resolve of resolutions) {
            resolve(new Response(JSON.stringify(report), {
              status: 200,
              headers: {'Content-Type': 'application/json'},
            }));
          }
          await Promise.all([first, second]);
          window.fetch = realFetch;
          Date.now = realNow;
          return {callsBeforeResolution, firstRequestAborted};
        }""")
        self.assertEqual(result["callsBeforeResolution"], 2)
        self.assertTrue(result["firstRequestAborted"])

    def test_branch_view_pins_branch_target_to_its_spine(self):
        # Navigating by a queue reference resolves once; the client then pins
        # the view to the branch's spine so later polls never depend on the
        # reference (which 404s after finalization).
        self.page.goto(self.base_url + "?branch_target=@0123456789ab")
        self.page.wait_for_selector("text=branch report")
        self.page.wait_for_function(
            "() => __reportClient.getState().branch_target === 'raise -----'"
        )
        self.assertIn("branch_target=raise", self.page.url)
        self.assertNotIn("0123456789ab", self.page.url)
        self.assertEqual(self.page.locator("#branch-target-input").input_value(), "raise -----")

    def test_filter_change_leaves_typed_branch_target_untouched(self):
        # A spine typed but not applied stays uncommitted; toggling a
        # filter applies against the current view, never navigating to the typed
        # text nor erasing it from the box.
        self.page.goto(self.base_url)
        self.page.wait_for_selector("h1")
        self.page.locator("#branch-target-input").fill("CRANE")
        self.page.locator("details.filters").evaluate("node => node.open = true")
        # The overview offers only the stages it reports on, so the filter
        # change is made with one of those.
        self.page.locator('[data-branch-status][value="finalizing"]').uncheck()
        self.page.wait_for_function(
            "() => !__reportClient.getState().branch_status.includes('finalizing')"
        )
        self.assertEqual(
            self.page.evaluate("() => __reportClient.getState().branch_target"), ""
        )
        self.assertNotIn("CRANE", self.page.url)
        self.assertEqual(self.page.locator("#branch-target-input").input_value(), "CRANE")

    def test_view_fields_appear_only_where_the_kind_can_use_them(self):
        self.page.locator("[data-kind=hotspots]").click()
        self.page.wait_for_function(
            "() => __reportClient.getState().kind === 'hotspots'"
        )
        self.page.locator("details.filters").evaluate("node => node.open = true")
        self.assertFalse(self.page.locator("#by-field").is_hidden())
        self.assertFalse(self.page.locator("#epoch-field").is_hidden())
        self.assertFalse(self.page.locator("#since-seconds-field").is_hidden())
        self.assertTrue(self.page.locator("#sort-field").is_hidden())
        self.page.locator("[data-kind=cache]").click()
        self.page.wait_for_function(
            "() => __reportClient.getState().kind === 'cache'"
        )
        self.assertTrue(self.page.locator("#filters-group").is_hidden())
        self.assertTrue(self.page.locator("#sort-field").is_hidden())
        # The source view keeps the filter group for its own state filter and
        # drops the branch-shaped half of it; which controls it offers is
        # pinned by test_sources_controls_offer_source_axes_not_branch_ones.
        self.page.locator("[data-kind=openers]").click()
        self.page.wait_for_function(
            "() => __reportClient.getState().kind === 'openers'"
        )
        self.assertFalse(self.page.locator("#filters-group").is_hidden())
        self.assertTrue(self.page.locator("#branch-filters").is_hidden())
        self.assertFalse(self.page.locator("#limit-field").is_hidden())
        # The control pages this view rather than capping it, and says so.
        self.assertEqual(self.page.locator("#limit-label").inner_text(),
                         "Words per page")

    def test_word_report_sort_only_offers_options_the_server_accepts(self):
        # A word report's sort is restricted server-side to size/workers/
        # priority (validate_report_request); age/nodes/slowest would
        # silently bounce back to "default" with no explanation if offered,
        # and iOS Safari's native picker ignores "hidden" on <option> — so
        # the invalid ones, and the meaningless blank "default", must be
        # absent from the DOM entirely, not just hidden.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("text=word report")
        values = self.page.eval_on_selector_all(
            "#sort option", "options => options.map(o => o.value)"
        )
        self.assertEqual(values, ["size", "workers", "priority"])
        self.assertEqual(self.page.evaluate("__reportClient.getState().sort"), "size")
        self.page.locator("[data-kind=queue]").click()
        self.page.wait_for_function("() => __reportClient.getState().kind === 'queue'")
        self.assertEqual(
            self.page.eval_on_selector_all("#sort option", "options => options.map(o => o.value)"),
            ["", "age", "size", "workers", "priority", "nodes", "slowest"],
        )
        # Every option names what it orders by; none is labelled "default"
        # alone, which names no field a reader could sort on.
        labels = self.page.eval_on_selector_all(
            "#sort option", "options => options.map(o => o.textContent)"
        )
        self.assertEqual(labels[0], "worked first, then priority (default)")
        self.assertNotIn("default", labels[1:])

    def test_every_opener_sort_option_reaches_the_request(self):
        """Picking a sort must ask the server for that sort.

        Menu values and server sort keys are separate lists, and every step
        between them absorbs a mismatch: an empty value is dropped from the
        query string, `collect_opener_report` substitutes "completed" for a
        falsy sort, and `_sorted_openers` reads its dispatch table with `.get`
        and leaves the rows alone when the lookup misses.  A menu option the
        request never carries therefore renders a successful report in some
        other order, which is what the ERD option did while its value was "".

        Asserting the option values against the server's tables catches a
        renamed key but not a dropped one, so this drives each option through
        the control a reader actually uses and reads the URL the client builds
        from it.
        """
        self.page.locator("[data-kind=openers]").click()
        self.page.wait_for_function(
            "() => __reportClient.getState().kind === 'openers'"
        )
        self.page.locator("details.filters").evaluate("node => node.open = true")
        values = self.page.eval_on_selector_all(
            "#sort option", "options => options.map(o => o.value)"
        )
        self.assertIn("erd", values)
        for value in values:
            with self.subTest(sort=value):
                self.page.select_option("#sort", value)
                self.page.wait_for_function(
                    "value => __reportClient.getState().sort === value",
                    arg=value,
                )
                request_url = self.page.evaluate(
                    "() => buildAPIURL(parsePageState({search: location.search}))"
                )
                self.assertIn(f"sort={value}", request_url)
                self.assertIn(f"sort={value}", self.page.url)

    def test_every_opener_group_by_option_reaches_the_request(self):
        self.page.locator("[data-kind=openers]").click()
        self.page.wait_for_function(
            "() => __reportClient.getState().kind === 'openers'"
        )
        self.page.locator("details.filters").evaluate("node => node.open = true")
        values = self.page.eval_on_selector_all(
            "#group-by option", "options => options.map(o => o.value)"
        )
        for value in values:
            with self.subTest(group_by=value):
                self.page.select_option("#group-by", value)
                self.page.wait_for_function(
                    "value => __reportClient.getState().group_by === value",
                    arg=value,
                )
                request_url = self.page.evaluate(
                    "() => buildAPIURL(parsePageState({search: location.search}))"
                )
                self.assertIn(f"group_by={value}", request_url)

    def test_opener_erd_sort_is_dropped_by_views_that_reject_it(self):
        # `erd` is an opener-only sort, so it must join the set line 500's
        # normalization clears on the way to another view.  The empty-string
        # spelling was filtered out of that set by its own falsiness, which
        # left the reset with nothing to do.
        self.page.locator("[data-kind=openers]").click()
        self.page.wait_for_function(
            "() => __reportClient.getState().kind === 'openers'"
        )
        self.page.locator("details.filters").evaluate("node => node.open = true")
        self.page.select_option("#sort", "erd")
        self.page.wait_for_function(
            "() => __reportClient.getState().sort === 'erd'"
        )
        self.page.locator("[data-kind=queue]").click()
        self.page.wait_for_function(
            "() => __reportClient.getState().kind === 'queue'"
        )
        self.assertEqual(self.page.evaluate("__reportClient.getState().sort"), "")
        self.assertNotIn("sort=erd", self.page.url)

    def test_refresh_popover_toggles_open_and_closed(self):
        self.assertEqual(self.page.locator(".conn-wrap.open").count(), 0)
        self.page.locator("#connection").click()
        self.assertEqual(self.page.locator(".conn-wrap.open").count(), 1)
        self.page.keyboard.press("Escape")
        self.assertEqual(self.page.locator(".conn-wrap.open").count(), 0)

    def test_source_error_banner_shows_a_failed_source(self):
        result = self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view')).json();
          report.sources.queue.error='database is locked';
          applyReport(report,null,__reportClient.getState());
          return document.querySelector('.source-error-banner')?.textContent||null;
        }""")
        self.assertEqual(result, "queue unavailable: database is locked")

    def test_source_error_banner_absent_on_a_healthy_report(self):
        self.page.wait_for_selector(".report-meta")
        self.assertEqual(self.page.locator(".source-error-banner").count(), 0)

    def test_unresolvable_reference_reports_error_not_a_fake_report(self):
        self.page.route(
            "**/api/view**",
            lambda route: route.fulfill(
                status=404, content_type="application/json",
                body='{"error":{"kind":"not_found","message":"branch reference @dead not found"}}',
            ),
        )
        self.page.evaluate(
            "__reportClient.setState({...__reportClient.getState(),kind:'auto',branch_target:'@dead'})"
        )
        self.page.wait_for_selector("#report .error")
        self.assertIn("not found", self.page.locator("#report .error").inner_text())
        self.page.unroute("**/api/view**")

    def grid_script(self, body):
        return "async () => {" + GRID_SCRIPT_HELPERS + body + "}"

    def two_column_overview(self):
        """A viewport where the branch grid lays out in exactly two columns."""
        self.page.set_viewport_size({"width": 500, "height": 1400})
        self.page.wait_for_selector(".grid > [data-identity]")
        columns = self.page.evaluate(
            "() => getComputedStyle(document.querySelector('.grid'))"
            ".gridTemplateColumns.split(' ').filter(Boolean).length"
        )
        self.assertEqual(columns, 2)

    def test_held_completion_keeps_its_place_in_an_imposed_sort(self):
        """A finished branch is held where its size puts it, not at the end.

        The hold is added after the server has ordered its rows, so appending
        it would drop the largest branch below every smaller one still running.
        """
        result = self.page.evaluate(self.grid_script("""
          const base=await overviewReport();
          const sorted={...__reportClient.getState(),sort:'size'};
          const sized=(names,counts)=>{
            const report=namedBranches(base,names);
            report.data.branches.forEach((row,index)=>{row.answer_count=counts[index];});
            return report;
          };
          const identities=()=>[...document.querySelectorAll(
            '[data-grid-key="branches"] > [data-identity]')]
            .map(node=>node.dataset.identity);
          const all=sized(['big','mid','small'],[100,50,10]);
          all.data.branches[0].branch_status='finalizing';
          const departed=sized(['mid','small'],[50,10]);
          applyReport(all,null,sorted);await settled();
          applyReport(departed,all,sorted);await settled();
          const card=document.querySelector('[data-identity="big"]');
          return {order:identities(),className:card?card.className:null};
        """))
        self.assertEqual(result["order"], ["big", "mid", "small"])
        self.assertIn("recently-completed", result["className"])

    def test_overview_sort_menu_names_its_unsorted_default(self):
        """Choosing a sort must be reversible, so the packing is an option too."""
        self.page.locator("details.filters").evaluate("node => node.open = true")
        labels = self.page.eval_on_selector_all(
            "#sort option", "options => options.map(o => o.textContent)"
        )
        self.assertEqual(labels[0], "unsorted (default)")
        self.assertIn("# of answers", labels)
        self.assertEqual(
            self.page.evaluate("() => __reportClient.getState().sort"), ""
        )
        self.page.select_option("#sort", "size")
        self.page.wait_for_function(
            "() => __reportClient.getState().sort === 'size'"
        )
        self.page.select_option("#sort", "")
        self.page.wait_for_function("() => __reportClient.getState().sort === ''")

    def test_overview_follows_an_imposed_sort_instead_of_its_packing(self):
        """Packing holds each card's place, so it answers only for the default.

        The server has already ordered the rows for an imposed sort, so the
        grid must read in the order it was sent rather than the one the cards
        happen to be sitting in.
        """
        order = self.page.evaluate(self.grid_script("""
          const base=await overviewReport();
          const identities=()=>[...document.querySelectorAll(
            '[data-grid-key="branches"] > [data-identity]')]
            .map(node=>node.dataset.identity);
          const packed={...__reportClient.getState(),sort:''};
          const sorted={...__reportClient.getState(),sort:'size'};
          const first=namedBranches(base,['A','B','C']);
          const reordered=namedBranches(base,['C','A','B']);
          applyReport(first,null,packed);await settled();
          applyReport(reordered,first,packed);await settled();
          const held=identities();
          applyReport(first,null,sorted);await settled();
          applyReport(reordered,first,sorted);await settled();
          return {held,followed:identities()};
        """))
        # Default order: the cards keep the places the packing gave them.
        self.assertEqual(order["held"], ["A", "B", "C"])
        # Imposed order: the grid reads in the order the server sent.
        self.assertEqual(order["followed"], ["C", "A", "B"])

    def test_overview_departure_compacts_within_its_own_column(self):
        self.two_column_overview()
        result = self.page.evaluate(self.grid_script("""
          const base=await overviewReport();
          const state=__reportClient.getState();
          const five=namedBranches(base,['P','Q','R','S','T']);
          const withoutP=namedBranches(base,['Q','R','S','T']);
          applyReport(five,null,state);await settled();
          // A second identical report lets the packing settle onto the columns
          // it will actually use before anything departs.
          applyReport(five,five,state);await settled();
          const before=gridCells();
          applyReport(withoutP,five,state);await settled();
          return {before,after:gridCells()};
        """))
        # P sits at the top of the left column, R and T beneath it.
        self.assertEqual(result["before"]["P"], [0, 0])
        self.assertEqual(result["before"]["R"], [1, 0])
        self.assertEqual(result["before"]["T"], [2, 0])
        # Its column closes upward and the right column is untouched.
        self.assertEqual(result["after"]["R"], [0, 0])
        self.assertEqual(result["after"]["T"], [1, 0])
        self.assertEqual(result["after"]["Q"], result["before"]["Q"])
        self.assertEqual(result["after"]["S"], result["before"]["S"])

    def test_overview_crosses_columns_only_to_save_a_row(self):
        self.two_column_overview()
        result = self.page.evaluate(self.grid_script("""
          const base=await overviewReport();
          const state=__reportClient.getState();
          const four=namedBranches(base,['A','B','C','D']);
          const leftColumn=namedBranches(base,['A','C']);
          applyReport(four,null,state);await settled();
          applyReport(four,four,state);await settled();
          const before=gridCells();
          applyReport(leftColumn,four,state);await settled();
          return {before,after:gridCells()};
        """))
        # A over C in the left column, B over D in the right.
        self.assertEqual(result["before"]["A"], [0, 0])
        self.assertEqual(result["before"]["C"], [1, 0])
        # With the right column gone, staying put would cost a second row, so C
        # moves diagonally up into it.
        self.assertEqual(result["after"]["A"], [0, 0])
        self.assertEqual(result["after"]["C"], [0, 1])

    def test_overview_arrivals_fill_in_reading_order(self):
        self.two_column_overview()
        cells = self.page.evaluate(self.grid_script("""
          const base=await overviewReport();
          const state=__reportClient.getState();
          applyReport(namedBranches(base,['seed']),null,state);await settled();
          applyReport(namedBranches(base,['P','Q','R','S','T']),
                      namedBranches(base,['seed']),state);await settled();
          return gridCells();
        """))
        self.assertEqual(
            [cells[name] for name in ("P", "Q", "R", "S", "T")],
            [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0]],
        )

    def test_overview_holds_completed_branch_under_each_stage_filter(self):
        """The hold survives narrowing the overview to one worked stage.

        A branch leaves the overview both when it finishes and when it merely
        loses its worker, and the hold is what tells those apart — so it cannot
        depend on the status filter standing at exactly its default.
        """
        for statuses in (["evaluating"], ["finalizing"], ["evaluating", "finalizing"]):
            with self.subTest(branch_status=statuses):
                held = self.page.evaluate(
                    self.grid_script("""
                      const base=await overviewReport();
                      const state={...__reportClient.getState(),
                                   branch_status:%s,branch_worker_status:['active']};
                      const finalizing=namedBranches(base,['complete']);
                      finalizing.data.branches[0].branch_status='finalizing';
                      const empty=namedBranches(base,[]);
                      applyReport(finalizing,null,state);await settled();
                      applyReport(empty,finalizing,state);
                      const card=document.querySelector('[data-identity="complete"]');
                      return card?card.className:null;
                    """ % json.dumps(statuses))
                )
                self.assertIsNotNone(held)
                self.assertIn("recently-completed", held)

    def test_overview_holds_completed_branch_before_its_departure(self):
        """A completed branch stays visible long enough to explain its exit."""
        result = self.page.evaluate(self.grid_script("""
          const base=await overviewReport();
          const state=__reportClient.getState();
          const finalizing=namedBranches(base,['complete']);
          finalizing.data.branches[0].branch_status='finalizing';
          const empty=namedBranches(base,[]);
          applyReport(finalizing,null,state);await settled();
          applyReport(empty,finalizing,state);
          const card=()=>document.querySelector('[data-identity="complete"]');
          const held={className:card().className,background:getComputedStyle(card()).backgroundColor,borderWidth:getComputedStyle(card()).borderWidth,text:card().innerText};
          const realNow=Date.now;Date.now=()=>realNow()+5001;
          applyReport(empty,empty,state);Date.now=realNow;
          await settled();
          const ordinary=namedBranches(base,['ordinary']);
          applyReport(ordinary,null,state);await settled();
          applyReport(empty,ordinary,state);
          return {held,remaining:!!card(),ordinaryClass:document.querySelector('[data-identity="ordinary"]').className};
        """))
        self.assertIn("recently-completed", result["held"]["className"])
        self.assertEqual(result["held"]["background"], "rgb(234, 242, 252)")
        self.assertEqual(result["held"]["borderWidth"], "3px")
        self.assertIn("done", result["held"]["text"])
        self.assertFalse(result["remaining"])
        self.assertNotIn("recently-completed", result["ordinaryClass"])

    def test_overview_does_not_read_a_paged_out_row_as_completed(self):
        """A short page loses rows to reordering as well as to finishing.

        When the overview matches more branches than it carries, a finalizing
        row missing from the next poll may only have moved off the page.  Real
        completions come from the server's own list.
        """
        for matched, held in ((5, False), (0, True)):
            with self.subTest(matched_branch_count=matched):
                card = self.page.evaluate(self.grid_script("""
                  const base=await overviewReport();
                  const state=__reportClient.getState();
                  const finalizing=namedBranches(base,['complete']);
                  finalizing.data.branches[0].branch_status='finalizing';
                  const next=namedBranches(base,['other']);
                  next.data.matched_branch_count=%d+1;
                  applyReport(finalizing,null,state);await settled();
                  applyReport(next,finalizing,state);await settled();
                  return !!document.querySelector('[data-identity="complete"]');
                """ % matched))
                self.assertEqual(card, held)

    def test_overview_still_shows_a_completion_the_server_reports_on_a_short_page(self):
        card = self.page.evaluate(self.grid_script("""
          const base=await overviewReport();
          const state=__reportClient.getState();
          const finalizing=namedBranches(base,['complete']);
          finalizing.data.branches[0].branch_status='finalizing';
          const next=namedBranches(base,['other']);
          next.data.matched_branch_count=500;
          const row=structuredClone(finalizing.data.branches[0]);
          row.branch_status='done';row.branch_worker_status=null;
          row.recently_completed=true;row.finalized_at=next.generated_at-1;
          next.data.recently_completed_branches=[row];
          applyReport(finalizing,null,state);await settled();
          applyReport(next,finalizing,state);await settled();
          const held=document.querySelector('[data-identity="complete"]');
          return held?held.className:null;
        """))
        self.assertIsNotNone(card)
        self.assertIn("recently-completed", card)

    def test_overview_holds_finalization_not_seen_in_the_prior_poll(self):
        result = self.page.evaluate(self.grid_script("""
          const base=await overviewReport();
          const state=__reportClient.getState();
          const completed=structuredClone(base);
          completed.data.branches=[];
          const row=structuredClone(base.data.branches[0]);
          row.branch_key_hex='telemetry';row.branch_reference='telemetry';
          row.branch_status='done';row.branch_worker_status=null;
          row.recently_completed=true;row.finalized_at=base.generated_at-1;
          completed.data.recently_completed_branches=[row];
          applyReport(completed,null,state);
          const card=document.querySelector('[data-identity="telemetry"]');
          return {className:card.className,text:card.innerText};
        """))
        self.assertIn("recently-completed", result["className"])
        self.assertIn("done", result["text"])

    def test_grid_transition_moves_the_page_below_it_monotonically(self):
        """The content under the grid must never reverse direction mid-flight.

        Every jump reported against this animation has been the page below the
        grid lurching one way and gliding back the other, because its position
        was the sum of separately animated card boxes.  The grid now carries one
        animated height, so a transition may move that content but only ever in
        the direction it is going to end up.
        """
        self.two_column_overview()
        for label, before_names, after_names in (
            ("shrinking", list("abcdefgh"), list("ace")),
            ("growing", list("ace"), list("abcdefgh")),
        ):
            with self.subTest(label):
                samples = self.page.evaluate(self.grid_script("""
                  const [beforeNames,afterNames]=%s;
                  const base=await overviewReport();
                  const state=__reportClient.getState();
                  applyReport(namedBranches(base,beforeNames),null,state);await settled();
                  const start=Math.round(workersHeading().getBoundingClientRect().top);
                  applyReport(namedBranches(base,afterNames),
                              namedBranches(base,beforeNames),state);
                  const samples=await sampleEveryFrame(
                    ()=>[Math.round(workersHeading().getBoundingClientRect().top)]);
                  return [[0,start],...samples];
                """ % json.dumps([before_names, after_names])))
                positions = [top for _, top in samples]
                steps = [
                    second - first
                    for first, second in zip(positions, positions[1:])
                    if second != first
                ]
                self.assertTrue(steps, "the page below the grid never moved")
                self.assertTrue(
                    all(step > 0 for step in steps) or all(step < 0 for step in steps),
                    f"page below the grid reversed direction: {steps}",
                )

    def test_grid_transition_never_widens_the_document(self):
        """Overflow during an animation is invisible to a resting measurement.

        A card translated past the right edge widens the document for as long as
        it is out there, and the phone rescales the whole page to fit and back.
        test_no_horizontal_scroll_at_required_widths only ever measures a settled
        layout, so it cannot see this.
        """
        for width in (390, 500, 620, 880):
            with self.subTest(width=width):
                self.page.set_viewport_size({"width": width, "height": 900})
                self.page.wait_for_selector(".grid > [data-identity]")
                samples = self.page.evaluate(self.grid_script("""
                  const base=await overviewReport();
                  const state=__reportClient.getState();
                  const few=namedBranches(base,['a','b','c']);
                  const many=namedBranches(base,['a','b','c','d','e','f','g','h']);
                  applyReport(few,null,state);await settled();
                  applyReport(many,few,state);
                  const growing=await sampleEveryFrame(()=>[
                    document.documentElement.scrollWidth,document.documentElement.clientWidth]);
                  applyReport(few,many,state);
                  const shrinking=await sampleEveryFrame(()=>[
                    document.documentElement.scrollWidth,document.documentElement.clientWidth]);
                  return [...growing,...shrinking];
                """))
                overflowing = [
                    (millis, scroll, client)
                    for millis, scroll, client in samples
                    if scroll > client
                ]
                self.assertEqual(overflowing, [], f"document widened at {width}px")

    def test_grids_are_paired_by_name_not_by_position(self):
        """A word report's grids come and go, so position is not identity.

        One response group disappearing while another appears leaves the grid
        count unchanged.  Pairing by position would then measure a grid against
        a different grid entirely, and every card in it would be classified as
        having both left and arrived: live cards fading out as ghosts inside a
        neighbour while their real cards wipe in as though newly claimed.
        """
        result = self.page.evaluate(self.grid_script("""
          const realFetch=window.fetch.bind(window);
          parkThePoll();
          const base=await (await realFetch('/api/view?branch_target=CRANE')).json();
          const state={...__reportClient.getState(),branch_target:'CRANE',group_by:'status'};
          const grouped=(labels)=>{
            const report=structuredClone(base);
            report.data.response_group_groups=labels.map(label=>({
              label,
              rollup:{answer_count:2,branch_count:2},
              rows:[1,2].map(index=>{
                const row=structuredClone(base.data.response_groups[0]);
                row.branch_key_hex=label+index;row.branch_reference=label+index;
                return row;
              }),
            }));
            return report;
          };
          const before=grouped(['alpha','beta']),after=grouped(['beta','gamma']);
          applyReport(before,null,state);await settled();
          applyReport(after,before,state);
          const gridsNow=()=>[...document.querySelectorAll('.grid[data-grid-key]')].map(grid=>({
            key:grid.dataset.gridKey,
            cards:[...grid.querySelectorAll(':scope > [data-identity]')].map(node=>node.dataset.identity),
          }));
          const midFlight=gridsNow();
          await settled();
          return {midFlight,settledGrids:gridsNow()};
        """))
        # Mid-flight, no card may appear under two grids: that only happens when
        # a grid is measured against one it is not.
        seen = [
            identity
            for grid in result["midFlight"]
            for identity in grid["cards"]
        ]
        self.assertEqual(sorted(seen), sorted(set(seen)), f"card in two grids: {result['midFlight']}")
        # beta survives untouched; alpha's cards are gone and gamma's are its own.
        settled_grids = {grid["key"]: sorted(grid["cards"]) for grid in result["settledGrids"]}
        self.assertEqual(
            settled_grids,
            {
                "response-groups/beta": ["beta1", "beta2"],
                "response-groups/gamma": ["gamma1", "gamma2"],
            },
        )

    def test_packing_rebuild_preserves_reading_order_across_a_resize(self):
        """The column count is always one refresh behind a viewport change.

        That is only safe because rebuilding the columns for a new count is
        order-preserving, so the cards a reader is looking at stay in the order
        they were in.  Nothing else pins that identity.
        """
        refresh = self.grid_script("""
          const base=await overviewReport();
          const state=__reportClient.getState();
          const eight=namedBranches(base,['a','b','c','d','e','f','g','h']);
          applyReport(eight,window.__applied||null,state);
          window.__applied=eight;
          await settled();
          const branches=document.querySelector('.grid[data-grid-key="branches"]');
          return {
            order:[...branches.querySelectorAll(':scope > [data-identity]')]
              .map(node=>node.dataset.identity),
            columns:getComputedStyle(branches)
              .gridTemplateColumns.split(' ').filter(Boolean).length,
          };
        """)
        self.two_column_overview()
        self.page.evaluate(refresh)
        narrow = self.page.evaluate(refresh)
        self.page.set_viewport_size({"width": 1000, "height": 1400})
        # The first refresh after a resize still packs on the old column count;
        # the second is the one that rebuilds the columns for the new one.
        first_after = self.page.evaluate(refresh)
        rebuilt = self.page.evaluate(refresh)
        self.assertEqual(narrow["columns"], 2)
        self.assertEqual(narrow["order"], list("abcdefgh"))
        self.assertGreater(first_after["columns"], 2)
        self.assertEqual(first_after["order"], list("abcdefgh"))
        self.assertEqual(rebuilt["order"], list("abcdefgh"))

    def test_grid_transition_returns_the_grid_to_normal_layout(self):
        result = self.page.evaluate(self.grid_script("""
          const base=await overviewReport();
          const state=__reportClient.getState();
          const many=namedBranches(base,['a','b','c','d','e','f']);
          for(const row of many.data.branches){
            row.branch_status='evaluating';
            row.completed_candidate_count=Math.min(row.completed_candidate_count,row.candidate_count-1);
          }
          const few=namedBranches(base,['b','d']);
          applyReport(many,null,state);await settled();
          applyReport(few,many,state);
          const midFlight={
            gridStyle:document.querySelector('.grid').getAttribute('style')||'',
            pinned:[...document.querySelectorAll('.grid > [data-identity]')]
              .filter(node=>node.style.position==='absolute').length,
          };
          await settled();
          const grid=document.querySelector('.grid');
          return {midFlight,
            identities:[...grid.querySelectorAll(':scope > [data-identity]')]
              .map(node=>node.dataset.identity),
            gridStyle:grid.getAttribute('style')||'',
            styled:[...grid.querySelectorAll(':scope > [data-identity]')]
              .filter(node=>node.getAttribute('style')).length};
        """))
        # Mid-flight the grid is a fixed-height canvas of pinned cards.
        self.assertIn("height", result["midFlight"]["gridStyle"])
        self.assertGreater(result["midFlight"]["pinned"], 0)
        # Afterwards nothing of that remains, and the departed cards are gone.
        self.assertEqual(sorted(result["identities"]), ["b", "d"])
        self.assertEqual(result["gridStyle"], "")
        self.assertEqual(result["styled"], 0)

    def test_queue_reorder_animates_every_moved_card(self):
        """Grids whose order carries meaning still reflow, and all of them move.

        Only the overview's branches are packed by column; a sort the user chose
        must reorder as asked.
        """
        result = self.page.evaluate(self.grid_script("""
          const state={...__reportClient.getState(),kind:'queue',sort:'default'};
          const realFetch=window.fetch.bind(window);
          parkThePoll();
          const report=await (await realFetch('/api/view/queue')).json();
          applyReport(report,null,state);
          const identities=()=>[...document.querySelectorAll('.grid > [data-identity]')]
            .map(node=>node.dataset.identity);
          const before=identities();
          const reordered=structuredClone(report);
          reordered.data.rows.reverse();
          applyReport(reordered,report,{...state,sort:'priority'});
          const moved=[...document.querySelectorAll('.grid > [data-identity]')]
            .filter(node=>node.getAnimations().length).map(node=>node.dataset.identity);
          await settled();
          return {moved,before,after:identities()};
        """))
        self.assertGreater(len(result["moved"]), 1)
        self.assertEqual(result["after"], list(reversed(result["before"])))

    def test_reached_via_climbs_to_the_word_report_for_its_last_guess(self):
        self.apply_branch_target("RAISE .....")
        button = "section:has-text('Reached via') button:has-text('Up to')"
        self.page.wait_for_selector(button + " .word")
        # The word is drawn as tiles, the way a word is drawn everywhere else,
        # rather than spelled out in the button's text.
        tiles = self.page.locator(button + " .word").first
        self.assertEqual(tiles.get_attribute("data-spine"), "RAISE")
        self.assertEqual(self.page.locator(button + " .word .letter.blank").count(), 5)
        # The visible label is "Up to" plus tiles separated by a drawn gap, so
        # the accessible name is stated rather than derived from the text.
        # Resolving by role and name proves the computed name, not merely that
        # the attribute is present.
        by_name = self.page.get_by_role("button", name="Up to RAISE word report")
        self.assertEqual(by_name.count(), 1)
        by_name.click()
        self.page.wait_for_selector("text=word report")
        self.assertEqual(
            self.page.locator("#branch-target-input").input_value(), "RAISE")

    def test_climbing_a_deeper_spine_keeps_the_guesses_above_it(self):
        """Only the last pattern is dropped; the steps that reached it stay,
        so the word report opens in the context it was reached from."""
        target = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.branch.spine=[{word:'salet',pattern:'-----'},
                                   {word:'crane',pattern:'y----'},
                                   {word:'began',pattern:'-y---'}];
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          const button=[...document.querySelectorAll("section button")]
            .find(node=>node.textContent.startsWith('Up to'));
          const tiles=button.querySelector('.word');
          const result={spine:tiles&&tiles.dataset.spine,
                        blankTiles:tiles?tiles.querySelectorAll('.letter.blank').length:0,
                        colouredTiles:tiles?tiles.querySelectorAll('.letter.g,.letter.y').length:0};
          button.click();
          result.value=document.querySelector('#branch-target-input').value;
          return result;
        }""")
        # The climbed-to guess is drawn unpatterned: it names a word, not a
        # branch, so no response colours belong on it.
        self.assertEqual(target["spine"], "BEGAN")
        self.assertEqual(target["blankTiles"], 5)
        self.assertEqual(target["colouredTiles"], 0)
        self.assertEqual(target["value"], "SALET ----- CRANE y---- BEGAN")

    # A word report reached through a spine.  Two steps and a trailing word
    # cover the whole target shape: the responses that were played, and the
    # word that was named but never played.
    DEEPER_WORD_REPORT = """async () => {
      const report=await (await fetch('/api/view?branch_target=QUEUE')).json();
      report.branch_target={kind:'word',
        steps:[{word:'booby',pattern:'-y-g-'},{word:'crane',pattern:'-----'}],
        trailing_word:'reist',branch_reference:null,
        input_text:'BOOBY -y-g- CRANE ----- REIST'};
      report.data.word='reist';
      report.data.context.spine=[{word:'booby',pattern:'-y-g-',word_is_answer:true},
                                 {word:'crane',pattern:'-----',word_is_answer:false}];
      applyReport(report,null,{...__reportClient.getState(),
        branch_target:'BOOBY -y-g- CRANE ----- REIST'});
    }"""

    def test_report_header_draws_its_target_as_tiles(self):
        """The header names the target the report answered, and a word is
        drawn rather than spelled.  A response has no spelling at all: the
        pattern text belongs in the box it is typed into, not on the page."""
        self.page.evaluate(self.DEEPER_WORD_REPORT)
        meta = self.page.locator(".report-meta")
        self.assertNotIn("-y-g-", meta.inner_text())
        words = meta.locator(".tiles .word")
        self.assertEqual(
            [words.nth(index).get_attribute("data-spine")
             for index in range(words.count())],
            ["BOOBY -y-g-", "CRANE -----", "REIST"])
        # The responses are drawn as colours, and the trailing word gets the
        # blank tiles a word with no response is drawn with everywhere else.
        self.assertEqual(meta.locator(".word").nth(0).locator(".letter.y").count(), 1)
        self.assertEqual(meta.locator(".word").nth(0).locator(".letter.g").count(), 1)
        self.assertEqual(meta.locator(".word").nth(2).locator(".letter.blank").count(), 5)

    def test_header_keeps_a_reference_as_text_and_names_no_empty_target(self):
        """A queue reference names no word, so it has no tiles to draw and
        stays as text.  A report with no target covers everything and its
        header names no scope at all."""
        result = self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view?branch_target=QUEUE')).json();
          report.branch_target={kind:'branch_reference',steps:[],trailing_word:null,
                                branch_reference:'abcd1234',input_text:'@abcd1234'};
          applyReport(report,null,{...__reportClient.getState(),
                                   branch_target:'@abcd1234'});
          const read=()=>({text:document.querySelector('.report-meta').innerText,
                           tiles:document.querySelectorAll('.report-meta .word').length});
          const reference=read();
          const overview=await (await fetch('/api/view')).json();
          applyReport(overview,null,{...__reportClient.getState(),branch_target:''});
          return {reference,untargeted:read()};
        }""")
        self.assertIn("@abcd1234", result["reference"]["text"])
        self.assertEqual(result["reference"]["tiles"], 0)
        self.assertIn("overview report", result["untargeted"]["text"])
        self.assertNotIn("root", result["untargeted"]["text"])
        self.assertEqual(result["untargeted"]["tiles"], 0)

    def test_word_report_climbs_to_the_branch_it_was_guessed_in(self):
        """One level up from a word report is the branch that word was guessed
        in.  The branch report climbs to the word above it in turn, so the two
        buttons alternate all the way up to the opener."""
        self.page.evaluate(self.DEEPER_WORD_REPORT)
        button = self.page.get_by_role(
            "button", name="Up to BOOBY -y-g- CRANE ----- branch report")
        self.assertEqual(button.count(), 1)
        # The spine is the button rather than a caption above one: every guess
        # that reached this word is drawn with the response it drew.
        words = button.locator(".word")
        self.assertEqual(
            [words.nth(index).get_attribute("data-spine")
             for index in range(words.count())],
            ["BOOBY -y-g-", "CRANE -----"])
        button.click()
        self.page.wait_for_selector("text=branch report")
        self.assertEqual(self.page.locator("#branch-target-input").input_value(),
                         "BOOBY -y-g- CRANE -----")

    def test_an_opener_word_report_has_no_level_above_it(self):
        """A word report with no spine is an opener's own: nothing was played
        to reach it, so there is neither a climb nor an empty block where the
        spine that would carry one belongs."""
        self.apply_branch_target("QUEUE")
        self.page.wait_for_selector("text=word report")
        self.assertEqual(self.page.locator("#report button.word-button").count(), 0)
        self.assertEqual(self.page.locator("#report > .tiles").count(), 0)

    def test_spine_and_identity_share_one_two_column_row(self):
        """The spine reads first, so it takes the left half."""
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("section:has-text('Reached via')")
        result = self.page.evaluate("""() => {
          const pair=[...document.querySelectorAll('#report .section-pair')]
            .find(node=>node.innerText.includes('Identity'));
          if(!pair)return {found:false};
          return {found:true,
                  titles:[...pair.querySelectorAll(':scope > section > h2')].map(node=>node.textContent),
                  columns:getComputedStyle(pair).gridTemplateColumns.split(' ').filter(Boolean).length};
        }""")
        self.assertTrue(result["found"])
        self.assertEqual(result["titles"], ["Reached via", "Identity"])
        self.assertEqual(result["columns"], 2)
        # The pair wrapper is a div, so a section-scoped selector still lands on
        # the one section it names rather than on both halves of the row.
        self.assertNotIn(
            "Reached via",
            self.page.locator("section:has-text('Identity')").first.inner_text())

    def test_bundles_and_cache_share_one_two_column_row(self):
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("text=Bundles")
        result = self.page.evaluate("""() => {
          const pair=[...document.querySelectorAll('#report .section-pair')]
            .find(node=>node.innerText.includes('Bundles'));
          if(!pair)return {found:false};
          return {found:true,
                  titles:[...pair.querySelectorAll(':scope > section > h2')].map(node=>node.textContent),
                  columns:getComputedStyle(pair).gridTemplateColumns.split(' ').filter(Boolean).length};
        }""")
        self.assertTrue(result["found"])
        self.assertEqual(result["titles"], ["Bundles", "Cache"])
        self.assertEqual(result["columns"], 2)

    def test_paired_sections_share_one_top_and_bottom_edge(self):
        """Side-by-side panels of unequal content must still box up equally."""
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("text=Bundles")
        rows = self.page.evaluate("""() => [...document.querySelectorAll('#report .section-pair')].map(pair => {
          const boxes=[...pair.querySelectorAll(':scope > section')].map(node=>node.getBoundingClientRect());
          return {tops:boxes.map(box=>Math.round(box.top)),
                  bottoms:boxes.map(box=>Math.round(box.bottom)),
                  contentDiffers:new Set([...pair.querySelectorAll(':scope > section')].map(node=>{
                    const children=[...node.children];
                    return Math.round(children[children.length-1].getBoundingClientRect().bottom
                                      -children[0].getBoundingClientRect().top);
                  })).size>1};
        })""")
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(len(set(row["tops"])), 1)
            self.assertEqual(len(set(row["bottoms"])), 1)
        # A row whose two halves hold the same amount would pass on any
        # alignment, so at least one must actually have unequal content.
        self.assertTrue(any(row["contentDiffers"] for row in rows))

    def test_section_pairs_stay_two_columns_on_a_phone(self):
        """This client is read mostly on a phone, so the pairing has to hold
        at phone widths or it does nothing where it is actually looked at."""
        self.page.set_viewport_size({"width": 390, "height": 800})
        try:
            self.apply_branch_target("RAISE .....")
            self.page.wait_for_selector("text=Bundles")
            columns = self.page.evaluate("""() => [...document.querySelectorAll('#report .section-pair')]
              .map(node=>getComputedStyle(node).gridTemplateColumns.split(' ').filter(Boolean).length)""")
            measured = self.page.evaluate(
                "() => ({scroll: document.documentElement.scrollWidth,"
                " client: document.documentElement.clientWidth})")
        finally:
            self.page.set_viewport_size({"width": 1200, "height": 800})
        self.assertTrue(columns)
        self.assertEqual(set(columns), {2})
        self.assertLessEqual(measured["scroll"], measured["client"])

    def test_a_deep_spine_stacks_inside_its_half_width_panel(self):
        """A spine too wide for half a phone must stack its guesses into a
        column, not clip them: .tiles is nowrap with overflow hidden, so a
        row that does not fit loses guesses off the end silently."""
        self.page.set_viewport_size({"width": 390, "height": 800})
        try:
            result = self.page.evaluate("""async () => {
              const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
              branch.data.branch.spine=[{word:'salet',pattern:'-----'},
                                       {word:'crane',pattern:'y----'},
                                       {word:'lubes',pattern:'--g--'}];
              applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
              const tiles=document.querySelector('.section-pair .tiles');
              return {stacked:tiles.classList.contains('stacked'),
                      guesses:tiles.querySelectorAll('.word').length,
                      clipped:tiles.scrollWidth>tiles.clientWidth};
            }""")
        finally:
            self.page.set_viewport_size({"width": 1200, "height": 800})
        self.assertEqual(result["guesses"], 3)
        self.assertTrue(result["stacked"])
        self.assertFalse(result["clipped"])

    def test_live_workers_sits_between_candidates_and_bundles(self):
        """The two panels that change every poll are kept adjacent."""
        titles = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.workers=[{worker_id:'worker-5',state:'working',is_live:true,updated_at:branch.generated_at,current_candidate:'crane',current_candidate_is_answer:false,current_node_count:900,nodes_per_second:12,branch_reference:'eb81eb81eb81',bundle_progress:null}];
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          return [...document.querySelectorAll('#report section.section > h2')].map(node=>node.textContent);
        }""")
        for name in ("Candidates", "Live workers", "Bundles"):
            self.assertIn(name, titles)
        self.assertLess(titles.index("Candidates"), titles.index("Live workers"))
        self.assertLess(titles.index("Live workers"), titles.index("Bundles"))

    def test_worker_card_reports_its_position_within_the_bundle(self):
        text = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.workers=[{worker_id:'worker-5',state:'working',is_live:true,updated_at:branch.generated_at,current_candidate:'crane',current_candidate_is_answer:false,current_node_count:900,nodes_per_second:12,branch_reference:'eb81eb81eb81',bundle_progress:{bundle_id:'worker-5:1:1',candidate_count:8,completed_candidate_count:0,reported_position:3}}];
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          return document.querySelector('.card.worker').innerText;
        }""")
        self.assertIn("bundle 3/8", text)

    def test_worker_card_dashes_a_bundle_position_it_cannot_place(self):
        """A bundle boundary between two polls leaves the heartbeat naming the
        previous bundle's candidate; the size is still known."""
        text = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.workers=[{worker_id:'worker-5',state:'working',is_live:true,updated_at:branch.generated_at,current_candidate:'crane',current_candidate_is_answer:false,current_node_count:900,nodes_per_second:12,branch_reference:'eb81eb81eb81',bundle_progress:{bundle_id:'worker-5:1:1',candidate_count:8,completed_candidate_count:0,reported_position:null}}];
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          return document.querySelector('.card.worker').innerText;
        }""")
        self.assertIn("bundle \u2014/8", text)

    def test_worker_card_omits_bundle_progress_when_the_worker_holds_none(self):
        text = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.workers=[{worker_id:'worker-5',state:'working',is_live:true,updated_at:branch.generated_at,current_candidate:'crane',current_candidate_is_answer:false,current_node_count:900,nodes_per_second:12,branch_reference:'eb81eb81eb81',bundle_progress:null}];
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          return document.querySelector('.card.worker').innerText;
        }""")
        self.assertNotIn("bundle", text)

    def _sweep(self, workers_js, candidate_count=100):
        """Render a strip whose first half is complete, and report how each
        worker's marker was drawn against the cell geometry."""
        return self.page.evaluate("""async ([workersJs,candidateCount]) => {
          """ + SWEEP_BITMAP_JS + """
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.queue.candidate_count=candidateCount;
          branch.data.completed_candidate_bitmap=
            sweepBitmap(candidateCount/2,candidateCount);
          branch.data.workers=JSON.parse(workersJs).map(worker=>({
            state:'working',is_live:true,updated_at:branch.generated_at,
            current_candidate:'crane',branch_reference:'eb81eb81eb81',...worker}));
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          // The digit shift is a transitioned transform, so a rect read now
          // reports where a digit started rather than where it settles.
          await new Promise(resolve=>setTimeout(resolve,500));
          const cells=[...document.querySelectorAll('.sweep-cell')]
            .map(node=>{const box=node.getBoundingClientRect();
                        return {left:box.left,width:box.width};});
          return {cells, markers:[...document.querySelectorAll('.sweep-marker')].map(node=>{
            const box=node.getBoundingClientRect();
            const digit=node.querySelector('.sweep-digit');
            const digitBox=digit.getBoundingClientRect();
            return {classes:node.className,
                    zIndex:getComputedStyle(node).zIndex,
                    centre:box.left+box.width/2,
                    digitCentre:digitBox.left+digitBox.width/2,
                    digitWidth:digitBox.width,
                    barWidth:getComputedStyle(node,'::after').width,
                    barHeight:getComputedStyle(node,'::after').height};})};
        }""", [json.dumps(workers_js), candidate_count])

    def _colliding_pair(self):
        # 1,000 candidates over 50 cells puts 20 in a cell, so two adjacent
        # candidates land about a pixel apart and their digits must overlap.
        return self._sweep([
            {"worker_id": "worker-1", "candidate_index": 500,
             "work_position": {"candidate_index": 500, "state": "working"}},
            {"worker_id": "worker-2", "candidate_index": 501,
             "work_position": {"candidate_index": 501, "state": "working"}}],
            candidate_count=1000)

    def test_colliding_digits_separate_while_their_pointers_hold_position(self):
        """Position is the pointer's claim and identity is the digit's; only
        the digit may move to resolve a collision."""
        sweep = self._colliding_pair()
        first, second = sweep["markers"]
        # The pointers stay about a pixel apart: proportional placement is
        # untouched by the spread.
        self.assertLess(abs(second["centre"] - first["centre"]),
                        first["digitWidth"] / 2)
        # The digits are pushed apart far enough not to overlap.
        self.assertGreaterEqual(
            abs(second["digitCentre"] - first["digitCentre"]),
            first["digitWidth"] - 0.5)

    def test_digits_separate_symmetrically_around_the_collision(self):
        """Both digits give ground, rather than one holding still while the
        other is shoved away."""
        first, second = self._colliding_pair()["markers"]
        self.assertLess(first["digitCentre"], first["centre"] - 1)
        self.assertGreater(second["digitCentre"], second["centre"] + 1)

    def test_a_lone_digit_is_never_shifted(self):
        sweep = self._sweep([
            {"worker_id": "worker-1", "candidate_index": 50,
             "work_position": {"candidate_index": 50, "state": "working"}}])
        marker = sweep["markers"][0]
        self.assertAlmostEqual(marker["digitCentre"], marker["centre"], delta=0.5)

    def test_widely_spaced_digits_are_left_alone(self):
        sweep = self._sweep([
            {"worker_id": "worker-1", "candidate_index": 10,
             "work_position": {"candidate_index": 10, "state": "working"}},
            {"worker_id": "worker-2", "candidate_index": 90,
             "work_position": {"candidate_index": 90, "state": "working"}}])
        for marker in sweep["markers"]:
            self.assertAlmostEqual(
                marker["digitCentre"], marker["centre"], delta=0.5)

    def test_a_marker_lands_proportionally_inside_its_cell(self):
        """A cell spans many candidates, so a marker must show where in the
        cell its candidate falls rather than snapping to the cell."""
        # 100 candidates over 50 cells: cell 40 holds candidates 80 and 81.
        sweep = self._sweep([
            {"worker_id": "worker-1", "candidate_index": 80,
             "work_position": {"candidate_index": 80, "state": "working"}},
            {"worker_id": "worker-2", "candidate_index": 81,
             "work_position": {"candidate_index": 81, "state": "working"}}])
        cell = sweep["cells"][40]
        opening, halfway = (marker["centre"] for marker in sweep["markers"])
        self.assertAlmostEqual(opening, cell["left"], delta=1.0)
        self.assertAlmostEqual(halfway, cell["left"] + cell["width"] / 2, delta=1.0)
        # And the two must actually be apart, or nothing above is proved.
        self.assertGreater(halfway - opening, 1.0)

    def test_markers_across_the_strip_stay_in_candidate_order(self):
        """Proportional placement must be monotone: a later candidate never
        draws left of an earlier one."""
        sweep = self._sweep([
            {"worker_id": "worker-%d" % number, "candidate_index": index,
             "work_position": {"candidate_index": index, "state": "working"}}
            for number, index in enumerate((0, 25, 51, 80, 81, 99))])
        centres = [marker["centre"] for marker in sweep["markers"]]
        self.assertEqual(centres, sorted(centres))
        self.assertEqual(len(set(centres)), len(centres))

    def test_a_last_reported_marker_draws_a_bar_not_a_pointer(self):
        """A worker between bundles has an area, not a point, so its pointer
        becomes a bar as wide as the marker."""
        markers = self._sweep([
            {"worker_id": "worker-1", "candidate_index": 20,
             "work_position": {"candidate_index": 20, "state": "last_reported"}}])["markers"]
        self.assertEqual(len(markers), 1)
        self.assertIn("last-reported", markers[0]["classes"])
        # The pointer is a zero-width border triangle; the bar has real width.
        self.assertNotEqual(markers[0]["barWidth"], "0px")
        self.assertNotEqual(markers[0]["barHeight"], "0px")

    def test_a_working_marker_keeps_its_pointer(self):
        markers = self._sweep([
            {"worker_id": "worker-1", "candidate_index": 70,
             "work_position": {"candidate_index": 70, "state": "working"}}])["markers"]
        self.assertNotIn("last-reported", markers[0]["classes"])
        self.assertEqual(markers[0]["barWidth"], "0px")

    def test_a_last_reported_marker_sits_behind_a_working_one(self):
        """An uncertain position must never hide a known one."""
        markers = self._sweep([
            {"worker_id": "worker-1", "candidate_index": 20,
             "work_position": {"candidate_index": 20, "state": "last_reported"}},
            {"worker_id": "worker-2", "candidate_index": 21,
             "work_position": {"candidate_index": 21, "state": "working"}}])["markers"]
        behind = next(m for m in markers if "last-reported" in m["classes"])
        in_front = next(m for m in markers if "last-reported" not in m["classes"])
        self.assertLess(int(behind["zIndex"]), int(in_front["zIndex"]))

    def test_the_marker_follows_work_position_not_the_heartbeat_index(self):
        """The heartbeat names a candidate in the completed first half; the
        derived position is in the second half, and that is where it draws."""
        sweep = self._sweep([
            {"worker_id": "worker-1", "candidate_index": 10,
             "work_position": {"candidate_index": 80, "state": "working"}}])
        # Candidate 80 of 100 opens cell 40 of 50; the heartbeat's 10 is cell 5.
        self.assertAlmostEqual(
            sweep["markers"][0]["centre"], sweep["cells"][40]["left"], delta=1.0)

    def test_republished_candidates_render_as_summary_not_raw_list(self):
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("text=Bundles")
        text = self.page.locator("#report").inner_text()
        self.assertIn("re-queued", text)
        self.assertIn("candidates re-queued", text)
        self.assertNotIn("7×2", text)

    def _cleared_target_state(self):
        # A word report holds no status filter, so clearing its word arrives
        # at the overview with empty lists.
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("text=word report")
        self.assertEqual(self.page.evaluate(
            "() => __reportClient.getState().branch_status"), [])
        self.apply_branch_target("")
        self.page.wait_for_function(
            "() => __reportClient.getState().branch_target === ''")
        return self.page.evaluate("""() => ({
          state: __reportClient.getState(), search: location.search})""")

    def test_clearing_a_word_returns_to_the_overview_with_its_own_statuses(self):
        # A word report holds no status filter, as empty lists, and the
        # overview writes empty lists as "all": carried over, they asked for
        # every branch the queue holds.
        result = self._cleared_target_state()
        self.assertEqual(result["state"]["branch_status"],
                         ["evaluating", "finalizing"])
        self.assertEqual(result["state"]["branch_worker_status"], ["active"])
        self.assertNotIn("branch_status", result["search"])
        self.assertNotIn("branch_worker_status", result["search"])

    def test_a_word_typed_on_the_overview_is_not_narrowed_to_branches_in_flight(self):
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("text=word report")
        state = self.page.evaluate("""() => ({
          state: __reportClient.getState(), search: location.search})""")
        self.assertEqual(state["state"]["branch_status"], [])
        self.assertEqual(state["state"]["branch_worker_status"], [])
        self.assertNotIn("branch_status", state["search"])

    def test_a_tab_opens_with_its_own_status_filters(self):
        self.page.locator("[data-kind=queue]").click()
        self.page.wait_for_function(
            "() => __reportClient.getState().kind === 'queue'")
        state = self.page.evaluate("() => __reportClient.getState()")
        self.assertEqual(state["branch_status"], [])
        self.assertEqual(state["branch_worker_status"], [])

    def test_filters_chosen_in_a_view_survive_moving_within_it(self):
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("text=word report")
        self.page.evaluate("""() => __reportClient.setState(
          {...__reportClient.getState(), branch_status: ['done']})""")
        self.apply_branch_target("CRANE")
        self.page.wait_for_function(
            "() => __reportClient.getState().branch_target === 'CRANE'")
        self.assertEqual(self.page.evaluate(
            "() => __reportClient.getState().branch_status"), ["done"])
        # Flat and Tree are one view: the toggle keeps its filters.
        self.page.locator("#layout-tree").click()
        self.page.wait_for_function("() => __reportClient.getState().tree")
        self.assertEqual(self.page.evaluate(
            "() => __reportClient.getState().branch_status"), ["done"])

    def test_an_overview_filter_chosen_on_the_overview_is_kept(self):
        self.page.evaluate("""() => __reportClient.setState(
          {...__reportClient.getState(), branch_status: [],
           branch_worker_status: []})""")
        state = self.page.evaluate("() => __reportClient.getState()")
        self.assertEqual(state["branch_status"], [])
        self.assertEqual(state["branch_worker_status"], [])

    def test_target_box_has_a_clear_button_and_no_back_button(self):
        clear = self.page.locator("#clear-target")
        target = self.page.locator("#branch-target-input")
        self.assertEqual(self.page.locator("#back").count(), 0)
        self.assertEqual(
            self.page.locator(".branch-target button:text-is('Back')").count(), 0)
        self.assertFalse(clear.is_visible())
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("text=word report")
        self.assertTrue(clear.is_visible())
        target.focus()
        clear.click()
        self.assertEqual(target.input_value(), "")
        self.assertFalse(clear.is_visible())
        # Clearing leaves the box unfocused, so a phone keyboard closes
        # rather than opening over the overview the clear just applied.
        self.assertFalse(self.page.evaluate(
            "() => document.activeElement.id === 'branch-target-input'"))
        # Clearing applies at once: an emptied target in the inferred report
        # is the overview.
        self.page.wait_for_selector("#report h1:text-is('overview report')")
        self.assertNotIn("branch_target", self.page.url)

    def test_target_box_is_applied_with_an_apply_button(self):
        self.assertEqual(
            self.page.locator(".branch-target > button").inner_text(), "Apply")

    def test_clear_button_tracks_a_target_set_by_navigation(self):
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("text=word report")
        self.assertTrue(self.page.locator("#clear-target").is_visible())
        self.page.evaluate("() => history.back()")
        self.page.wait_for_function(
            "() => __reportClient.getState().branch_target === ''")
        self.assertFalse(self.page.locator("#clear-target").is_visible())

    def test_clear_button_stays_inside_the_box_at_phone_width(self):
        self.page.set_viewport_size({"width": 375, "height": 800})
        self.page.locator("#branch-target-input").fill("SALET -----")
        clear = self.page.locator("#clear-target").bounding_box()
        box = self.page.locator("#branch-target-input").bounding_box()
        self.assertGreaterEqual(clear["x"], box["x"])
        self.assertLessEqual(clear["x"] + clear["width"], box["x"] + box["width"])
        self.assertLessEqual(self.page.evaluate(
            "() => document.documentElement.scrollWidth"), 375)

    def _apply_overview_matching(self, matched_branch_count):
        self.page.route("**/api/view**", lambda route: route.abort())
        report = copy.deepcopy(load_fixtures(FIXTURE_DIRECTORY)["overview.json"])
        report["data"]["matched_branch_count"] = matched_branch_count
        self.page.evaluate("""(report) => applyReport(
          report, null, __reportClient.getState())""", report)
        self.page.wait_for_selector("text=Workers")
        return len(report["data"]["branches"])

    def test_overview_says_when_it_shows_only_some_of_the_matched_branches(self):
        shown = self._apply_overview_matching(607750)
        self.assertIn(f"Shown {shown} of 607,750 matched branches",
                      self.page.locator("#report").inner_text())

    def test_overview_is_silent_when_it_shows_every_matched_branch(self):
        shown = self._apply_overview_matching(3)
        self.assertEqual(shown, 3)
        self.assertNotIn("matched branches",
                         self.page.locator("#report").inner_text())

    def test_url_state_round_trips_branch_filters(self):
        state = self.page.evaluate("""() => parsePageState({search:'?kind=queue&branch_status=queued,done&branch_worker_status=waiting&limit=25&sort=nodes&poll=5000'})""")
        self.assertEqual(state["branch_status"], ["queued", "done"])
        self.assertEqual(state["branch_worker_status"], ["waiting"])
        self.assertEqual(state["limit"], 25)
        self.assertEqual(state["sort"], "nodes")
        self.assertEqual(state["poll"], 5000)

    def test_state_normalization_removes_incompatible_controls(self):
        states = self.page.evaluate("""() => ({
          overview: parsePageState({search:''}),
          all: parsePageState({search:'?branch_worker_status=all'}),
          historical: parsePageState({search:'?kind=hotspots&by=cut-reuse&branch_status=queued&branch_worker_status=active'}),
          tree: parsePageState({search:'?branch_target=RAISE%20.....&tree=1&claims=1&answers=1'}),
          word: parsePageState({search:'?branch_target=RAISE&sort=nodes'})
        })""")
        self.assertEqual(
            states["overview"]["branch_status"], ["evaluating", "finalizing"]
        )
        self.assertEqual(states["overview"]["branch_worker_status"], ["active"])
        self.assertEqual(states["all"]["branch_worker_status"], [])
        self.assertEqual(states["historical"]["branch_status"], [])
        self.assertEqual(states["historical"]["branch_worker_status"], [])
        # Tree is a layout of the branch report, so the report's own options stand.
        self.assertTrue(states["tree"]["claims"])
        self.assertTrue(states["tree"]["answers"])
        self.assertEqual(states["word"]["sort"], "size")

    def test_unqueued_branch_status_is_kept_only_for_word_reports(self):
        states = self.page.evaluate("""() => ({
          word: parsePageState({search:'?branch_target=RAISE&branch_status=unqueued,done'}),
          overview: parsePageState({search:'?branch_status=unqueued'}),
          queue: parsePageState({search:'?kind=queue&branch_status=unqueued,done'}),
          wordTree: parsePageState({search:'?branch_target=RAISE&tree=1&branch_status=unqueued'}),
          branch: parsePageState({search:'?branch_target=RAISE%20.....&branch_status=unqueued'})
        })""")
        self.assertEqual(states["word"]["branch_status"], ["unqueued", "done"])
        self.assertEqual(states["overview"]["branch_status"], [])
        self.assertEqual(states["queue"]["branch_status"], ["done"])
        self.assertEqual(states["wordTree"]["branch_status"], ["unqueued"])
        self.assertEqual(states["branch"]["branch_status"], [])

    def test_unqueued_checkbox_is_shown_only_for_word_reports(self):
        selector = '[data-branch-status][value="unqueued"]'
        self.page.locator("details.filters").evaluate("node => node.open = true")
        self.assertFalse(self.page.locator(selector).is_visible())
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("text=word report")
        self.page.locator("details.filters").evaluate("node => node.open = true")
        self.assertTrue(self.page.locator(selector).is_visible())

    def test_overview_offers_and_defaults_to_the_worked_stages(self):
        state = self.page.evaluate("() => parsePageState({search:''})")
        self.assertEqual(state["branch_status"], ["evaluating", "finalizing"])
        self.assertEqual(state["branch_worker_status"], ["active"])
        self.page.locator("details.filters").evaluate("node => node.open = true")
        shown = self.page.eval_on_selector_all(
            "[data-branch-status]",
            "inputs => inputs.filter(input => !input.parentElement.hidden)"
            ".map(input => input.value)",
        )
        self.assertEqual(shown, ["evaluating", "finalizing"])
        # A stage the overview does not report on cannot arrive by URL either.
        carried = self.page.evaluate(
            "() => parsePageState({search:'?branch_status=queued,done,evaluating'})"
        )
        self.assertEqual(carried["branch_status"], ["evaluating"])

    def test_worker_status_checkboxes_gray_out_when_they_cannot_apply(self):
        active = '[data-branch-worker-status][value="active"]'
        waiting = '[data-branch-worker-status][value="waiting"]'
        # The queue report offers every stage, including the ones that carry no
        # worker status; the overview offers only the two that do.
        self.page.locator("[data-kind=queue]").click()
        self.page.wait_for_selector("text=queue report")
        self.page.locator("details.filters").evaluate("node => node.open = true")
        self.assertFalse(self.page.locator(active).is_disabled())
        for value in ("evaluating", "finalizing"):
            self.page.locator(f'[data-branch-status][value="{value}"]').uncheck()
        self.page.locator('[data-branch-status][value="queued"]').check()
        self.page.wait_for_function(
            "() => JSON.stringify(__reportClient.getState().branch_status)"
            " === JSON.stringify(['queued'])"
        )
        for selector in (active, waiting):
            self.assertTrue(self.page.locator(selector).is_disabled())
        self.assertEqual(
            self.page.eval_on_selector(
                active, "input => getComputedStyle(input.parentElement).opacity"
            ),
            "0.45",
        )
        self.page.locator('[data-branch-status][value="evaluating"]').check()
        self.page.wait_for_function(
            "() => __reportClient.getState().branch_status.includes('evaluating')"
        )
        for selector in (active, waiting):
            self.assertFalse(self.page.locator(selector).is_disabled())

    def test_filter_checkboxes_show_the_counts_their_report_sent(self):
        labels = self.page.evaluate("""async () => {
          const read=selector=>[...document.querySelectorAll(selector)].map(input=>input.parentElement.textContent.trim());
          const queue=await (await fetch('/api/view/queue')).json();
          queue.data.facet_counts={branch_status:{queued:312121,evaluating:14,finalizing:0,done:295622},branch_worker_status:{active:5,waiting:9}};
          applyReport(queue,null,{...__reportClient.getState(),kind:'queue'});
          const counted={statuses:read('[data-branch-status]'),workers:read('[data-branch-worker-status]')};
          const cache=await (await fetch('/api/view/cache')).json();
          delete cache.data.facet_counts;
          applyReport(cache,null,{...__reportClient.getState(),kind:'cache'});
          return {...counted,bare:read('[data-branch-status]')};
        }""")
        self.assertEqual(labels["statuses"], [
            "unqueued", "queued (312,121)", "evaluating (14)",
            "finalizing (0)", "done (295,622)"])
        self.assertEqual(labels["workers"], ["active (5)", "waiting (9)"])
        # A report that counts nothing leaves no other view's counts behind.
        self.assertEqual(labels["bare"], [
            "unqueued", "queued", "evaluating", "finalizing", "done"])

    def test_opener_state_checkboxes_show_their_counts(self):
        labels = self.page.evaluate("""async () => {
          const openers=await (await fetch('/api/view/openers')).json();
          openers.data.facet_counts={opener_state:{active:6,queued:9148,complete:5707}};
          applyReport(openers,null,{...__reportClient.getState(),kind:'openers'});
          return [...document.querySelectorAll('[data-source-state]')].map(input=>input.parentElement.textContent.trim());
        }""")
        self.assertEqual(labels, [
            "active (6)", "queued (9,148)", "complete (5,707)"])

    def test_word_summary_keeps_unfiltered_totals(self):
        text = self.page.evaluate("""async () => {
          const report=await (await fetch('/api/view?branch_target=QUEUE')).json();
          const done=structuredClone(report);
          done.data.total_rows=4;done.data.matched_rows=3;
          done.data.response_groups=done.data.response_groups.filter(row=>row.branch_status==='done');
          applyReport(done,null,{...__reportClient.getState(),branch_target:'QUEUE',branch_status:['done']});
          return document.querySelector('#report').innerText;
        }""")
        self.assertIn("Shown 3 of 3 matched · 4 total response groups", text)
        self.assertIn("response groups", text)

    def test_selected_detail_remains_visible_after_leaving_parent_filter(self):
        text = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.branch.branch_status='done';branch.data.branch.branch_worker_status=null;
          branch.data.queue.branch_status='done';branch.data.queue.branch_worker_status=null;
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....',branch_worker_status:['active'],branch_status:[]});
          return document.querySelector('#report').innerText;
        }""")
        self.assertIn("status done", text)
        self.assertNotIn("no longer matches the parent filter", text)

    def test_cache_renderer_handles_root_word_and_branch_contracts(self):
        identities = self.page.evaluate("""async () => {
          const root=await (await fetch('/api/view/cache')).json();
          applyReport(root,null,{...__reportClient.getState(),kind:'cache'});
          const rootIdentities=[...document.querySelectorAll('[data-identity]')].map(node=>node.dataset.identity);
          const word=structuredClone(root);word.data={summary:{response_group_count:1},rows:[{branch_key_hex:'word-key',branch_reference:'word-ref',cache_state:'missing'}]};
          applyReport(word,null,{...__reportClient.getState(),kind:'cache',branch_target:'RAISE'});
          const wordIdentities=[...document.querySelectorAll('[data-identity]')].map(node=>node.dataset.identity);
          const branch=structuredClone(root);branch.data={branch_key_hex:'branch-key',branch_reference:'branch-ref',cache:{cache_state:'exact',best_guess:'crane',best_erd:2.1}};
          applyReport(branch,null,{...__reportClient.getState(),kind:'cache',branch_target:'RAISE .....'});
          return {rootIdentities,wordIdentities,branchIdentities:[...document.querySelectorAll('[data-identity]')].map(node=>node.dataset.identity)};
        }""")
        self.assertEqual(identities["rootIdentities"], ["01", "02"])
        self.assertEqual(identities["wordIdentities"], ["word-key"])
        self.assertEqual(identities["branchIdentities"], ["branch-key"])

    def test_stale_request_cannot_replace_newer_navigation(self):
        result = self.page.evaluate("""async () => {
          const originalFetch=window.fetch.bind(window);
          const overview=await (await originalFetch('/api/view')).json();
          const branch=await (await originalFetch('/api/view?branch_target=RAISE%20.....')).json();
          let releaseOverview;
          window.fetch=(url)=>url.includes('branch_target=RAISE')
            ? Promise.resolve(new Response(JSON.stringify(branch),{status:200,headers:{'Content-Type':'application/json'}}))
            : new Promise(resolve=>{releaseOverview=()=>resolve(new Response(JSON.stringify(overview),{status:200,headers:{'Content-Type':'application/json'}}));});
          __reportClient.setState({...__reportClient.getState(),kind:'auto',branch_target:''});
          __reportClient.setState({...__reportClient.getState(),kind:'auto',branch_target:'RAISE .....'});
          await new Promise(resolve=>setTimeout(resolve,20));
          releaseOverview();await new Promise(resolve=>setTimeout(resolve,20));
          window.fetch=originalFetch;
          return {heading:document.querySelector('h1').textContent,branch_target:__reportClient.getState().branch_target};
        }""")
        self.assertEqual(result["heading"], "branch report")
        self.assertEqual(result["branch_target"], "RAISE .....")

    def test_malicious_text_is_literal_and_inert(self):
        self.page.route(
            "**/api/view**",
            lambda route: route.fulfill(
                status=400, content_type="application/json",
                body='{"error":{"message":"<img id=\\"owned\\" src=x onerror=\\"window.owned=1\\">"}}',
            ),
        )
        self.page.evaluate(
            "__reportClient.setState({...__reportClient.getState(),kind:'auto',branch_target:'@dead'})"
        )
        self.page.wait_for_selector("#report .error")
        result = self.page.evaluate(
            "() => ({owned:window.owned||0,node:!!document.querySelector('#owned'),text:document.querySelector('#report').textContent})"
        )
        self.page.unroute("**/api/view**")
        self.assertEqual(result["owned"], 0)
        self.assertFalse(result["node"])
        self.assertIn("<img id=", result["text"])

    def test_tile_colors_match_wordle_palette(self):
        self.apply_branch_target("CACHE")
        self.page.wait_for_selector(".word > .letter")
        colors = self.page.evaluate("""() => {
          const result={};
          for(const name of ['g','y','']){
            const word=document.createElement('span');word.className='word word-sm';
            const node=document.createElement('span');node.className='letter '+name;
            word.append(node);document.body.append(word);
            result[name||'gray']=getComputedStyle(node).backgroundColor;word.remove();}
          return result;
        }""")
        declared = self.page.evaluate("getComputedStyle(document.documentElement).getPropertyValue('--green').trim()")
        self.assertEqual(declared, "#6aaa64")
        self.assertEqual(colors["g"], "rgb(106, 170, 100)")
        self.assertEqual(colors["y"], "rgb(201, 180, 88)")
        self.assertEqual(colors["gray"], "rgb(120, 124, 126)")

    def sample_theme_colors(self):
        """--bg and the unplayed-tile background under the page's current
        color-scheme preference, read live with no reload in between."""
        return self.page.evaluate("""() => {
          const word=document.createElement('span');word.className='word word-sm';
          const node=document.createElement('span');node.className='letter blank';
          word.append(node);document.body.append(word);
          const result={
            bg:getComputedStyle(document.documentElement).getPropertyValue('--bg').trim(),
            blankTile:getComputedStyle(node).backgroundColor,
          };
          word.remove();
          return result;
        }""")

    def test_dark_mode_follows_os_color_scheme_live(self):
        # Default emulation is light; the unplayed tile matches the page
        # background, which is white.
        light = self.sample_theme_colors()
        self.assertEqual(light["bg"], "#ffffff")
        self.assertEqual(light["blankTile"], "rgb(255, 255, 255)")

        # Flipping the OS/browser preference repaints every themed color
        # immediately -- no reload, no in-page toggle -- because every color
        # in report_client.html reads a custom property rather than a literal.
        self.page.emulate_media(color_scheme="dark")
        dark = self.sample_theme_colors()
        self.assertNotEqual(dark["bg"], light["bg"])
        self.assertNotEqual(dark["blankTile"], light["blankTile"])
        # The unplayed tile still tracks the page background in dark mode.
        self.assertEqual(dark["blankTile"], "rgb(18, 18, 19)")

        # Flipping back is just as live.
        self.page.emulate_media(color_scheme="light")
        restored = self.sample_theme_colors()
        self.assertEqual(restored["bg"], light["bg"])
        self.assertEqual(restored["blankTile"], light["blankTile"])

    def render_sweep_marker(self):
        """Render a branch report with one live worker; the marker persists
        in the DOM afterward for a subsequent theme check with no rerender."""
        self.page.evaluate("""async () => {
          """ + SWEEP_BITMAP_JS + """
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.completed_candidate_bitmap=
            sweepBitmap(50,branch.data.queue.candidate_count);
          branch.data.workers=[{worker_id:'worker-3',worker_number:'3',updated_at:999,is_live:true,branch_key_hex:'01',branch_reference:'111111111111',candidate_index:75,current_candidate:'crane',current_candidate_is_answer:true}];
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
        }""")

    def sweep_marker_background_image(self):
        """The decoded SVG data URI currently behind the .sweep-digit."""
        return self.page.evaluate("""() => {
          const marker=document.querySelector('.sweep-digit');
          const raw=marker.style.backgroundImage;
          const uri=raw.slice('url("'.length,-'")'.length);
          return decodeURIComponent(uri);
        }""")

    def test_worker_marker_halo_tracks_theme_with_no_rerender(self):
        # The worker-marker digit is baked into an SVG data URI at render
        # time, so it must be actively refreshed on a color-scheme change --
        # reading --panel/--text live only fixes the *next* render.  This
        # never calls applyReport a second time: every other themed color
        # repaints on the OS/browser preference alone, and the marker must
        # keep up the same way, not wait for the next poll to replace it.
        self.render_sweep_marker()
        # The background poll (default every 2s) would otherwise call
        # fetchReport()/applyReport() again on its own schedule and rebuild
        # the marker from scratch with live colors, which would mask a
        # missing live-refresh path.  Blocking it means only the
        # media-query listener under test can update the marker already
        # on screen.
        self.page.route("**/api/view*", lambda route: route.abort())
        light_svg = self.sweep_marker_background_image()
        self.assertIn('stroke="#f8f9fa"', light_svg)
        self.assertIn('fill="#1a1a1b"', light_svg)

        self.page.emulate_media(color_scheme="dark")
        self.page.wait_for_function(
            "document.querySelector('.sweep-digit').style.backgroundImage.includes('%231c1c1e')"
        )
        dark_svg = self.sweep_marker_background_image()
        self.assertIn('stroke="#1c1c1e"', dark_svg)
        self.assertIn('fill="#e4e6eb"', dark_svg)

    def test_notch_is_drawn_in_the_letter_colour(self):
        # The one test with an opinion about notch colour: it must equal the
        # letter colour of the tile it sits on, which is what currentColor buys
        # -- white over a response colour, dark over the unplayed tile.
        tones = self.page.evaluate("""() => {
          const result = {};
          for (const tone of ['g', 'y', '', 'blank']) {
            const word = document.createElement('span');
            word.className = 'word word-sm is-answer';
            for (let index = 0; index < 5; index++) {
              const letter = document.createElement('span');
              letter.className = 'letter ' + tone;
              letter.textContent = 'A';
              word.append(letter);
            }
            document.body.append(word);
            const last = word.querySelector('.letter:nth-child(5)');
            result[tone || 'gray'] = {
              notch: getComputedStyle(last, '::after').borderTopColor,
              letter: getComputedStyle(last).color,
            };
            word.remove();
          }
          return result;
        }""")
        for tone, colors in tones.items():
            self.assertEqual(colors["notch"], colors["letter"], tone)

    def test_notch_renders_on_every_tone_and_size(self):
        drawn = self.page.evaluate("""() => {
          const result = {};
          for (const size of ['word-sm', 'word-md', 'word-lg']) {
            for (const tone of ['g', 'y', '', 'blank']) {
              const word = document.createElement('span');
              word.className = 'word ' + size + ' is-answer';
              for (let index = 0; index < 5; index++) {
                const letter = document.createElement('span');
                letter.className = 'letter ' + tone;
                letter.textContent = 'A';
                word.append(letter);
              }
              document.body.append(word);
              const after = getComputedStyle(
                word.querySelector('.letter:nth-child(5)'), '::after');
              result[size + '/' + (tone || 'gray')] =
                after.content !== 'none' && parseFloat(after.borderTopWidth) > 0;
              word.remove();
            }
          }
          return result;
        }""")
        self.assertEqual(len(drawn), 12)
        for combination, present in drawn.items():
            self.assertTrue(present, combination)

    def test_a_word_that_is_not_an_answer_carries_no_notch(self):
        absent = self.page.evaluate("""() => {
          const word = document.createElement('span');
          word.className = 'word word-sm';
          for (let index = 0; index < 5; index++) {
            const letter = document.createElement('span');
            letter.className = 'letter';
            letter.textContent = 'A';
            word.append(letter);
          }
          document.body.append(word);
          const after = getComputedStyle(
            word.querySelector('.letter:nth-child(5)'), '::after');
          const result = after.content === 'none'
            || parseFloat(after.borderTopWidth) === 0;
          word.remove();
          return result;
        }""")
        self.assertTrue(absent)

    def test_letters_sit_centred_in_their_tiles_at_every_size(self):
        # The browser rounds font ascent and descent to whole pixels and snaps
        # the baseline it derives from them, which left a capital up to a pixel
        # high in its tile.  Compare the baseline the tile actually uses against
        # the one cap-centring wants, computed from the font's real ink.
        offsets = self.page.evaluate("""() => {
          const inkExtents = (weight, family) => {
            const size = 600, box = 1200;
            const canvas = document.createElement('canvas');
            canvas.width = canvas.height = box;
            const context = canvas.getContext('2d', {willReadFrequently: true});
            context.fillStyle = '#fff'; context.fillRect(0, 0, box, box);
            context.fillStyle = '#000';
            context.font = weight + ' ' + size + 'px ' + family;
            context.textBaseline = 'alphabetic';
            context.fillText('HETIL', 40, 900);
            const pixels = context.getImageData(0, 0, box, box).data;
            let top = null, bottom = null;
            for (let y = 0; y < box; y++) {
              let inked = false;
              for (let x = 0; x < box; x++)
                if (pixels[(y * box + x) * 4] < 128) { inked = true; break; }
              if (inked) { if (top === null) top = y; bottom = y; }
            }
            return {ascent: (900 - top) / size, descent: (bottom + 1 - 900) / size};
          };
          const result = {};
          for (const size of ['word-sm', 'word-md', 'word-lg']) {
            const word = document.createElement('span');
            word.className = 'word ' + size;
            const letter = document.createElement('span');
            letter.className = 'letter'; letter.textContent = 'H';
            word.append(letter); document.body.append(word);
            const style = getComputedStyle(letter);
            const ink = inkExtents(style.fontWeight, style.fontFamily);
            const tile = parseFloat(style.height);
            const fontSize = parseFloat(style.fontSize);
            const marker = document.createElement('span');
            marker.style.cssText = 'display:inline-block;width:0;height:0';
            letter.append(marker);
            const actual = marker.getBoundingClientRect().top
              - letter.getBoundingClientRect().top;
            const wanted = (tile + (ink.ascent - ink.descent) * fontSize) / 2;
            word.remove();
            result[size] = actual - wanted;
          }
          return result;
        }""")
        # A baseline can only land on a whole pixel, so half a pixel is the
        # floor; before the correction the smallest tile was a full pixel out.
        for size, offset in offsets.items():
            self.assertLessEqual(abs(offset), 0.5 + 1e-9, f"{size} off by {offset}")

    def test_tile_letters_share_the_baseline_of_adjacent_text(self):
        delta = self.page.evaluate("""() => {
          const line = document.createElement('div');
          line.style.cssText = 'font:13px/1.4 monospace';
          const before = document.createElement('span');
          before.style.cssText = 'display:inline-block;width:0;height:0';
          const word = document.createElement('span');
          word.className = 'word word-sm';
          for (const character of 'CRANE') {
            const letter = document.createElement('span');
            letter.className = 'letter blank'; letter.textContent = character;
            word.append(letter);
          }
          line.append('best ', before, word);
          document.body.append(line);
          const inside = document.createElement('span');
          inside.style.cssText = 'display:inline-block;width:0;height:0';
          word.querySelector('.letter').append(inside);
          const result = inside.getBoundingClientRect().top
            - before.getBoundingClientRect().top;
          line.remove();
          return result;
        }""")
        self.assertLessEqual(abs(delta), 1.0, f"tile baseline off by {delta}px")

    def copy_selection(self, locator):
        """Text the clipboard would receive for a selection of `locator`."""
        return locator.evaluate("""(host) => {
          const range = document.createRange();
          range.selectNodeContents(host);
          const selection = getSelection();
          selection.removeAllRanges();
          selection.addRange(range);
          const data = new DataTransfer();
          const event = new ClipboardEvent(
            'copy', {clipboardData: data, bubbles: true, cancelable: true});
          document.dispatchEvent(event);
          selection.removeAllRanges();
          return {text: data.getData('text/plain'), handled: event.defaultPrevented};
        }""")

    def test_copying_a_word_yields_text_the_branch_target_box_parses(self):
        # The response lives in the tile colors, which no selection can reach,
        # so a copied word carries its pattern as spine text instead.
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("section:has-text('Reached via') .word")
        copied = self.copy_selection(
            self.page.locator("section:has-text('Reached via') .tiles").first)
        self.assertTrue(copied["handled"])
        self.assertEqual(copied["text"], "RAISE -----")
        self.assertNotIn("\n", copied["text"])
        # Round trip: paste it back and the same branch comes up.
        self.page.fill("#branch-target-input", copied["text"])
        self.page.click("#apply")
        self.page.wait_for_selector("section:has-text('Identity')")
        self.assertIn("@1111", self.page.locator(
            "section:has-text('Identity')").first.inner_text())

    def test_copying_a_multi_guess_spine_stays_on_one_line(self):
        self.page.locator("[data-kind=queue]").click()
        self.page.wait_for_selector(".card .tiles .word")
        copied = self.page.evaluate("""() => {
          const spine = [...document.querySelectorAll('.card .tiles')]
            .find(node => node.querySelectorAll('.word').length > 1);
          const range = document.createRange();
          range.selectNodeContents(spine);
          const selection = getSelection();
          selection.removeAllRanges(); selection.addRange(range);
          const data = new DataTransfer();
          document.dispatchEvent(new ClipboardEvent(
            'copy', {clipboardData: data, bubbles: true, cancelable: true}));
          selection.removeAllRanges();
          return data.getData('text/plain');
        }""")
        self.assertNotIn("\n", copied)
        self.assertEqual(copied, "RAISE ----- ALIBI y----")

    def test_copying_part_of_a_word_still_yields_the_whole_guess(self):
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("section:has-text('Reached via') .word")
        copied = self.page.evaluate("""() => {
          const word = document.querySelector("section .tiles .word");
          const range = document.createRange();
          range.setStart(word.children[1].firstChild, 0);
          range.setEnd(word.children[3].firstChild, 1);
          const selection = getSelection();
          selection.removeAllRanges(); selection.addRange(range);
          const data = new DataTransfer();
          document.dispatchEvent(new ClipboardEvent(
            'copy', {clipboardData: data, bubbles: true, cancelable: true}));
          selection.removeAllRanges();
          return data.getData('text/plain');
        }""")
        self.assertEqual(copied, "RAISE -----")

    def test_copying_prose_is_left_to_the_browser(self):
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("section:has-text('Identity')")
        copied = self.copy_selection(
            self.page.locator("section:has-text('Identity') .metrics").first)
        self.assertFalse(copied["handled"])

    def test_copying_prose_that_contains_a_word_is_left_to_the_browser(self):
        # The case with teeth: a fact row holds both prose and a word.  Rewriting
        # it would flatten the row, because textContent carries neither the line
        # breaks block layout makes nor the middots generated content draws.
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("section:has-text('Queue') .labeled-facts")
        facts = self.page.locator("section:has-text('Queue') .labeled-facts").first
        self.assertGreater(facts.locator(".word").count(), 0)
        copied = self.copy_selection(facts)
        self.assertFalse(copied["handled"], copied["text"])

    def test_copying_a_whole_report_keeps_its_line_structure(self):
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("section:has-text('Queue')")
        result = self.page.evaluate("""() => {
          const range = document.createRange();
          range.selectNodeContents(document.getElementById('report'));
          const selection = getSelection();
          selection.removeAllRanges(); selection.addRange(range);
          const native = selection.toString();
          const data = new DataTransfer();
          const event = new ClipboardEvent(
            'copy', {clipboardData: data, bubbles: true, cancelable: true});
          document.dispatchEvent(event);
          selection.removeAllRanges();
          return {handled: event.defaultPrevented,
                  nativeLines: native.split(String.fromCharCode(10)).length};
        }""")
        self.assertFalse(result["handled"])
        self.assertGreater(result["nativeLines"], 20)

    def test_copy_spine_button_and_a_copied_selection_agree(self):
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("section:has-text('Reached via') .word")
        selected = self.copy_selection(
            self.page.locator("section:has-text('Reached via') .tiles").first)
        self.page.evaluate("""() => {
          Object.defineProperty(navigator, 'clipboard', {
            configurable: true, value: undefined,
          });
          window.__copiedText = null;
          document.execCommand = command => {
            if (command !== 'copy') return false;
            window.__copiedText = document.activeElement.value;
            return true;
          };
        }""")
        self.page.click("section:has-text('Reached via') button:has-text('Copy spine')")
        self.page.wait_for_selector(
            "section:has-text('Reached via') button:has-text('Copied')")
        self.assertEqual(
            self.page.evaluate("() => window.__copiedText"), selected["text"])

    def test_rendered_views_mark_answers_on_colored_and_heading_tiles(self):
        # Guards the coverage hole the fixtures used to have: every answer flag
        # sat on a small unplayed tile, so a notch that failed on a response
        # color or at heading size would have gone unseen.
        self.page.goto(self.base_url + "?branch_target=CACHE")
        self.page.wait_for_selector("h2 .word")
        heading = self.page.locator("h2 .word").first
        self.assertTrue(self.answer_notch(heading))
        self.assertIn("word-lg", heading.get_attribute("class"))
        group = self.page.locator(".grid .card .word").first
        self.assertTrue(self.answer_notch(group))
        self.assertGreater(
            group.locator(".letter.g, .letter.y, .letter:not(.blank)").count(), 0)

        self.page.goto(self.base_url)
        self.page.wait_for_selector(".card .tiles .word")
        colored = self.page.locator(
            ".card .tiles .word:has(.letter.y), .card .tiles .word:has(.letter.g)"
        ).first
        self.assertTrue(self.answer_notch(colored))

    def test_unmeasurable_font_gives_up_centring_once_not_every_repaint(self):
        # centerLetters runs from applyReport, so a failure that does not latch
        # rasterises a 1200x1200 canvas on every poll forever.  A browser whose
        # canvas reads back blank (privacy hardening) is the reachable case.
        page = self.browser.new_page(viewport={"width": 1200, "height": 800})
        try:
            page.add_init_script("""
              window.__readbacks = 0;
              const original = CanvasRenderingContext2D.prototype.getImageData;
              CanvasRenderingContext2D.prototype.getImageData = function (...args) {
                window.__readbacks++;
                const data = original.apply(this, args);
                data.data.fill(255);
                return data;
              };
            """)
            page.goto(self.base_url)
            page.wait_for_selector(".card")
            at_load = page.evaluate("() => window.__readbacks")
            self.assertGreater(at_load, 0)
            page.evaluate("""async () => {
              const report = await (await fetch('/api/view')).json();
              for (let index = 0; index < 5; index++)
                applyReport(report, null, __reportClient.getState());
            }""")
            self.assertEqual(page.evaluate("() => window.__readbacks"), at_load)
        finally:
            page.close()

    def test_notch_geometry_scales_with_the_tile(self):
        # Both the notch and the gap holding it off the corner are tile ratios.
        # The inset is derived from --tile, which only exists on the word, so a
        # declaration in the wrong place computes invalid and silently falls
        # back to auto -- visible only by measuring.
        geometry = self.page.evaluate("""() => {
          const result = {};
          for (const size of ['word-sm', 'word-md', 'word-lg']) {
            const word = document.createElement('span');
            word.className = 'word ' + size + ' is-answer';
            for (let index = 0; index < 5; index++) {
              const letter = document.createElement('span');
              letter.className = 'letter'; letter.textContent = 'A';
              word.append(letter);
            }
            document.body.append(word);
            const last = word.querySelector('.letter:nth-child(5)');
            const after = getComputedStyle(last, '::after');
            const tile = parseFloat(getComputedStyle(last).height);
            result[size] = {
              notch: parseFloat(after.borderTopWidth) / tile,
              inset: parseFloat(after.top) / tile,
            };
            word.remove();
          }
          return result;
        }""")
        ratios = {size: value["inset"] for size, value in geometry.items()}
        self.assertEqual(len(set(round(ratio, 4) for ratio in ratios.values())), 1, ratios)
        for size, value in geometry.items():
            self.assertAlmostEqual(value["inset"], 0.07, places=3, msg=size)
            self.assertAlmostEqual(value["notch"], 0.38, places=1, msg=size)

    def test_a_lattice_rational_wraps_instead_of_leaving_the_card(self):
        # An ERD on the lattice trails a rational whose width grows with the
        # answer count, so "best CLART 3.131 1,572/502" is wider than a branch
        # card.  Held rigid it left the card; it may wrap after the decimal,
        # but the word must never split from the decimal it earned.
        for width in (390, 480, 700, 1200):
            self.page.set_viewport_size({"width": width, "height": 900})
            self.page.goto(self.base_url)
            self.page.wait_for_selector(".card")
            measured = self.page.evaluate("""async () => {
              """ + SWEEP_BITMAP_JS + """
              const report = await (await fetch('/api/view')).json();
              report.data.branches = [{...report.data.branches[0],
                answer_count: 502, candidate_count: 14855,
                completed_candidate_count: 6363, best_guess: 'clart',
                best_guess_is_answer: false, best_erd: 1572 / 502,
                best_erd_numerator: 1572, best_erd_denominator: 502,
                worker_count: 1,
                completed_candidate_bitmap: sweepBitmap(0, 14855),
                spine: [{word: 'raise', pattern: '-----'}]}];
              applyReport(report, null, {...__reportClient.getState()});
              const card = document.querySelector('.card');
              const fact = [...document.querySelectorAll('.stat-line > span')]
                .find(item => item.textContent.includes('best'));
              const pair = fact.querySelector('.word-erd-pair');
              return {
                text: fact.textContent,
                overflow: fact.getBoundingClientRect().right
                          - card.getBoundingClientRect().right,
                pairLines: pair.getClientRects().length,
                pairText: pair.textContent,
              };
            }""")
            self.assertIn("1,572/502", measured["text"])
            self.assertLessEqual(
                measured["overflow"], 0.5,
                f"the ERD left the card at {width}px: {measured}")
            # The pair is one unbroken run: CLART and 3.131 together.
            self.assertEqual(measured["pairLines"], 1, measured)
            self.assertEqual(measured["pairText"], "CLART 3.131", measured)

    def test_no_horizontal_scroll_at_required_widths(self):
        # Every view, not just whichever one setUp left loaded: the tree view
        # reached phone widths overflowing because it was never measured here.
        for path in (
            "", "?kind=queue", "?kind=workers", "?kind=cache", "?kind=hotspots",
            "?kind=work_distribution",
            "?kind=leaderboard", "?kind=openers", "?kind=queue&tree=1",
            "?kind=word", "?kind=branch&branch_target=CRANE",
            "?branch_target=RAISE+.....",
            "?branch_target=RAISE+.....&tree=1",
            # The word view carries the word-progress table, which is wider
            # than a phone and must scroll inside its own box.
            "?branch_target=SALET",
        ):
            self.page.goto(self.base_url + path)
            self.page.wait_for_selector("h1")
            if "branch_target=SALET" in path:
                self.page.wait_for_selector("table.word-progress")
            # A select is as wide as its longest option, so the filter panel
            # is measured open as well as closed.
            for filters_open in (False, True):
                self.page.locator("details.filters").evaluate(
                    "(node, open) => { node.open = open; }", filters_open)
                for width in (375, 390, 480, 800, 1200):
                    with self.subTest(path=path or "overview", width=width,
                                      filters_open=filters_open):
                        self.page.set_viewport_size(
                            {"width": width, "height": 800})
                        measured = self.page.evaluate(
                            "() => ({scroll: document.documentElement.scrollWidth,"
                            " client: document.documentElement.clientWidth})"
                        )
                        self.assertLessEqual(
                            measured["scroll"], measured["client"])

    def test_touch_layout_does_not_cover_controls_with_sticky_header(self):
        context = self.browser.new_context(
            viewport={"width": 800, "height": 600},
            has_touch=True,
            is_mobile=True,
        )
        page = context.new_page()
        try:
            page.goto(self.base_url)
            page.wait_for_selector("h1")
            self.assertEqual(
                page.locator("header").evaluate(
                    "node => getComputedStyle(node).position"
                ),
                "static",
            )
        finally:
            context.close()

    def test_tablet_leaderboard_keeps_legends_for_unlabeled_bar_segments(self):
        context = self.browser.new_context(
            viewport={"width": 834, "height": 1112},
            has_touch=True,
            is_mobile=True,
        )
        page = context.new_page()
        try:
            # A card fetches its breakdown as it comes on screen, so the
            # groups under measurement are supplied by the detail request
            # rather than written into the ranking.  Installed before the
            # page loads, because the first cards fetch as soon as they draw.
            page.add_init_script("""(() => {
              const realFetch = window.fetch.bind(window);
              window.fetch = (url, options) => realFetch(url, options).then(async response => {
                if (!String(url).includes('branch_target=')) return response;
                const report = await response.json();
                report.data.detail = {
                  word: 'salet', available: true, word_is_answer: false,
                  answer_count: 284,
                  response_groups: [
                    ...Array.from({length: 24}, (_, index) => ({
                      pattern: String(index), answer_count: 1,
                    })),
                    ...[2, 5, 9, 17, 33, 65, 129].map((answer_count, index) => ({
                      pattern: 'large-' + String(index), answer_count,
                    })),
                  ],
                };
                return new Response(JSON.stringify(report), {
                  status: 200, headers: {'Content-Type': 'application/json'},
                });
              });
            })();""")
            page.goto(self.base_url + "?kind=leaderboard")
            page.wait_for_selector(".response-bucket-legend > span")
            measured = page.evaluate("""async () => {
              await new Promise(requestAnimationFrame);
              const segment = [...document.querySelectorAll('.response-count-segment')]
                .find(node => node.title.startsWith('2–4 answers'));
              const legend = [...document.querySelectorAll('.response-bucket-legend > span')]
                .find(node => node.textContent === '2–4 words: 1');
              return {
                touch: matchMedia('(hover:none) and (pointer:coarse)').matches,
                fontSize: getComputedStyle(segment).fontSize,
                segmentText: segment.textContent,
                legendText: legend?.textContent,
              };
            }""")
            self.assertTrue(measured["touch"], measured)
            self.assertNotEqual(measured["fontSize"], "0px", measured)
            self.assertEqual(measured["segmentText"], "", measured)
            self.assertEqual(measured["legendText"], "2–4 words: 1", measured)
        finally:
            context.close()

    def test_leaderboard_legend_labels_never_overlap_after_an_unhandled_resize(self):
        # The bucket legend lays its labels out with plain CSS grid flow, so
        # no two labels can overlap regardless of the card's width or
        # whether a render has ever run at that width. setUp's page is
        # already 1200px wide; each width below drops straight to it with no
        # wait, so nothing gets a chance to re-render first.
        self.page.goto(self.base_url + "?kind=leaderboard")
        self.page.wait_for_selector(".grid.leaderboard > .leaderboard-card")
        self._leaderboard_breakdown(0)
        self.page.wait_for_selector(".response-bucket-legend > span")
        for width in (375, 480, 600, 700, 800, 801, 900, 1000, 1100, 1199, 1200):
            with self.subTest(width=width):
                self.page.set_viewport_size({"width": width, "height": 800})
                overlaps = self.page.evaluate("""() => {
                  const overlaps = [];
                  for (const legend of document.querySelectorAll('.response-bucket-legend')) {
                    const spans = [...legend.querySelectorAll(':scope > span')]
                      .map(span => span.getBoundingClientRect());
                    for (let i = 0; i < spans.length; i++) {
                      for (let j = i + 1; j < spans.length; j++) {
                        const a = spans[i], b = spans[j];
                        if (a.left < b.right && b.left < a.right &&
                            a.top < b.bottom && b.top < a.bottom) {
                          overlaps.push([i, j]);
                        }
                      }
                    }
                  }
                  return overlaps;
                }""")
                self.assertEqual(overlaps, [], overlaps)

    def test_branch_report_renders_candidate_sweep_with_worker_marker(self):
        result = self.page.evaluate("""async () => {
          """ + SWEEP_BITMAP_JS + """
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.completed_candidate_bitmap=
            sweepBitmap(50,branch.data.queue.candidate_count);
          branch.data.workers=[{worker_id:'worker-3',worker_number:'3',updated_at:999,is_live:true,branch_key_hex:'01',branch_reference:'111111111111',candidate_index:75,current_candidate:'crane',current_candidate_is_answer:true}];
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          const cells=[...document.querySelectorAll('.sweep-cell')];
          return {cellCount:cells.length,firstFill:cells[0].style.getPropertyValue('--fill'),lastFill:cells[cells.length-1].style.getPropertyValue('--fill'),fills:cells.map(cell=>Number.parseInt(cell.style.getPropertyValue('--fill'),10)),markers:[...document.querySelectorAll('.sweep-digit')].map(digit=>digit.dataset.workerNumber)};
        }""")
        self.assertEqual(result["cellCount"], 50)
        self.assertEqual(result["firstFill"], "100%")
        self.assertEqual(result["lastFill"], "0%")
        self.assertEqual(result["markers"], ["3"])
        self.assertFalse(any(85 < fill < 100 for fill in result["fills"]))

    def test_completed_sweep_cells_are_marked_for_desaturated_color(self):
        result = self.page.evaluate("""async () => {
          """ + SWEEP_BITMAP_JS + """
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.completed_candidate_bitmap=sweepBitmap(
            branch.data.queue.candidate_count,branch.data.queue.candidate_count);
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          const cells=[...document.querySelectorAll('.sweep-cell')];
          const rootStyle=getComputedStyle(document.documentElement);
          const probe=document.createElement('span');
          probe.style.color=rootStyle.getPropertyValue('--green-complete');
          document.body.append(probe);
          const greenCompleteColor=getComputedStyle(probe).color;
          probe.style.color=rootStyle.getPropertyValue('--green');
          const greenColor=getComputedStyle(probe).color;
          probe.remove();
          return {
            completeCount:cells.filter(cell=>cell.classList.contains('complete')).length,
            completeColor:getComputedStyle(cells[0]).backgroundColor,
            greenCompleteColor,
            greenColor,
          };
        }""")
        self.assertEqual(result["completeCount"], 50)
        # A completed cell's flat fill is the --green-complete custom
        # property, distinct from the --green used while filling — not a
        # specific shade, so this survives future tuning of either color.
        self.assertEqual(result["completeColor"], result["greenCompleteColor"])
        self.assertNotEqual(result["completeColor"], result["greenColor"])

    def test_overview_branch_cards_render_sweep_with_worker_markers(self):
        result = self.page.evaluate("""() => {
          const cards=[...document.querySelectorAll('#report .grid article.card.clickable')];
          const first=cards.find(card=>card.dataset.identity==='01');
          const cells=[...first.querySelectorAll('.sweep-cell')];
          return {sweepCount:document.querySelectorAll('#report .sweep').length,cellCount:cells.length,workerNumbers:[...first.querySelectorAll('.sweep-digit')].map(digit=>digit.dataset.workerNumber),fullCells:cells.filter(cell=>cell.style.getPropertyValue('--fill')==='100%').length};
        }""")
        self.assertEqual(result["sweepCount"], 3)
        self.assertEqual(result["cellCount"], 50)
        self.assertEqual(result["workerNumbers"], ["0"])
        self.assertGreater(result["fullCells"], 0)

    def test_worker_marker_slides_between_cells_on_progress(self):
        result = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          const makeWorker=index=>({worker_id:'worker-3',worker_number:'3',updated_at:999,is_live:true,branch_key_hex:'01',branch_reference:'111111111111',candidate_index:index,current_candidate:'crane',current_candidate_is_answer:true});
          branch.data.workers=[makeWorker(10)];
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          const moved=structuredClone(branch);moved.data.workers=[makeWorker(80)];
          applyReport(moved,branch,{...__reportClient.getState(),branch_target:'RAISE .....'});
          const marker=document.querySelector('.sweep-marker');
          const during=Number.parseFloat(getComputedStyle(marker).left);
          await new Promise(resolve=>setTimeout(resolve,700));
          const settled=Number.parseFloat(getComputedStyle(marker).left);

          const rebranched=structuredClone(branch);rebranched.data.workers=[{...makeWorker(80),branch_key_hex:'02',branch_reference:'222222222222'}];
          applyReport(rebranched,branch,{...__reportClient.getState(),branch_target:'RAISE .....'});
          const jumped=document.querySelector('.sweep-marker');
          const immediate=Number.parseFloat(getComputedStyle(jumped).left);
          const fadingIn=getComputedStyle(jumped).opacity;
          return {during,settled,immediate,fadingIn};
        }""")
        self.assertLess(result["during"], result["settled"] - 10)
        self.assertAlmostEqual(result["immediate"], result["settled"], delta=2)
        self.assertLess(float(result["fadingIn"]), 1)

    def test_worker_markers_carry_a_pointer_triangle(self):
        result = self.page.evaluate("""() => {
          const marker=document.querySelector('.sweep-marker');
          const after=getComputedStyle(marker,'::after');
          return {content:after.content,bottomColor:after.borderBottomColor,bottomWidth:parseFloat(after.borderBottomWidth),leftColor:after.borderLeftColor,textColor:getComputedStyle(document.documentElement).getPropertyValue('--text').trim(),markerCount:document.querySelectorAll('.sweep-marker').length};
        }""")
        self.assertNotEqual(result["content"], "none")
        self.assertGreater(result["bottomWidth"], 0)
        self.assertEqual(result["bottomColor"], "rgb(26, 26, 27)")
        self.assertIn("rgba(0, 0, 0, 0)", result["leftColor"])

    def test_rows_without_claim_indexes_fall_back_to_progress_bar(self):
        self.page.locator("[data-kind=queue]").click()
        self.page.wait_for_selector("text=queue report")
        self.assertEqual(self.page.locator("#report .sweep").count(), 0)
        self.assertGreater(self.page.locator("#report .progress").count(), 0)

    def test_a_spine_is_one_row_or_one_column_never_a_ragged_mix(self):
        # A guess and its response are one object now, so the old hazard (a word
        # wrapping away from its pattern) cannot arise.  What can is a spine
        # laying some guesses across and wrapping the rest onto a second row;
        # the whole spine drops to a column instead, and never clips.
        for width in (320, 375, 390, 600, 1200):
            self.page.set_viewport_size({"width": width, "height": 900})
            for path in ("", "?branch_target=RAISE+.....", "?kind=queue"):
                self.page.goto(self.base_url + path)
                self.page.wait_for_selector(".tiles")
                spines = self.page.evaluate("""() => [...document.querySelectorAll('.tiles')]
                  .map(node => {
                    const words = [...node.querySelectorAll('.word')];
                    const tops = new Set(words.map(
                      word => Math.round(word.getBoundingClientRect().top)));
                    return {stacked: node.classList.contains('stacked'),
                            clipped: node.scrollWidth > node.clientWidth,
                            words: words.length, rows: tops.size};
                  })""")
                self.assertTrue(spines, f"no spine at {width} on {path!r}")
                for spine in spines:
                    where = f"at {width} on {path!r}: {spine}"
                    self.assertFalse(spine["clipped"], f"spine clipped {where}")
                    # One row carrying every guess, or one guess per row.  Any
                    # count between the two is the ragged mix this forbids.
                    self.assertEqual(
                        spine["rows"],
                        spine["words"] if spine["stacked"] else 1,
                        f"ragged spine {where}")

    def test_integers_use_comma_separators(self):
        self.apply_branch_target("RAISE .....")
        self.page.wait_for_selector("text=branch report")
        text = self.page.locator("#report").inner_text()
        self.assertIn("12,000", text)
        self.assertNotIn("12000", text)

    def test_candidates_are_uppercase_and_answers_are_notched(self):
        text = self.page.evaluate("""async () => {
          const branch=await (await fetch('/api/view?branch_target=RAISE%20.....')).json();
          branch.data.workers=[{worker_id:'worker-3',worker_number:'3',updated_at:999,is_live:true,branch_key_hex:'01',branch_reference:'111111111111',current_candidate:'crane',current_candidate_is_answer:true,current_max_guess_depth:2,nodes_per_second:10}];
          applyReport(branch,null,{...__reportClient.getState(),branch_target:'RAISE .....'});
          return document.querySelector('#report').innerText;
        }""")
        self.assertIn("CRANE", text)
        self.assertNotIn("crane", text)
        self.assertTrue(self.answer_notch(
            self.page.locator(".card.worker .word").first))

    def test_hotspot_population_is_humanized_and_hex_is_hidden(self):
        self.page.locator("[data-kind=hotspots]").click()
        self.page.wait_for_selector("text=hotspots report")
        text = self.page.locator("#report").inner_text()
        self.assertIn("recent cut-reuse misses", text)
        self.assertNotIn("recent_cut_reuse_misses", text)
        self.page.locator("[data-kind=cache]").click()
        self.page.wait_for_selector("text=cache report")
        cache_text = self.page.locator("#report").inner_text()
        self.assertNotIn("branch key hex", cache_text)
        self.assertNotIn("branch_key_hex", cache_text)

    def open_work_distribution(self):
        self.page.locator("[data-kind=work_distribution]").click()
        self.page.wait_for_selector("table.work-distribution")

    def test_work_distribution_renders_every_band_with_its_ratio(self):
        self.open_work_distribution()
        labels = self.page.locator(
            "table.work-distribution tbody tr td:first-child"
        ).all_inner_texts()
        self.assertEqual(
            labels, ["<=2s", "2-30s", "30s-5m", "5m-1h", ">1h"])
        text = self.page.locator("#report").inner_text()
        self.assertIn("finalized branches", text)
        self.assertNotIn("epoch_finalized_branches", text)
        self.assertIn("whole epoch", text)
        # The cheap band coordinates far out of proportion to its work and the
        # expensive band far under; both are called out rather than left in the
        # column for the reader to find.
        self.assertEqual(
            self.page.locator(
                "table.work-distribution tbody tr:first-child td.ratio-heavy"
            ).count(), 1)
        self.assertEqual(
            self.page.locator(
                "table.work-distribution tbody tr:last-child td.ratio-light"
            ).count(), 1)

    def test_work_distribution_counts_are_thousands_separated(self):
        self.open_work_distribution()
        row = self.page.locator(
            "table.work-distribution tbody tr").last.inner_text()
        self.assertIn("360,000,000", row)
        self.assertNotIn("360000000", row)

    def test_work_distribution_names_branches_it_could_not_band(self):
        # A branch with no recorded worker time is excluded rather than seated
        # in the cheapest band, and the reader is told it exists.
        self.open_work_distribution()
        text = self.page.locator("#report").inner_text()
        self.assertIn("unrecorded worker or coordination time", text)

    def _distribution_requests(self):
        """Record every distribution scan the page starts from now on."""
        requests = []
        self.page.on("request", lambda request: (
            requests.append(request.url)
            if "/api/view/work-distribution" in request.url else None))
        return requests

    def test_work_distribution_is_exempt_while_its_first_scan_is_in_flight(self):
        # A scan slower than STUCK_REQUEST_TIMEOUT_MILLIS would otherwise be aborted and
        # restarted while lastReport still held the previous view, and an
        # aborted fetch does not stop the query already running on the server.
        # The exemption must hold from the moment the scan starts, not from the
        # moment its report lands.
        self.page.goto(self.base_url)
        self.page.wait_for_selector("#report h1:text-is('overview report')")
        in_flight = self.page.evaluate("""async () => {
          let release;
          const held = new Promise(resolve => { release = resolve; });
          const realFetch = window.fetch;
          window.fetch = (...args) => String(args[0]).includes('work-distribution')
            ? held.then(() => realFetch(...args)) : realFetch(...args);
          const before = __reportClient.getState();
          __reportClient.setState({...before, kind: 'work_distribution'});
          await new Promise(resolve => setTimeout(resolve, 50));
          const skipped = window.__skipAutomaticScanProbe();
          release();
          window.fetch = realFetch;
          return skipped;
        }""")
        self.assertTrue(in_flight)

    def test_work_distribution_retries_a_failed_change_of_context(self):
        # A cached report is an exemption only for the request that produced it.
        # Changing epoch, window or answer count and having that scan fail
        # leaves the previous distribution payload in lastReport; matching on
        # kind alone would suppress every retry, and the failed navigation has
        # already replaced the report with an error that takes the Refresh
        # button with it, so nothing could restart the view.
        self.open_work_distribution()
        self.page.route("**/api/view/work-distribution**",
                        lambda route: route.abort())
        stranded = self.page.evaluate("""async () => {
          __reportClient.setState({...__reportClient.getState(), epoch: 11});
          await new Promise(resolve => setTimeout(resolve, 400));
          return window.__skipAutomaticScanProbe();
        }""")
        self.assertFalse(stranded)
        self.page.unroute("**/api/view/work-distribution**")
        self.page.wait_for_selector("table.work-distribution")

    def test_work_distribution_does_not_rescan_when_the_tab_is_reentered(self):
        # visibilitychange refreshes every other view on return.  Here it would
        # break the UI's own promise that the view does not auto-refresh, and
        # while a slow scan is in flight it would abort the browser request and
        # start a second full scan the server runs alongside the first.
        self.open_work_distribution()
        requests = self._distribution_requests()
        self.page.evaluate(
            "() => document.dispatchEvent(new Event('visibilitychange'))")
        self.page.wait_for_timeout(500)
        self.assertEqual(requests, [])

    def test_work_distribution_recovers_when_its_first_scan_never_lands(self):
        # A page opened in a background tab early-returns from fetchReport while
        # hidden, and a first scan can simply fail; either way the view reaches
        # a state with no report of its kind and nothing in flight.  Exempting
        # on the selected kind alone would stand it up empty with no path that
        # ever starts a scan, so the exemption must lift here.
        self.page.goto(self.base_url)
        self.page.wait_for_selector("#report h1:text-is('overview report')")
        self.page.route("**/api/view/work-distribution**",
                        lambda route: route.abort())
        stranded = self.page.evaluate("""async () => {
          __reportClient.setState({...__reportClient.getState(),
                                   kind: 'work_distribution'});
          await new Promise(resolve => setTimeout(resolve, 400));
          return {kind: __reportClient.getState().kind,
                  skipped: window.__skipAutomaticScanProbe()};
        }""")
        # The kind is selected and the exemption is lifted, which is what lets
        # the poll or a return to the tab try again.
        self.assertEqual(stranded["kind"], "work_distribution")
        self.assertFalse(stranded["skipped"])
        self.page.unroute("**/api/view/work-distribution**")
        self.page.wait_for_selector("table.work-distribution")

    def test_work_distribution_does_not_refetch_on_the_poll_timer(self):
        # The scan outlasts the poll interval, so a timer-driven refetch would
        # pile scans on top of each other.
        self.open_work_distribution()
        requests = []
        self.page.on("request", lambda request: (
            requests.append(request.url)
            if "/api/view/work-distribution" in request.url else None))
        self.page.wait_for_timeout(2500)
        self.assertEqual(requests, [])
        # Explicit refresh still works: the view is off the clock, not frozen.
        self.page.locator("#work-distribution-refresh").click()
        self.page.wait_for_timeout(500)
        self.assertEqual(len(requests), 1)

    def test_work_distribution_withdraws_filters_it_cannot_honor(self):
        # A control the report ignores is worse than no control: it invites a
        # filter whose absence from the result reads as "no such branches".
        self.open_work_distribution()
        self.page.locator("details.filters").evaluate("node => node.open = true")
        self.assertTrue(self.page.locator("#branch-status-filters").is_hidden())
        self.assertTrue(self.page.locator("#budget-field").is_hidden())
        self.assertTrue(self.page.locator("#priority-field").is_hidden())
        self.assertTrue(self.page.locator("#sort-field").is_hidden())
        self.assertTrue(self.page.locator("#limit-field").is_hidden())
        self.assertTrue(self.page.locator("#by-field").is_hidden())
        # The answer-count range is applied, so it stays; the telemetry bounds
        # are shared with hotspots and stay too.
        self.assertTrue(self.page.locator("#minimum-answer-count").is_visible())
        self.assertTrue(self.page.locator("#maximum-answer-count").is_visible())
        self.assertTrue(self.page.locator("#epoch-field").is_visible())
        self.assertTrue(self.page.locator("#since-seconds-field").is_visible())
        # A page cursor the API refuses must never leave the client, or the
        # view breaks on a parameter the reader cannot see or clear.
        self.assertEqual(
            self.page.evaluate(
                "() => __reportClient.getState().finalization_cursor"),
            "")

    def test_a_tree_asked_of_the_overview_opens_the_overview(self):
        self.page.goto(self.base_url + "?tree=1")
        self.page.wait_for_selector("text=overview report")
        state = self.page.evaluate("() => __reportClient.getState()")
        self.assertFalse(state["tree"])
        self.assertEqual(state["branch_status"], ["evaluating", "finalizing"])
        self.assertEqual(
            self.page.locator("[data-overview]").get_attribute("aria-current"),
            "page")
        self.assertTrue(self.page.locator("#layout-toggle").is_hidden())

    def test_work_distribution_offers_no_tree_layout(self):
        self.open_work_distribution()
        self.assertTrue(self.page.locator("#layout-toggle").is_hidden())

    def open_sources(self):
        self.page.locator("[data-kind=openers]").click()
        self.page.wait_for_selector("#report h1:text-is('openers report')")

    def test_overview_hides_opener_state_filters(self):
        self.page.goto(self.base_url)
        self.page.wait_for_selector("#report h1:text-is('overview report')")
        self.page.locator("details.filters").evaluate("node => node.open = true")
        self.assertTrue(self.page.locator("#opener-state-filters").is_hidden())

    def test_sources_view_collapses_every_word_to_one_card(self):
        # The report's unit is the source word: three queued roots owning 1,376
        # branches between them read as three cards, and no branch card is
        # rendered until one of them is named.
        self.open_sources()
        requests = self.page.locator(".card.source-word")
        self.assertEqual(requests.count(), 3)
        self.assertEqual(
            self.page.locator("[data-grid-key=source-memberships]").count(), 0
        )
        # Grouped by state out of the box: the fixture's two queued words and
        # its one complete word read as two groups without touching a control.
        self.assertEqual(
            self.page.evaluate("() => __reportClient.getState().group_by"), "state")
        groups = self.page.locator(".source-word-groups > details")
        self.assertEqual(groups.count(), 2)
        self.assertEqual(
            [" ".join(groups.nth(index).locator("summary strong").inner_text().split())
             for index in range(2)],
            ["queued", "complete"])
        metrics = " ".join(
            self.page.locator("#report .metrics").first.inner_text().split()
        )
        self.assertIn("3 openers", metrics)
        self.assertIn("1,376 branches", metrics)
        self.assertIn("1,211 open", metrics)
        request_text = " ".join(requests.first.inner_text().split())
        self.assertIn("priority 5", request_text)
        self.assertIn("1,240 branches", request_text)
        self.assertIn("1,203 open", request_text)
        self.assertIn("37 done", request_text)
        self.assertIn("12 direct", request_text)
        self.assertIn("3 workers", request_text)
        # A word queued more than once is still one card, and says so rather
        # than splitting into a card per request.
        self.assertIn("2 requests", request_text)
        complete_text = " ".join(
            requests.filter(has_text="CRANE").inner_text().split())
        self.assertIn("completed 8m ago", complete_text)
        self.assertNotIn("priority 1", complete_text)
        self.assertNotIn("0 open", complete_text)

    def test_sources_progress_separates_no_work_from_completed_work(self):
        self.open_sources()
        progress = self.page.locator(".card.source-word .source-group-progress").first
        segments = self.page.eval_on_selector_all(
                ".card.source-word .source-group-progress:first-of-type > span",
                "spans => spans.map(span => ({className: span.className, width: Number.parseFloat(span.style.width)}))",
            )[:2]
        self.assertEqual([segment["className"] for segment in segments],
                         ["no-work work-boundary", ""])
        self.assertEqual(
            progress.locator("span.no-work").evaluate(
                "span => getComputedStyle(span).borderRightWidth"),
            "1px",
        )
        self.assertAlmostEqual(segments[0]["width"], 100 * 136 / 148, places=4)
        self.assertAlmostEqual(segments[1]["width"], 100 * 3 / 148, places=4)
        segment_boxes = self.page.locator(
            ".card.source-word .source-group-progress:first-of-type > span"
        ).evaluate_all("spans => spans.slice(0, 2).map(span => { const box = span.getBoundingClientRect(); return {left: box.left, top: box.top, width: box.width}; })")
        self.assertEqual(segment_boxes[0]["top"], segment_boxes[1]["top"])
        self.assertAlmostEqual(
            segment_boxes[0]["left"] + segment_boxes[0]["width"],
            segment_boxes[1]["left"],
            places=2,
        )
        self.assertEqual(
            progress.get_attribute("title"),
            "136 response groups need no work; 3 of 12 work groups completed",
        )

    def test_sources_progress_marks_no_work_before_unfinished_work(self):
        self.open_sources()
        class_name = self.page.evaluate("""async () => {
          const report = await (await fetch('/api/view/openers')).json();
          report.data.summary[0].direct_done_branch_count = 0;
          applyReport(report, null, parsePageState({search:'?kind=openers'}));
          return document.querySelector('.source-group-progress > span').className;
        }""")
        self.assertEqual(class_name, "no-work work-boundary")

    def test_sources_controls_offer_source_axes_not_branch_ones(self):
        self.open_sources()
        self.page.locator("details.filters").evaluate("node => node.open = true")
        # A source word has its own state; branch status, phase, answer count,
        # budget and priority all describe one branch, so they stay hidden.
        self.assertFalse(self.page.locator("#opener-state-filters").is_hidden())
        self.assertTrue(self.page.locator("#branch-filters").is_hidden())
        self.assertFalse(self.page.locator("#sort-field").is_hidden())
        self.assertFalse(self.page.locator("#group-by-field").is_hidden())
        self.assertEqual(
            self.page.eval_on_selector_all(
                "[data-source-state]", "inputs => inputs.map(i => i.value)"),
            ["active", "queued", "complete"])
        # iOS Safari shows hidden <option>s, so each report's own strategies
        # must be the only ones in the DOM.
        self.assertEqual(
            self.page.eval_on_selector_all(
                "#group-by option", "options => options.map(o => o.value)"),
            ["state", "completed", "elapsed", "worker_time", "requested",
             "worker_presence", "queue_position", "none"])
        self.assertEqual(
            self.page.eval_on_selector_all(
                "#group-by option", "options => options.map(o => [o.value, o.textContent])"),
            [["state", "state (default)"], ["completed", "completion date"],
             ["elapsed", "elapsed time"], ["worker_time", "total worker time"],
             ["requested", "time since request"], ["worker_presence", "worker"],
             ["queue_position", "queue position"], ["none", "none"]],
        )
        # State is the default, and "none" is an explicit choice rather than
        # the absence of one.
        self.assertEqual(self.page.locator("#group-by").input_value(), "state")
        self.assertEqual(self.page.locator("#sort").input_value(), "default")
        self.assertEqual(
            self.page.eval_on_selector_all(
                "#sort option", "options => options.map(o => o.value)"),
            ["default", "completed", "erd", "elapsed", "worker_time", "priority",
             "requested", "age", "word", "branches", "open", "done", "workers"])

    def test_sources_state_filter_and_sort_reach_the_request(self):
        result = self.page.evaluate("""() => ({
          filtered: buildAPIURL(parsePageState({search:'?kind=openers&opener_state=queued,active'})),
          sorted: buildAPIURL(parsePageState({search:'?kind=openers&sort=branches'})),
          grouped: buildAPIURL(parsePageState({search:'?kind=openers&group_by=state'})),
          branchSort: buildAPIURL(parsePageState({search:'?kind=openers&sort=nodes'})),
          branchGroup: buildAPIURL(parsePageState({search:'?kind=openers&group_by=cache_state'})),
          ungrouped: buildAPIURL(parsePageState({search:'?kind=openers&group_by=none'})),
          elsewhere: buildAPIURL(parsePageState({search:'?kind=queue&opener_state=queued'}))
        })""")
        # The list's own defaults: unfinished words, a page at a time.
        defaults = "opener_state=active%2Cqueued"
        self.assertEqual(result["ungrouped"],
                         f"/api/view/openers?{defaults}&group_by=none&limit=100")
        # URLSearchParams percent-encodes the separator; the server decodes it.
        self.assertEqual(
            result["filtered"],
            "/api/view/openers?opener_state=queued%2Cactive&group_by=state"
            "&limit=100")
        self.assertEqual(
            result["sorted"],
            f"/api/view/openers?{defaults}&sort=branches&group_by=state&limit=100")
        self.assertEqual(result["grouped"],
                         f"/api/view/openers?{defaults}&group_by=state&limit=100")
        # A sort or grouping this report cannot serve falls back to the
        # default rather than being sent to be rejected, and the source filter
        # never leaks to a report that would reject it.
        self.assertEqual(result["branchSort"],
                         f"/api/view/openers?{defaults}&group_by=state&limit=100")
        self.assertEqual(result["branchGroup"],
                         f"/api/view/openers?{defaults}&group_by=state&limit=100")
        self.assertEqual(result["elsewhere"], "/api/view/queue")

    def test_sources_grouping_marks_visible_cards_as_stale_while_regrouping(self):
        self.open_sources()
        result = self.page.evaluate("""async () => {
          const originalFetch=window.fetch.bind(window);
          const replacement=await (await originalFetch('/api/view/openers')).json();
          let release;
          window.fetch=(url, options)=>String(url).includes('group_by=elapsed')
            ? new Promise(resolve=>{release=()=>resolve(new Response(JSON.stringify(replacement),{status:200,headers:{'Content-Type':'application/json'}}));})
            : originalFetch(url, options);
          const groupBy=document.querySelector('#group-by');
          groupBy.value='elapsed';
          groupBy.dispatchEvent(new Event('change',{bubbles:true}));
          await new Promise(resolve=>setTimeout(resolve,20));
          const pending={
            status:document.querySelector('#report-status').textContent,
            hidden:document.querySelector('#report-status').hidden,
            groupBy:groupBy.value,
            oldGroups:[...document.querySelectorAll('.source-word-groups > details > summary strong')].map(node=>node.textContent),
          };
          release();
          await new Promise(resolve=>setTimeout(resolve,20));
          const settled=document.querySelector('#report-status').hidden;
          window.fetch=originalFetch;
          return {pending,settled};
        }""")
        self.assertEqual(result["pending"]["groupBy"], "elapsed")
        self.assertFalse(result["pending"]["hidden"])
        self.assertEqual(
            result["pending"]["status"],
            "Showing groups by state (default) while regrouping by elapsed time…",
        )
        self.assertEqual(result["pending"]["oldGroups"], ["queued", "complete"])
        self.assertTrue(result["settled"])

    def test_sources_pager_walks_the_word_list(self):
        # The page size is the "Words per page" control; without a pager a
        # limit would just truncate the list with no way to the rest.  The
        # fixture server ignores query parameters, so the paged payload is
        # applied directly -- the pager is what is under test.
        def apply_page(offset, shown):
            self.page.evaluate("""async ([offset, shown]) => {
              const report = await (await fetch('/api/view/openers')).json();
              report.data.matched_opener_count = 12;
              report.data.total_opener_count = 12;
              report.data.opener_offset = offset;
              report.data.summary = report.data.summary.slice(0, shown);
              delete report.data.summary_groups;
              applyReport(report, null,
                parsePageState({search:'?kind=openers&limit=3&group_by=none'}));
            }""", [offset, shown])
        apply_page(0, 3)
        pager = self.page.locator(".source-word-pager")
        self.assertIn("Showing 1–3 of 12 words",
                      " ".join(pager.inner_text().split()))
        previous_button = pager.locator("button", has_text="Prev")
        next_button = pager.locator("button", has_text="Next")
        # Nothing before the first page, and nothing after the last.
        self.assertTrue(previous_button.is_disabled())
        self.assertFalse(next_button.is_disabled())
        apply_page(9, 3)
        self.assertIn("Showing 10–12 of 12 words",
                      " ".join(pager.inner_text().split()))
        self.assertFalse(pager.locator("button", has_text="Prev").is_disabled())
        self.assertTrue(pager.locator("button", has_text="Next").is_disabled())

    def test_each_group_pages_on_its_own(self):
        self.open_sources()
        self.page.evaluate("""async () => {
          const report = await (await fetch('/api/view/openers')).json();
          const rows = report.data.summary;
          const rollup = count => ({opener_count: count,
            unfinished_opener_count: count, active_opener_count: 0,
            branch_count: 0, open_branch_count: 0, done_branch_count: 0,
            worker_count: 0});
          report.data.summary_groups = [
            {label: 'active', offset: 0, rows: rows.slice(0, 1), rollup: rollup(1)},
            {label: 'queued', offset: 0, rows: rows.slice(0, 2), rollup: rollup(5)},
          ];
          applyReport(report, null, parsePageState(
            {search: '?kind=openers&limit=2&group_by=state'}));
        }""")
        groups = self.page.locator(".source-word-groups > details")
        # A group that fits on one page has no pager.
        self.assertEqual(groups.nth(0).locator(".source-word-pager").count(), 0)
        pager = groups.nth(1).locator(".source-word-pager")
        self.assertIn("Showing 1–2 of 5 words", " ".join(pager.inner_text().split()))
        self.assertEqual(self.page.locator(
            ".source-words-pager, #report > .source-word-pager").count(), 0)
        pager.locator("button", has_text="Next").click()
        state = self.page.evaluate("__reportClient.getState()")
        self.assertEqual(state["group_offsets"], {"queued": 2})
        self.assertIn("group_offset=2%3Aqueued", self.page.url)
        self.assertIn("group_offset=2%3Aqueued", self.page.evaluate(
            "buildAPIURL(__reportClient.getState())"))
        # Changing a control returns every group to its first page.
        self.page.evaluate(
            "__reportClient.setState({...__reportClient.getState(), group_offsets: {}})")
        self.assertNotIn("group_offset", self.page.url)

    def test_a_group_offset_survives_a_reload_whatever_its_label_holds(self):
        state = self.page.evaluate("""() => parsePageState(
            {search: '?kind=openers&group_by=elapsed&group_offset=100%3A%5B0%2C%201%20hour%29'})""")
        self.assertEqual(state["group_offsets"], {"[0, 1 hour)": 100})
        self.assertIn("group_offset=100%3A%5B0%2C+1+hour%29",
                      self.page.evaluate("""() => buildAPIURL(parsePageState(
            {search: '?kind=openers&group_by=elapsed&group_offset=100%3A%5B0%2C%201%20hour%29'}))"""))
        # Ungrouped, there is nothing for a group offset to page, and nor is
        # there in one named word's view, whose one word a carried offset
        # would page away.
        self.assertEqual(self.page.evaluate("""() => parsePageState(
            {search: '?kind=openers&group_by=none&group_offset=3%3Aqueued'}).group_offsets"""), {})
        named = '?kind=openers&branch_target=SALET&group_by=state&group_offset=100%3Aqueued'
        self.assertEqual(self.page.evaluate(
            f"() => parsePageState({{search: '{named}'}}).group_offsets"), {})
        self.assertNotIn("group_offset", self.page.evaluate(
            f"() => buildAPIURL(parsePageState({{search: '{named}'}}))"))

    def test_sources_branch_rows_have_their_own_pager(self):
        # The branch list pages like the word list: a named word can own
        # hundreds of branches, and a page size that truncated them with no
        # way to the rest is the defect the word pager already fixed.
        self.page.evaluate("""async () => {
          const report = await (await fetch('/api/view/openers?branch_target=SALET')).json();
          report.data.matched_rows = 40;
          report.data.branch_row_offset = 4;
          report.data.rows = report.data.rows.slice(0, 4);
          applyReport(report, null,
            parsePageState({search:'?kind=openers&branch_target=SALET&limit=4'}));
        }""")
        pager = self.page.locator(".branch-row-pager")
        self.assertIn("Showing 5–8 of 40 branch rows",
                      " ".join(pager.inner_text().split()))
        self.assertFalse(pager.locator("button", has_text="Prev").is_disabled())
        self.assertFalse(pager.locator("button", has_text="Next").is_disabled())
        # The word pager is a separate control over a separate list.
        self.assertEqual(self.page.locator(".source-word-pager").count(), 0)

    def test_sources_pager_is_absent_without_a_page_size(self):
        self.open_sources()
        self.assertEqual(self.page.locator(".source-word-pager").count(), 0)
        self.assertEqual(
            self.page.evaluate("() => __reportClient.getState().opener_offset"),
            None)
        self.assertEqual(self.page.locator(".branch-row-pager").count(), 0)

    def test_sources_grouping_buckets_cards_under_their_rollup(self):
        # The fixture server ignores query parameters, so the grouped payload
        # is applied directly -- the renderer is what is under test.
        self.page.evaluate("""async () => {
          const report = await (await fetch('/api/view/openers')).json();
          const rows = report.data.summary;
          const bucket = state => rows.filter(row => row.state === state);
          const rollup = group => ({
            opener_count: group.length,
            unfinished_opener_count: group.filter(row => row.state !== 'complete').length,
            active_opener_count: group.filter(row => row.state === 'active').length,
            branch_count: group.reduce((total, row) => total + row.branch_count, 0),
            open_branch_count: group.reduce((total, row) => total + row.open_branch_count, 0),
            done_branch_count: group.reduce((total, row) => total + row.done_branch_count, 0),
            worker_count: group.reduce((total, row) => total + row.worker_count, 0),
          });
          report.data.summary_groups = ['queued', 'complete'].map(state => ({
            label: state, rows: bucket(state), rollup: rollup(bucket(state)),
          }));
          applyReport(report, null,
            parsePageState({search:'?kind=openers&group_by=state'}));
        }""")
        groups = self.page.locator(".source-word-groups > details")
        self.assertEqual(groups.count(), 2)
        first = " ".join(groups.first.locator("summary").inner_text().split())
        self.assertIn("queued", first)
        self.assertIn("2 words", first)
        # Open and done are said of the branches, and a group with no active
        # word names no workers.
        self.assertIn("2 words · 1,336 branches (1,211 open, 125 done)", first)
        self.assertNotIn("worker", first)
        # A group of finished words states no branch totals rather than zero.
        second = " ".join(groups.nth(1).locator("summary").inner_text().split())
        self.assertNotIn("branch", second)
        self.assertEqual(
            groups.first.locator("[data-grid-key='source-words/queued'] > .card")
            .count(), 2)
        self.assertEqual(
            groups.nth(1).locator("[data-grid-key='source-words/complete'] > .card")
            .count(), 1)
        # Every word lands in exactly one group.
        self.assertEqual(
            self.page.locator(".source-word-groups .card").count(), 3)

    def test_a_group_header_names_only_what_applies_to_it(self):
        self.open_sources()
        headers = self.page.evaluate("""async () => {
          const report = await (await fetch('/api/view/openers')).json();
          const rows = report.data.summary;
          const rollup = (counts) => ({opener_count: 3, branch_count: 40,
            open_branch_count: 30, done_branch_count: 10, worker_count: 2,
            ...counts});
          report.data.summary_groups = [
            {label: 'active', rows: rows.slice(0, 1),
             rollup: rollup({unfinished_opener_count: 3, active_opener_count: 3})},
            {label: '[0, 1 hour)', rows: rows.slice(1, 2),
             rollup: rollup({unfinished_opener_count: 1, active_opener_count: 1})},
          ];
          applyReport(report, null,
            parsePageState({search:'?kind=openers&group_by=state'}));
          return [...document.querySelectorAll('.source-word-groups > details > summary')]
            .map(node => ({text: node.textContent,
                           labelWraps: getComputedStyle(
                             node.querySelector('strong')).whiteSpace}));
        }""")
        self.assertEqual(
            [" ".join(header["text"].split()) for header in headers], [
            "active 3 words · 40 branches (30 open, 10 done) · 2 workers",
            # Among finished words, the branches are the unfinished ones'.
            "[0, 1 hour) 3 words · 1 unfinished: 40 branches "
            "(30 open, 10 done) · 2 workers",
        ])
        # A count never parts from the word it counts, and a label never
        # breaks inside itself.
        text = headers[1]["text"]
        for phrase in ("3 words", "1 unfinished", "40 branches", "30 open",
                       "10 done", "2 workers"):
            self.assertIn(phrase.replace(" ", "\u00a0"), text)
        self.assertEqual({header["labelWraps"] for header in headers}, {"nowrap"})

    def test_the_opener_list_shows_the_pace_and_where_it_ends(self):
        self.open_sources()
        metrics = " ".join(self.page.locator(".metrics").first.inner_text().split())
        # The fixture: two finished in the three-day window, a day to go.
        self.assertIn("2 finished in the last 3 days", metrics)
        self.assertIn("1.0d", metrics)
        self.assertIn("ETA at that rate", metrics)
        text = self.page.evaluate("""async () => {
          const report = await (await fetch('/api/view/openers')).json();
          report.data.eta_seconds = null;
          applyReport(report, null, parsePageState({search:'?kind=openers'}));
          return [...document.querySelectorAll('.metrics .metric')]
            .find(node => node.textContent.includes('ETA at that rate'))
            .querySelector('strong').textContent;
        }""")
        # Nothing finished in the window projects no end, and no date.
        self.assertEqual(text, "—")

    def test_sources_card_opens_the_word_report_where_its_erd_lives(self):
        # The card leads to the word report: that is where a word's ERD,
        # response groups and word progress are, and it is what an operator
        # reaches for after seeing a word listed.
        self.open_sources()
        self.page.locator(".card.source-word").first.click()
        self.page.wait_for_selector("text=word report")
        self.assertIn("branch_target=SALET", self.page.url)
        self.assertNotIn("kind=openers", self.page.url)
        # The source-only grouping cannot be served by a word report, so it
        # must not ride along into a request that would be rejected.
        self.assertNotIn("group_by", self.page.url)
        # Nor the list's page size, which a word report would read as a cap
        # on its response groups.
        self.assertNotIn("limit", self.page.url)
        self.assertNotIn("limit", self.page.evaluate(
            "buildAPIURL(__reportClient.getState())"))

    def test_sources_card_shows_the_words_own_erd(self):
        self.open_sources()
        cards = {
            card.locator("[data-spine]").first.get_attribute("data-spine"):
                " ".join(card.inner_text().split())
            for card in self.page.locator(".card.source-word").all()
        }
        # Complete: the exact ERD and the worst-case line it earned.
        self.assertIn("ERD 3.421 10,977/3,209 · max 5", cards["RAISE"])
        self.assertIn("ERD 3.389 10,876/3,209 · max 4", cards["CRANE"])
        # Still searching: how much of it is solved, not a number that moves.
        self.assertIn("ERD pending · 96/148 groups solved", cards["SALET"])

    def test_an_opener_page_never_parts_a_count_from_its_word(self):
        # The ERD fact is the one on a card that wraps, so it may break only
        # between its parts; so may the filter note and a pager's caption.
        self.open_sources()
        texts = self.page.evaluate("""async () => {
          const report = await (await fetch('/api/view/openers')).json();
          report.data.matched_opener_count = 2;
          report.data.total_opener_count = 2760;
          delete report.data.summary_groups;
          applyReport(report, null, parsePageState(
            {search: '?kind=openers&limit=1&group_by=none'}));
          return {
            cards: [...document.querySelectorAll('.card.source-word')]
              .map(card => card.textContent).join(' '),
            page: document.querySelector('#report').textContent,
          };
        }""")
        for phrase in ("ERD 3.421", "max 5", "ERD pending",
                       "96/148 groups solved"):
            self.assertIn(phrase.replace(" ", "\u00a0"), texts["cards"])
        for phrase in ("2,760 words", "2 words"):
            self.assertIn(phrase.replace(" ", "\u00a0"), texts["page"])

    def test_active_source_card_shows_elapsed_work_time(self):
        text = self.page.evaluate("""async () => {
          const report = await (await fetch('/api/view/openers')).json();
          const row = report.data.summary[0];
          row.state = 'active';
          row.elapsed_time_millis = 30000;
          row.worker_time_millis = null;
          delete report.data.summary_groups;
          applyReport(report, null, parsePageState({search:'?kind=openers'}));
          return document.querySelector('.card.source-word').innerText;
        }""")

        self.assertIn("elapsed 30s", text)

    def test_sources_branch_cards_appear_only_for_the_named_word(self):
        self.open_sources()
        self.page.locator(".card.source-word").first.locator(
            "button", has_text="Branches").click()
        self.page.wait_for_selector("[data-grid-key=source-memberships] > .card")
        ownership = self.page.locator("[data-grid-key=source-memberships] > .card")
        self.assertEqual(ownership.count(), 4)
        # The shared branch is never reduced to a single owner: each owning
        # request gets its own row, carrying that request's requested priority
        # beside the branch's effective one.
        shared = " ".join(
            self.page.locator('[data-identity="2:02"]').inner_text().split()
        )
        self.assertIn("shared", shared)
        self.assertIn("requested priority 3", shared)
        self.assertIn("effective priority 5", shared)
        self.assertIn("owners 2", shared)
        self.assertIn("parent @11111111", shared)
        sole = " ".join(
            self.page.locator('[data-identity="2:04"]').inner_text().split()
        )
        # Owned by only one request: no "shared" chip -- its absence is what
        # says so, rather than a redundant "sole" chip beside it.
        self.assertNotIn("shared", sole)
        self.assertNotIn("parent", sole)
        ownership_text = " ".join(
            self.page.locator("#report").inner_text().split()
        )
        self.assertIn("Shown 4 of 4 matched", ownership_text)
        self.assertIn("1 shared branch", ownership_text)

    def test_a_membership_names_its_opener_in_tiles(self):
        """A membership's opener is a work id and a word.  The id is a number
        and stays text; the word is drawn, like the root step above it."""
        self.open_named_source()
        result = self.page.evaluate("""() => {
          const fact=[...document.querySelectorAll(
            '[data-grid-key=source-memberships] > .card .fact')]
            .find(node=>node.querySelector('.fact-label').textContent==='opener');
          const cell=fact.lastElementChild,text=cell.cloneNode(true);
          text.querySelectorAll('.word').forEach(node=>node.remove());
          return {text:text.textContent,
                  words:[...cell.querySelectorAll('.word')]
                          .map(node=>node.dataset.spine)};
        }""")
        # Whatever separates the two is layout, not content: the only text in
        # the fact is the id.
        self.assertEqual(result["text"].strip(), "#1")
        self.assertEqual(result["words"], ["SALET"])

    def open_named_source(self):
        self.open_sources()
        self.page.locator(".card.source-word").first.locator(
            "button", has_text="Branches").click()
        self.page.wait_for_selector("[data-grid-key=source-memberships] > .card")

    def test_sources_metrics_survive_a_row_limit_truncating_the_grid(self):
        # matched_rows and shared_branch_count are the model's pre-limit
        # counts; a limit that drops every shared row from the grid must not
        # silently shrink the metric beside it.  The fixture server ignores
        # limit, so the truncated payload is applied directly.
        self.page.evaluate("""async () => {
          const report = await (await fetch('/api/view/openers?branch_target=SALET')).json();
          report.data.rows = report.data.rows.filter(row => !row.is_shared);
          applyReport(report, null,
            parsePageState({search:'?kind=openers&branch_target=SALET'}));
        }""")
        shown = self.page.locator("[data-grid-key=source-memberships] > .card")
        self.assertEqual(shown.count(), 2)
        report_text = " ".join(self.page.locator("#report").inner_text().split())
        self.assertIn("Shown 2 of 4 matched", report_text)
        self.assertIn("1 shared branch", report_text)

    def test_named_word_with_no_live_branches_is_not_the_unpicked_state(self):
        # An empty row list means two different things, and telling a reader
        # to pick a word they have already picked is the wrong one.
        self.page.evaluate("""async () => {
          const report = await (await fetch('/api/view/openers?branch_target=SALET')).json();
          report.data.rows = [];
          report.data.matched_rows = 0;
          applyReport(report, null,
            parsePageState({search:'?kind=openers&branch_target=SALET'}));
        }""")
        text = " ".join(self.page.locator("#report").inner_text().split())
        self.assertIn("SALET owns no live branches", text)
        self.assertNotIn("Pick a word", text)
        # The unfiltered view no longer carries a prompt for an action that is
        # not required to understand the source-word cards.
        self.open_sources()
        self.assertNotIn(
            "Pick a word", self.page.locator("#report").inner_text())

    def test_sources_metrics_count_a_branch_two_words_own_once(self):
        # The totals come from the model, which counts each branch once; the
        # client must not re-derive them by summing the per-word counts.
        metrics = self.page.evaluate("""async () => {
          const report = await (await fetch('/api/view/openers')).json();
          report.data.matched_branch_count = 900;
          report.data.matched_open_branch_count = 700;
          applyReport(report, null, parsePageState({search:'?kind=openers'}));
          return document.querySelector('#report .metrics').innerText;
        }""")
        metrics = " ".join(metrics.split())
        self.assertIn("900 branches", metrics)
        self.assertIn("700 open", metrics)
        # 1,376 is what summing the fixture's per-word counts would give.
        self.assertNotIn("1,376", metrics)

    def test_sources_ownership_row_draws_its_lineage_as_a_spine_step(self):
        self.open_named_source()
        # Scoped to the lineage the card draws as a spine.  The opener fact
        # beneath it names that same word unpatterned, so a card-wide count is
        # no longer a count of lineage steps.
        root_step = self.page.locator('[data-identity="1:02"] .tiles .word')
        self.assertEqual(root_step.count(), 1)
        self.assertEqual(root_step.get_attribute("data-spine"), "SALET -y---")

    def test_sources_branches_control_narrows_the_report_and_clears_it_again(self):
        self.open_sources()
        card = self.page.locator(".card.source-word").first
        card.locator("button", has_text="Branches").click()
        self.page.wait_for_function(
            "() => __reportClient.getState().branch_target === 'SALET'"
        )
        self.assertIn("kind=openers", self.page.url)
        self.assertIn("branch_target=SALET", self.page.url)
        # The card that set the filter is the one that clears it, and is drawn
        # as the filter in force while it is -- otherwise nothing in the view
        # widens it again.
        marked = ".card.source-word.filtered"
        self.page.wait_for_selector(marked)
        self.page.locator(marked).locator(
            "button", has_text="Hide branches").click()
        self.page.wait_for_function(
            "() => __reportClient.getState().branch_target === ''"
        )
        self.assertNotIn("branch_target", self.page.url)
        self.page.wait_for_selector(marked, state="detached")

    def test_clearing_the_target_keeps_the_openers_view(self):
        self.open_named_source()
        self.page.locator("#clear-target").click()
        self.page.wait_for_function(
            "() => __reportClient.getState().branch_target === ''")
        state = self.page.evaluate("() => __reportClient.getState()")
        self.assertEqual(state["kind"], "openers")
        # Back to the list as the Openers tab opens it, with its default
        # state filter rather than every state.
        self.assertEqual(state["opener_state"], ["active", "queued"])
        self.assertNotIn("branch_target", self.page.url)
        self.assertNotIn("opener_state", self.page.url)
        self.page.wait_for_selector("#report h1:text-is('openers report')")
        self.page.wait_for_selector(
            ".card.source-word.filtered", state="detached")

    def test_applying_a_word_keeps_the_openers_view(self):
        self.open_sources()
        self.apply_branch_target("SALET")
        self.page.wait_for_function(
            "() => __reportClient.getState().branch_target === 'SALET'")
        self.assertEqual(
            self.page.evaluate("() => __reportClient.getState().kind"),
            "openers")
        self.page.wait_for_selector(".card.source-word.filtered")

    def test_applying_a_spine_from_openers_opens_the_inferred_report(self):
        # Openers reads only a trailing word, so a branch spine would be
        # dropped there; it opens the report the spine names instead.
        self.open_sources()
        self.apply_branch_target("RAISE -----")
        self.page.wait_for_function(
            "() => __reportClient.getState().branch_target === 'RAISE -----'")
        self.assertEqual(
            self.page.evaluate("() => __reportClient.getState().kind"), "auto")

    def test_applying_a_word_from_the_leaderboard_opens_the_word_report(self):
        self.page.locator("[data-kind=leaderboard]").click()
        self.page.wait_for_function(
            "() => __reportClient.getState().kind === 'leaderboard'")
        self.apply_branch_target("SALET")
        self.page.wait_for_selector("text=word report")
        self.assertEqual(
            self.page.evaluate("() => __reportClient.getState().kind"), "auto")

    def test_sources_ownership_card_opens_the_branch_it_names(self):
        self.open_named_source()
        self.page.locator('[data-identity="2:04"]').click()
        self.page.wait_for_selector("text=branch report")

    def test_sources_state_keeps_only_the_word_and_limit_the_report_reads(self):
        # The opener report reads a trailing word and a row limit, and rejects
        # a target naming no word rather than ignoring it, so the client must
        # not forward a branch spine or a branch filter it happens to be
        # carrying from the view the operator came from.  A spine that does
        # reach a word is accepted by the report, which then answers for the
        # trailing word alone -- so the prefix is dropped here rather than
        # displayed as though it had narrowed the answer.
        result = self.page.evaluate("""() => ({
          explicit: buildAPIURL(parsePageState({search:'?kind=openers'})),
          word: buildAPIURL(parsePageState({search:'?kind=openers&branch_target=SALET'})),
          spineToWord: buildAPIURL(parsePageState({search:'?kind=openers&branch_target=SALET+-y---+CRANE'})),
          branch: buildAPIURL(parsePageState({search:'?kind=openers&branch_target=RAISE+-----'})),
          reference: buildAPIURL(parsePageState({search:'?kind=openers&branch_target=%40222222222222'})),
          filtered: buildAPIURL(parsePageState({search:'?kind=openers&branch_status=evaluating&priority=3&sort=size&tree=1'})),
          limited: buildAPIURL(parsePageState({search:'?kind=openers&limit=2'}))
        })""")
        # Grouping by state is the default, and the request says so rather
        # than leaving the server to guess: a pasted URL reproduces the view.
        # The list of every opener defaults to the unfinished ones; a named
        # word's view has no state default.  Both are paged by default.
        listed = "/api/view/openers?opener_state=active%2Cqueued&group_by=state"
        self.assertEqual(result["explicit"], listed + "&limit=100")
        self.assertEqual(
            result["word"],
            "/api/view/openers?branch_target=SALET&group_by=state&limit=100")
        self.assertEqual(
            result["spineToWord"],
            "/api/view/openers?branch_target=CRANE&group_by=state&limit=100")
        self.assertEqual(result["branch"], listed + "&limit=100")
        self.assertEqual(result["reference"], listed + "&limit=100")
        self.assertEqual(result["filtered"], listed + "&limit=100")
        self.assertEqual(result["limited"], listed + "&limit=2")

    def test_the_opener_list_opens_on_unfinished_words_a_page_at_a_time(self):
        self.page.evaluate(
            "__reportClient.setState(parsePageState({search:'?kind=openers'}))")
        state = self.page.evaluate("__reportClient.getState()")
        self.assertEqual(state["opener_state"], ["active", "queued"])
        # The page size is the report's own: it reaches the request, not the
        # state another report would inherit.
        self.assertIsNone(state["limit"])
        self.assertIn("limit=100", self.page.evaluate(
            "buildAPIURL(__reportClient.getState())"))
        # The default is the page's own, so its URL does not spell it out.
        self.assertNotIn("opener_state", self.page.url)
        checked = self.page.evaluate("""() => [...document.querySelectorAll(
            '[data-source-state]:checked')].map(input => input.value)""")
        self.assertEqual(sorted(checked), ["active", "queued"])

    def test_every_opener_state_is_one_choice_away(self):
        # No state ticked is every state: the request names none, and the
        # page says so, so a reload does not fall back to the default.
        result = self.page.evaluate("""() => ({
          all: buildAPIURL(parsePageState({search:'?kind=openers&opener_state=all'})),
          state: parsePageState({search:'?kind=openers&opener_state=all'}).opener_state
        })""")
        self.assertEqual(result["all"],
                         "/api/view/openers?group_by=state&limit=100")
        self.assertEqual(result["state"], [])
        self.page.evaluate("""__reportClient.setState(
            parsePageState({search:'?kind=openers&opener_state=all'}))""")
        self.assertIn("opener_state=all", self.page.url)

    def test_returning_to_openers_restores_its_default_states(self):
        self.page.evaluate("""__reportClient.setState(
            parsePageState({search:'?kind=openers&opener_state=complete'}))""")
        self.page.locator("[data-kind=queue]").click()
        self.page.locator("[data-kind=openers]").click()
        self.assertEqual(
            self.page.evaluate("__reportClient.getState().opener_state"),
            ["active", "queued"])

    def test_worker_cards_name_the_scheduling_role_and_why(self):
        preferred = self.page.locator('.card.worker[data-identity="worker-0"]')
        # The visible text carries the noun: "preferred" alone would not say
        # preferred what, and a tooltip cannot supply it on a touch screen.
        self.assertIn("preferred opener", preferred.inner_text())
        reason = preferred.get_by_title("serving its preferred opener work")
        self.assertEqual(reason.count(), 1)
        fallback = self.page.locator('.card.worker[data-identity="worker-3"]')
        self.assertIn("fallback opener", fallback.inner_text())
        self.assertIn(
            "no claimable bundle",
            fallback.get_by_title(re.compile("fallback")).get_attribute("title"),
        )
        # A worker between claims has no role recorded, and none is invented
        # for it on the card.
        idle = self.page.locator('.card.worker[data-identity="worker-1"]')
        self.assertNotIn("unattributed", idle.inner_text())
        self.assertEqual(idle.get_by_title(re.compile("serving")).count(), 0)

    def test_layout_toggle_is_hidden_where_there_is_no_topology(self):
        toggle = self.page.locator("#layout-toggle")
        flat = self.page.locator("#layout-flat")
        tree = self.page.locator("#layout-tree")
        # The overview, cache, hotspots, leaderboard, and sources have no branch
        # topology, so the layout switch is hidden entirely rather than
        # shown-but-inert.
        self.assertFalse(toggle.is_visible())
        for treeless in ("cache", "hotspots", "leaderboard", "openers"):
            self.page.locator(f"[data-kind={treeless}]").click()
            self.page.wait_for_selector(f"text={treeless} report")
            self.assertFalse(toggle.is_visible())
        self.page.locator("[data-kind=queue]").click()
        self.page.wait_for_selector("text=queue report")
        self.assertTrue(toggle.is_visible())
        # Flat is the selected layout by default; Tree is not.
        self.assertEqual(flat.get_attribute("aria-pressed"), "true")
        self.assertEqual(tree.get_attribute("aria-pressed"), "false")
        tree.click()
        self.page.wait_for_selector("ul.tree > li")
        self.assertEqual(tree.get_attribute("aria-pressed"), "true")
        self.assertEqual(flat.get_attribute("aria-pressed"), "false")
        self.assertIn("tree=1", self.page.url)
        flat.click()
        self.page.wait_for_timeout(150)
        self.assertEqual(tree.get_attribute("aria-pressed"), "false")
        self.assertEqual(flat.get_attribute("aria-pressed"), "true")
        self.assertNotIn("tree=1", self.page.url)

    def test_review_screenshots_are_written(self):
        with tempfile.TemporaryDirectory() as directory:
            for width in (390, 1200):
                for name, path in (
                    ("overview", ""), ("word", "?branch_target=CACHE"),
                    ("branch", "?branch_target=RAISE+....."),
                    ("tree", "?kind=queue&tree=1"),
                ):
                    self.page.set_viewport_size({"width": width, "height": 900})
                    self.page.goto(self.base_url + path)
                    self.page.wait_for_selector("h1")
                    screenshot = os.path.join(directory, f"{name}-{width}.png")
                    self.page.screenshot(path=screenshot, full_page=True)
                    self.assertGreater(os.path.getsize(screenshot), 0)


@unittest.skipIf(SKIP_CHROMIUM_TESTS, "SKIP_CHROMIUM_TESTS=1")
class ChromiumReportClientTest(ReportClientContract, unittest.TestCase):
    """The client's contract against Chromium."""

    engine_name = "Chromium"
    opt_out_hint = "set SKIP_CHROMIUM_TESTS=1 to run without Chromium coverage"
    launch_failure_hint = "Playwright Chromium failed to start"

    @classmethod
    def start_browser(cls, playwright):
        return _launch_chromium(playwright)


@unittest.skipIf(SKIP_WEBKIT_TESTS, "SKIP_WEBKIT_TESTS=1")
class WebKitReportClientTest(ReportClientContract, unittest.TestCase):
    """The client's contract against WebKit, which is how it is mostly used.

    `_launch_webkit` tries Playwright's bundled native build first and falls
    back to running the browser inside the Microsoft Playwright container (see
    tests/webkit_container.py) only when that fails -- rocky's glibc cannot run
    the native build at all, while most other environments, CI included, can.
    Either way the browser is real and the test process stays local.
    """

    engine_name = "WebKit"
    opt_out_hint = "set SKIP_WEBKIT_TESTS=1 to run without WebKit coverage"
    launch_failure_hint = (
        "WebKit failed to start natively and its container fallback also "
        "failed.  Native WebKit needs `playwright install --with-deps "
        "webkit`; the container fallback needs podman or docker and the "
        "mcr.microsoft.com/playwright image at the installed playwright's "
        "version.  Set SKIP_WEBKIT_TESTS=1 to run without WebKit "
        "coverage."
    )
    #: Set when the native build could not run and the container answered.
    container = None

    @classmethod
    def start_browser(cls, playwright):
        browser, cls.container = _launch_webkit(playwright)
        return browser

    @classmethod
    def release_engine(cls):
        if cls.container is not None:
            cls.container.stop()


if __name__ == "__main__":
    unittest.main()
