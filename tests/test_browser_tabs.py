"""Tab indexing must be consistent, and the new-tab index must be reported exactly.

Reproduces the reported bug: with an extra restored/background tab, guessing
``index=1`` lands on the wrong tab. The manager now reports the real index.
"""

from __future__ import annotations

from codebot.browser.manager import BrowserManager


class FakePage:
    def __init__(self, url, closed=False):
        self.url = url
        self._closed = closed

    def is_closed(self):
        return self._closed


class FakeContext:
    def __init__(self, pages):
        self.pages = pages


def _manager(pages):
    m = BrowserManager.__new__(BrowserManager)  # skip __init__/start (no real browser)
    m.context = FakeContext(pages)
    m.page = pages[0]
    m.new_page = None
    m.new_tab_opened = False
    m.logger = lambda *a, **k: None
    return m


def test_open_pages_excludes_closed():
    p0, p1_closed, p2 = FakePage("a"), FakePage("b", closed=True), FakePage("popup")
    m = _manager([p0, p1_closed, p2])
    assert m.open_pages == [p0, p2]  # closed tab filtered out


def test_new_tab_index_is_exact_not_guessed():
    # A restored background tab sits at raw index 1; the popup is the last raw page.
    # Naively "index 1" would hit the background tab — the bug. new_tab_index()
    # returns the popup's real index in the closed-filtered list instead.
    p_work = FakePage("https://leetcode.com/problem")
    p_bg = FakePage("chrome://newtab")
    popup = FakePage("https://leetcode.com/oauth-popup")
    m = _manager([p_work, p_bg, popup])
    m._handle_new_page = BrowserManager._handle_new_page.__get__(m)
    m._handle_new_page(popup)
    assert m.new_tab_opened is True
    assert m.new_tab_index() == 2          # exact index into open_pages
    assert m.open_pages[m.new_tab_index()] is popup

    # If a tab closes and shifts indices, the reported index still points at the popup.
    p_bg._closed = True
    assert m.open_pages[m.new_tab_index()] is popup
