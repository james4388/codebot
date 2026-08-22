"""Playwright browser control with humanized interaction.

Cleanups vs. the original:
* No bare ``except:`` — every handler catches ``Exception`` and logs.
* ``get_screenshot_bytes()`` returns raw bytes (no base64 encode/decode round-trip).
* ``run_js()`` defaults to the *main frame* (all-frames is opt-in) to avoid surprising
  merged/duplicated output and wasted cross-origin evals.
* ``go_to()`` enforces an optional domain allowlist.
* ``current_domain`` exposed for the selector cache and allowlist.
"""

from __future__ import annotations

import asyncio
import math
import random
from urllib.parse import urlparse

from playwright.async_api import async_playwright

# SOFn markers that carry the frame dimensions (exclude DHT/DAC/RSTn/etc.).
_JPEG_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def _jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    """Parse (width, height) from JPEG bytes — stdlib only, no PIL."""
    try:
        if data[:2] != b"\xff\xd8":
            return None
        i, n = 2, len(data)
        while i + 9 < n:
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in _JPEG_SOF:
                height = (data[i + 5] << 8) | data[i + 6]
                width = (data[i + 7] << 8) | data[i + 8]
                return width, height
            if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:  # standalone markers
                i += 2
                continue
            i += 2 + ((data[i + 2] << 8) | data[i + 3])  # skip this segment
    except Exception:
        return None
    return None


_INTERACTABLE_JS = r"""
({mode, keywords}) => {
    const results = [];
    const elements = document.querySelectorAll('*');
    for (let el of elements) {
        if (el.id === 'agent-status-badge') continue;  // never surface our own status overlay
        const style = window.getComputedStyle(el);
        if (style.display === 'none' || style.visibility === 'hidden' ||
            el.offsetWidth === 0 || el.offsetHeight === 0 || style.opacity === '0') continue;
        const tagName = el.tagName.toLowerCase();
        if (mode === 'interactables') {
            const isInteractiveTag = ['button','a','input','select','textarea'].includes(tagName);
            const hasInteractiveRole = el.hasAttribute('role') &&
                ['button','link','tab','menuitem','radio','checkbox','switch'].includes(el.getAttribute('role'));
            const hasOnClick = el.hasAttribute('onclick');
            const isBtnClass = typeof el.className === 'string' && el.className.includes('btn');
            const hasPointerCursor = style.cursor === 'pointer';
            if (!isInteractiveTag && !hasInteractiveRole && !hasOnClick && !isBtnClass && !hasPointerCursor) continue;
        } else if (mode === 'search') {
            if (['script','style','meta','link','noscript','head','html','body'].includes(tagName)) continue;
        }
        if (!el.hasAttribute('data-agent-id')) {
            el.setAttribute('data-agent-id', Math.random().toString(36).substring(2, 9));
        }
        const text = (el.innerText || el.value || '').trim();
        const ariaLabel = el.getAttribute('aria-label') || '';
        const title = el.getAttribute('title') || '';
        const href = el.getAttribute('href') || '';
        const src = el.getAttribute('src') || '';
        const placeholder = el.getAttribute('placeholder') || '';
        const nameAttr = el.getAttribute('name') || '';
        const id = el.id ? '#' + el.id : '';
        let selector = tagName;
        if (id) { selector += id; }
        else if (el.className && typeof el.className === 'string') {
            const classes = el.className.split(' ').map(c => c.trim()).filter(c => c && !c.includes(':')).slice(0, 2);
            if (classes.length > 0) selector += '.' + classes.join('.');
        }
        if (mode === 'search') {
            let matched = false;
            for (let kw of keywords) {
                const k = kw.toLowerCase();
                if (text.toLowerCase().includes(k) || ariaLabel.toLowerCase().includes(k) ||
                    title.toLowerCase().includes(k) || href.toLowerCase().includes(k) ||
                    src.toLowerCase().includes(k) || placeholder.toLowerCase().includes(k) ||
                    nameAttr.toLowerCase().includes(k) || selector.toLowerCase().includes(k)) { matched = true; break; }
            }
            if (!matched) continue;
        }
        const rect = el.getBoundingClientRect();
        const cx = Math.round(rect.left + rect.width / 2);
        const cy = Math.round(rect.top + rect.height / 2);
        // "visible" = center is on-screen AND nothing unrelated (e.g. a modal overlay) is drawn
        // on top of it. elementFromPoint returns the topmost node at that point; if it is the
        // element, a descendant, or an ancestor of it, a click there lands on our target — else
        // the element is covered/occluded and clicking it would hit whatever is on top instead.
        const vw = window.innerWidth || document.documentElement.clientWidth;
        const vh = window.innerHeight || document.documentElement.clientHeight;
        const inView = cx >= 0 && cy >= 0 && cx <= vw && cy <= vh;
        let occluded = false, topHit = false;
        if (inView) {
            const hit = document.elementFromPoint(cx, cy);
            occluded = !(hit && (el === hit || el.contains(hit) || hit.contains(el)));
            // topHit: a click at the center lands on THIS element (or a child of it) — i.e. this is
            // the node that actually receives the click, not a wrapper sitting behind its own child.
            topHit = !!hit && (hit === el || el.contains(hit));
        }
        // "clickable": looks like a real click target (interactive tag/role, an onclick, or a
        // pointer cursor). Used to pick the right representative when a control renders as a stack.
        const clickable = ['button','a','input','select','textarea','option','label','summary'].includes(tagName)
            || (el.hasAttribute('role') && ['button','link','tab','menuitem','radio','checkbox','switch','option'].includes(el.getAttribute('role')))
            || el.hasAttribute('onclick') || style.cursor === 'pointer';
        // Effective stacking order: the nearest ancestor with an explicit z-index governs the
        // element's stacking context, so a frontmost modal (high z-index) outranks the page
        // behind it. Used only for ordering — higher z is listed first.
        let z = 0, node = el, hops = 0;
        while (node && hops < 20) {
            const zi = parseInt(window.getComputedStyle(node).zIndex, 10);
            if (!isNaN(zi)) { z = zi; break; }
            node = node.parentElement; hops++;
        }
        results.push({
            selector: `[data-agent-id="${el.getAttribute('data-agent-id')}"]`,
            text: text.substring(0, 50), aria_label: ariaLabel, title: title,
            role: el.getAttribute('role') || '',
            disabled: el.disabled === true || el.getAttribute('aria-disabled') === 'true' || el.classList.contains('disabled'),
            visible: inView && !occluded,
            x: cx, y: cy,
            area: rect.width * rect.height, z: z,
            clickable: clickable, topHit: topHit
        });
    }
    return results;
}
"""


class BrowserManager:
    def __init__(self, user_data_dir="./.browser_profile", logger=print,
                 headless=False, allowed_domains=None, nav_timeout_ms=15000):
        self.logger = logger
        self.user_data_dir = str(user_data_dir)
        self.headless = headless
        self.allowed_domains = allowed_domains or []
        self.nav_timeout_ms = nav_timeout_ms
        self.playwright = None
        self.context = None
        self.page = None
        self.new_tab_opened = False
        self.current_status = "🤖 Agent Interacting..."
        # Pixel size of the last screenshot shown to the model, so xy clicks can be
        # mapped as a fraction of the current viewport (resolution/DPR/resize independent).
        self._last_shot_size: tuple[int, int] | None = None

    # --- lifecycle ---------------------------------------------------------
    async def start(self):
        import os
        os.makedirs(self.user_data_dir, exist_ok=True)
        self._playwright_mgr = async_playwright()
        self.playwright = await self._playwright_mgr.start()
        self.context = await self.playwright.chromium.launch_persistent_context(
            user_data_dir=self.user_data_dir,
            channel="chrome",
            headless=self.headless,
            args=["--disable-blink-features=AutomationControlled", "--disable-infobars",
                  "--window-size=1280,800"],
            ignore_default_args=["--enable-automation"],
            no_viewport=True,
            permissions=["clipboard-read", "clipboard-write"],
            handle_sigint=False, handle_sigterm=False, handle_sighup=False,
        )
        self.page = self.context.pages[0] if self.context.pages else await self.context.new_page()
        self.context.on("page", self._handle_new_page)
        return self

    def _handle_new_page(self, page):
        self.new_tab_opened = True
        self.new_page = page  # keep a handle so we can report/switch to the exact tab
        self.logger(f"\n[Browser] New tab/popup opened: {page.url}.")

    @property
    def open_pages(self):
        """The single source of truth for tab indexing (closed tabs excluded)."""
        return [p for p in self.context.pages if not p.is_closed()]

    def new_tab_index(self):
        """Live index (into ``open_pages``) of the most recently opened tab, or None."""
        page = getattr(self, "new_page", None)
        if not page:
            return None
        try:
            pages = self.open_pages
            if page in pages:
                return pages.index(page)
        except Exception:
            pass
        return None

    async def close(self):
        try:
            if self.context:
                await self.context.close()
            if self.playwright:
                await self.playwright.stop()
        except Exception as e:
            self.logger(f"[Browser] Error during close: {e}")

    async def ensure_valid_page(self) -> bool:
        try:
            if self.page.is_closed():
                pages = [p for p in self.context.pages if not p.is_closed()]
                if pages:
                    self.page = pages[-1]
                    self.logger(f"\n[Browser] Active page was closed. Switched to: {await self.page.title()}")
                else:
                    self.page = await self.context.new_page()
                    self.logger("\n[Browser] All pages closed. Created a new one.")
                return True
        except Exception as e:
            self.logger(f"[Browser] ensure_valid_page error: {e}")
        return False

    # --- navigation --------------------------------------------------------
    @property
    def current_domain(self) -> str:
        try:
            return urlparse(self.page.url).hostname or ""
        except Exception:
            return ""

    def is_domain_allowed(self, url: str) -> bool:
        if not self.allowed_domains:
            return True
        host = (urlparse(url).hostname or "").lower()
        return any(host == d.lower() or host.endswith("." + d.lower()) for d in self.allowed_domains)

    async def go_to(self, url):
        if not self.is_domain_allowed(url):
            return False, (f"Blocked by domain allowlist. '{urlparse(url).hostname}' is not in "
                           f"allowed_domains ({self.allowed_domains}).")
        try:
            await self.page.goto(url, wait_until="domcontentloaded", timeout=self.nav_timeout_ms)
            await asyncio.sleep(2.0)
            return True, ""
        except Exception as e:
            self.logger(f"[Browser] Error navigating to {url}: {e}")
            return False, str(e)

    async def wait(self, seconds):
        try:
            await self.page.wait_for_timeout(seconds * 1000)
        except Exception:
            await asyncio.sleep(seconds)

    def get_url(self):
        return self.page.url

    # --- vision ------------------------------------------------------------
    async def get_screenshot_bytes(self) -> bytes | None:
        await self.ensure_valid_page()
        try:
            await self.unlock_user_input()
            data = await self.page.screenshot(type="jpeg", quality=70)
            await self.lock_user_input()
            # Record the actual image dimensions the model will estimate coordinates from.
            dims = _jpeg_dimensions(data)
            if dims:
                self._last_shot_size = dims
            return data
        except Exception as e:
            self.logger(f"[Browser] Error taking screenshot: {e}")
            return None

    async def get_dom_state_hash(self):
        js = ("() => document.body ? "
              "document.querySelectorAll('*').length + '_' + document.body.innerText.length : '0_0'")
        try:
            return await self.page.evaluate(js)
        except Exception:
            return None

    # --- element discovery -------------------------------------------------
    async def _extract_elements(self, mode="interactables", keywords=None):
        all_elements = []
        for frame in self.page.frames:
            try:
                frame_els = await frame.evaluate(_INTERACTABLE_JS, {"mode": mode, "keywords": keywords or []})
            except Exception:
                continue
            if not frame_els:
                continue
            try:
                iframe_el = await frame.frame_element()
                box = await iframe_el.bounding_box() if iframe_el else None
                if box:
                    for el in frame_els:
                        el["x"] += box["x"]
                        el["y"] += box["y"]
            except Exception:
                pass
            all_elements.extend(frame_els)

        unique, seen = [], set()
        for r in all_elements:
            sig = f"{r['selector']}_{r['x']}_{r['y']}"
            if sig not in seen:
                seen.add(sig)
                unique.append(r)

        unique = self._collapse_stacks(unique)

        # Order so the agent reaches for the right node first: on-screen & un-occluded elements
        # before hidden/covered ones, then frontmost (highest z) — so the active modal outranks
        # the page behind it — then the usual size/reading-order tiebreak.
        if mode == "search":
            unique.sort(key=lambda x: (not x.get("visible", True), -x.get("z", 0), x.get("area", 0)))
            unique = unique[:50]
        else:
            unique.sort(key=lambda x: (not x.get("visible", True), -x.get("z", 0), x["y"], x["x"]))
        for r in unique:
            r.pop("area", None)
            r.pop("z", None)
            r.pop("clickable", None)
            r.pop("topHit", None)
        return unique

    @staticmethod
    def _collapse_stacks(elements: list) -> list:
        """Collapse stacked wrappers into one representative each.

        A single visible control is often a nest of nodes (``div > span > button``) that all
        render the SAME text at the SAME point, so an element listing shows it 3-5 times and the
        model may click a non-clickable wrapper. Group elements with matching text whose centers
        nearly coincide, and keep the best target: visible, then the node that actually receives a
        click there (clickable / topmost hit), then interactive role, then enabled, then the most
        specific (smallest) node. Preferring the clickable node matters for custom widgets
        (Storyline/SCORM buttons) where the nest is ``div[cursor:pointer] > span`` with NO ARIA
        role — the inert inner span is smaller, so a size-only tiebreak would wrongly keep it and
        hide the real target. Icons/blank-text elements are never collapsed (distinct targets that
        merely lack text)."""
        _INTERACTIVE = {"button", "link", "tab", "menuitem", "checkbox", "radio", "switch"}

        def rank(r):
            interactive = (r.get("role") or "") in _INTERACTIVE
            return (bool(r.get("visible", True)),
                    bool(r.get("clickable", False)),
                    bool(r.get("topHit", False)),
                    interactive,
                    not r.get("disabled", False), -r.get("area", 0), r.get("z", 0))

        used = [False] * len(elements)
        kept = []
        for i, r in enumerate(elements):
            if used[i]:
                continue
            text = (r.get("text") or "").strip()
            if not text:
                kept.append(r)  # no text -> can't safely tell duplicates from distinct icons
                continue
            key = text[:24].lower()
            cluster = [r]
            used[i] = True
            for j in range(i + 1, len(elements)):
                if used[j]:
                    continue
                o = elements[j]
                if ((o.get("text") or "").strip()[:24].lower() == key
                        and abs(o["x"] - r["x"]) <= 25 and abs(o["y"] - r["y"]) <= 25):
                    cluster.append(o)
                    used[j] = True
            kept.append(max(cluster, key=rank))
        return kept

    async def search_elements(self, keywords: list) -> list:
        return await self._extract_elements(mode="search", keywords=keywords)

    async def get_interactables(self) -> list:
        return await self._extract_elements(mode="interactables")

    async def get_element_coordinates(self, selector):
        selector = selector.replace(":contains(", ":has-text(")
        for frame in self.page.frames:
            try:
                for loc in await frame.locator(selector).all():
                    if await loc.is_visible():
                        try:
                            await loc.scroll_into_view_if_needed()
                        except Exception:
                            pass
                        await asyncio.sleep(0.1)
                        box = await loc.bounding_box()
                        if box:
                            return {"x": box["x"] + box["width"] / 2, "y": box["y"] + box["height"] / 2}
            except Exception:
                continue
        self.logger("[Browser] Locator bounding_box failed, falling back to JS.")
        safe = selector.replace('"', '\\"')
        js = f"""() => {{
            const els = document.querySelectorAll("{safe}");
            for (let el of els) {{
                if (el.offsetWidth > 0 && el.offsetHeight > 0) {{
                    const r = el.getBoundingClientRect();
                    return {{x: r.left + r.width / 2, y: r.top + r.height / 2}};
                }}
            }}
            return null;
        }}"""
        try:
            return await self.page.evaluate(js)
        except Exception as e:
            self.logger(f"[Browser] Error finding coordinates for {selector}: {e}")
            return None

    # --- humanized input ---------------------------------------------------
    async def _smooth_mouse_move(self, target_x, target_y):
        start_x, start_y = random.randint(0, 100), random.randint(0, 100)
        steps = random.randint(15, 30)
        for i in range(steps):
            t = i / steps
            ease = 1 - math.pow(1 - t, 3)
            cx = start_x + (target_x - start_x) * ease + random.uniform(-2, 2)
            cy = start_y + (target_y - start_y) * ease + random.uniform(-2, 2)
            await self.page.mouse.move(cx, cy)
            await asyncio.sleep(random.uniform(0.01, 0.03))
        await self.page.mouse.move(target_x, target_y)
        await asyncio.sleep(random.uniform(0.1, 0.3))

    async def _is_disabled(self, loc) -> bool:
        try:
            classes = ((await loc.get_attribute("class")) or "").lower().split()
            return ((await loc.is_disabled())
                    or (await loc.get_attribute("aria-disabled")) == "true"
                    or "disabled" in classes)
        except Exception:
            return False

    async def smooth_click(self, selector):
        await self.unlock_user_input()
        selector = selector.replace(":contains(", ":has-text(")
        try:
            locators = []
            for frame in self.page.frames:
                try:
                    locators.extend(await frame.locator(selector).all())
                except Exception:
                    pass
            for loc in locators:
                if not await loc.is_visible():
                    continue
                if await self._is_disabled(loc):
                    await self.lock_user_input()
                    return False, f"Element '{selector}' is disabled and cannot be clicked."
                try:
                    await loc.scroll_into_view_if_needed()
                except Exception:
                    pass
                await asyncio.sleep(0.1)
                box = await loc.bounding_box()
                if box:
                    tx, ty = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
                    await self._smooth_mouse_move(tx, ty)
                    await self.page.mouse.click(tx, ty, delay=random.randint(50, 150))
                    await asyncio.sleep(random.uniform(0.5, 1.5))
                    await self.lock_user_input()
                    return True, "Success"
                try:
                    await loc.click(force=True, delay=random.randint(50, 150))
                    await asyncio.sleep(random.uniform(0.5, 1.5))
                    await self.lock_user_input()
                    return True, "Success (native click fallback)"
                except Exception as e:
                    self.logger(f"[Browser] Native click fallback failed for '{selector}': {e}")
            await self.lock_user_input()
            return False, f"Could not find a visible, clickable element for '{selector}'."
        except Exception as e:
            self.logger(f"[Browser] Locator click failed: {e}")
            await self.lock_user_input()
            return False, str(e)

    async def smooth_click_text(self, text):
        await self.unlock_user_input()
        try:
            locators = []
            for frame in self.page.frames:
                try:
                    locators.extend(await frame.get_by_text(text, exact=True).all())
                except Exception:
                    pass
            if not locators:
                for frame in self.page.frames:
                    try:
                        locators.extend(await frame.get_by_text(text, exact=False).all())
                    except Exception:
                        pass
            visible = [loc for loc in locators if await loc.is_visible()]
            interactive, other = [], []
            for loc in visible:
                try:
                    tag = (await loc.evaluate("el => el.tagName")).lower()
                    role = ((await loc.get_attribute("role")) or "").lower()
                    (interactive if tag in ("button", "a", "input") or role in ("button", "link") else other).append(loc)
                except Exception:
                    other.append(loc)
            for loc in interactive + other:
                if await self._is_disabled(loc):
                    await self.lock_user_input()
                    return False, f"Element with text '{text}' is disabled and cannot be clicked."
                try:
                    await loc.scroll_into_view_if_needed()
                except Exception:
                    pass
                await asyncio.sleep(0.1)
                box = await loc.bounding_box()
                n = len(visible)
                warn = "" if n <= 1 else (f" (Warning: {n} visible elements matched '{text}'; clicked the first. "
                                          "Use a CSS selector or coordinates if this was wrong.)")
                if box:
                    tx, ty = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
                    await self._smooth_mouse_move(tx, ty)
                    await self.page.mouse.click(tx, ty, delay=random.randint(50, 150))
                    await asyncio.sleep(random.uniform(0.5, 1.5))
                    await self.lock_user_input()
                    return True, "Success" + warn
                try:
                    await loc.click(force=True, delay=random.randint(50, 150))
                    await asyncio.sleep(random.uniform(0.5, 1.5))
                    await self.lock_user_input()
                    return True, "Success (native click fallback)" + warn
                except Exception as e:
                    self.logger(f"[Browser] Native click fallback failed for '{text}': {e}")
            await self.lock_user_input()
            return False, f"Failed to click visible text '{text}'."
        except Exception as e:
            self.logger(f"[Browser] click_text '{text}' failed: {e}")
            await self.lock_user_input()
            return False, f"Error finding text '{text}': {e}"

    # Describe the topmost element at a viewport CSS-pixel point (descending same-origin
    # iframes). elementFromPoint uses the same coordinate space as page.mouse.click, so the
    # report is exactly what a click there would land on.
    _DESCRIBE_AT_POINT_JS = r"""
    (coords) => {
        let x = coords.x, y = coords.y;
        let el = document.elementFromPoint(x, y), depth = 0;
        while (el && el.tagName === 'IFRAME' && depth < 3) {  // descend same-origin iframes
            try {
                const r = el.getBoundingClientRect();
                const idoc = el.contentDocument;
                if (!idoc) break;
                x -= r.left; y -= r.top;
                const inner = idoc.elementFromPoint(x, y);
                if (!inner) break;
                el = inner; depth++;
            } catch (e) { break; }
        }
        if (!el) return {hit: false};
        const tag = el.tagName.toLowerCase();
        const text = (el.innerText || el.value || el.getAttribute('aria-label') || '')
            .trim().replace(/\s+/g, ' ').slice(0, 80);
        const role = el.getAttribute('role') || '';
        const style = window.getComputedStyle(el);
        const interactive = ['a','button','input','select','textarea','label','summary','option'].includes(tag)
            || el.hasAttribute('onclick')
            || ['button','link','tab','menuitem','checkbox','radio','switch'].includes(role)
            || style.cursor === 'pointer';
        return {hit: true, tag, text, role, interactive,
                background: (tag === 'html' || tag === 'body'), in_iframe: depth > 0};
    }
    """

    async def _describe_at_point(self, x, y):
        try:
            return await self.page.evaluate(self._DESCRIBE_AT_POINT_JS, {"x": x, "y": y})
        except Exception:
            return None

    async def smooth_click_xy(self, x, y):
        await self.unlock_user_input()
        # The model estimates coordinates from the screenshot it was shown. Map that image
        # pixel to the CURRENT viewport as a fraction of the actual screenshot size:
        #   css = x * innerWidth_now / screenshot_width
        # This is independent of resolution, device pixel ratio, AND window resizing — the
        # harness computes the "percentage" from the real image dimensions we recorded.
        try:
            vw, vh = await self.page.evaluate("[window.innerWidth, window.innerHeight]")
        except Exception:
            vw, vh = None, None

        click_x, click_y, scaled_note = x, y, ""
        shot = self._last_shot_size
        if shot and vw and vh and shot[0] and shot[1]:
            iw, ih = shot
            click_x, click_y = x * vw / iw, y * vh / ih
            if (iw, ih) != (vw, vh):
                scaled_note = f" [mapped from screenshot {iw}x{ih} to viewport {vw}x{vh} -> ({click_x:.0f},{click_y:.0f})]"
        else:
            # No screenshot recorded yet: fall back to the device pixel ratio.
            try:
                dpr = float(await self.page.evaluate("window.devicePixelRatio")) or 1.0
            except Exception:
                dpr = 1.0
            if dpr != 1:
                click_x, click_y = x / dpr, y / dpr
                scaled_note = f" [scaled by /{dpr:g} to viewport ({click_x:.0f},{click_y:.0f})]"

        info = await self._describe_at_point(click_x, click_y)

        # Safety net: if the mapped point misses but the raw coords hit a real element,
        # the model likely passed already-viewport coords (or the mapping was off) — use raw.
        if (click_x, click_y) != (x, y) and (not info or not info.get("hit") or info.get("background")):
            raw = await self._describe_at_point(x, y)
            if raw and raw.get("hit") and not raw.get("background"):
                info, click_x, click_y, scaled_note = raw, x, y, " [used raw coordinates as-is]"

        await self._smooth_mouse_move(click_x, click_y)
        await self.page.mouse.click(click_x, click_y, delay=random.randint(50, 150))
        await asyncio.sleep(random.uniform(0.5, 1.5))
        await self.lock_user_input()

        if not info or not info.get("hit"):
            return False, (f"Clicked ({x:.0f},{y:.0f}){scaled_note} but there was NO element there — the point is "
                           "empty or outside the viewport, so your coordinate estimate MISSED. Do not guess "
                           "coordinates again; use browser_search_elements then browser_click, or browser_click_text.")
        if info.get("background"):
            return False, (f"Clicked ({x:.0f},{y:.0f}){scaled_note} but it landed on the page background "
                           f"(<{info['tag']}>), not a real target — your estimate MISSED. Locate the element with "
                           "browser_search_elements and click it by selector instead of guessing coordinates.")
        label = info.get("text") or info.get("role") or "(no visible text)"
        where = " inside an iframe" if info.get("in_iframe") else ""
        if info.get("interactive"):
            return True, f"Clicked ({x:.0f},{y:.0f}){scaled_note} -> hit interactive <{info['tag']}> \"{label}\"{where}."
        return True, (f"Clicked ({x:.0f},{y:.0f}){scaled_note} -> hit <{info['tag']}> \"{label}\"{where}, which is NOT "
                      "interactive and may be the wrong target. If nothing changed, use browser_search_elements or "
                      "browser_click_text on the element you actually want.")

    async def smooth_drag_and_drop(self, source_selector, target_selector):
        await self.unlock_user_input()
        try:
            src = await self.get_element_coordinates(source_selector)
            dst = await self.get_element_coordinates(target_selector)
            if not src or not dst:
                await self.lock_user_input()
                return False, "Could not find coordinates for drag and drop."
            await self._smooth_mouse_move(src["x"], src["y"])
            await self.page.mouse.down()
            await asyncio.sleep(random.uniform(0.1, 0.3))
            await self._smooth_mouse_move(dst["x"], dst["y"])
            await asyncio.sleep(random.uniform(0.1, 0.3))
            await self.page.mouse.up()
            await asyncio.sleep(random.uniform(0.5, 1.5))
            await self.lock_user_input()
            return True, "Success"
        except Exception as e:
            self.logger(f"[Browser] Drag and drop failed: {e}")
            await self.lock_user_input()
            return False, str(e)

    async def _focus_visible(self, selector):
        selector = selector.replace(":contains(", ":has-text(")
        for frame in self.page.frames:
            try:
                for loc in await frame.locator(selector).all():
                    if await loc.is_visible():
                        return loc
            except Exception:
                pass
        return None

    async def smooth_type(self, selector, text):
        await self.unlock_user_input()
        loc = await self._focus_visible(selector)
        if not loc:
            await self.lock_user_input()
            return False
        try:
            await loc.scroll_into_view_if_needed()
        except Exception:
            pass
        await asyncio.sleep(0.1)
        box = await loc.bounding_box()
        if box:
            await self._smooth_mouse_move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            await self.page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            await asyncio.sleep(0.1)
        try:
            await loc.focus()
            await loc.type(text, delay=random.randint(30, 120))
        except Exception as e:
            self.logger(f"[Browser] Native type failed: {e}")
            await self.lock_user_input()
            return False
        await asyncio.sleep(random.uniform(0.5, 1.0))
        await self.lock_user_input()
        return True

    async def smooth_paste(self, selector, text):
        await self.unlock_user_input()
        loc = await self._focus_visible(selector)
        if not loc:
            await self.lock_user_input()
            return False
        try:
            await loc.scroll_into_view_if_needed()
        except Exception:
            pass
        await asyncio.sleep(0.1)
        box = await loc.bounding_box()
        try:
            if box:
                cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
                await self._smooth_mouse_move(cx, cy)
                await self.page.mouse.click(cx, cy)
                await asyncio.sleep(0.1)
            import sys
            modifier = "Meta" if sys.platform == "darwin" else "Control"
            await self.page.keyboard.press(f"{modifier}+A")
            await asyncio.sleep(0.1)
            await self.page.keyboard.press("Backspace")
            await asyncio.sleep(0.1)
            # Dispatch a synthetic paste event to bypass cascading auto-indent (Monaco etc.)
            await self.page.evaluate(
                """text => {
                    const dt = new DataTransfer();
                    dt.setData('text/plain', text);
                    const ev = new ClipboardEvent('paste', {clipboardData: dt, bubbles: true, cancelable: true});
                    document.activeElement.dispatchEvent(ev);
                }""",
                text,
            )
        except Exception as e:
            self.logger(f"[Browser] Native paste failed: {e}")
            await self.lock_user_input()
            return False
        await asyncio.sleep(random.uniform(0.5, 1.0))
        await self.lock_user_input()
        return True

    async def scroll(self, direction, amount):
        try:
            await self.page.mouse.wheel(0, amount if direction == "down" else -amount)
            await asyncio.sleep(1)
            return True
        except Exception as e:
            self.logger(f"[Browser] Failed to scroll: {e}")
            return False

    # --- selects & forms ---------------------------------------------------
    @staticmethod
    def _match_option(options: list[dict], wanted: str) -> dict | None:
        """Pick the option that best matches `wanted` (exact label/value, then partial)."""
        w = (wanted or "").strip().lower()
        if not w:
            return None
        for o in options:  # exact label or value (case-insensitive)
            if o["label"].strip().lower() == w or o["value"].strip().lower() == w:
                return o
        for o in options:  # partial, either direction (skip the empty placeholder value)
            lab = o["label"].strip().lower()
            if lab and (w in lab or lab in w):
                return o
        for o in options:
            if o["value"].strip() and w in o["value"].strip().lower():
                return o
        return None

    async def select_option(self, selector, option):
        """Choose an option in a native <select> by visible label (or value).

        Native option lists are drawn by the OS, so coordinate/text clicks can't reach
        them — Playwright sets the value directly and fires the change events. Matching is
        forgiving (exact label, then case-insensitive/partial) and selection is by index so
        it is unambiguous even when several options share a value.
        """
        await self.unlock_user_input()
        selector = selector.replace(":contains(", ":has-text(")
        try:
            loc = None
            for frame in self.page.frames:
                try:
                    for cand in await frame.locator(selector).all():
                        if await cand.is_visible():
                            loc = cand
                            break
                except Exception:
                    continue
                if loc:
                    break
            if not loc:
                await self.lock_user_input()
                return False, f"Could not find a visible element for '{selector}'."
            tag = (await loc.evaluate("el => el.tagName")).lower()
            if tag != "select":
                await self.lock_user_input()
                return False, (f"'{selector}' is a <{tag}>, not a native <select> — this is a custom dropdown. "
                               "Open it with browser_click, then click the option with browser_click_text.")
            options = await loc.evaluate(
                "el => Array.from(el.options).map((o, i) => "
                "({value: o.value, label: (o.label || o.text || '').trim(), index: i}))")
            chosen = self._match_option(options, option)
            if chosen is None:
                labels = ", ".join(repr(o["label"]) for o in options if o["label"]) or "(no options)"
                await self.lock_user_input()
                return False, f"No option matching '{option}'. Available options: {labels}."
            try:
                await loc.scroll_into_view_if_needed()
            except Exception:
                pass
            await loc.select_option(index=chosen["index"])
            await asyncio.sleep(random.uniform(0.3, 0.8))
            await self.lock_user_input()
            return True, f"Selected '{chosen['label'] or chosen['value']}'."
        except Exception as e:
            self.logger(f"[Browser] select_option failed for '{selector}': {e}")
            await self.lock_user_input()
            return False, str(e)

    _READ_FORM_JS = r"""
    (scopeSel) => {
        const root = scopeSel ? document.querySelector(scopeSel) : document;
        if (!root) return {fields: []};
        const labelFor = (el) => {
            let lab = '';
            if (el.id) { const l = document.querySelector('label[for="' + CSS.escape(el.id) + '"]'); if (l) lab = l.innerText; }
            if (!lab) { const w = el.closest('label'); if (w) lab = w.innerText; }
            if (!lab) lab = el.getAttribute('aria-label') || '';
            if (!lab) { const lb = el.getAttribute('aria-labelledby'); if (lb) { const t = document.getElementById(lb); if (t) lab = t.innerText; } }
            if (!lab) lab = el.getAttribute('placeholder') || '';
            return lab.trim().replace(/\s+/g, ' ').slice(0, 80);
        };
        const out = [];
        for (const el of root.querySelectorAll('input, select, textarea, button[type="submit"]')) {
            const tag = el.tagName.toLowerCase();
            const type = tag === 'input' ? (el.getAttribute('type') || 'text').toLowerCase() : tag;
            if (type === 'hidden') continue;
            const style = window.getComputedStyle(el);
            if (style.display === 'none' || style.visibility === 'hidden') continue;
            if (!el.hasAttribute('data-agent-id')) el.setAttribute('data-agent-id', Math.random().toString(36).substring(2, 9));
            // Prefer a durable, human-readable handle (id/name) so memory can recall it and the
            // trace stays readable — but ONLY when it uniquely identifies THIS element. When id/name
            // is missing or ambiguous (duplicate ids, two forms sharing name="username", the
            // empty-id/empty-name inputs many sites ship) fall back to the guaranteed-unique
            // data-agent-id we just stamped — the same handle the element-listing tools use.
            const uid = '[data-agent-id="' + el.getAttribute('data-agent-id') + '"]';
            let selector = uid;
            if (el.id && document.querySelectorAll('#' + CSS.escape(el.id)).length === 1) {
                selector = '#' + CSS.escape(el.id);
            } else if (el.name && document.querySelectorAll(tag + '[name="' + CSS.escape(el.name) + '"]').length === 1) {
                selector = tag + '[name="' + CSS.escape(el.name) + '"]';
            }
            const field = {selector, label: labelFor(el), type, name: el.getAttribute('name') || '',
                required: el.required === true || el.getAttribute('aria-required') === 'true'};
            if (type === 'checkbox' || type === 'radio') field.checked = el.checked === true;
            else if (tag === 'select') {
                field.value = ((el.options[el.selectedIndex] || {}).text || '').trim();
                field.options = Array.from(el.options).map(o => (o.label || o.text || '').trim()).filter(Boolean).slice(0, 25);
            } else if (type === 'submit' || tag === 'button') field.text = (el.innerText || el.value || '').trim().slice(0, 40);
            else field.value = el.value || '';
            out.push(field);
            if (out.length >= 60) break;
        }
        return {fields: out};
    }
    """

    async def read_form(self, selector=""):
        """Return the page's form controls (across frames) as a list of field descriptors."""
        fields = []
        for frame in self.page.frames:
            try:
                res = await frame.evaluate(self._READ_FORM_JS, selector or "")
            except Exception:
                continue
            if res and res.get("fields"):
                fields.extend(res["fields"])
            if len(fields) >= 60:
                break
        return {"fields": fields[:60]}

    async def _fill_one(self, selector, value):
        sel = selector.replace(":contains(", ":has-text(")
        loc = await self._focus_visible(sel)
        if not loc:
            return False, "no visible element for this selector"
        try:
            tag = (await loc.evaluate("el => el.tagName")).lower()
            itype = (await loc.evaluate("el => (el.getAttribute('type') || '').toLowerCase()")) if tag == "input" else ""
        except Exception:
            tag, itype = "", ""
        val = "" if value is None else str(value)
        if tag == "select":
            return await self.select_option(sel, val)
        if itype in ("checkbox", "radio"):
            want = val.strip().lower() in ("1", "true", "yes", "on", "check", "checked", "x")
            try:
                if itype == "radio":
                    await loc.check()
                    return True, "selected"
                await loc.set_checked(want)
                return True, "checked" if want else "unchecked"
            except Exception as e:
                return False, str(e)
        try:  # text-like: clear then type humanized
            await loc.fill("")
        except Exception:
            pass
        ok = await self.smooth_type(sel, val)
        return (True, "typed") if ok else (False, "could not type into this field")

    async def fill_form(self, fields: dict) -> list:
        """Fill many controls in order; each element's kind (text/select/checkbox) is auto-detected."""
        results = []
        for selector, value in fields.items():
            ok, detail = await self._fill_one(str(selector), value)
            results.append({"selector": selector, "ok": ok, "detail": detail})
        return results

    async def upload_file(self, selector, file_path):
        """Attach local file(s) to a file-upload control.

        Two mechanisms are handled transparently: a real ``<input type="file">`` — which
        Playwright can set directly even when the site HIDES it behind a styled button (the
        common case) — and a custom "Upload"/"Choose file" trigger that pops the OS file
        dialog, which we intercept via the file-chooser event (a coordinate/text click can
        never pick a file out of that native dialog). ``file_path`` may be a single path or a
        comma-separated list; ``~`` is expanded and each path must point to a real file.
        """
        import os
        paths, missing = [], []
        for p in str(file_path).split(","):
            p = p.strip()
            if not p:
                continue
            full = os.path.abspath(os.path.expanduser(p))
            (paths if os.path.isfile(full) else missing).append(full)
        if missing:
            return False, (f"File(s) not found: {', '.join(missing)}. Pass an absolute path "
                           "(e.g. /Users/you/receipt.pdf) to a file that exists on disk.")
        if not paths:
            return False, "No file path given."

        await self.unlock_user_input()
        sel = selector.replace(":contains(", ":has-text(")
        names = ", ".join(os.path.basename(p) for p in paths)
        try:
            # 1) Direct: the selector IS (or wraps) a real <input type=file>. set_input_files
            #    works even on hidden inputs, which is how most styled upload widgets are built.
            for frame in self.page.frames:
                try:
                    base = frame.locator(sel).first
                    if await base.count() == 0:
                        continue
                except Exception:
                    continue
                target = None
                try:
                    tag = (await base.evaluate("el => el.tagName")).lower()
                    itype = await base.evaluate("el => (el.getAttribute('type') || '').toLowerCase()")
                    if tag == "input" and itype == "file":
                        target = base
                except Exception:
                    pass
                if target is None:  # a label/div wrapping the real (often hidden) input
                    try:
                        inner = frame.locator(sel).locator("input[type=file]").first
                        if await inner.count() > 0:
                            target = inner
                    except Exception:
                        pass
                if target is not None:
                    await target.set_input_files(paths)
                    await asyncio.sleep(random.uniform(0.4, 0.9))
                    await self.lock_user_input()
                    return True, f"Uploaded {names} via the file input."

            # 2) Trigger: the selector is a button/label that opens the native file dialog.
            loc = await self._focus_visible(sel)
            if loc is None:  # accept an off-screen match too, then scroll it in
                for frame in self.page.frames:
                    try:
                        cands = await frame.locator(sel).all()
                    except Exception:
                        cands = []
                    if cands:
                        loc = cands[0]
                        break
            if loc is None:
                await self.lock_user_input()
                return False, (f"Could not find '{selector}'. Point it at the <input type=file> "
                               "or the upload button that opens the file dialog.")
            async with self.page.expect_file_chooser(timeout=8000) as fc_info:
                try:
                    await loc.scroll_into_view_if_needed()
                except Exception:
                    pass
                await loc.click()
            chooser = await fc_info.value
            await chooser.set_files(paths)
            await asyncio.sleep(random.uniform(0.4, 0.9))
            await self.lock_user_input()
            return True, f"Uploaded {names} via the file dialog."
        except Exception as e:
            first = str(e).splitlines()[0] if str(e) else str(e)
            self.logger(f"[Browser] upload_file failed for '{selector}': {first}")
            await self.lock_user_input()
            return False, (f"Upload failed: {first}. If the page uses a hidden <input type=file>, "
                           "pass that input's selector; otherwise point at the button that opens the dialog.")

    # --- reading / JS ------------------------------------------------------
    async def run_js(self, script, all_frames: bool = False):
        import json
        if not all_frames:
            try:
                res = await self.page.evaluate(script)
            except Exception as e:
                return f"Executed with error: {e}"
            if res is None:
                return "None"
            return json.dumps(res) if isinstance(res, (dict, list)) else str(res)

        results, last_error = [], None
        for frame in self.page.frames:
            try:
                res = await frame.evaluate(script)
                if res is not None:
                    results.append(json.dumps(res) if isinstance(res, (dict, list)) else str(res))
            except Exception as e:
                last_error = e
        if results:
            return " | ".join(dict.fromkeys(results))
        if last_error:
            return f"Executed with no return, but caught error: {last_error}"
        return "None"

    async def read_page_text(self) -> str:
        # Read EVERY frame, not just the top document: on iframe apps (SCORM courses, embedded
        # editors, checkout widgets) the real content lives inside a child frame, so the top
        # document's innerText is often just chrome — or, mid-action, only our own injected
        # "🤖 Agent Interacting…" badge. That empty/badge-only read used to blind the agent (and
        # the independent verifier) to whether a click actually did anything. We also hide the
        # status badge during the read so its text never pollutes the page content.
        js = """() => {
            const badge = document.getElementById('agent-status-badge');
            const prev = badge ? badge.style.display : null;
            if (badge) badge.style.display = 'none';
            let t = '';
            try { t = (document.body && document.body.innerText) ? document.body.innerText : ''; }
            finally { if (badge && prev !== null) badge.style.display = prev; }
            return t;
        }"""
        parts, seen, total = [], set(), 0
        for frame in self.page.frames:  # frames[0] is the main frame, so it leads
            try:
                txt = (await frame.evaluate(js) or "").strip()
            except Exception:
                continue
            if not txt or txt in seen:
                continue
            seen.add(txt)
            parts.append(txt)
            total += len(txt)
            if total > 12000:  # plenty for the model/verifier; guard against frame-heavy pages
                break
        text = "\n\n".join(parts).strip()
        return text or "(no visible text found on the page)"

    async def extract_html(self, selector):
        try:
            loc = self.page.locator(selector).first
            await loc.wait_for(state="attached", timeout=2000)
            return await loc.inner_html()
        except Exception as e:
            return f"Failed to extract HTML: {e}"

    async def wait_for_condition(self, selector, state="visible", timeout=10000):
        try:
            loc = self.page.locator(selector).first
            await loc.wait_for(state=state, timeout=timeout)
            return True, "Success"
        except Exception as e:
            first_line = str(e).split("\n")[0]
            self.logger(f"[Browser] wait_for_condition failed: {first_line}")
            return False, first_line

    async def observe_changes(self, timeout=15000):
        import difflib
        import time
        initial = (await self.page.evaluate("document.body.innerText")) or ""
        current = initial
        start = stable = time.monotonic()
        while time.monotonic() - start < (timeout / 1000.0):
            await asyncio.sleep(0.5)
            new_text = (await self.page.evaluate("document.body.innerText")) or ""
            if new_text != current:
                current, stable = new_text, time.monotonic()
            elif time.monotonic() - stable > 1.5:
                break
        diff = list(difflib.ndiff(initial.splitlines(), current.splitlines()))
        added = [l[2:].strip() for l in diff if l.startswith("+ ") and l[2:].strip()]
        removed = [l[2:].strip() for l in diff if l.startswith("- ") and l[2:].strip()]
        return {"added": sorted(set(added)), "removed": sorted(set(removed))}

    # --- tabs --------------------------------------------------------------
    async def get_tabs_info(self):
        try:
            info = []
            # Index consistently with switch_tab/close_tab (over open_pages, not raw pages).
            for i, p in enumerate(self.open_pages):
                status = " (active)" if p == self.page else ""
                info.append(f"Tab {i}: {(await p.title()) or 'Untitled'} - {p.url}{status}")
            return "\n".join(info) if info else "No open tabs."
        except Exception as e:
            return f"Error getting tabs info: {e}"

    async def switch_tab(self, index):
        try:
            pages = self.open_pages
            if 0 <= index < len(pages):
                await self.unlock_user_input()
                self.page = pages[index]
                await self.page.bring_to_front()
                await self.lock_user_input()
                if getattr(self, "new_page", None) is self.page:
                    self.new_page = None  # consumed the pending new tab
                return True
            return False
        except Exception as e:
            self.logger(f"[Browser] Error switching tab: {e}")
            return False

    async def close_tab(self, index=None):
        try:
            pages = self.open_pages
            if index is None:
                index = pages.index(self.page) if self.page in pages else -1
            if 0 <= index < len(pages):
                target = pages[index]
                if target == self.page:
                    await self.unlock_user_input()
                await target.close()
                pages = self.open_pages
                if target == self.page and pages:
                    self.page = pages[-1]
                    await self.page.bring_to_front()
                    await self.lock_user_input()
                return True
            return False
        except Exception as e:
            self.logger(f"[Browser] Error closing tab: {e}")
            return False

    # --- on-page status badge ---------------------------------------------
    async def lock_user_input(self, message=None):
        self.current_status = message or getattr(self, "current_status", "🤖 Agent Interacting...")
        js = """
        (message) => {
            let badge = document.getElementById('agent-status-badge');
            if (!badge) {
                badge = document.createElement('div');
                badge.id = 'agent-status-badge';
                Object.assign(badge.style, {position:'fixed', bottom:'20px', left:'50%',
                    transform:'translateX(-50%)', background:'rgba(0,0,0,0.8)', color:'#0ff',
                    fontFamily:'monospace', fontSize:'14px', padding:'8px 12px', borderRadius:'5px',
                    border:'1px solid #0ff', zIndex:'99999999', pointerEvents:'none',
                    animation:'agent-glow 1.5s infinite alternate'});
                const style = document.createElement('style');
                style.innerHTML = '@keyframes agent-glow { from { box-shadow: 0 0 5px rgba(0,255,255,0.5); }' +
                    ' to { box-shadow: 0 0 20px rgba(0,255,255,1); } }';
                document.body.appendChild(style);
                document.body.appendChild(badge);
            }
            badge.innerText = message;
            badge.style.display = 'block';
        }
        """
        try:
            await self.page.evaluate(js, self.current_status)
        except Exception:
            pass

    async def unlock_user_input(self):
        js = """() => { const b = document.getElementById('agent-status-badge'); if (b) b.style.display='none'; }"""
        try:
            await self.page.evaluate(js)
        except Exception:
            pass
