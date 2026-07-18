import base64
import time
import random
import math
from playwright.sync_api import sync_playwright

class BrowserManager:
    def __init__(self, user_data_dir="./.browser_profile"):
        self.logger = print
        import os
        os.makedirs(user_data_dir, exist_ok=True)
        self.playwright = sync_playwright().start()
        # Headful browser with persistent state so logins are saved
        # Using channel="chrome" uses the real Google Chrome installed on the Mac 
        # instead of Chromium, which has a different TLS fingerprint that Turnstile catches.
        self.context = self.playwright.chromium.launch_persistent_context(
            user_data_dir=user_data_dir,
            channel="chrome",
            headless=False,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--disable-infobars",
                "--window-size=1280,800"
            ],
            ignore_default_args=["--enable-automation"],
            no_viewport=True,
            permissions=["clipboard-read", "clipboard-write"],
            handle_sigint=False,
            handle_sigterm=False,
            handle_sighup=False
        )
        
        # Persistent context usually spawns an initial blank page
        if len(self.context.pages) > 0:
            self.page = self.context.pages[0]
        else:
            self.page = self.context.new_page()
            
        self.context.on("page", self._handle_new_page)

    def _handle_new_page(self, page):
        """Notify about new tabs/popups, but do not automatically switch to them."""
        self.logger(f"\n[Browser] New tab/popup opened: {page.url}.")

    def ensure_valid_page(self):
        """Checks if the active page was closed, and if so, falls back to another open tab."""
        try:
            if self.page.is_closed():
                pages = self.context.pages
                if pages:
                    # Switch to the last open tab
                    self.page = pages[-1]
                    self.logger(f"\n[Browser] Active page was closed. Automatically switched to tab: {self.page.title()}")
                    return True
                else:
                    self.logger(f"\n[Browser] All pages closed. Creating a new one.")
                    self.page = self.context.new_page()
                    return True
        except:
            pass
        return False

    def go_to(self, url):
        try:
            self.page.goto(url, wait_until="networkidle", timeout=15000)
            return True, ""
        except Exception as e:
            self.logger(f"Error navigating to {url}: {e}")
            return False, str(e)

    def wait(self, seconds):
        """Wait while processing Playwright events (allows popups to register)."""
        try:
            self.page.wait_for_timeout(seconds * 1000)
        except:
            import time
            time.sleep(seconds)

    def get_screenshot_base64(self):
        """Returns the current page screenshot as a base64 string, hiding the status badge to avoid false visual changes."""
        self.ensure_valid_page()
        try:
            # Hide the glowing badge so it doesn't corrupt the visual diffing
            self.unlock_user_input()
            
            # Use jpeg and compression for speed, but note that compression artifacts
            # can still occasionally cause minor pixel differences.
            screenshot_bytes = self.page.screenshot(type="jpeg", quality=70)
            
            # Show the badge again
            self.lock_user_input()
            
            return base64.b64encode(screenshot_bytes).decode("utf-8")
        except Exception as e:
            self.logger(f"Error taking screenshot: {e}")
            return None

    def get_dom_state_hash(self):
        """Returns a lightweight signature of the DOM to detect changes."""
        js = "() => document.body ? document.querySelectorAll('*').length + '_' + document.body.innerText.length : '0_0'"
        try:
            return self.page.evaluate(js)
        except:
            return None

    def lock_user_input(self, message=None):
        """Displays a status badge, but does not block user clicks to avoid triggering anti-bot protections."""
        if message:
            self.current_status = message
        else:
            message = getattr(self, 'current_status', '🤖 Agent Interacting...')
            
        js_code = f"""
        () => {{
            let badge = document.getElementById('agent-status-badge');
            if (!badge) {{
                badge = document.createElement('div');
                badge.id = 'agent-status-badge';
                badge.style.position = 'fixed';
                badge.style.bottom = '20px';
                badge.style.left = '50%';
                badge.style.transform = 'translateX(-50%)';
                badge.style.background = 'rgba(0, 0, 0, 0.8)';
                badge.style.color = '#0ff';
                badge.style.fontFamily = 'monospace';
                badge.style.fontSize = '14px';
                badge.style.padding = '8px 12px';
                badge.style.borderRadius = '5px';
                badge.style.border = '1px solid #0ff';
                badge.style.zIndex = '99999999';
                badge.style.pointerEvents = 'none'; // Do not block clicks
                badge.style.animation = 'agent-glow 1.5s infinite alternate';
                
                const style = document.createElement('style');
                style.id = 'agent-status-style';
                style.innerHTML = `
                    @keyframes agent-glow {{
                        from {{ box-shadow: 0 0 5px rgba(0, 255, 255, 0.5); }}
                        to {{ box-shadow: 0 0 20px rgba(0, 255, 255, 1); }}
                    }}
                `;
                
                document.body.appendChild(style);
                document.body.appendChild(badge);
            }}
            
            badge.innerText = `{message}`;
            badge.style.display = 'block';
        }}
        """
        try:
            self.page.evaluate(js_code)
        except:
            pass

    def unlock_user_input(self):
        """Hides the status badge when user interaction is required."""
        js_code = """
        () => {
            const badge = document.getElementById('agent-status-badge');
            if (badge) {
                badge.style.display = 'none';
            }
        }
        """
        try:
            self.page.evaluate(js_code)
        except:
            pass

    def get_element_coordinates(self, selector):
        """Finds the center coordinates of an element, using Playwright locator or JS fallback."""
        # Fix common LLM jQuery hallucination
        selector = selector.replace(":contains(", ":has-text(")
        
        for frame in self.page.frames:
            try:
                locators = frame.locator(selector).all()
                for loc in locators:
                    if loc.is_visible():
                        try:
                            loc.scroll_into_view_if_needed()
                        except:
                            pass
                        time.sleep(0.1) # Wait for scroll
                        box = loc.bounding_box()
                        if box:
                            return {
                                'x': box['x'] + box['width'] / 2,
                                'y': box['y'] + box['height'] / 2
                            }
            except Exception as e:
                pass
                
        self.logger(f"Locator bounding_box failed, falling back to JS.")

        # JS fallback for tricky selectors, checking visibility
        js_code = f"""
        () => {{
            const els = document.querySelectorAll("{selector.replace('"', '\\"')}");
            for (let el of els) {{
                if (el.offsetWidth > 0 && el.offsetHeight > 0) {{
                    const rect = el.getBoundingClientRect();
                    return {{
                        x: rect.left + rect.width / 2,
                        y: rect.top + rect.height / 2
                    }};
                }}
            }}
            return null;
        }}
        """
        try:
            return self.page.evaluate(js_code)
        except Exception as e:
            self.logger(f"Error finding coordinates for {selector}: {e}")
            return None

    def get_interactables(self):
        """Returns a list of interactive elements (buttons, links, inputs) with their coordinates and attributes."""
        js_code = """
        () => {
            const interactables = [];
            const elements = document.querySelectorAll('*');
            
            for (let el of elements) {
                // Check if element is visible first to save computation
                const style = window.getComputedStyle(el);
                if (style.display === 'none' || style.visibility === 'hidden' || el.offsetWidth === 0 || el.offsetHeight === 0 || style.opacity === '0') {
                    continue;
                }
                
                // Determine if it is interactive
                const tagName = el.tagName.toLowerCase();
                const isInteractiveTag = ['button', 'a', 'input', 'select', 'textarea'].includes(tagName);
                const hasInteractiveRole = el.hasAttribute('role') && ['button', 'link', 'tab', 'menuitem', 'radio', 'checkbox', 'switch'].includes(el.getAttribute('role'));
                const hasOnClick = el.hasAttribute('onclick');
                const isBtnClass = typeof el.className === 'string' && el.className.includes('btn');
                const hasPointerCursor = style.cursor === 'pointer';
                
                if (!isInteractiveTag && !hasInteractiveRole && !hasOnClick && !isBtnClass && !hasPointerCursor) {
                    continue;
                }
                
                const rect = el.getBoundingClientRect();
                const x = Math.round(rect.left + rect.width / 2);
                const y = Math.round(rect.top + rect.height / 2);
                
                // Get identifying text/labels
                const text = (el.innerText || el.value || '').trim().substring(0, 50);
                const ariaLabel = el.getAttribute('aria-label') || '';
                const title = el.getAttribute('title') || '';
                const role = el.getAttribute('role') || '';
                const isDisabled = el.disabled === true || el.getAttribute('aria-disabled') === 'true' || el.classList.contains('disabled');
                const id = el.id ? '#' + el.id : '';
                
                // Construct a robust selector
                let selector = el.tagName.toLowerCase();
                if (id) {
                    selector += id;
                } else if (el.className && typeof el.className === 'string') {
                    const classes = el.className.split(' ').map(c => c.trim()).filter(c => c && !c.includes(':')).slice(0, 2);
                    if (classes.length > 0) {
                        selector += '.' + classes.join('.');
                    }
                }
                
                if (ariaLabel) {
                    selector += `[aria-label="${ariaLabel.replace('"', '\\"')}"]`;
                } else if (title) {
                    selector += `[title="${title.replace('"', '\\"')}"]`;
                }

                // Inject a unique ID to guarantee the selector only matches this specific element
                if (!el.hasAttribute('data-agent-id')) {
                    el.setAttribute('data-agent-id', Math.random().toString(36).substring(2, 9));
                }
                selector += `[data-agent-id="${el.getAttribute('data-agent-id')}"]`;
                
                interactables.push({
                    selector: selector,
                    text: text,
                    aria_label: ariaLabel,
                    title: title,
                    role: role,
                    disabled: isDisabled,
                    x: x,
                    y: y
                });
            }
            return interactables;
        }
        """
        all_interactables = []
        for frame in self.page.frames:
            try:
                frame_els = frame.evaluate(js_code)
                if frame_els:
                    try:
                        iframe_el = frame.frame_element()
                        if iframe_el:
                            box = iframe_el.bounding_box()
                            if box:
                                for el in frame_els:
                                    el['x'] += box['x']
                                    el['y'] += box['y']
                    except:
                        pass
                    all_interactables.extend(frame_els)
            except:
                pass
        
        # Remove exact duplicates (same selector and same coordinates)
        unique_results = []
        seen = set()
        for r in all_interactables:
            sig = f"{r['selector']}_{r['x']}_{r['y']}"
            if sig not in seen:
                seen.add(sig)
                unique_results.append(r)
        return unique_results

    def _smooth_mouse_move(self, target_x, target_y):
        """Moves the mouse smoothly to the target coordinates to avoid bot detection."""
        # Get current mouse position (Playwright doesn't expose it directly, 
        # but we can assume it starts from top-left or last known. We'll simulate from a random point if unknown).
        # To make it simple, we just do a multi-step mouse.move
        start_x = random.randint(0, 100)
        start_y = random.randint(0, 100)
        
        steps = random.randint(15, 30)
        for i in range(steps):
            t = i / steps
            # Ease-out cubic formula
            ease_t = 1 - math.pow(1 - t, 3)
            current_x = start_x + (target_x - start_x) * ease_t
            current_y = start_y + (target_y - start_y) * ease_t
            
            # Add some jitter
            jitter_x = random.uniform(-2, 2)
            jitter_y = random.uniform(-2, 2)
            
            self.page.mouse.move(current_x + jitter_x, current_y + jitter_y)
            time.sleep(random.uniform(0.01, 0.03))
        
        # Final snap to target
        self.page.mouse.move(target_x, target_y)
        time.sleep(random.uniform(0.1, 0.3))

    def smooth_click(self, selector):
        self.unlock_user_input() # Lift overlay so we don't click it
        
        # Fix common LLM jQuery hallucination
        selector = selector.replace(":contains(", ":has-text(")
        
        try:
            locators = []
            for frame in self.page.frames:
                try: locators.extend(frame.locator(selector).all())
                except: pass
                
            for loc in locators:
                if loc.is_visible():
                    classes = (loc.get_attribute("class") or "").lower()
                    if loc.is_disabled() or loc.get_attribute("aria-disabled") == "true" or "disabled" in classes:
                        self.logger(f"Locator '{selector}' is disabled.")
                        self.lock_user_input()
                        return False, f"Element '{selector}' is disabled and cannot be clicked."
                        
                    try:
                        loc.scroll_into_view_if_needed()
                    except:
                        pass
                    time.sleep(0.1)
                        
                    box = loc.bounding_box()
                    if box:
                        target_x = box['x'] + box['width'] / 2
                        target_y = box['y'] + box['height'] / 2
                        self._smooth_mouse_move(target_x, target_y)
                        self.page.mouse.click(target_x, target_y, delay=random.randint(50, 150))
                        time.sleep(random.uniform(0.5, 1.5))
                        self.lock_user_input()
                        return True, "Success"
                    else:
                        try:
                            loc.click(force=True, delay=random.randint(50, 150))
                            time.sleep(random.uniform(0.5, 1.5))
                            self.lock_user_input()
                            return True, "Success (Native Click Fallback)"
                        except Exception as e:
                            self.logger(f"Native click fallback failed for '{selector}': {e}")
                            
            self.lock_user_input()
            return False, f"Failed to find visible bounding box or click element '{selector}'."
        except Exception as e:
            self.logger(f"Locator click failed: {e}")
            self.lock_user_input()
            return False, str(e)

    def smooth_click_xy(self, x, y):
        """Clicks an exact (x, y) coordinate smoothly."""
        self.unlock_user_input()
        self._smooth_mouse_move(x, y)
        self.page.mouse.click(x, y, delay=random.randint(50, 150))
        time.sleep(random.uniform(0.5, 1.5))
        self.lock_user_input()
        return True, "Success"

    def smooth_click_text(self, text):
        """Clicks an element by its visible text content."""
        self.unlock_user_input() # Lift overlay
        try:
            # Try exact match first, fallback to partial match
            locators = []
            for frame in self.page.frames:
                try: locators.extend(frame.get_by_text(text, exact=True).all())
                except: pass
                
            if not locators:
                for frame in self.page.frames:
                    try: locators.extend(frame.get_by_text(text, exact=False).all())
                    except: pass
                
            # Filter visible locators
            visible_locators = [loc for loc in locators if loc.is_visible()]
            
            # Prioritize interactive tags/roles to avoid clicking plain text sentences
            interactive_locs = []
            other_locs = []
            for loc in visible_locators:
                try:
                    tag = loc.evaluate("el => el.tagName").lower()
                    role = (loc.get_attribute("role") or "").lower()
                    if tag in ['button', 'a', 'input'] or role in ['button', 'link']:
                        interactive_locs.append(loc)
                    else:
                        other_locs.append(loc)
                except:
                    other_locs.append(loc)
                    
            for loc in (interactive_locs + other_locs):
                classes = (loc.get_attribute("class") or "").lower()
                if loc.is_disabled() or loc.get_attribute("aria-disabled") == "true" or "disabled" in classes:
                    self.logger(f"Locator text '{text}' is disabled.")
                    self.lock_user_input()
                    return False, f"Element with text '{text}' is disabled and cannot be clicked."

                try:
                    loc.scroll_into_view_if_needed()
                except:
                    pass
                time.sleep(0.1)

                box = loc.bounding_box()
                if box:
                    target_x = box['x'] + box['width'] / 2
                    target_y = box['y'] + box['height'] / 2
                    self._smooth_mouse_move(target_x, target_y)
                    self.page.mouse.click(target_x, target_y, delay=random.randint(50, 150))
                    time.sleep(random.uniform(0.5, 1.5))
                    self.lock_user_input()
                    return True, "Success"
                else:
                    try:
                        loc.click(force=True, delay=random.randint(50, 150))
                        time.sleep(random.uniform(0.5, 1.5))
                        self.lock_user_input()
                        return True, "Success (Native Click Fallback)"
                    except Exception as e:
                        self.logger(f"Native click fallback failed for '{text}': {e}")
            
            # If we didn't return, we failed to find a visible element with that text
            self.logger(f"Locator text '{text}' found no visible bounding box or could not be clicked.")
            self.lock_user_input()
            return False, f"Failed to click visible text '{text}'."
        except Exception as e:
            self.logger(f"Locator text '{text}' failed: {e}")
            self.lock_user_input()
            return False, f"Error finding text '{text}': {e}"

    def smooth_type(self, selector, text):
        self.unlock_user_input() # Lift overlay
        selector = selector.replace(":contains(", ":has-text(")
        
        loc_to_use = None
        for frame in self.page.frames:
            try:
                for loc in frame.locator(selector).all():
                    if loc.is_visible():
                        loc_to_use = loc
                        break
            except: pass
            if loc_to_use: break
            
        if loc_to_use:
            try: loc_to_use.scroll_into_view_if_needed()
            except: pass
            time.sleep(0.1)
            
            box = loc_to_use.bounding_box()
            if box:
                self._smooth_mouse_move(box['x'] + box['width']/2, box['y'] + box['height']/2)
                self.page.mouse.click(box['x'] + box['width']/2, box['y'] + box['height']/2)
                time.sleep(0.1)
                
            try:
                loc_to_use.focus()
                loc_to_use.type(text, delay=random.randint(30, 120))
            except Exception as e:
                self.logger(f"Native type failed: {e}")
                self.lock_user_input()
                return False
                
            time.sleep(random.uniform(0.5, 1.0))
            self.lock_user_input()
            return True
            
        self.lock_user_input()
        return False

    def smooth_paste(self, selector, text):
        """Pastes raw text directly to bypass auto-formatting in editors like Monaco."""
        self.unlock_user_input() # Lift overlay
        selector = selector.replace(":contains(", ":has-text(")
        
        loc_to_use = None
        for frame in self.page.frames:
            try:
                for loc in frame.locator(selector).all():
                    if loc.is_visible():
                        loc_to_use = loc
                        break
            except: pass
            if loc_to_use: break
            
        if loc_to_use:
            try: loc_to_use.scroll_into_view_if_needed()
            except: pass
            time.sleep(0.1)
            
            box = loc_to_use.bounding_box()
            if box:
                self._smooth_mouse_move(box['x'] + box['width']/2, box['y'] + box['height']/2)
                self.page.mouse.click(box['x'] + box['width']/2, box['y'] + box['height']/2)
                time.sleep(0.1)
                
            try:
                loc_to_use.focus()
                loc_to_use.fill(text)
            except Exception as e:
                self.logger(f"Native fill failed: {e}")
                self.lock_user_input()
                return False
                
            time.sleep(random.uniform(0.5, 1.0))
            self.lock_user_input()
            return True
            
        self.lock_user_input()
        return False

    def scroll(self, direction, amount):
        """Scrolls the page up or down by the specified pixel amount."""
        try:
            if direction == "down":
                self.page.mouse.wheel(0, amount)
            elif direction == "up":
                self.page.mouse.wheel(0, -amount)
            time.sleep(1)
            return True
        except Exception as e:
            self.logger(f"Failed to scroll: {e}")
            return False

    def run_js(self, script):
        """Evaluates Javascript in the page and all iframes, and returns the result."""
        import json
        results = []
        last_error = None
        
        for frame in self.page.frames:
            try:
                res = frame.evaluate(script)
                if res is not None:
                    if isinstance(res, (dict, list)):
                        results.append(json.dumps(res))
                    else:
                        results.append(str(res))
            except Exception as e:
                last_error = e
                
        if results:
            # Deduplicate results if all frames return the same thing
            unique_results = list(dict.fromkeys(results))
            return " | ".join(unique_results)
            
        if last_error:
            return f"Executed with no return, but caught error (might be cross-origin or syntax): {last_error}"
            
        return "None"

    def extract_html(self, selector):
        """Returns the innerHTML of the first element matching the selector."""
        try:
            locator = self.page.locator(selector).first
            locator.wait_for(state="attached", timeout=2000)
            return locator.inner_html()
        except Exception as e:
            return f"Failed to extract HTML: {e}"

    def get_url(self):
        return self.page.url

    def wait_for_condition(self, selector, state="visible", timeout=10000):
        """Waits for an element to reach a specific state."""
        try:
            locator = self.page.locator(selector).first
            locator.wait_for(state=state, timeout=timeout)
            return True, "Success"
        except Exception as e:
            error_msg = str(e).split('\n')[0]
            self.logger(f"wait_for_condition failed: {error_msg}")
            return False, error_msg

    def observe_changes(self, timeout=15000):
        """Observe DOM text changes until it stabilizes or timeout is reached."""
        import time
        import difflib
        
        initial_text = self.page.evaluate("document.body.innerText") or ""
        current_text = initial_text
        
        start_time = time.time()
        stable_time = time.time()
        
        # Poll until text is stable for 1.5 seconds OR we hit max timeout
        while time.time() - start_time < (timeout / 1000.0):
            time.sleep(0.5)
            new_text = self.page.evaluate("document.body.innerText") or ""
            
            if new_text != current_text:
                current_text = new_text
                stable_time = time.time() # Reset stability timer
            elif time.time() - stable_time > 1.5:
                # DOM has been stable for 1.5 seconds, break early
                break
                
        diff = list(difflib.ndiff(initial_text.splitlines(), current_text.splitlines()))
        added = [l[2:].strip() for l in diff if l.startswith('+ ') and l[2:].strip()]
        removed = [l[2:].strip() for l in diff if l.startswith('- ') and l[2:].strip()]
        
        return {"added": list(set(added)), "removed": list(set(removed))}

    def get_tabs_info(self):
        try:
            info = []
            for i, p in enumerate(self.context.pages):
                if p.is_closed():
                    continue
                status = " (active)" if p == self.page else ""
                title = p.title() or "Untitled"
                info.append(f"Tab {i}: {title} - {p.url}{status}")
            return "\n".join(info)
        except Exception as e:
            return f"Error getting tabs info: {e}"

    def switch_tab(self, index):
        try:
            pages = [p for p in self.context.pages if not p.is_closed()]
            if 0 <= index < len(pages):
                self.page = pages[index]
                self.page.bring_to_front()
                return True
            return False
        except Exception as e:
            self.logger(f"Error switching tab: {e}")
            return False

    def close_tab(self, index=None):
        try:
            pages = [p for p in self.context.pages if not p.is_closed()]
            if index is None:
                if self.page in pages:
                    index = pages.index(self.page)
                else:
                    return False
                    
            if 0 <= index < len(pages):
                target_page = pages[index]
                target_page.close()
                pages = [p for p in self.context.pages if not p.is_closed()]
                if target_page == self.page and pages:
                    self.page = pages[-1]
                    self.page.bring_to_front()
                return True
            return False
        except Exception as e:
            self.logger(f"Error closing tab: {e}")
            return False

    def close(self):
        self.context.close()
        self.playwright.stop()
