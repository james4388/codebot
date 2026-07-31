import base64
import random
import math
import asyncio
from playwright.async_api import async_playwright

class BrowserManager:
    def __init__(self, user_data_dir="./.browser_profile", logger=print):
        self.logger = logger
        self.user_data_dir = user_data_dir
        self.playwright = None
        self.context = None
        self.page = None
        self.new_tab_opened = False

    async def start(self):
        import os
        os.makedirs(self.user_data_dir, exist_ok=True)
        self._playwright_mgr = async_playwright()
        self.playwright = await self._playwright_mgr.start()
        
        self.context = await self.playwright.chromium.launch_persistent_context(
            user_data_dir=self.user_data_dir,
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
        
        if len(self.context.pages) > 0:
            self.page = self.context.pages[0]
        else:
            self.page = await self.context.new_page()
            
        self.context.on("page", self._handle_new_page)
        return self

    def _handle_new_page(self, page):
        self.new_tab_opened = True
        self.logger(f"\n[Browser] New tab/popup opened: {page.url}.")

    async def ensure_valid_page(self):
        try:
            if self.page.is_closed():
                pages = self.context.pages
                if pages:
                    self.page = pages[-1]
                    title = await self.page.title()
                    self.logger(f"\n[Browser] Active page was closed. Automatically switched to tab: {title}")
                    return True
                else:
                    self.logger(f"\n[Browser] All pages closed. Creating a new one.")
                    self.page = await self.context.new_page()
                    return True
        except:
            pass
        return False

    async def _extract_elements(self, mode="interactables", keywords=None):
        js_code = """
        ({mode, keywords}) => {
            const results = [];
            const elements = document.querySelectorAll('*');
            
            for (let el of elements) {
                const style = window.getComputedStyle(el);
                if (style.display === 'none' || style.visibility === 'hidden' || el.offsetWidth === 0 || el.offsetHeight === 0 || style.opacity === '0') {
                    continue;
                }
                
                const tagName = el.tagName.toLowerCase();
                
                if (mode === 'interactables') {
                    const isInteractiveTag = ['button', 'a', 'input', 'select', 'textarea'].includes(tagName);
                    const hasInteractiveRole = el.hasAttribute('role') && ['button', 'link', 'tab', 'menuitem', 'radio', 'checkbox', 'switch'].includes(el.getAttribute('role'));
                    const hasOnClick = el.hasAttribute('onclick');
                    const isBtnClass = typeof el.className === 'string' && el.className.includes('btn');
                    const hasPointerCursor = style.cursor === 'pointer';
                    
                    if (!isInteractiveTag && !hasInteractiveRole && !hasOnClick && !isBtnClass && !hasPointerCursor) {
                        continue;
                    }
                } else if (mode === 'search') {
                    if (['script', 'style', 'meta', 'link', 'noscript', 'head', 'html', 'body'].includes(tagName)) continue;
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
                if (id) {
                    selector += id;
                } else if (el.className && typeof el.className === 'string') {
                    const classes = el.className.split(' ').map(c => c.trim()).filter(c => c && !c.includes(':')).slice(0, 2);
                    if (classes.length > 0) {
                        selector += '.' + classes.join('.');
                    }
                }
                
                if (mode === 'search') {
                    let matched = false;
                    for (let kw of keywords) {
                        const k = kw.toLowerCase();
                        if (text.toLowerCase().includes(k) || 
                            ariaLabel.toLowerCase().includes(k) || 
                            title.toLowerCase().includes(k) || 
                            href.toLowerCase().includes(k) ||
                            src.toLowerCase().includes(k) ||
                            placeholder.toLowerCase().includes(k) ||
                            nameAttr.toLowerCase().includes(k) ||
                            selector.toLowerCase().includes(k)) {
                            matched = true;
                            break;
                        }
                    }
                    if (!matched) continue;
                }
                
                const rect = el.getBoundingClientRect();
                const x = Math.round(rect.left + rect.width / 2);
                const y = Math.round(rect.top + rect.height / 2);
                
                const finalSelector = `[data-agent-id="${el.getAttribute('data-agent-id')}"]`;
                
                results.push({
                    selector: finalSelector,
                    text: text.substring(0, 50),
                    aria_label: ariaLabel,
                    title: title,
                    role: el.getAttribute('role') || '',
                    disabled: el.disabled === true || el.getAttribute('aria-disabled') === 'true' || el.classList.contains('disabled'),
                    x: x,
                    y: y,
                    area: rect.width * rect.height
                });
            }
            return results;
        }
        """
        all_elements = []
        for frame in self.page.frames:
            try:
                frame_els = await frame.evaluate(js_code, {"mode": mode, "keywords": keywords or []})
                if frame_els:
                    try:
                        iframe_el = await frame.frame_element()
                        if iframe_el:
                            box = await iframe_el.bounding_box()
                            if box:
                                for el in frame_els:
                                    el['x'] += box['x']
                                    el['y'] += box['y']
                    except:
                        pass
                    all_elements.extend(frame_els)
            except:
                pass
        
        unique_results = []
        seen = set()
        for r in all_elements:
            sig = f"{r['selector']}_{r['x']}_{r['y']}"
            if sig not in seen:
                seen.add(sig)
                unique_results.append(r)
                
        if mode == 'search':
            unique_results.sort(key=lambda x: x.get('area', 0))
            unique_results = unique_results[:50]
        else:
            unique_results.sort(key=lambda x: (x['y'], x['x']))
            
        for r in unique_results:
            r.pop('area', None)
            
        return unique_results

    async def search_elements(self, keywords: list) -> list:
        """Search ALL visible elements by keywords"""
        return await self._extract_elements(mode="search", keywords=keywords)

    async def go_to(self, url):
        try:
            await self.page.goto(url, wait_until="domcontentloaded", timeout=15000)
            await asyncio.sleep(2.0)
            return True, ""
        except Exception as e:
            self.logger(f"Error navigating to {url}: {e}")
            return False, str(e)

    async def wait(self, seconds):
        try:
            await self.page.wait_for_timeout(seconds * 1000)
        except:
            await asyncio.sleep(seconds)

    async def get_screenshot_base64(self):
        await self.ensure_valid_page()
        try:
            await self.unlock_user_input()
            screenshot_bytes = await self.page.screenshot(type="jpeg", quality=70)
            await self.lock_user_input()
            return base64.b64encode(screenshot_bytes).decode("utf-8")
        except Exception as e:
            self.logger(f"Error taking screenshot: {e}")
            return None

    async def get_dom_state_hash(self):
        js = "() => document.body ? document.querySelectorAll('*').length + '_' + document.body.innerText.length : '0_0'"
        try:
            return await self.page.evaluate(js)
        except:
            return None

    async def lock_user_input(self, message=None):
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
                badge.style.pointerEvents = 'none';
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
            await self.page.evaluate(js_code)
        except:
            pass

    async def unlock_user_input(self):
        js_code = """
        () => {
            const badge = document.getElementById('agent-status-badge');
            if (badge) {
                badge.style.display = 'none';
            }
        }
        """
        try:
            await self.page.evaluate(js_code)
        except:
            pass

    async def get_element_coordinates(self, selector):
        selector = selector.replace(":contains(", ":has-text(")
        
        for frame in self.page.frames:
            try:
                locators = await frame.locator(selector).all()
                for loc in locators:
                    if await loc.is_visible():
                        try:
                            await loc.scroll_into_view_if_needed()
                        except:
                            pass
                        await asyncio.sleep(0.1)
                        box = await loc.bounding_box()
                        if box:
                            return {
                                'x': box['x'] + box['width'] / 2,
                                'y': box['y'] + box['height'] / 2
                            }
            except Exception as e:
                pass
                
        self.logger(f"Locator bounding_box failed, falling back to JS.")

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
            return await self.page.evaluate(js_code)
        except Exception as e:
            self.logger(f"Error finding coordinates for {selector}: {e}")
            return None

    async def get_interactables(self):
        return await self._extract_elements(mode="interactables")

    async def _smooth_mouse_move(self, target_x, target_y):
        start_x = random.randint(0, 100)
        start_y = random.randint(0, 100)
        
        steps = random.randint(15, 30)
        for i in range(steps):
            t = i / steps
            ease_t = 1 - math.pow(1 - t, 3)
            current_x = start_x + (target_x - start_x) * ease_t
            current_y = start_y + (target_y - start_y) * ease_t
            
            jitter_x = random.uniform(-2, 2)
            jitter_y = random.uniform(-2, 2)
            
            await self.page.mouse.move(current_x + jitter_x, current_y + jitter_y)
            await asyncio.sleep(random.uniform(0.01, 0.03))
        
        await self.page.mouse.move(target_x, target_y)
        await asyncio.sleep(random.uniform(0.1, 0.3))

    async def smooth_click(self, selector):
        await self.unlock_user_input()
        selector = selector.replace(":contains(", ":has-text(")
        
        try:
            locators = []
            for frame in self.page.frames:
                try: locators.extend(await frame.locator(selector).all())
                except: pass
                
            for loc in locators:
                if await loc.is_visible():
                    classes = ((await loc.get_attribute("class")) or "").lower()
                    if (await loc.is_disabled()) or (await loc.get_attribute("aria-disabled")) == "true" or "disabled" in classes.split():
                        self.logger(f"Locator '{selector}' is disabled.")
                        await self.lock_user_input()
                        return False, f"Element '{selector}' is disabled and cannot be clicked."
                        
                    try:
                        await loc.scroll_into_view_if_needed()
                    except:
                        pass
                    await asyncio.sleep(0.1)
                        
                    box = await loc.bounding_box()
                    if box:
                        target_x = box['x'] + box['width'] / 2
                        target_y = box['y'] + box['height'] / 2
                        await self._smooth_mouse_move(target_x, target_y)
                        await self.page.mouse.click(target_x, target_y, delay=random.randint(50, 150))
                        await asyncio.sleep(random.uniform(0.5, 1.5))
                        await self.lock_user_input()
                        return True, "Success"
                    else:
                        try:
                            await loc.click(force=True, delay=random.randint(50, 150))
                            await asyncio.sleep(random.uniform(0.5, 1.5))
                            await self.lock_user_input()
                            return True, "Success (Native Click Fallback)"
                        except Exception as e:
                            self.logger(f"Native click fallback failed for '{selector}': {e}")
                            
            await self.lock_user_input()
            return False, f"Failed to find visible bounding box or click element '{selector}'."
        except Exception as e:
            self.logger(f"Locator click failed: {e}")
            await self.lock_user_input()
            return False, str(e)

    async def smooth_drag_and_drop(self, source_selector, target_selector):
        await self.unlock_user_input()
        try:
            source_coords = await self.get_element_coordinates(source_selector)
            target_coords = await self.get_element_coordinates(target_selector)
            
            if not source_coords or not target_coords:
                await self.lock_user_input()
                return False, f"Could not find coordinates for drag and drop."

            await self._smooth_mouse_move(source_coords['x'], source_coords['y'])
            await self.page.mouse.down()
            await asyncio.sleep(random.uniform(0.1, 0.3))
            
            await self._smooth_mouse_move(target_coords['x'], target_coords['y'])
            await asyncio.sleep(random.uniform(0.1, 0.3))
            await self.page.mouse.up()
            
            await asyncio.sleep(random.uniform(0.5, 1.5))
            await self.lock_user_input()
            return True, "Success"
        except Exception as e:
            self.logger(f"Drag and drop failed: {e}")
            await self.lock_user_input()
            return False, str(e)

    async def smooth_click_xy(self, x, y):
        await self.unlock_user_input()
        await self._smooth_mouse_move(x, y)
        await self.page.mouse.click(x, y, delay=random.randint(50, 150))
        await asyncio.sleep(random.uniform(0.5, 1.5))
        await self.lock_user_input()
        return True, "Success"

    async def smooth_click_text(self, text):
        await self.unlock_user_input()
        try:
            locators = []
            for frame in self.page.frames:
                try: locators.extend(await frame.get_by_text(text, exact=True).all())
                except: pass
                
            if not locators:
                for frame in self.page.frames:
                    try: locators.extend(await frame.get_by_text(text, exact=False).all())
                    except: pass
                
            visible_locators = []
            for loc in locators:
                if await loc.is_visible():
                    visible_locators.append(loc)
            
            interactive_locs = []
            other_locs = []
            for loc in visible_locators:
                try:
                    tag = (await loc.evaluate("el => el.tagName")).lower()
                    role = ((await loc.get_attribute("role")) or "").lower()
                    if tag in ['button', 'a', 'input'] or role in ['button', 'link']:
                        interactive_locs.append(loc)
                    else:
                        other_locs.append(loc)
                except:
                    other_locs.append(loc)
                    
            for loc in (interactive_locs + other_locs):
                classes = ((await loc.get_attribute("class")) or "").lower()
                if (await loc.is_disabled()) or (await loc.get_attribute("aria-disabled")) == "true" or "disabled" in classes.split():
                    self.logger(f"Locator text '{text}' is disabled.")
                    await self.lock_user_input()
                    return False, f"Element with text '{text}' is disabled and cannot be clicked."

                try:
                    await loc.scroll_into_view_if_needed()
                except:
                    pass
                await asyncio.sleep(0.1)

                box = await loc.bounding_box()
                if box:
                    target_x = box['x'] + box['width'] / 2
                    target_y = box['y'] + box['height'] / 2
                    await self._smooth_mouse_move(target_x, target_y)
                    await self.page.mouse.click(target_x, target_y, delay=random.randint(50, 150))
                    await asyncio.sleep(random.uniform(0.5, 1.5))
                    await self.lock_user_input()
                    match_count = len(visible_locators)
                    msg = "Success" if match_count <= 1 else f"Success (Warning: found {match_count} visible elements matching '{text}'. Clicked the first one. If nothing happened, consider using a more specific CSS selector or coordinates.)"
                    return True, msg
                else:
                    try:
                        await loc.click(force=True, delay=random.randint(50, 150))
                        await asyncio.sleep(random.uniform(0.5, 1.5))
                        await self.lock_user_input()
                        match_count = len(visible_locators)
                        msg = "Success (Native Click Fallback)" if match_count <= 1 else f"Success (Native Click Fallback. Warning: found {match_count} visible elements matching '{text}'. Clicked the first one.)"
                        return True, msg
                    except Exception as e:
                        self.logger(f"Native click fallback failed for '{text}': {e}")
            
            self.logger(f"Locator text '{text}' found no visible bounding box or could not be clicked.")
            await self.lock_user_input()
            return False, f"Failed to click visible text '{text}'."
        except Exception as e:
            self.logger(f"Locator text '{text}' failed: {e}")
            await self.lock_user_input()
            return False, f"Error finding text '{text}': {e}"

    async def smooth_type(self, selector, text):
        await self.unlock_user_input()
        selector = selector.replace(":contains(", ":has-text(")
        
        loc_to_use = None
        for frame in self.page.frames:
            try:
                for loc in await frame.locator(selector).all():
                    if await loc.is_visible():
                        loc_to_use = loc
                        break
            except: pass
            if loc_to_use: break
            
        if loc_to_use:
            try: await loc_to_use.scroll_into_view_if_needed()
            except: pass
            await asyncio.sleep(0.1)
            
            box = await loc_to_use.bounding_box()
            if box:
                await self._smooth_mouse_move(box['x'] + box['width']/2, box['y'] + box['height']/2)
                await self.page.mouse.click(box['x'] + box['width']/2, box['y'] + box['height']/2)
                await asyncio.sleep(0.1)
                
            try:
                await loc_to_use.focus()
                await loc_to_use.type(text, delay=random.randint(30, 120))
            except Exception as e:
                self.logger(f"Native type failed: {e}")
                await self.lock_user_input()
                return False
                
            await asyncio.sleep(random.uniform(0.5, 1.0))
            await self.lock_user_input()
            return True
            
        await self.lock_user_input()
        return False

    async def smooth_paste(self, selector, text):
        await self.unlock_user_input()
        selector = selector.replace(":contains(", ":has-text(")
        
        loc_to_use = None
        for frame in self.page.frames:
            try:
                for loc in await frame.locator(selector).all():
                    if await loc.is_visible():
                        loc_to_use = loc
                        break
            except: pass
            if loc_to_use: break
            
        if loc_to_use:
            try: await loc_to_use.scroll_into_view_if_needed()
            except: pass
            await asyncio.sleep(0.1)
            
            box = await loc_to_use.bounding_box()
            if box:
                await self._smooth_mouse_move(box['x'] + box['width']/2, box['y'] + box['height']/2)
                await self.page.mouse.click(box['x'] + box['width']/2, box['y'] + box['height']/2)
                await asyncio.sleep(0.1)
                
            try:
                # Click to ensure focus
                await self.page.mouse.click(box['x'] + box['width']/2, box['y'] + box['height']/2)
                await asyncio.sleep(0.1)
                
                # Clear existing text (Ctrl/Cmd + A, Backspace)
                import sys
                modifier = "Meta" if sys.platform == "darwin" else "Control"
                await self.page.keyboard.press(f"{modifier}+A")
                await asyncio.sleep(0.1)
                await self.page.keyboard.press("Backspace")
                await asyncio.sleep(0.1)
                
                # Dispatch a true synthetic paste event to bypass cascading auto-indent in Monaco
                await self.page.evaluate('''text => {
                    const dataTransfer = new DataTransfer();
                    dataTransfer.setData('text/plain', text);
                    const event = new ClipboardEvent('paste', {
                        clipboardData: dataTransfer,
                        bubbles: true,
                        cancelable: true
                    });
                    document.activeElement.dispatchEvent(event);
                }''', text)
            except Exception as e:
                self.logger(f"Native paste failed: {e}")
                await self.lock_user_input()
                return False
            await asyncio.sleep(random.uniform(0.5, 1.0))
            await self.lock_user_input()
            return True
            
        await self.lock_user_input()
        return False

    async def scroll(self, direction, amount):
        try:
            if direction == "down":
                await self.page.mouse.wheel(0, amount)
            elif direction == "up":
                await self.page.mouse.wheel(0, -amount)
            await asyncio.sleep(1)
            return True
        except Exception as e:
            self.logger(f"Failed to scroll: {e}")
            return False

    async def run_js(self, script):
        import json
        results = []
        last_error = None
        
        for frame in self.page.frames:
            try:
                res = await frame.evaluate(script)
                if res is not None:
                    if isinstance(res, (dict, list)):
                        results.append(json.dumps(res))
                    else:
                        results.append(str(res))
            except Exception as e:
                last_error = e
                
        if results:
            unique_results = list(dict.fromkeys(results))
            return " | ".join(unique_results)
            
        if last_error:
            return f"Executed with no return, but caught error: {last_error}"
            
        return "None"

    async def extract_html(self, selector):
        try:
            locator = self.page.locator(selector).first
            await locator.wait_for(state="attached", timeout=2000)
            return await locator.inner_html()
        except Exception as e:
            return f"Failed to extract HTML: {e}"

    def get_url(self):
        return self.page.url

    async def wait_for_condition(self, selector, state="visible", timeout=10000):
        try:
            locator = self.page.locator(selector).first
            await locator.wait_for(state=state, timeout=timeout)
            return True, "Success"
        except Exception as e:
            error_msg = str(e).split('\\n')[0]
            self.logger(f"wait_for_condition failed: {error_msg}")
            return False, error_msg

    async def observe_changes(self, timeout=15000):
        import time
        import difflib
        
        initial_text = (await self.page.evaluate("document.body.innerText")) or ""
        current_text = initial_text
        
        start_time = time.time()
        stable_time = time.time()
        
        while time.time() - start_time < (timeout / 1000.0):
            await asyncio.sleep(0.5)
            new_text = (await self.page.evaluate("document.body.innerText")) or ""
            
            if new_text != current_text:
                current_text = new_text
                stable_time = time.time()
            elif time.time() - stable_time > 1.5:
                break
                
        diff = list(difflib.ndiff(initial_text.splitlines(), current_text.splitlines()))
        added = [l[2:].strip() for l in diff if l.startswith('+ ') and l[2:].strip()]
        removed = [l[2:].strip() for l in diff if l.startswith('- ') and l[2:].strip()]
        
        return {"added": list(set(added)), "removed": list(set(removed))}

    async def get_tabs_info(self):
        try:
            info = []
            for i, p in enumerate(self.context.pages):
                if p.is_closed():
                    continue
                status = " (active)" if p == self.page else ""
                title = (await p.title()) or "Untitled"
                info.append(f"Tab {i}: {title} - {p.url}{status}")
            return "\\n".join(info)
        except Exception as e:
            return f"Error getting tabs info: {e}"

    async def switch_tab(self, index):
        try:
            pages = [p for p in self.context.pages if not p.is_closed()]
            if 0 <= index < len(pages):
                await self.unlock_user_input()
                self.page = pages[index]
                await self.page.bring_to_front()
                await self.lock_user_input()
                return True
            return False
        except Exception as e:
            self.logger(f"Error switching tab: {e}")
            return False

    async def close_tab(self, index=None):
        try:
            pages = [p for p in self.context.pages if not p.is_closed()]
            if index is None:
                if self.page in pages:
                    index = pages.index(self.page)
                else:
                    return False
                    
            if 0 <= index < len(pages):
                target_page = pages[index]
                if target_page == self.page:
                    await self.unlock_user_input()
                await target_page.close()
                pages = [p for p in self.context.pages if not p.is_closed()]
                if target_page == self.page and pages:
                    self.page = pages[-1]
                    await self.page.bring_to_front()
                    await self.lock_user_input()
                return True
            return False
        except Exception as e:
            self.logger(f"Error closing tab: {e}")
            return False

    async def close(self):
        if self.context:
            await self.context.close()
        if self.playwright:
            await self.playwright.stop()
