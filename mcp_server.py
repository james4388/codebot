import asyncio
from mcp.server.fastmcp import FastMCP
from browser import BrowserManager

# Create the MCP server
mcp = FastMCP("CodebotBrowser")

# We instantiate a single browser manager to be shared across tool calls
browser = None

def get_browser():
    global browser
    if browser is None:
        browser = BrowserManager()
    return browser

@mcp.tool()
def browser_goto(url: str) -> str:
    """Navigate the browser to a specific URL."""
    b = get_browser()
    b.go_to(url)
    return f"Navigated to {url}"

@mcp.tool()
def browser_click(selector: str) -> str:
    """Click an element using a CSS selector."""
    b = get_browser()
    success = b.smooth_click(selector)
    if success:
        return f"Successfully clicked element matching: {selector}"
    return f"Failed to find or click element matching: {selector}"

@mcp.tool()
def browser_click_text(text: str) -> str:
    """Click an element that contains the specified visible text."""
    b = get_browser()
    success = b.smooth_click_text(text)
    if success:
        return f"Successfully clicked element containing text: '{text}'"
    return f"Failed to find or click element containing text: '{text}'"

@mcp.tool()
def browser_type(selector: str, text: str) -> str:
    """Type text into an element found by CSS selector."""
    b = get_browser()
    success = b.smooth_type(selector, text)
    if success:
        return f"Successfully typed into {selector}"
    return f"Failed to find element to type into: {selector}"

@mcp.tool()
def browser_scroll(direction: str, amount: int) -> str:
    """Scroll the page 'up' or 'down' by a pixel amount (e.g. 500)."""
    b = get_browser()
    success = b.scroll(direction, amount)
    if success:
        return f"Scrolled {direction} by {amount}px."
    return "Failed to scroll."

@mcp.tool()
def browser_run_js(script: str) -> str:
    """Run arbitrary Javascript in the page and get the stringified result."""
    b = get_browser()
    return b.run_js(script)

@mcp.tool()
def browser_extract_html(selector: str) -> str:
    """Get the inner HTML of the first element matching the CSS selector."""
    b = get_browser()
    return b.extract_html(selector)

@mcp.tool()
def browser_wait_for_condition(selector: str, state: str = "visible", timeout: int = 10000) -> str:
    """Wait for an element to reach a specific state ('attached', 'detached', 'visible', 'hidden')."""
    b = get_browser()
    success, msg = b.wait_for_condition(selector, state, timeout)
    if success:
         return f"Element {selector} reached state {state}."
    return f"Failed to wait for {selector} to reach {state}. Reason: {msg}"

@mcp.tool()
def browser_observe_changes(timeout: int = 15000) -> str:
    """Observe DOM text changes over a period of time, returning text that was added and removed."""
    b = get_browser()
    diff = b.observe_changes(timeout)
    import json
    return f"DOM Text Changes: {json.dumps(diff)}"

if __name__ == "__main__":
    print("Starting Codebot MCP Server on stdio...")
    mcp.run()
