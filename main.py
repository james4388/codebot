import argparse
from rich.console import Console
from rich.panel import Panel

from browser import BrowserManager
from skills_manager import SkillsManager
from agent import CodebotAgent

console = Console()

def main():
    parser = argparse.ArgumentParser(description="Codebot CLI Agent")
    parser.add_argument("--prompt", type=str, help="The task you want the agent to accomplish")
    parser.add_argument("--url", type=str, default="http://localhost:11434/v1", help="Ollama API URL")
    args = parser.parse_args()

    console.print(Panel.fit("[bold green]Welcome to Codebot CLI Agent[/bold green]"))

    prompt = args.prompt
    if not prompt:
        prompt = console.input("[bold cyan]Enter your prompt:[/bold cyan] ")

    console.print(f"[bold yellow]Initializing skills and browser...[/bold yellow]")
    
    skills_manager = SkillsManager()
    browser_manager = BrowserManager()
    
    try:
        agent = CodebotAgent(
            browser_manager=browser_manager,
            skills_manager=skills_manager,
            base_url=args.url
        )
        
        agent.run(prompt)
    except KeyboardInterrupt:
        console.print("[bold red]\nProcess interrupted by user.[/bold red]")
    finally:
        console.print("[bold yellow]Cleaning up...[/bold yellow]")
        browser_manager.close()
        if 'agent' in locals() and hasattr(agent, 'log_file'):
            console.print(f"[bold cyan]Session log saved to: {agent.log_file}[/bold cyan]")
        console.print("[bold green]Done.[/bold green]")

if __name__ == "__main__":
    main()
