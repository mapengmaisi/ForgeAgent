from pathlib import Path

import typer
from rich.console import Console
from rich.pretty import Pretty

from ForgeAgent.tools.registry import build_tools
from ForgeAgent.core.state import RuntimeState
from ForgeAgent.core.agent import stream_agent_events

console = Console()


def list_tools(workspace: Path = typer.Option(Path("./workspace"), "--workspace", "-w")) -> None:
    """List available tools and their argument schemas."""
    state = RuntimeState(workspace)
    for tool in build_tools(state):
        console.print(f"[bold cyan]{tool.name}[/bold cyan]", Pretty(tool.args_schema.model_json_schema()))

console = Console()


def run(task: str, workspace: Path = typer.Option(Path("./workspace"), "--workspace", "-w"), max_attempts: int = typer.Option(3, "--max-attempts", min=1), max_parallel_agents: int = typer.Option(3, "--max-parallel-agents", min=1), max_parallel_searches: int = typer.Option(3, "--max-parallel-searches", min=1)) -> None:
    """Run a task inside WORKSPACE."""
    workspace.mkdir(parents=True, exist_ok=True)
    for event in stream_agent_events(task, workspace=workspace, max_attempts=max_attempts, max_parallel_agents=max_parallel_agents, max_parallel_searches=max_parallel_searches):
        kind = event["type"]
        if kind == "planner":
            console.print("[bold cyan]📋 Planner[/bold cyan]", Pretty(event["content"]))
        elif kind == "actor_batch_started":
            console.print(f"[bold yellow]🔧 Actor batch {event.get('batch_id')}[/bold yellow] tasks={event.get('task_ids', [])}")
        elif kind == "handoff":
            console.print("[yellow]handoff[/yellow]", Pretty(event))
        elif kind == "actor_started":
            console.print(f"[yellow]actor started[/yellow] {event.get('task_id')} ({event.get('actor_kind')}) attempt={event.get('attempt')}")
        elif kind == "actor_completed":
            color = "green" if event.get("ok") else "red"
            console.print(f"[{color}]actor completed[/{color}] {event.get('task_id')} {event.get('duration_ms')}ms {event.get('error', '')}")
        elif kind == "actor_retry":
            console.print("[yellow]actor retry[/yellow]", Pretty(event))
        elif kind == "actor_conflict":
            console.print("[red]actor conflict[/red]", event.get("detail"))
        elif kind == "actor_aggregate" or kind == "actor":
            console.print("[bold yellow]🔧 Actor aggregate[/bold yellow]", event.get("summary", event.get("content", "")))
        elif kind == "verifier":
            label = "[bold green]✅ Verifier[/bold green]" if event["passed"] else "[bold red]❌ Verifier[/bold red]"
            console.print(label, Pretty(event["content"]))
        elif kind == "final_answer":
            console.print("[bold magenta]📝 Final[/bold magenta]")
            console.print(event["content"])


def main() -> None:
    typer.run(run)


if __name__ == "__main__":
    main()
