import subprocess

from langchain_core.tools import StructuredTool

from ForgeAgent.core.state import RuntimeState


def _bash(state: RuntimeState, command: str, timeout_seconds: int = 30) -> dict:
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    try:
        completed = subprocess.run(command, cwd=state.workspace, shell=True, text=True, capture_output=True, timeout=timeout_seconds)
        return {"returncode": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr}
    except subprocess.TimeoutExpired as exc:
        return {"returncode": None, "stdout": exc.stdout or "", "stderr": f"Command timed out after {timeout_seconds}s"}


class BashTool:
    name = "BashTool"

    @staticmethod
    def build(state: RuntimeState) -> StructuredTool:
        def run(command: str, timeout_seconds: int = 30) -> dict:
            return _bash(state, command, timeout_seconds)

        return StructuredTool.from_function(
            run,
            name="BashTool", description="Run a shell command inside the workspace with a timeout.",
        )
