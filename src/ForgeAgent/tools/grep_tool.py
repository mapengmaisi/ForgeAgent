import re
from pathlib import Path

from langchain_core.tools import StructuredTool

from ForgeAgent.core.paths import resolve_workspace_path
from ForgeAgent.core.state import RuntimeState


def _grep(state: RuntimeState, pattern: str, path: str = ".", glob: str = "*", head_limit: int = 100, ignore_case: bool = False) -> dict:
    if head_limit < 0:
        raise ValueError("head_limit must be non-negative")
    if head_limit == 0:
        return {"matches": []}
    root = resolve_workspace_path(state.workspace, path)
    if not root.exists():
        raise FileNotFoundError(path)
    flags = re.IGNORECASE if ignore_case else 0
    regex = re.compile(pattern, flags)
    files = [root] if root.is_file() else sorted(root.rglob(glob))
    matches = []
    for file in files:
        if not file.is_file():
            continue
        try:
            for line_no, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
                if regex.search(line):
                    matches.append({"file": str(file.relative_to(state.workspace)), "line": line_no, "text": line})
                    if len(matches) >= head_limit:
                        return {"matches": matches}
        except UnicodeDecodeError:
            continue
    return {"matches": matches}


class GrepTool:
    name = "GrepTool"

    @staticmethod
    def build(state: RuntimeState) -> StructuredTool:
        def run(pattern: str, path: str = ".", glob: str = "*", head_limit: int = 100, ignore_case: bool = False) -> dict:
            return _grep(state, pattern, path, glob, head_limit, ignore_case)

        return StructuredTool.from_function(
            run,
            name="GrepTool", description="Search workspace files with a regular expression.",
        )
