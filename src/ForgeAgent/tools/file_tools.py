from langchain_core.tools import StructuredTool

from ForgeAgent.core.paths import resolve_workspace_path
from ForgeAgent.core.state import RuntimeState


def _read(state: RuntimeState, file_path: str, offset: int = 0, limit: int = 200) -> dict:
    path = resolve_workspace_path(state.workspace, file_path)
    if not path.is_file():
        raise FileNotFoundError(file_path)
    if offset < 0 or limit < 0:
        raise ValueError("offset and limit must be non-negative")
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    return {"file_path": str(path.relative_to(state.workspace)), "content": "".join(lines[offset:offset + limit])}


def _write(state: RuntimeState, file_path: str, content: str) -> dict:
    path = resolve_workspace_path(state.workspace, file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return {"file_path": str(path.relative_to(state.workspace)), "bytes": len(content.encode("utf-8"))}


def _edit(state: RuntimeState, file_path: str, old_text: str, new_text: str) -> dict:
    path = resolve_workspace_path(state.workspace, file_path)
    if not path.is_file():
        raise FileNotFoundError(file_path)
    text = path.read_text(encoding="utf-8")
    matches = text.count(old_text)
    if matches != 1:
        raise ValueError(f"Expected exactly one match, found {matches}")
    path.write_text(text.replace(old_text, new_text), encoding="utf-8")
    return {"file_path": str(path.relative_to(state.workspace)), "replaced": 1}


class FileReadTool:
    name = "FileReadTool"

    @staticmethod
    def build(state: RuntimeState) -> StructuredTool:
        def run(file_path: str, offset: int = 0, limit: int = 200) -> dict:
            return _read(state, file_path, offset, limit)

        return StructuredTool.from_function(
            run,
            name="FileReadTool", description="Read lines from a workspace file.",
        )


class FileWriteTool:
    name = "FileWriteTool"

    @staticmethod
    def build(state: RuntimeState) -> StructuredTool:
        def run(file_path: str, content: str) -> dict:
            return _write(state, file_path, content)

        return StructuredTool.from_function(
            run,
            name="FileWriteTool", description="Create or overwrite a workspace file.",
        )


class FileEditTool:
    name = "FileEditTool"

    @staticmethod
    def build(state: RuntimeState) -> StructuredTool:
        def run(file_path: str, old_text: str, new_text: str) -> dict:
            return _edit(state, file_path, old_text, new_text)

        return StructuredTool.from_function(
            run,
            name="FileEditTool", description="Replace one unique text fragment in a workspace file.",
        )
