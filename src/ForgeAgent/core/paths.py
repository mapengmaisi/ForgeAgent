from pathlib import Path


def resolve_workspace_path(workspace: Path, file_path: str | Path) -> Path:
    """Resolve a user path and reject paths outside the workspace."""
    root = workspace.resolve()
    candidate = Path(file_path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve(strict=False)
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path is outside workspace: {file_path}") from exc
    return candidate
