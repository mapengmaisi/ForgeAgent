from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimeState:
    """Runtime context shared by all tools."""

    workspace: Path

    def __post_init__(self) -> None:
        workspace = Path(self.workspace).expanduser().resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        object.__setattr__(self, "workspace", workspace)
