from langchain_core.tools import StructuredTool

from ForgeAgent.core.state import RuntimeState
from .bash_tool import BashTool
from .file_tools import FileEditTool, FileReadTool, FileWriteTool
from .grep_tool import GrepTool


def build_tools(state: RuntimeState) -> list[StructuredTool]:
    return [FileReadTool.build(state), FileWriteTool.build(state), FileEditTool.build(state), GrepTool.build(state), BashTool.build(state)]
