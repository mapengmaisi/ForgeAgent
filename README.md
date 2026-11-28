# ForgeAgent

A small Python CLI coding agent using Typer, LangChain `StructuredTool`, and an OpenAI chat model.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
Copy-Item .env.example .env
# Put your OpenAI API key in .env
```

## Run

```powershell
ForgeAgent "Create a small snake game" --workspace .\workspace --max-attempts 3
```

Actor execution is bounded and dependency-aware. Use `--max-parallel-agents 1` for deterministic serial execution, or increase it for independent actor tasks. Search workers additionally respect `--max-parallel-searches`.

The workspace is created automatically. File tools resolve and validate paths against it. Bash commands start with the workspace as their current directory.
