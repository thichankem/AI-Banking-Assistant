# Contributing & Coding Standards

All contributions to **AI Banking Assistant (A-Bank)** must follow the repository standards below to keep the codebase minimal, readable, and safe to publish.

## Mandatory Coding Standards

1. **No `__init__.py` Files**
   - Do not create `__init__.py` in any package directory.
   - Always import symbols directly from their module file (e.g., `from agent_banking.tools.rag_tool import BankingRAGTool`).

2. **Explicit `if` / `else` Only (No Ternary Expressions)**
   - Do not use Python inline conditional expressions (`x if cond else y`) or JavaScript `?:` ternaries in new or modified code.
   - Write explicit, readable `if` / `else` blocks.

3. **Zero Regex**
   - Do not `import re` or call regular-expression helpers for parsing, validation, or routing.
   - Use standard string methods (`in`, `split`, `startswith`, `endswith`, `strip`, `lower`, `replace`, `find`) or character checks.

4. **English Documentation & Docstrings**
   - Write all code comments, docstrings, UI labels, error messages, and Markdown documentation in clear English.
   - Every module, class, function, method, async function, and nested helper must carry an accurate, concise docstring describing what it does.

5. **Minimalism & Simplicity**
   - Keep code short, direct, and easy to follow. Avoid speculative abstractions, redundant aliases, unused imports, and dead helper functions.
   - Do not commit test outputs, cache databases, logs, or temporary artifacts.

6. **Centralized Configuration & Secret Hygiene**
   - Read environment variables exclusively through `agent_banking/config/settings.py`.
   - Never hardcode API keys, tokens, provider URLs, or personal machine paths in source code or documentation.
   - Never commit `.env` or local prompt override directories (`agent_banking/config/prompts/`).
   - Keep `.env`, `GEMINI.md`, and `AGENTS.md` excluded in `.gitignore`.

7. **Diagrams as Code (Mermaid Only)**
   - Author all architecture, sequence, and workflow diagrams using fenced ` ```mermaid ` blocks. Do not add `.drawio` or XML diagram files.

## Extending the Assistant

- **Adding a tool**: Place the Python handler under `agent_banking/tools/extensions/` and add matching `tool.yaml` (JSON Schema Draft 2020-12 contract) and `runtime.yaml` (handler binding and policy) inside `agent_banking/tools/<tool_name>/`. See [agent_banking/agent/README.md](agent_banking/agent/README.md#adding-a-tool).
- **Adding a skill**: Add `agent_banking/skills/<skill-name>/SKILL.md` with YAML frontmatter whose `name` matches the directory name. See [agent_banking/agent/README.md](agent_banking/agent/README.md#adding-a-skill).
- **Overriding prompts**: Copy only the keys you want to customize into `agent_banking/config/prompts/<same-name>.yaml` (git-ignored) instead of editing tracked defaults unnecessarily.

## Verification Checklist Before Opening a PR

Run these checks from the repository root before submitting changes:

1. **Python AST & rules audit**: Confirm zero syntax errors, zero `__init__.py` files, zero `ast.IfExp` ternaries, zero `re` imports, zero missing docstrings, and zero unused imports.
2. **Frontend syntax check**: Run `node --check frontend/*.js` for modified JavaScript files; if editing `frontend/visualizations/`, rebuild with `npm --prefix frontend/visualizations run build`.
3. **YAML & JSON validity**: Ensure no tabs in YAML files and validate modified JSON/YAML configs load cleanly.
4. **Secret scan**: Confirm no API keys, bearer tokens, provider endpoints, or local user paths appear in tracked diffs.
5. **Documentation sync**: Update `README.md`, `ARCHITECTURE.md`, or module READMEs when changing routes, CLI entrypoints, tools, skills, or configuration keys.
