# Taste

## Coding style
- Wants generated/edited code to carry explicit comments for each step or phase (e.g. every stage of a procedure gets its own comment explaining what it does), not just a top-level summary. Confidence: 0.7

## Communication / workflow
- For questions answerable by reading code or existing context (what a parameter does, whether a script can do X), wants a direct answer from inspection — explicitly states "不需要执行任何命令" and has repeated this after the assistant ran shell commands to look it up. Confidence: 0.8
- Wants the assistant to halt and report back whenever user-supplied data, credentials, or decisions are missing, rather than guessing, substituting defaults, or proceeding on assumptions ("需要任何用户数据请随时停止并告知"). Confidence: 0.75
