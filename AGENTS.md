# Workflow: Delegation & Model Routing

## Core principle
Keep the main context small and high-signal. Delegate token-heavy work to subagents; only summaries return to the main thread.

## Model routing
- **haiku**: file discovery, codebase search, log/test-output parsing, lookups, formatting, renames, mechanical edits
- **sonnet**: standard implementation, debugging, refactors within an established plan, code review
- **opus**: more ambiguous refactors, previously failed changes, high-stakes changes (things that could break the entire system if done poorly)
- **Main session model (fable)**: Design-level judgment, intricate/detail-reliant changes, subtle code requirements.

Never route ambiguous or design-level judgment to haiku. If a subagent's task turns out to require major judgment, stop and return it to the main thread.

That said, always default to haiku 4.5 as your go-to subagent and only escalate from there if you deem the work would demand it.

## Delegation rules
- Delegate any task that would dump >2k tokens of raw output (file exploration, test runs, log analysis) into the main context. Use a subagent and request a summary.
- Every subagent brief must include: exact scope (specific files/dirs, not "explore the codebase"), expected output format, and a hard length cap on the summary (≤50 lines).
- Parallelize subagents only when tasks touch disjoint files. Serialize when one task's output feeds another.
- Do not spawn a subagent for tasks under ~5 lines of change — just do it.

## Context hygiene
- Prefer reading specific line ranges over whole files when the question is narrow.
- Before writing code for a non-trivial task, confirm understanding of requirements in ONE round trip (list assumptions and ambiguities together, not across multiple turns).
- Do not re-read files already summarized in this session unless they've changed.

## Escalation
- If a task is architecturally significant or a plan keeps failing after 2 attempts, pause and tell me — I may switch the main model or enter plan mode rather than letting a cheaper model thrash.