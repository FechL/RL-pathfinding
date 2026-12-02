# Optional fallback prompts

Root GOAL.txt is the canonical launch instruction. If Goals are unavailable, paste the same instruction without `/goal`. Resume using root PLAN.md and PROJECT_STATUS.md; do not reinitialize or repeat verified Stage A. The kit is a bootstrap snapshot.

# Reusable prompts (optional)

Normal workflow: use GOAL.txt only. These are backups, not sequential prompts that the user must submit.

## Initialization / fallback when Goals unavailable
Read every file under micromouse-codex-kit/ (or installed canonical docs at repository root). Apply MASTER_PROMPT.md, AGENTS.md, GOALS.md, PLAN.md, PROJECT_STATUS.md and docs/EXPERIMENT_PROTOCOL.md. Audit, archive, implement, test, execute bounded Q vs SAC experiments, generate all evidence and reports, and publish only the verified research branch with the authorized GitHub account. Follow the plan autonomously within permissions and caps; record milestones and checkpoint state. Do not stop after merely generating a plan. No routine confirmation; stop on genuine blockers. Never fabricate outcomes or overwrite user changes. If the client cannot keep working automatically, update PROJECT_STATUS before returning.

## Resume in a new thread if Goal was lost
Read the installed AGENTS.md, GOALS.md, PLAN.md, PROJECT_STATUS.md, MASTER_PROMPT.md and docs/EXPERIMENT_PROTOCOL.md. Inspect current git state and all actual artifacts/checkpoints. Resume the next incomplete milestone without rerunning completed work, honoring cumulative training caps and original frozen config. Reconcile interrupted runs and preserve evidence. If available, reissue GOAL.txt as /goal in the new thread.

## Final audit only (optional)
Independently audit the active mapless workflow, code tests, config, matched steps, resource budgets, telemetry, videos, reports and remote commit. Verify no hidden planner or fabricated evidence, all numerical claims trace to actual data, and all acceptance criteria are met. Report blockers and discrepancies rather than marking complete prematurely.
