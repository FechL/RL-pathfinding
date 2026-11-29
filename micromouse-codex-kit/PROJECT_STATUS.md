# PROJECT_STATUS — live verified state

Initial handoff: 29 November 2026. This file is a starting snapshot, not a runtime audit of the new study.

| Item | Status | Evidence |
|---|---|---|
| Scope Q-Learning vs SAC, tanpa DFS | CONFIRMED | User decisions, docs/DECISIONS.md |
| Historical master | HISTORICAL | 04c729a5a2f35eba971625c723cf8fe28fd59f7c; recheck actual HEAD |
| Connected identity on prior audit | HISTORICAL | rafli5131; verify current credentials |
| Prior GitHub write attempt | HISTORICAL | HTTP 403 on upstream FechL only; personal repository `rafli5131/RL-pathfinding` now selected |
| Archive branch | VERIFIED | `archive/pre-mapless-2026-11-29` points to 04c729a5a2f35eba971625c723cf8fe28fd59f7c on personal repository |
| Research kit | PREPARED | Intended branch `research/mapless-q-sac`; recheck actual remote SHA at launch |
| New mapless code, tests, training, evidence, reports | PENDING | Not yet verified |

## Next action
Read kit, verify repo and local account, inspect changes and branches, archive safely, install canonical docs, then follow PLAN.md.

## Milestone log (append, do not overwrite evidence)
For each milestone record date, status (CONFIRMED/PROPOSED/IMPLEMENTED/VERIFIED/PENDING/HISTORICAL/SUPERSEDED/UNKNOWN), actual HEAD and branch, paths, test command + exit code, run_id, config/checkpoint hashes, observed steps, resource use, blocker and next action. Never mark complete without evidence.

## Checkpoint register
No new mapless run verified at handoff. Record algorithm, seed, step, path, SHA256, config hash, resume validation and terminal status here. If interrupted, preserve partial artifacts and record remaining budget.
