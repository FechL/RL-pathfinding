# PROJECT_STATUS — live verified state

Date: 29 November 2026. Repository rafli5131/RL-pathfinding, branch research/mapless-q-sac.

| Item | Status | Evidence |
|---|---|---|
| Scope Q vs SAC with shared A* guidance | ACTIVE USER CORRECTION | docs/DECISIONS.md; both learned policies still output continuous motion |
| Historical snapshot / master | VERIFIED | 04c729a5a2f35eba971625c723cf8fe28fd59f7c |
| Remote archive | VERIFIED | archive/pre-mapless-2026-11-29 at same SHA |
| Personal GitHub identity | VERIFIED | rafli5131; repo owner; prior kit commit f71b72c |
| Bootstrap kit | VERIFIED | f71b72cc840207a30dd693991209b033a5244500 |
| Stage A — remote audit, docs, source isolation, artifact cleanup | COMPLETE | This Stage A commit, docs/REPOSITORY_AUDIT.md; root canonical docs |
| Stage B — continuous mathematical environment | VERIFIED | 11 passed, 0 skipped; original world SHA matched; see docs/STAGE_B_VALIDATION.md |
| Stage B — Gymnasium integration | COMPLETE | `.venv`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests` => 7 passed, 0 skipped, exit 0; actual-world Gymnasium `check_env` passed |
| Stage C — agents, telemetry, resume, smoke | IMPLEMENTED / SMOKE VERIFIED | Sparse Q and SB3 SAC; 10 tests pass; Q/SAC resume counters retained; smoke under `output/mapless/smoke/` |
| Stage C — final evaluation, charts, videos | PARTIAL | Matched frozen evaluation complete; graphs/videos pending |
| A*-guided scope (latest user correction) | IMPLEMENTED / TRAINING PENDING | `AStarRoute` supplies same safe route/subgoal and progress target to Q and SAC; learned policies still command continuous motion |
| Mapless condition (prior scope) | EXPLORATORY COMPLETE THROUGH 250k; 260k SAFE CHECKPOINT | Results retained separately. 0/12 successes through 250k; 260k segment stopped at safe checkpoint after scope change. Not pooled with active study. |
| A*-guided integration and smoke | VERIFIED | 11 tests pass; actual-world Gymnasium `check_env` passes; smoke Q/SAC each 1k steps, SAC 500 updates; two paired smoke evals; config SHA `2c49a6…192938b` |
| A*-guided Stage D–E | PENDING | Frozen Q 50k / SAC matched 50k and extended cap 100k have not run; final analysis, videos and reports pending |

## Stage A evidence
Remote audit compared research head f71b72c and archive/master at baseline. Source imports inspected (controllers, main trainer/adapters, tests, recording paths); original source trees preserved under legacy/ with identical Git SHAs; world/protos and dependencies unchanged. Historical outputs/models/reports removed from active branch only, still in archive/master. Root run.sh and Webots controller guard against accidental old execution; pytest.ini limits active discovery. Root README, AGENTS, GOALS, PLAN, protocol, deliverable specification, audit and launch prompt installed. Kit retained as immutable bootstrap reference. No runtime navigation tests, training, or local working-tree inspection performed; Stage B/C must run actual tests. Stage A evidence is static remote tree/diff verification, not proof of physical model accuracy. Final remote commit SHA/identity verified by publishing session; use git log to inspect this milestone commit.

## Next action
Start the separate A*-guided Q run at 50k, then SAC fresh matched at 50k and resume only to the 100k cap or success criterion. Preserve all prior mapless runs as exploratory data.

## Milestone log
Append date, actual HEAD, changed paths, test command/exit code, run ID, config/checkpoint hash, observed steps, resource use, blocker and next action after each stage. Do not replace verified progress with bootstrap kit.

## Checkpoint register
No new mapless run yet. Record algorithm, seed, steps, path, SHA256, config hash, resume validation and terminal status; preserve partial data.

## Stage B milestone — 29 November 2026
Core environment source implemented at `controllers/micromouse/mapless/`; tests `tests/test_mapless_core.py`. Parent e4859321f1c219553710fcee7295ce9f2aa2a42f. Local Python 3.13.5 / NumPy 2.3.5: `python -m pytest -q tests` => 6 passed, 1 skipped (Gymnasium not installed); compileall exit 0. World reconstructed byte-identically from remote source; Git blob `32ce37f62b8f275c6f6777c7f74fd48e598b7885`, 217 walls. Static imports audited, 120-step random-command integrity check passed. No algorithm training, no Webots runtime, no SB3 integration. Test source blob hashes in docs/STAGE_B_VALIDATION.md.

## Stage B integration milestone — 29 November 2026
Current HEAD `ccc0cd845e2259454d1b4af29e4f55e1416d986a`. Created project `.venv`; installed `requirements-test.txt` and its `requirements-training.txt` dependencies. Installed versions: Python 3.13.5, NumPy 2.5.5, Gymnasium 1.4.0, SB3 2.9.2, Torch 2.15.0+cpu, pytest 9.2.0. Plain pytest initially failed before collection because the ambient ROS pytest plugin imports absent PyYAML; with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests` => 7 passed, 0 skipped, exit 0. `PYTHONPATH=controllers/micromouse .venv/bin/python -c "from gymnasium.utils.env_checker import check_env; from mapless.env import MaplessEnv; check_env(MaplessEnv(), skip_render_check=True); print('actual-world check_env passed')"` => exit 0 on actual 217-wall maze. Gymnasium emitted only advisory about asymmetric physical action bounds; retained per environment contract. No environment code changes needed. Stage B is verified for kinematic surrogate; Webots physics remains unverified.

## Stage C milestone — 29 November 2026
Sparse numerical Q agent, fresh SB3 continuous SAC trainer, Q/SAC per-step telemetry, process-tree RSS/CPU sampling, checkpoint/resume (including simulator and RNG state), frozen evaluator, and protocol config are implemented. Mapless condition is historical exploratory evidence only. Active A*-guided protocol hash `2c49a6c28e34b46f32b58c9cdd7d38b5f9d5e21c2478501bec372b3fe192938b` selects shared 0.1 m grid A*, 0.4 m route subgoals, 50k Q, 50k SAC matched, and 100k SAC total cap. Eleven tests pass; actual-world Gymnasium checker passes. A*-guided smoke reached Q 1,000 steps and SAC 1,000 steps/500 updates; smoke evaluator pairs 2 headings. Outcomes are not final evidence. Final A*-guided runs remain pending.

## Scope-change and SAC stop milestone — 29 November 2026
User specified: retain Q vs SAC for motion control but use A* for navigation. A*-guided run path `output/astar_guided/` is separated from prior `output/mapless/` artifacts. The prior mapless SAC reached 250k and evaluated 0/12 successes; it was stopped at its valid 260,000-step checkpoint after the scope change. An additional 995 telemetry rows after that checkpoint are preserved in an incomplete gzip and excluded. This checkpoint is exploratory only.
