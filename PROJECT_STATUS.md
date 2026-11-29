# PROJECT_STATUS — live verified state

Date: 29 November 2026. Repository rafli5131/RL-pathfinding, branch research/mapless-q-sac.

| Item | Status | Evidence |
|---|---|---|
| Scope Q vs SAC, continuous mapless | CONFIRMED | docs/DECISIONS.md |
| Historical snapshot / master | VERIFIED | 04c729a5a2f35eba971625c723cf8fe28fd59f7c |
| Remote archive | VERIFIED | archive/pre-mapless-2026-11-29 at same SHA |
| Personal GitHub identity | VERIFIED | rafli5131; repo owner; prior kit commit f71b72c |
| Bootstrap kit | VERIFIED | f71b72cc840207a30dd693991209b033a5244500 |
| Stage A — remote audit, docs, source isolation, artifact cleanup | COMPLETE | This Stage A commit, docs/REPOSITORY_AUDIT.md; root canonical docs |
| Stage B — continuous mathematical environment | IMPLEMENTED / CORE VERIFIED | 6 passed, 1 skipped; original world SHA matched; see docs/STAGE_B_VALIDATION.md |
| Stage B — Gymnasium integration | COMPLETE | `.venv`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests` => 7 passed, 0 skipped, exit 0; actual-world Gymnasium `check_env` passed |
| Stage C — agents, telemetry, resume, smoke | IMPLEMENTED / SMOKE VERIFIED | Sparse Q and SB3 SAC; 10 tests pass; Q/SAC resume counters retained; smoke under `output/mapless/smoke/` |
| Stage C — final evaluation, charts, videos | PENDING | No final runs or frozen evaluation yet |
| Stage D–E | PENDING | No final training, analysis or reports yet |

## Stage A evidence
Remote audit compared research head f71b72c and archive/master at baseline. Source imports inspected (controllers, main trainer/adapters, tests, recording paths); original source trees preserved under legacy/ with identical Git SHAs; world/protos and dependencies unchanged. Historical outputs/models/reports removed from active branch only, still in archive/master. Root run.sh and Webots controller guard against accidental old execution; pytest.ini limits active discovery. Root README, AGENTS, GOALS, PLAN, protocol, deliverable specification, audit and launch prompt installed. Kit retained as immutable bootstrap reference. No runtime navigation tests, training, or local working-tree inspection performed; Stage B/C must run actual tests. Stage A evidence is static remote tree/diff verification, not proof of physical model accuracy. Final remote commit SHA/identity verified by publishing session; use git log to inspect this milestone commit.

## Next action
Freeze protocol v1, then run the bounded Q study and matched SAC segment. Do not repeat Stage A or rebuild the tested transition kernel without evidence of a defect.

## Milestone log
Append date, actual HEAD, changed paths, test command/exit code, run ID, config/checkpoint hash, observed steps, resource use, blocker and next action after each stage. Do not replace verified progress with bootstrap kit.

## Checkpoint register
No new mapless run yet. Record algorithm, seed, steps, path, SHA256, config hash, resume validation and terminal status; preserve partial data.

## Stage B milestone — 29 November 2026
Core environment source implemented at `controllers/micromouse/mapless/`; tests `tests/test_mapless_core.py`. Parent e4859321f1c219553710fcee7295ce9f2aa2a42f. Local Python 3.13.5 / NumPy 2.3.5: `python -m pytest -q tests` => 6 passed, 1 skipped (Gymnasium not installed); compileall exit 0. World reconstructed byte-identically from remote source; Git blob `32ce37f62b8f275c6f6777c7f74fd48e598b7885`, 217 walls. Static imports audited, 120-step random-command integrity check passed. No algorithm training, no Webots runtime, no SB3 integration. Test source blob hashes in docs/STAGE_B_VALIDATION.md.

## Stage B integration milestone — 29 November 2026
Current HEAD `ccc0cd845e2259454d1b4af29e4f55e1416d986a`. Created project `.venv`; installed `requirements-test.txt` and its `requirements-training.txt` dependencies. Installed versions: Python 3.13.5, NumPy 2.5.5, Gymnasium 1.4.0, SB3 2.9.2, Torch 2.15.0+cpu, pytest 9.2.0. Plain pytest initially failed before collection because the ambient ROS pytest plugin imports absent PyYAML; with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests` => 7 passed, 0 skipped, exit 0. `PYTHONPATH=controllers/micromouse .venv/bin/python -c "from gymnasium.utils.env_checker import check_env; from mapless.env import MaplessEnv; check_env(MaplessEnv(), skip_render_check=True); print('actual-world check_env passed')"` => exit 0 on actual 217-wall maze. Gymnasium emitted only advisory about asymmetric physical action bounds; retained per environment contract. No environment code changes needed. Stage B is verified for kinematic surrogate; Webots physics remains unverified.

## Stage C milestone — 29 November 2026
Sparse numerical Q agent, fresh SB3 continuous SAC trainer, Q/SAC per-step telemetry, process-tree RSS/CPU sampling, checkpoint/resume (including simulator and RNG state), frozen paired evaluator and protocol config added. Config `configs/mapless/experiment_v1.json` selects seed 42, Q cap 100,000 steps/30 min/2 GiB, SAC total cap 500,000 steps/4 h/4 GiB, 64 numeric Q candidates, 4-decimal state keys, SAC 256x256 policy, 12 paired resets and 10/12 success stopping rule. No final runs yet. `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests` => 10 passed, exit 0; compileall exit 0. Q smoke 2,000 steps, SAC smoke 2,000 steps, plus SAC update smoke (12 steps, 8 updates) all stop at requested counts; SAC resume smoke reaches step 30, Q resume reaches step 110. Smoke results are not research outcomes. Checkpoint evidence under `output/mapless/smoke/`. Current source changes are uncommitted; prior HEAD remains `ccc0cd8` for now.
