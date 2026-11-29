# Stage B validation evidence — 29 November 2026

Status: CORE VERIFIED, INTEGRATION PENDING. No training evidence. Parent e4859321f1c219553710fcee7295ce9f2aa2a42f.

## Environment and actual local runs
Python 3.13.5; NumPy 2.3.5; pytest installed. Local test workspace contained exact code/test blobs listed below. Original world reconstructed losslessly from source fields read via GitHub, with Git blob SHA verified against remote `32ce37f62b8f275c6f6777c7f74fd48e598b7885` (217 walls).
- `python -m pytest -q tests` => `......s [100%]`, **6 passed, 1 skipped in 0.09s**, exit 0. Fixture physics/arc/motor limits, parallel-ray sensor, swept collision, continuous observations, deterministic reset, common reward sum, goal/collision/time-limit semantics, actual-world reset at 12 headings passed. Gymnasium integration test skipped because missing package.
- `python -m compileall -q controllers tests` => exit 0.
- Static Python AST import audit: core imports dataclasses, pathlib, math, re, numpy; adapter imports pathlib, math, numpy, gymnasium, .core. No legacy/planner/maze_search imports. Not a runtime verification of future agents.
- Actual-world integrity check: fixed RNG seed 123, 120 uniformly sampled numerical actions, reset on episode end; 10 terminal episodes encountered; finite 10D observations within bounds, finite rewards equal component sums, every accepted pose collision-envelope free. Validation only, not policy training, not success-rate experiment.
- Attempted `python -m pip install --disable-pip-version-check --retries 0 --timeout 3 'gymnasium>=1.2,<2'` failed (no available distribution); local network unavailable. Gymnasium/SB3/Webots not executed. Do not claim all tests passed.

## Git object verification
| Path | Exact local-tested blob SHA |
|---|---|
| controllers/micromouse/mapless/__init__.py | 63f8c752ad11b9081fe74efe79af43f295aee34a |
| controllers/micromouse/mapless/core.py | 08500b113d53dfd2a91900e123b26f8aa29c60a0 |
| controllers/micromouse/mapless/env.py | 08823633be10bad6da2a1029ff22597fa51664b3 |
| tests/test_mapless_core.py | 5c9202afa66da41036f5463540ea98f8a9ba1856 |

## Required remaining gate (Codex local)
Install requirements-test.txt in a project virtual environment. Run `python -m pytest -q tests` with real world present (no skip). Run Gymnasium checker on actual maze: `PYTHONPATH=controllers/micromouse python -c "from gymnasium.utils.env_checker import check_env; from mapless.env import MaplessEnv; check_env(MaplessEnv(), skip_render_check=True)"`. Log commands/exit codes and resolve failures before Stage C. Add actual-world Gymnasium checker as automated test when validating. No claim of full Stage B completion until this gate is verified. Webots remains separately scoped; no actual policy trained.

## Gate completion record (2026-11-29)
The prior remaining-gate note is historical. In project `.venv`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests` passes 11 tests with 0 skips, and `check_env(MaplessEnv(navigation='astar'), skip_render_check=True)` passes on the original maze. See the Stage B integration entry in `PROJECT_STATUS.md`; Webots remains separately unverified.
