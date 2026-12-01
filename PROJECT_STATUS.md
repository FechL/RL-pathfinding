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
| Stage B — Gymnasium integration | COMPLETE | `.venv`; final tests => 11 passed; actual-world Gymnasium `check_env` passed |
| Stage C — agents, telemetry, resume, smoke | IMPLEMENTED / SMOKE VERIFIED | Sparse Q and SB3 SAC; 11 tests pass; Q/SAC resume counters retained; smoke under `output/mapless/smoke/` and `output/astar_guided/smoke/` |
| Stage C — final evaluation, charts, videos | COMPLETE LOCALLY | Two frozen evaluations, five figures, seven playable MP4s, frame mappings and hashes under `output/astar_guided/` |
| A*-guided scope (latest user correction) | COMPLETE / PUBLISHED | `AStarRoute` supplies same safe route/subgoal and progress target to Q and SAC; learned policies still command continuous motion |
| Mapless condition (prior scope) | EXPLORATORY COMPLETE THROUGH 250k; 260k SAFE CHECKPOINT | Results retained separately. 0/12 successes through 250k; 260k segment stopped at safe checkpoint after scope change. Not pooled with active study. |
| A*-guided integration and smoke | VERIFIED | 11 tests pass; actual-world Gymnasium `check_env` passes; smoke Q/SAC each 1k steps, SAC 500 updates; two paired smoke evals; config SHA `2c49a6…192938b` |
| A*-guided Stage D–E | COMPLETE / PUBLISHED | Q 50k, SAC matched 50k, SAC extended to 100k; 12 paired frozen headings at both checkpoints; reports, figures and videos generated, inspected and published at `13908dd13ccb43f1de313bd8b03caa0481452bd5` |

## Stage A evidence
Remote audit compared research head f71b72c and archive/master at baseline. Source imports inspected (controllers, main trainer/adapters, tests, recording paths); original source trees preserved under legacy/ with identical Git SHAs; world/protos and dependencies unchanged. Historical outputs/models/reports removed from active branch only, still in archive/master. Root run.sh and Webots controller guard against accidental old execution; pytest.ini limits active discovery. Root README, AGENTS, GOALS, PLAN, protocol, deliverable specification, audit and launch prompt installed. Kit retained as immutable bootstrap reference. No runtime navigation tests, training, or local working-tree inspection performed; Stage B/C must run actual tests. Stage A evidence is static remote tree/diff verification, not proof of physical model accuracy. Final remote commit SHA/identity verified by publishing session; use git log to inspect this milestone commit.

## Active A*-guided evidence
- Protocol: `configs/mapless/experiment_astar_v1.json`, SHA256 `2c49a6c28e34b46f32b58c9cdd7d38b5f9d5e21c2478501bec372b3fe192938b`; seed 42; common A* route; 0.1 m grid; 0.087 m clearance; 0.4 m subgoal spacing.
- Q run `astar_q_seed42_v1_50k`: 50,000 steps; 4,194 completed episodes; 146.65 s wall; 49,818 states; 49,997 visited state-action pairs; sampled peak RSS 162,795,520 bytes; stop `step_budget`.
- SAC matched `astar_sac_seed42_v1_matched50k`: 50,000 steps; 45,000 updates; 643.55 s; sampled peak RSS 418,811,904 bytes; stop `step_budget`.
- SAC extended `astar_sac_seed42_v1_extended100k`: 100,000 total steps; 95,000 updates; cumulative wall 1,471.68 s; sampled peak RSS 424,054,784 bytes; stop `step_budget` at configured total cap.
- Matched frozen evaluation: same 12 headings (SHA256 `e88c0df39fc2b61875468edd35db6961233eca07ab718e6955536ec2b629b1fd`). Q 0/12 success, 12/12 collision, mean 10.5 decisions. SAC 50k 0/12 success, 1/12 collision, mean 1,724.3 decisions and 3.208 m path.
- Extended frozen evaluation uses those same headings. Q unchanged: 0/12 success, 12/12 collision. SAC 100k: 0/12 success, 0/12 collision, mean 1,875 decisions and 6.269 m path. Success stop threshold 10/12 with zero collision was not met; no further training beyond 100k cap.
- Artifact scripts: `tools/analyze_astar_guided.py`, `tools/create_astar_reports.py`; analysis summary: `output/astar_guided/analysis/study_v1/analysis_summary.json`; reports: `reports/astar_guided/`; five figures and seven MP4s with manifests under `output/astar_guided/`.
- Reports rendered and page-inspected. Tests: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests` => 11 passed, 1 Gymnasium asymmetric-Box advisory. `tools/validate_astar_artifacts.py` passed: exact training row counts, step/episode reconciliation, report parsing, video manifests/source hashes and every MP4 frame decode. Artifact publication and attribution are verified; this status sync records the final state.

## Publication milestone — 29 November 2026
- Artifact commit `13908dd13ccb43f1de313bd8b03caa0481452bd5` was pushed fast-forward to `research/mapless-q-sac`; no force push or master merge.
- Remote `git ls-remote` and GitHub API confirmed that SHA at the branch head. GitHub author and committer both resolve to `rafli5131`; local author/committer identity is `rafliansyah <81957852+rafli5131@users.noreply.github.com>`.
- GitHub accepted all files. It emitted recommendation warnings for the three compressed training telemetry logs (about 70-72 MB each, below the 100 MB per-file limit). No Git LFS migration or history rewrite was performed.
- Final status sync commit `8969084714c2fd237fb3ed5d6dc66278d72e2a61` was pushed; remote branch head and author/committer were verified through GitHub.

## Milestone log
Append date, actual HEAD, changed paths, test command/exit code, run ID, config/checkpoint hash, observed steps, resource use, blocker and next action after each stage. Do not replace verified progress with bootstrap kit.

## SAC waypoint recovery v8/v9 — 30 November 2026
- v8 run `astar_sac_seed42_v8_waypointreward200k` completed fresh SAC training at exactly 200,000 steps / 195,000 gradient updates; stop `step_budget`; cumulative wall 3,210.3 s. Frozen benchmark seed 20261129: 0/12 success, 2 collision episodes, mean 1,837.8 steps and 5.972 m. Held-out seed 20261201: 0/12 success, 5 collisions, mean 1,761.7 steps and 5.678 m. v8 fails the frozen acceptance rule; evidence remains isolated under `output/astar_guided/.../study_v8/`.
- Diagnosis: both evaluation sets stopped at route waypoint 7, generally 0.52–0.59 m from the active waypoint. Protocol v9 (`configs/mapless/experiment_astar_sac_tolerance055_v9.json`) raises only the waypoint advance tolerance to 0.55 m while retaining the buffered A* route, 0.15 m clearance, 16-sector LiDAR, shaping, curriculum, and SAC continuous motor control. It is a fresh policy because route progression changes the MDP.
- v9 partial run `astar_sac_seed42_v9_tolerance055_200k`: stopped after the complete 60k checkpoint (61,873 step rows observed; 1,873 post-checkpoint rows excluded) when a geometry audit found 19/36 compressed waypoint segments crossed walls at 0.15 m clearance. At 50k, 0/4 successes or collisions and four timeouts at waypoint 3 (mean path 5.209 m). v9 is not a final experiment; the 60k policy/replay/RNG checkpoint and ordered step shards preserve the partial evidence.
- Defect correction: A* waypoint compression now selects only straight segments passing swept clearance and limits each subgoal to <=0.4 m of raw-route arc length. On the original maze at 0.15 m clearance, all 42 segments pass the check. Tests: 18 passed; actual-world Gymnasium `check_env` passed with a 24-D observation. Fresh v10 SAC smoke reached 1,000 steps / 500 updates and its two-heading evaluator completed. Protocol `configs/mapless/experiment_astar_sac_safe_waypoints_v10.json` is frozen for fresh training. No SAC success is claimed yet.
- v10 50k diagnostic (4 headings): 0/4 successes or collisions, all timeouts; mean path fell from 4.544 m at 30k to 2.394 m at 50k. Step telemetry shows deterministic actions near zero at waypoint 7 about 0.46 m from the target. Main run continues toward its 200k budget; this is diagnostic evidence only.
- v10 partial run `astar_sac_seed42_v10_safe_waypoints_200k`: stopped at its complete 100k/95k-update checkpoint after the 100k diagnostic also timed out 4/4 with no collisions. All final poses were near waypoint 7 (0.09–0.14 m from it); the active target waypoint 9 was 0.64–0.69 m away and occluded from each pose, while waypoint 7 was visible. The 105,963 observed rows include 5,963 uncheckpointed rows excluded from checkpoint accounting.
- v11 target recovery: if the active route target is not line-of-sight clear from the robot, backtrack to the nearest previous A* waypoint visible at configured swept clearance. This changes only the shared A* subgoal and never commands or smooths motor actions. Tests: 19 passed; actual-world Gymnasium checker passed; replaying the recorded 100k failure pose recovers from waypoint 9 to visible waypoint 7. Fresh smoke: 1,000 steps / 500 updates; two-heading evaluator completed. Protocol `configs/mapless/experiment_astar_sac_visible_waypoint_recovery_v11.json` frozen; fresh SAC training pending. No success is claimed.
- v11 fresh run `astar_sac_seed42_v11_visible_recovery_200k` completed exactly 200,000 steps / 195,000 gradient updates; stop `step_budget`; elapsed 3,421.72 s; sampled peak process-tree RSS 437,424,128 bytes. Four telemetry shards reconcile to steps 1–200,000; final policy/replay/RNG checkpoint saved. Diagnostics: 20k 0/4 success, 4 collisions, 2.910 m; 30k 0/4, 4 collisions, 3.663 m; 50k 0/4, 4 collisions, 5.654 m; 100k 0/4, 4 collisions, 12.540 m (all collided at waypoint 32); 150k 0/4, 4 collisions (three paths around 3.25 m and one 10.925 m). Frozen benchmark and held-out 12-heading evaluations were interrupted before completion; partial logs are excluded from publication and no final SAC success is claimed. Evaluation remains pending.

## Checkpoint register
Final Q checkpoint: `output/astar_guided/q_learning/astar_q_seed42_v1_50k/checkpoints/final.pkl`. SAC matched: `output/astar_guided/sac/astar_sac_seed42_v1_matched50k/checkpoints/final.zip`. SAC extended: `output/astar_guided/sac/astar_sac_seed42_v1_extended100k/checkpoints/final.zip`. Run configs record source commit, world/protocol hashes, environment and dependency versions. All three final telemetry step logs pass gzip integrity checks.

## Stage B milestone — 29 November 2026
Core environment source implemented at `controllers/micromouse/mapless/`; tests `tests/test_mapless_core.py`. Parent e4859321f1c219553710fcee7295ce9f2aa2a42f. Local Python 3.13.5 / NumPy 2.3.5: `python -m pytest -q tests` => 6 passed, 1 skipped (Gymnasium not installed); compileall exit 0. World reconstructed byte-identically from remote source; Git blob `32ce37f62b8f275c6f6777c7f74fd48e598b7885`, 217 walls. Static imports audited, 120-step random-command integrity check passed. No algorithm training, no Webots runtime, no SB3 integration. Test source blob hashes in docs/STAGE_B_VALIDATION.md.

## Stage B integration milestone — 29 November 2026
Current HEAD `ccc0cd845e2259454d1b4af29e4f55e1416d986a`. Created project `.venv`; installed `requirements-test.txt` and its `requirements-training.txt` dependencies. Installed versions: Python 3.13.5, NumPy 2.5.5, Gymnasium 1.4.0, SB3 2.9.2, Torch 2.15.0+cpu, pytest 9.2.0. Plain pytest initially failed before collection because the ambient ROS pytest plugin imports absent PyYAML; with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests` => 7 passed, 0 skipped, exit 0. `PYTHONPATH=controllers/micromouse .venv/bin/python -c "from gymnasium.utils.env_checker import check_env; from mapless.env import MaplessEnv; check_env(MaplessEnv(), skip_render_check=True); print('actual-world check_env passed')"` => exit 0 on actual 217-wall maze. Gymnasium emitted only advisory about asymmetric physical action bounds; retained per environment contract. No environment code changes needed. Stage B is verified for kinematic surrogate; Webots physics remains unverified.

## Stage C milestone — 29 November 2026
Sparse numerical Q agent, fresh SB3 continuous SAC trainer, Q/SAC per-step telemetry, process-tree RSS/CPU sampling, checkpoint/resume (including simulator and RNG state), frozen evaluator, and protocol config are implemented. Mapless condition is historical exploratory evidence only. Active A*-guided protocol hash `2c49a6c28e34b46f32b58c9cdd7d38b5f9d5e21c2478501bec372b3fe192938b` selects shared 0.1 m grid A*, 0.4 m route subgoals, 50k Q, 50k SAC matched, and 100k SAC total cap. Eleven tests pass; actual-world Gymnasium checker passes. A*-guided smoke reached Q 1,000 steps and SAC 1,000 steps/500 updates; smoke evaluator pairs 2 headings. Outcomes are not final evidence. Final A*-guided runs remain pending.

## Scope-change and SAC stop milestone — 29 November 2026
User specified: retain Q vs SAC for motion control but use A* for navigation. A*-guided run path `output/astar_guided/` is separated from prior `output/mapless/` artifacts. The prior mapless SAC reached 250k and evaluated 0/12 successes; it was stopped at its valid 260,000-step checkpoint after the scope change. An additional 995 telemetry rows after that checkpoint are preserved in an incomplete gzip and excluded. This checkpoint is exploratory only.


## SAC recovery v2 — 29 November 2026
- Separate protocol `configs/mapless/experiment_astar_recovery_v2.json`, SHA-256 `98adf759f43995218c4efcf86ac7b497f89d79bab85492e1ce51eecbe2cbc295`; source/trainer protocol selection pushed at `11b61df`.
- Resumed frozen v1 100k checkpoint for another 100k: total 200,000 steps, 195,000 gradient updates, incremental wall 1,654.9 s, cumulative 3,126.6 s, sampled peak RSS 425,234,432 bytes, stop `step_budget`. Final SAC checkpoint SHA-256 `8a5b2f15b8614d91c62275f19c55976d4b354dbb9c6792050da7284dbbcd8978`.
- Frozen benchmark (12 headings, seed 20261129): 0/12 SAC success, 12/12 collision. Held-out (12 headings, seed 20261201): 0/12 success, 12/12 collision. Mean steps 218.2 and 211.9 respectively. Checkpoint 120k/160k diagnostics at four separate headings each had 0/4 success and 0/4 collision; diagnostic only.
- SAC recovery FAILED. The unchanged additional training destabilized behavior relative to the v1 100k checkpoint (v1 had 0/12 success and 0/12 collision); it does not support claiming a successful SAC controller. Training/evaluation evidence and the final checkpoint are stored under `output/astar_guided/`. 100k-step training telemetry is split into four gzip shards under 100 MB each; the unsharded 141 MB local source log is excluded from GitHub push.
- Verification: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests` => 11 passed, exit 0; gzip integrity passed for training shards/resources/episodes and both evaluation sets.
- Next actionable step: diagnose SAC reward/waypoint interaction and train under a newly frozen protocol; do not continue the unchanged policy.


## Recovery v3/v4 status — 30 November 2026
- v3 protocol `configs/mapless/experiment_astar_sac_lookahead_v3.json` added a 13-D observation with current and next route waypoint; source was published as `e805fdd`.
- v3 was deliberately stopped at its checkpoint 80k after telemetry through step 81,537 showed 659 episode endings, including 652 collisions and no success; collisions repeated around route waypoints 7/8. This run is partial and excluded from claims. Its telemetry was recovered as three valid gzip shards; the original incomplete gzip remains local.
- v4 protocol `configs/mapless/experiment_astar_sac_clearance_v4.json` retains learned SAC motor control and lookahead, with A* clearance raised to 0.15 m to give the low-level policy additional margin. Fresh training is required because route geometry changed.
- Verification after code change: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests` => 12 passed, 0 skipped; A*-lookahead Gymnasium checker passed. v4 training/evaluation pending.


## Recovery v4/v5 status — 30 November 2026
- v4 at 0.15 m route clearance was stopped at complete checkpoint 40k after 46,715 telemetry rows recorded 584 terminal events: 574 collisions, 10 timeouts, no success. Endpoint again stalled at waypoint 7. Partial run is not a performance result. Checkpoint and two complete gzip telemetry shards retained at `output/astar_guided/sac/astar_sac_seed42_v4_clearance015_lookahead200k/`.
- v5 protocol `configs/mapless/experiment_astar_sac_heading_reward_v5.json` keeps continuous SAC motor actions, 0.15 m A* clearance and current/next waypoint features. It adds only a bounded relative-heading potential-difference reward, allowing SAC to learn turning while preserving distance progress, collision penalty and goal bonus.
- Implementation adds `Config.heading_alignment_weight` defaulting to 0, preserving v1-v4 dynamics when omitted. Tests: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests` => 13 passed; training/evaluation pending.


## Recovery v5/v6 status — 30 November 2026
- v5 added heading-alignment potential-difference reward weight 2.0; partial run stopped at checkpoint 20k after 27,529 telemetry rows and 586 episode endings (585 collisions, 1 timeout, 0 successes). Checkpoint and valid telemetry shards retained under `output/astar_guided/sac/astar_sac_seed42_v5_headingreward200k/`.
- v6 protocol `configs/mapless/experiment_astar_sac_lidar16_v6.json` retains 0.15 m route clearance, current/next A* waypoint features and heading reward, increasing forward LiDAR summaries from 5 to 16 sectors (24-D SAC observation). This addresses repeated early collisions while leaving motor-action selection to SAC.
- Verification: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests` => 14 passed; v6 training/evaluation pending.


## Recovery v6/v7 status — 30 November 2026
- v6 16-sector training stopped at complete checkpoint 20k after 24,149 rows recorded 554 collisions, 2 timeouts and 0 successes; episode failures concentrated near start. Partial evidence is retained under `output/astar_guided/sac/astar_sac_seed42_v6_lidar16_200k/`.
- v7 protocol `configs/mapless/experiment_astar_sac_curriculum_v7.json` keeps 16-sector LiDAR, heading reward shaping, waypoint lookahead and 0.15 m clearance; 75% of training resets face the first route subgoal with ±30° jitter, 25% remain uniformly random. Frozen evaluation passes explicit random headings and bypasses the training curriculum.
- Verification: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests` => 15 passed. v7 training/evaluation pending.


## Recovery v7/v8 status — 30 November 2026
- v7 partial run stopped at checkpoint 60k: 60,472 telemetry rows, 410 episode endings (398 collisions, 12 timeouts, 0 successes). Even with the heading curriculum it stalled around waypoint 7. Evidence is preserved under `output/astar_guided/sac/astar_sac_seed42_v7_curriculum200k/`.
- v8 protocol `configs/mapless/experiment_astar_sac_waypoint_reward_v8.json` retains 16-sector LiDAR, lookahead, 0.15 m clearance, heading shaping and training curriculum. It adds +2 reward only when physical position advances an A* waypoint; it does not emit or change motor actions.
- Verification: 16 tests pass, including waypoint reward accounting; v8 training and frozen evaluation pending.

## Recovery design milestone — 1 December 2026
User requests a repair design and agent Goal aimed at actual goal-reaching SAC. Baseline HEAD f818e88833890d8b73ef707377ac2a095f3dc80a. Latest v11 200k training is complete; final benchmark and held-out interrupted, no verified success. Diagnostic episodes (gzip) at 100k mean path 12.5397098 m, 150k 5.1779655 m; both 0/4 success and 4/4 collisions. Code audit identifies repeat waypoint reward risk, target switching/clearance risks and local observation scaling; causality remains to be tested. Active plan [docs/SAC_RECOVERY_V12_README.md](docs/SAC_RECOVERY_V12_README.md) and root GOAL.txt. Status DESIGN PUBLISHED / R0–R4 PENDING / NAVIGATION NOT VERIFIED. This documentation milestone does not change runtime or generate new training data. Next action complete v11 evaluations, then forensic audit and corrective gates; do not repeat old training. Resource ledger starts at 0 new SAC training steps / 0 seconds for this plan; recover any actual new work at agent launch and count it. Historical v1 reports are not final recovery reports.
