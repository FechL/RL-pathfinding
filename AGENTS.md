# AGENTS.md — Micromouse mapless navigation

Status: LATEST USER CORRECTION (2026-11-29); A*-guided navigation with learned Q/SAC motion control. A* route implementation and smoke are verified; final guided runs and reports are PENDING.

Root documents are canonical and live; `micromouse-codex-kit/` is a bootstrap snapshot. Stage A prepares repository, Stage B implements environment. Legacy source under `legacy/` is reference only; do not import it at runtime. The archive branch is the runnable historical snapshot.

Read [research specification](docs/MAPLESS_RESEARCH_SPEC.md), [implementation plan](docs/IMPLEMENTATION_PLAN.md), and [cleanup plan](docs/REPOSITORY_CLEANUP.md) before changing code. These documents supersede legacy research objectives, not evidence of existing implementation. Latest explicit owner correction takes precedence. Repository: rafli5131/RL-pathfinding; audited baseline master 04c729a5a2f35eba971625c723cf8fe28fd59f7c.

- Only Tabular Q-Learning (limited training, finite numerical approximation) and Soft Actor-Critic (SAC, native continuous action). No DDQN/NAF in active study.
- User correction (2026-11-29): use a shared A* route for navigation, while Q-Learning and SAC remain the learned motion controllers. A* may expose only the current route subgoal through the common numerical observation; both algorithms receive the same route and waypoints. It must not choose, replace, or smooth the robot's motor commands. No other planner, route replay, expert warm-start, hidden steering or discrete named motor primitives.
- Share environment, observation, reward, dynamics, reset distribution, action bounds and evaluation. Q-table may sample finite numerical action candidates; never call this native continuous Q-learning.
- Do not deliberately make Q fail or tune until SAC wins. Compare observed matched training steps and report extended SAC separately; report actual outcomes even if hypothesis fails.
- Preserve historical code, reports and raw data. New runs must have new IDs and paths. Never mix old data into new results.
- Record real telemetry, resource metrics, checkpoints, videos and three reports (DOCX/PDF); do not invent missing values. Distinguish kinematic simulation from Webots physics.
- Treat previous mapless Q/SAC outputs as a separate exploratory condition; never combine them with the new A*-guided condition. Audit, implement, test, smoke test, freeze configs, train, evaluate, analyze, then document. Mark every incomplete item explicitly.
- Publish only through the authorized personal GitHub account (verified login rafli5131, display name rafliansyah). Never forge authorship, suppress genuine provenance, rewrite history or use another account. Verify actual author/committer metadata and remote permissions before publishing.

## Goal-driven execution
Read GOALS.md, PLAN.md, PROJECT_STATUS.md, MASTER_PROMPT.md, docs/DECISIONS.md, docs/EXPERIMENT_PROTOCOL.md and docs/DELIVERABLES.md. Follow actual incomplete milestones, update status and checkpoint after each milestone. The selected Goal authorizes ordinary work within the explicitly bounded local defaults; do not ask repeatedly, but respect actual tool permissions and stop for genuine blockers. Do not overwrite newer verified status with the initial kit. Start at the first unchecked task in root PLAN.md. Verify branch HEAD and local credentials before any write. GOAL.txt and START_HERE.md are launch instructions; they do not activate a Goal by themselves.

## Stage B handoff
The core transition kernel, Gymnasium adapter and shared A* route exist in `controllers/micromouse/mapless/`. Read docs/MATHEMATICAL_MODEL.md, docs/SYSTEM_ARCHITECTURE.md and docs/STAGE_B_VALIDATION.md before changing them. Eleven tests and actual-world Gymnasium checker pass. Policies receive only numerical observations; A* route geometry and telemetry info are not policy inputs. Final A*-guided runs remain pending.
