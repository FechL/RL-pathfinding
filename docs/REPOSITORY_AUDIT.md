# Repository audit — Stage A

29 November 2026, remote GitHub source and tree audit. Target rafli5131/RL-pathfinding (authenticated user rafli5131, personal repo write access). Before Stage A: master/archive 04c729a5a2f35eba971625c723cf8fe28fd59f7c, research f71b72cc840207a30dd693991209b033a5244500. Archive verified before cleanup. Historical recursive tree untruncated, 433 entries. Original master unchanged. No local workspace inspected.

## Dependency findings and disposition
| Historical path (now legacy/ prefix) | Evidence | Disposition |
|---|---|---|
| controllers/micromouse/lidar_qlearning.py | ACTION_NAMES, ACTION_VW, safe_actions, discretize_state, TabularLidarQ, WaypointRecovery; imports planner | REFACTOR pure LiDAR aggregation/angle helpers only; old discretization, recovery and named actions excluded |
| controllers/micromouse/lidar_q_env.py | LidarQEnvironment imports ACTION_VW and planner geometry | REFACTOR physics/synthetic sensing only; new environment must not call legacy step |
| controllers/micromouse/maze_search.py | LidarMazeSearch, safe_actions, STOP_ACTION, replay | ARCHIVE, no active imports |
| tools/train_lidar_q.py | imports LidarMazeSearch, WaypointRecovery, NavigationMap, historical waypoint env | ARCHIVE trainer |
| tools/lidar_drl_env.py | LidarMission imports LidarMazeSearch, WaypointRecovery, STOP_ACTION and LidarQEnvironment | ARCHIVE; not mapless SAC |
| controllers/micromouse/lidar_drl.py | continuous actor helper but imports ACTION_VW, STOP_ACTION, safe_actions, waypoint_bearing | REFACTOR only pure action/actor math if useful; no discretization or hidden steering |
| tools/train_lidar_drl.py | SAC on LidarMission, imports remove_backtracking, route_search/replaying | ARCHIVE trainer, not reusable without removing planner |
| controllers/micromouse/lidar_dqn*.py; tools/*lidar_dqn*.py; configs/lidar_dqn.json | discrete action mask, DDQN, LidarMission/DFS | ARCHIVE |
| controllers/micromouse/continuous_control.py | ControlConfig, NavigationMap, imports planner.segment_is_free, q_learning.ContinuousMaze | REFACTOR pure wheel/pose equations; audit privileged map |
| controllers/micromouse/continuous_env.py | ContinuousDriveEnv, imports planner geometry | REFACTOR candidate, test unguided behavior and goal-relative observation |
| controllers/micromouse/planner.py | geometry helpers and plan_path share module | EXTRACT pure collision/geometry functions into independent module; do not import planner |
| controllers/micromouse/q_learning.py | ContinuousMaze, scene_signature and old Q training; imports planner | REFACTOR geometry only; no old policy |
| controllers/micromouse/micromouse.py, *_webots.py | legacy algorithm dispatch, waypoints, DFS and planner imports | ARCHIVE; replace active entrypoint after mapless validation |
| tools/train_continuous.py, continuous_warm_start.py, train_naf.py, naf.py | warm-start, old policies, guided/hidden goal modes, NAF | ARCHIVE; optional pure export/monitor helpers reviewed in Stage B/C |
| tools/train_q_learning.py | read_world parses geometry, old Q policy writes models/q_learning.json | EXTRACT world parsing only |
| tools/micromouse_recording.py | imports ACTION_NAMES and waypoint_bearing; old schema | REFACTOR telemetry schema and renderer; no legacy imports |
| tools/render_micromouse_recording.py, merge_micromouse_recording.py, validate_micromouse_recording.py, plot_training.py | historical recording/graphs, reusable rendering concepts | REFACTOR with new schema/manifest; validate actual frame mapping |
| tests/test_continuous.py, test_q_learning.py | depend on models/continuous_actor.json and models/q_learning.json respectively | ARCHIVE test suite; port relevant physics tests without old policies |
| tests/test_lidar_dqn.py, test_naf.py, test_planner.py, test_training_plots.py | old algorithms/paths | ARCHIVE; no active test discovery |
| worlds/world.wbt, worlds/maze_layout.json, worlds/textures, protos/ | original maze and physical robot geometry; world controller named micromouse | KEEP byte-identical; physics/sensor constants verified in Stage B |
| requirements*.txt | numpy/OpenCV, torch, Gymnasium, SB3, matplotlib version ranges | KEEP byte-identical; freeze actual environment before runs |
| controllers/micromouse/runtime.ini | hardcoded Miniconda base Python | HISTORICAL; configure local runtime in Stage B |
| remaining source scripts/views | preserved exact tree references; no independent runtime certification | LEGACY REFERENCE; audit individual code before extracting |

## Data inventory and archive
| Original group | Tracked blobs | Bytes |
|---|---:|---:|
| output/ | 292 | 388896061 |
| models/ | 5 | 926513 |
| reports/ | 27 | 13969046 |

Total 324 historical blobs, 403791620 bytes, removed from active checkout only, retained at exact baseline commit on archive/master. This is blob content size, not Git clone size or reclaimed disk/history. Historical README/runner/configs/controllers/tools/tests remain accessible on archive and in legacy source reference. Original source and world tree SHA preservation verified by comparison. No history rewrite or force push.

## Isolation and limits
Active run.sh help is informational; all other commands exit 2. Active Webots script exits with explicit pending status instead of running old planner. pytest.ini excludes legacy and bootstrapping docs; no real mapless tests exist yet. Source under legacy/ is reference-only, not an independently runnable relocated project. To run historical work, use a separate checkout of archive/pre-mapless-2026-11-29 with original layout and artifacts. Stage B must implement tested pure helpers and a new shared continuous environment, no active legacy imports. This audit is static source/remote tree evidence; no local Python/Webots/training execution or dependency compatibility checks have been performed. Do not claim new results.

## Next stage
Stage B: inspect world/proto and physics constants, validate raycast/collision geometry, define mathematical model and shared environment contract, implement Gymnasium Box observations/actions and tests. Use only goal/sensors and common reward; no DFS or map privilege. Record actual commands and test outcomes.
