# Stage B — system architecture

Status: transition kernel IMPLEMENTED and core VERIFIED; Gymnasium adapter IMPLEMENTED, integration PENDING. Actual training and Webots remain pending.

## Data flow
```text
start / goal + seeded reset heading
          |
          v
MaplessEnv.reset / step (Gymnasium, 10D observation, 2D Box command)
          |
          v
Simulator: observation -> future Q or SAC policy -> command [v, omega]
          |
          v
motor_step -> wheel slew/limits -> exact constant-twist integration
          |
          v
Geometry.free (conservative swept collision); goal/timeout termination
          |
          v
Geometry.scan -> sector minima + goal-relative bearing/distance + velocity
          |
          +-- reward components, pose/raw lidar/wheels/commands in info for logging
          v
observation returned to policy; repeat until terminal/truncated
```

## Module contracts
- core.Config: immutable validated environment parameters, SI units; defaults proposed for final experiment, freeze after smoke.
- core.Geometry: rectangular world geometry and ray/AABB intersection, no graph or search. read_world reads axis-aligned MazeWall blocks and fixed start/goal/floorSize.
- core.Simulator: same transition kernel for both algorithms; action physical numerical pair, pose internal, ray scan continuous ranges, step output five tuple. reset(heading) initializes fixed start, zero wheel speeds. Q and SAC must not access simulator private geometry, true pose from info or hidden route. info is for telemetry, not policy input; explicitly extract observation only.
- env.MaplessEnv: Gymnasium adapter; Box low [0,-2.7], high [.23,2.7], float32; 10D normalized observation. reset(seed=..., options={"heading": ...}) uses Gymnasium RNG for uniform heading when none supplied. No new trainer or recording pipeline yet.
- tests/test_mapless_core.py: five fixture tests, actual maze test, Gymnasium fixture checker. Actual maze checker and local integration gate remain pending.

## Dependency graph
core imports dataclasses/pathlib/math/re/numpy only. env imports pathlib/math/numpy/gymnasium/.core. Neither imports legacy, planner, maze_search, old action masks, waypoint or policy. Static AST import audit and random-command integrity check passed; future trainers must undergo separate call graph audit. World remains original (blob 32ce37f62b8f275c6f6777c7f74fd48e598b7885); source comments in world/proto refer to prior experiments and are not the active contract. Legacy Webots entrypoint remains disabled; kinematic surrogate is not Webots physics.
