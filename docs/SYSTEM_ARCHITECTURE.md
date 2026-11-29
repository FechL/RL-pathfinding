# Stage B — system architecture

Status: transition kernel, Gymnasium adapter and A* route integration implemented and tested; actual A*-guided training, analysis and Webots remain pending.

Latest correction: the active research condition is A*-guided. Insert a shared high-level A* route/subgoal provider before policy observation construction. It supplies current waypoint-relative data to both Q and SAC; it never issues motor commands. The previous mapless implementation and results remain separate and unchanged.

## Data flow
```text
start / goal + shared A* route + seeded reset heading
          |
          v
MaplessEnv.reset / step (Gymnasium, 10D observation with current A* subgoal, 2D Box command)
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
- env.MaplessEnv: Gymnasium adapter; Box low [0,-2.7], high [.23,2.7], float32; 10D normalized observation. A* mode replaces goal-relative bearing/distance with current route-subgoal-relative bearing/distance and shapes common progress reward to that subgoal. Route remains environment-private. Reset uses Gymnasium RNG for uniform heading when none supplied.
- Tests cover original world, A* route safety/determinism, checkpoint resume and Gymnasium checker; 11 pass, plus actual-world `check_env` passes.

## Dependency graph
Core imports standard/numerical libraries. A* depends on shared geometry and never imports policies or outputs motor commands. Active modules do not import legacy `planner.py`, `maze_search`, old action masks or waypoint controller code. World remains original (blob 32ce37f62b8f275c6f6777c7f74fd48e598b7885); kinematic surrogate is not Webots physics.
