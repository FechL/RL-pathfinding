# SAC v11 visible-waypoint recovery

Fresh SAC training used the shared A* route and the v11 recovery rule: when the active route waypoint was occluded, A* temporarily selected the nearest earlier visible waypoint. SAC alone selected continuous motor commands.

## Training

- Protocol: `configs/mapless/experiment_astar_sac_visible_waypoint_recovery_v11.json`.
- Run: `astar_sac_seed42_v11_visible_recovery_200k`.
- Training reached exactly 200,000 environment steps and 195,000 gradient updates; stop reason `step_budget`.
- Elapsed wall time: 3,421.72 s. Peak sampled process-tree RSS: 437,424,128 bytes.
- The four ordered step telemetry shards contain 50,000 rows each and cover global steps 1–200,000. Final policy, replay buffer, RNG and environment state are included in the run checkpoint directory.

## Frozen diagnostics

All sets below contain four headings and are diagnostics, not final acceptance evaluations.

| Checkpoint | Success | Collision episodes | Mean path |
|---|---:|---:|---:|
| 20k | 0/4 | 4 | 2.910 m |
| 30k | 0/4 | 4 | 3.663 m |
| 50k | 0/4 | 4 | 5.654 m |
| 100k | 0/4 | 4 | 12.540 m |
| 150k | 0/4 | 4 | Three episodes about 3.25 m; one 10.925 m |

The checkpoint 100k episodes all collided at waypoint 32. The later checkpoint regressed on three of the same diagnostic headings.

## Final evaluation status

The frozen 12-heading benchmark and 12-heading held-out evaluations were started after training but interrupted before completion. Their partial logs are excluded from this publication; they do not support a success rate. SAC success has not been established. Resume with complete frozen evaluations before making a final claim.

Completed diagnostic telemetry is stored in `checkpoint20k_diagnostic_4/`, `checkpoint30k_diagnostic_4/`, `checkpoint50k_diagnostic_4/`, `checkpoint100k_diagnostic_4/`, and `checkpoint150k_diagnostic_4/`. The 1,000-step training smoke and two-heading evaluator smoke are in `smoke_2/`.
