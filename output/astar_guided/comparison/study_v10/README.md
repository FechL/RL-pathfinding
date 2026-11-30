# SAC recovery v10: partial diagnostic

This fresh SAC condition fixed A* waypoint compression so every consecutive compressed waypoint segment passed swept clearance (0.15 m) and stayed within 0.4 m of raw-path arc length. It was stopped at checkpoint 100,000 after a reproducible off-route recovery problem was found. It is not a final experiment and is not pooled with other conditions.

## Observed results

- 20k diagnostic, 4 headings: 0/4 successes, 4 collision episodes; mean path 2.222 m.
- 30k diagnostic, 4 headings: 0/4 successes, 0 collisions, all timeout; mean path 4.544 m.
- 50k diagnostic, 4 headings: 0/4 successes, 0 collisions, all timeout; deterministic policy outputs were near zero at waypoint 7; mean path 2.394 m.
- 100k diagnostic, 4 headings: 0/4 successes, 0 collisions, all timeout; mean path 4.272 m. Final poses clustered near waypoint 7 while current waypoint 9 and the next targets were occluded by walls; waypoint 7 remained visible.
- Training had 105,963 observed step rows. The last resumable checkpoint is 100,000 steps / 95,000 gradient updates. The 5,963 rows after that checkpoint are kept separately and excluded from checkpoint accounting.

## Preserved evidence

- Protocol: `configs/mapless/experiment_astar_sac_safe_waypoints_v10.json`.
- Run config, stop record and checkpoint: `output/astar_guided/sac/astar_sac_seed42_v10_safe_waypoints_200k/`.
- Checkpoint-accounted telemetry: `telemetry/steps_shards/steps_part01.jsonl.gz` (1–50,000) and `steps_part02.jsonl.gz` (50,001–100,000).
- Uncheckpointed tail: `telemetry/uncheckpointed_tail.jsonl.gz` (100,001–105,963), excluded from training counters.
- Four-heading diagnostics: `checkpoint20k_diagnostic_4/`, `checkpoint30k_diagnostic_4/`, `checkpoint50k_diagnostic_4/`, and `checkpoint100k_diagnostic_4/`.
- No SAC success is claimed.
