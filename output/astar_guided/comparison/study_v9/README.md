# SAC recovery v9: partial diagnostic

This fresh SAC condition raised the route waypoint advance tolerance from 0.2 m to 0.55 m based on v8's waypoint-7 stall. It was stopped at the 60,000-step resumable checkpoint after a geometry audit exposed unsafe compressed route segments. It is not a final experiment and is not pooled with other conditions.

## Observed results

- Training had 61,873 valid step rows when stopped. Checkpoint `sac_00060000` is the last complete resumable state (60,000 environment steps, 55,000 gradient updates). The 1,873 subsequent rows are preserved separately and excluded from checkpoint accounting.
- 20k diagnostic: 0/4 successes, 3 collisions, 1 timeout; mean path 1.336 m.
- 30k diagnostic: 0/4 successes or collisions, 4 timeouts; mean path 4.275 m.
- 50k diagnostic: 0/4 successes or collisions, 4 timeouts at route waypoint 3; mean path 5.209 m.
- Geometry audit: 19 of 36 consecutive compressed waypoint segments were not swept-clear at 0.15 m clearance. This made the waypoint target geometrically unreachable by a straight segment at several corners and invalidated continuing this recovery condition.

## Preserved evidence

- Protocol: `configs/mapless/experiment_astar_sac_tolerance055_v9.json`.
- Run config, stop record, and resumable checkpoint: `output/astar_guided/sac/astar_sac_seed42_v9_tolerance055_200k/`.
- Ordered checkpoint-accounted training telemetry: `telemetry/steps_shards/steps_part01.jsonl.gz` (steps 1–50,000) and `steps_part02.jsonl.gz` (50,001–60,000).
- Post-checkpoint telemetry excluded from counters: `telemetry/uncheckpointed_tail.jsonl.gz` (steps 60,001–61,873).
- Four-heading diagnostics: `checkpoint20k_diagnostic_4/`, `checkpoint30k_diagnostic_4/`, and `checkpoint50k_diagnostic_4/`.
- Evaluation outcomes are diagnostics only. No SAC success is claimed.
