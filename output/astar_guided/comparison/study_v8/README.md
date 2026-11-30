# SAC recovery v8 evidence

This fresh SAC condition added a +2 reward per A* route waypoint advance. It is a separate recovery condition and is not pooled with Q-Learning or earlier runs.

## Outcome

- Training: 200,000 environment steps, 195,000 gradient updates; `step_budget`; cumulative wall time 3,210.3 s.
- Frozen benchmark (12 headings, seed 20261129): 0/12 successes, 2 collision episodes, mean 1,837.8 steps and 5.972 m path.
- Frozen held-out (12 headings, seed 20261201): 0/12 successes, 5 collision episodes, mean 1,761.7 steps and 5.678 m path.
- Neither set meets the success criterion of at least 10/12 goals with zero collisions. Episodes stalled at waypoint 7, generally 0.52–0.59 m from it. No success is claimed.

## Evidence

- Training protocol: `configs/mapless/experiment_astar_sac_waypoint_reward_v8.json`
- Training config and stop record: `output/astar_guided/sac/astar_sac_seed42_v8_waypointreward200k/`
- Step telemetry: `telemetry/steps_shards/steps_part01.jsonl.gz` through `steps_part04.jsonl.gz` (50,000 ordered rows each; global steps 1–200,000).
- Evaluation details and summaries: `output/astar_guided/comparison/study_v8/benchmark_12/` and `heldout_12/`.
- Final policy and resume state: `checkpoints/sac_00200000.zip` plus replay/RNG/state files.
- SHA256 `sac_00200000.zip`: `b089ff794feb8f86cfc3d2d778c370b2472d09ea8a03d0c76d010682aa2fe0c3`
- SHA256 `sac_00200000_replay.pkl`: `89a00f3f3841c640e86589e46f74ff17ff58d6a264863b4245e5fd82d208daa3`
- SHA256 `sac_00200000_rng.pkl`: `92677fce5565abeaf63e8c676fa7f1a6aacfd7ae3961bdb3e9593c9b70481e6a`
- SHA256 `sac_00200000_state.json`: `7e2f097bed68e4fcb87d3f69897e6e5716a8bdb21cbe811979c7a7133311a937`
