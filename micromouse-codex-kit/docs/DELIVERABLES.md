# Required outputs and acceptance evidence

Use output/mapless/q_learning/<run_id>/, output/mapless/sac/<run_id>/, output/mapless/comparison/<study_id>/; separate smoke and final. Each run has config, data, telemetry, models/checkpoints, graphs, videos, analysis and validation. Run IDs, hashes and source commit link every artifact. Follow GitHub file limits; lossless compression/manifest, no silent omission or unapproved storage.

## Telemetry
Per decision: run, algorithm, seed, phase, episode/global steps, sim/wall time, pose, goal, distance and bearing, raw LiDAR, normalized observation, command and executed v/omega, wheel velocities, reward terms, collision flags/counts, success, terminated/truncated, reason. Q: keys, new/revisit flags, visit counts, table size/entries, before/after Q, TD error, epsilon. SAC: loss/update metrics, entropy coefficient, replay occupancy, gradient updates at actual update interval. RSS and CPU utilization sampled with interval, training throughput, policy/serialized sizes. Per episode summary reconciled to step data. Missing metrics null with reason. Separate training from frozen evaluation and Webots. Preserve interrupted rows and label exclusion.

## Graphs
Q: table growth, unique state/state-action growth, revisit rate, TD error, epsilon, rewards, Q distribution, RSS. SAC: reward, success, actor/critic loss, entropy, replay occupancy, v/omega, collision, RSS. Comparison: reward/success/collision vs matched steps, wall time/throughput, RSS/CPU, policy size, action distribution, duration/path, trajectories. Label units, denominators, sample counts and matched/extended. Do not compare SAC loss directly to tabular TD error or use theoretical dense table as actual RAM.

## Video
Every actual episode (training and evaluation) reconstructed from actual telemetry if direct recording costly. Include maze, robot, goal, LiDAR, trajectory, commands, reward, collisions, episode/step and algorithm metrics; no simulated invented traces. Manifest source hashes, frame-to-step mapping, sampling, playback speed, any missing frames. Make training_comparison.mp4, evaluation_side_by_side.mp4, q_table_growth.mp4, continuous_action_comparison.mp4, trajectory_comparison.mp4 using available real evidence. If video cannot be generated, mark blocked, do not invent.

## Reports
Three standalone Indonesian academic reports: Tabular Q-Learning limited experiment, SAC continuous control, comparative analysis. Each DOCX and PDF. Follow existing report template if available and confirmed, else academic layout. Include title, methodology, formulae, diagrams, actual experiment config and results, traceable figures/tables, limitations and references (Watkins & Dayan 1992, Sutton & Barto 2018, Haarnoja et al. 2018, Tai et al. 2017; verify bibliographic metadata), repo commit, run IDs and verified video links. Render and inspect every page; check completeness and no placeholder. No invented findings; report hypothesis failure honestly. Report historical findings only clearly labeled historical if necessary. No Canva edits in this Goal.

## Final validation
Automated tests, active dependency audit, exact matched budget, frozen eval, telemetry reconciled, all artifacts exist and hashes match, videos decode and frame mapping valid, reports open/render correctly. Final status lists actual outcomes and remaining limitations. Verify GitHub branch/commit metadata and links, or explicit permission blocker. Do not claim success from plan alone.
