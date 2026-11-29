# Experiment protocol — bounded autonomous execution

**PROPOSED LOCAL DEFAULTS** (not lecturer-mandated or previously confirmed). User may edit before sending GOAL.txt. Starting the Goal chooses these caps; use no paid compute or cloud purchases. After smoke, freeze exact environment/agent settings, config SHA, hardware and criterion in run metadata. Reduce resource requirements if hardware cannot support them, log reason; do not exceed caps without user approval. Never modify criteria to manufacture the desired outcome.

| Setting | Default cap / rule |
|---|---|
| Primary training seed | 42 (one seed; no cross-seed generalization claim) |
| Q steps | 100,000 maximum |
| Q training wall clock | 30 minutes maximum, cumulative across resumes |
| Q process tree RSS | 2 GiB maximum |
| SAC steps | 500,000 total maximum, including matched segment |
| SAC training wall clock | 4 hours maximum, cumulative across resumes |
| SAC process tree RSS | 4 GiB maximum, or lower safe machine limit |
| Smoke | Up to 2,000 env steps per algorithm, separate artifacts; no final evidence |
| Checkpoint | Every 10,000 steps, exact Q matched step, and before safe stop |
| Evaluation | 12 paired reset conditions, frozen policies; independent evaluation RNG, no updates |
| Timeout | 300 seconds simulated per episode (verify world settings) |
| Extended success criterion | At least 10/12 goal successes with zero collision events across 12 trials, at a scheduled checkpoint |
| Extended checks | Every 50,000 steps after matched segment, plus final/cap checkpoint; stop on criterion or cap |
| Overall working time | Proposed max 6 hours local elapsed compute/task processing per run cycle (not wall time promise); checkpoint and report incomplete if exceeded |

Use an unambiguous memory monitor (RSS process tree sampling, record interval and possible shared pages) and safe stop margin. Report actual sampling, elapsed vs sim time and stop reason. Apply the same instrumentation to both. Do not exceed machine capacity. Avoid destructive system changes. On runtime/usage interruption, resume only within cumulative budgets.

## Shared environment
Use same geometry, goal/start, reset distribution, observation normalization, action bounds, kinematics, collision semantics, reward, dt, termination/truncation. Verify historical constants in actual code. Use only goal + sensor observations; no hidden map features, geodesic reward, planner, route replay, pretrained demonstrations or hidden steering. Geometry inside simulator only. If observation includes action history for smoothness or partial observability, both methods get identical information. Freeze these decisions before final training.

## Tabular baseline
High-precision numerical state keys (starting proposal: normalized float32 keys rounded to 4 decimal places; exact chosen precision logged). Finite, seeded numeric action bank sampled from the feasible Box (starting proposal: 64 candidates, include mathematically valid zero if appropriate, no named motions). Record bank/hash, dtype, epsilon, alpha/gamma, initial Q, tie breaking, unseen key behavior. Do not claim exact maximization over continuous domain. Sparse table; no dense allocation. Track observed state/action counts, revisit denominator, bytes and RSS. Budget stop is not proof of impossibility. If Q reaches goal, report it.

## SAC
Use fresh SAC standard implementation with native continuous Box actions, no expert warm-start. Save policy/critics/optimizer/replay and RNG/counters as supported; verify resume equivalence and disclose any limitation. One uninterrupted run or validated resume with exact checkpoint at actual Q steps. Freeze and evaluate at matched step; then extended separately. If SAC cannot reach exact matched step due cap, compare only checkpoints genuinely shared, or mark matched comparison unavailable; never interpolate to manufacture a result. Do not continue past extended criterion or cap.

## Evaluation and analysis
Pre-generate 12 paired reset conditions (e.g. fixed start, headings sampled from separate seeds 0–11); validate feasible resets, freeze list and hash. Use same seeds/initial poses/timeouts for both; no update, no epsilon exploration (seeded tie handling for Q), deterministic actor for SAC. Record successes, collisions, durations including failed runs and successful subset; keep counts/denominators. If using evaluation to stop extended training, explicitly label it as selection evaluation, and run a separate held-out frozen test set when feasible within caps. Never present selection results as independent generalization. Report single maze/seed limits.

Record learning curves against actual env steps and wall clock. At shared budget compare sample efficiency, state/revisit, reward, collision, path and resource cost; extended SAC separate. Neural network parameter size is fixed for a fixed architecture; replay and training RSS are not. Dense theoretical table growth is a theoretical extrapolation, not measured sparse storage. TD error and SAC loss have different definitions. No fake CPU/RAM/latency values. If using Webots, validate separately with exact final policy and separate provenance; do not conflate physics and kinematic simulator.
