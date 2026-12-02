# Decisions — canonical user corrections

## Latest correction (2026-11-29)
The active study now uses A* for high-level navigation and keeps Tabular Q-Learning vs SAC as the learned low-level motion controllers. A* supplies the same route and current subgoal to both; it does not choose or smooth motor actions. This overrides earlier bans on A*, planners, waypoints, and external routes. The active condition is A*-guided, not mapless. Existing mapless runs remain a distinct exploratory study and are never pooled with A*-guided outcomes.

CONFIRMED: Only Q-table vs SAC as learned methods. Q training limited, no requirement to finish or converge. SAC matched plus extended. Fully numerical continuous robot observation and action domain; no named discrete motion primitives. A* gives both methods identical high-level route subgoals; the RL policy remains responsible for each continuous motor command. Preserve old evidence separately. Compare training, table growth, resource use, navigation. Real telemetry, videos, three reports. Use user's authorized GitHub account rafli5131; preserve truthful attribution. Do not merge master during this work.

SUPERSEDED: Q vs Double DQN as main study, coarse state categories, 6 motion IDs, DFS navigation, route replay. Historical experiments are not deleted or reused as new data. The earlier mapless-only scope is superseded for the new A*-guided condition; mapless outputs stay separate.

PROPOSED DEFAULTS: exact budget and evaluation thresholds in EXPERIMENT_PROTOCOL.md. These are editable before Goal launch; they were not dictated by the lecturer. Freeze after smoke, no tuning to force a result. Baseline physics constants and arena must be verified against actual world.

UNKNOWN: newest remote HEAD at execution time, current local GitHub write access, training runtime, whether SAC can solve maze, resource capacity. Resolve through audit and execution.

Precedence: latest explicit user correction > this scope + research spec + protocol for numeric limits > implementation plan > historical code/reports. Actual tests/data determine implementation status. Record conflicts and resolution. Never invent evidence.
