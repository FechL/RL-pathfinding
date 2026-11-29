# Decisions — canonical user corrections

CONFIRMED: Only Q-table vs SAC. Q training limited, no requirement to finish or converge. SAC matched plus extended. Fully numerical continuous robot observation and action domain; no named discrete motion primitives. No DFS or external route planner; only goal, start, sensors and physics. Preserve old evidence separately. Compare training, table growth, resource use, navigation. Real telemetry, videos, three reports. Use user's authorized GitHub account rafli5131; preserve truthful attribution. Do not merge master during this work.

SUPERSEDED: Q vs Double DQN as main study, coarse state categories, 6 motion IDs, DFS-based waypoint control, route replay. Historical experiments are not deleted or reused as new data.

PROPOSED DEFAULTS: exact budget and evaluation thresholds in EXPERIMENT_PROTOCOL.md. These are editable before Goal launch; they were not dictated by the lecturer. Freeze after smoke, no tuning to force a result. Baseline physics constants and arena must be verified against actual world.

UNKNOWN: newest remote HEAD at execution time, current local GitHub write access, training runtime, whether SAC can solve maze, resource capacity. Resolve through audit and execution.

Precedence: latest explicit user correction > this scope + research spec + protocol for numeric limits > implementation plan > historical code/reports. Actual tests/data determine implementation status. Record conflicts and resolution. Never invent evidence.
