#!/usr/bin/env python3
"""R0-only geometric feasibility diagnostic; never used for policy training/eval."""
import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "controllers/micromouse"))
from mapless.core import Config, goal_relative
from mapless.env import MaplessEnv


def run(headings, output, protocol_data=None):
    output.mkdir(parents=True, exist_ok=False)
    nav = (protocol_data or {}).get("navigation", {})
    ecfg = (protocol_data or {}).get("environment", {})
    clearance = float(nav.get("clearance_m", 0.15))
    tolerance = float(nav.get("waypoint_tolerance_m", 0.2))
    lidar_sectors = int(nav.get("lidar_sector_count", 16))
    route_recovery = bool(nav.get("recover_to_visible_previous_waypoint", True))
    atomic_advance = bool(nav.get("atomic_waypoint_advance", False))
    transition_clearance = nav.get("waypoint_transition_clearance_m")
    recovery_clearance = nav.get("recovery_visibility_clearance_m")
    env = MaplessEnv(
        config=Config(heading_alignment_weight=float(ecfg.get("heading_alignment_weight", 2.0)),
                      waypoint_progress_bonus=float(ecfg.get("waypoint_progress_bonus", 2.0))),
        navigation="astar", astar_lookahead=bool(nav.get("include_next_waypoint_lookahead", True)),
        astar_clearance=clearance, astar_lidar_sectors=lidar_sectors,
        astar_waypoint_tolerance=tolerance,
        astar_recover_to_visible_waypoint=route_recovery,
        astar_atomic_waypoint_advance=atomic_advance,
        astar_transition_clearance=transition_clearance,
        astar_recovery_clearance=recovery_clearance,
        astar_observation_profile=str(nav.get("observation_profile", "legacy_v1")),
        training_heading_bias_probability=0.75,
        heading_bias_half_width=math.pi / 6,
    )
    episodes = []
    step_path = output / "tracking_diagnostic_steps.jsonl.gz"
    ep_path = output / "tracking_diagnostic_episodes.jsonl.gz"
    with gzip.open(step_path, "wt", encoding="utf-8") as sf, gzip.open(ep_path, "wt", encoding="utf-8") as ef:
        for ep, heading in enumerate(headings):
            obs, info = env.reset(seed=ep, options={"heading": float(heading)})
            done = False
            steps = 0
            while not done:
                # Diagnostic-only proportional heading/speed tracker. SAC is not loaded,
                # no generated actions or trajectories enter training or evaluation.
                # Read current state before acting. `info` is the previous
                # transition's return and becomes stale immediately after a
                # target switch.
                d, bearing = goal_relative(env._sim.pose, env.route.waypoint)
                d, bearing = float(d), float(bearing)
                # Rotate in place for sharp corners to avoid cutting through a
                # wall while the shared route subgoal changes direction.
                if abs(bearing) > 0.45:
                    v = 0.0
                else:
                    v = 0.23 * min(1.0, d / 0.30) * max(0.0, math.cos(bearing))
                omega = float(np.clip(2.5 * bearing, -2.7, 2.7))
                obs, reward, terminated, truncated, info = env.step(np.array([v, omega], dtype=np.float32))
                done = bool(terminated or truncated)
                steps += 1
                row = {
                    "episode": ep, "episode_step": steps, "heading": float(heading),
                    "pose": info["pose"].tolist(), "goal": info["goal"].tolist(),
                    "distance_to_goal": info["distance_to_goal"],
                    "route_waypoint_index": info.get("route_waypoint_index"),
                    "route_furthest_waypoint_index": info.get("route_furthest_waypoint_index"),
                    "route_subgoal_distance": info.get("route_subgoal_distance"),
                    "route_subgoal_bearing": info.get("route_subgoal_bearing"),
                    "route_recovery_active": info.get("route_recovery_active"),
                    "action_diagnostic_only": [v, omega],
                    "action_executed": info["executed_velocity"].tolist(),
                    "wheel_velocity": info["wheel_velocity"].tolist(),
                    "lidar_raw": info["lidar_raw"].tolist(),
                    "collision": info["collision"], "success": info["success"],
                    "terminated": terminated, "truncated": truncated,
                    "termination_reason": info["termination_reason"],
                    "simulation_time": info["simulation_time"],
                }
                sf.write(json.dumps(row, separators=(",", ":")) + "\n")
            summary = {
                "episode": ep, "heading": float(heading), "steps": steps,
                "success": bool(info["success"]), "collision": bool(info["collision"]),
                "collision_count": int(info["collision_count"]),
                "termination_reason": info["termination_reason"],
                "distance_to_goal": float(info["distance_to_goal"]),
                "route_waypoint_index": info.get("route_waypoint_index"),
                "route_furthest_waypoint_index": info.get("route_furthest_waypoint_index"),
                "path_length_m": float(info["path_length"]),
                "simulation_time_s": float(info["simulation_time"]),
            }
            episodes.append(summary)
            ef.write(json.dumps(summary, separators=(",", ":")) + "\n")
    env.close()
    manifest = {
        "diagnostic_only": True,
        "purpose": "Establish physical route feasibility; this controller is excluded from learned training/evaluation and all policy claims.",
        "maze": "worlds/world.wbt (original)",
        "controller": "diagnostic bounded heading/speed tracking of shared A* subgoal; rotate in place if |bearing|>0.45 rad, else v=0.23*min(1,d/0.30)*max(0,cos(bearing)); omega=clip(2.5*bearing,-2.7,2.7)",
        "protocol_file": str(protocol_data.get("protocol_id")) if protocol_data else "v11 recovery settings",
        "route_clearance_m": clearance,
        "waypoint_tolerance_m": tolerance,
        "atomic_waypoint_advance": atomic_advance,
        "transition_clearance_m": env.route.transition_clearance,
        "recovery_clearance_m": env.route.recovery_clearance,
        "timeout_s": 300,
        "headings": [float(x) for x in headings],
        "episodes": len(episodes),
        "successes": sum(e["success"] for e in episodes),
        "collision_episodes": sum(e["collision"] for e in episodes),
        "episodes_summary": episodes,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headings", required=True, help="JSON evaluation_config.json containing frozen headings")
    parser.add_argument("--output", required=True)
    parser.add_argument("--protocol-file", help="Optional frozen protocol to diagnose route transitions")
    args = parser.parse_args()
    data = json.loads(Path(args.headings).read_text())
    if data.get("frozen") is not True or len(data.get("headings_radians", [])) != 12:
        raise ValueError("Expected a frozen 12-heading manifest")
    protocol_data=json.loads((ROOT/args.protocol_file).read_text()) if args.protocol_file else None
    run(data["headings_radians"], Path(args.output), protocol_data)


if __name__ == "__main__":
    main()
