#!/usr/bin/env python3
"""Bounded sparse numerical tabular Q run on the shared Gymnasium environment."""
import argparse
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'controllers/micromouse'))
from mapless.env import MaplessEnv
from mapless.q_agent import SparseQAgent
from mapless.runtime import Jsonl, process_tree_metrics, process_cpu_percent, run_metadata


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--navigation',choices=['mapless','astar'],default='mapless')
    p.add_argument('--run-id', default=None)
    p.add_argument('--output', default=None)
    p.add_argument('--resume', default=None)
    p.add_argument('--checkpoint-every', type=int, default=10_000)
    p.add_argument('--wall-cap-seconds', type=int, default=1800)
    p.add_argument('--rss-cap-gib', type=float, default=2.)
    a = p.parse_args()
    run_id = a.run_id or ('q_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
    base=ROOT/('output/astar_guided/q_learning' if a.navigation=='astar' else 'output/mapless/q_learning')
    out = Path(a.output or base/run_id); out.mkdir(parents=True, exist_ok=True)
    env = MaplessEnv(navigation=a.navigation); obs,_ = env.reset(seed=a.seed)
    agent = SparseQAgent(env.action_space.low, env.action_space.high, seed=a.seed)
    prior_elapsed=0.; episodes=0; episode_return=0.; episode_step=0
    if a.resume:
        agent = SparseQAgent.load(a.resume)
        obs,_ = env.reset(seed=agent.seed)
        prior=Path(a.resume).parent.parent/'termination.json'
        if prior.exists(): prior_elapsed=float(json.loads(prior.read_text()).get('cumulative_wall_seconds',0.))
        state_path=Path(a.resume).with_suffix('.env.json')
        if state_path.exists():
            state=json.loads(state_path.read_text()); env.load_state_dict(state['environment']); obs=np.asarray(state['observation'],np.float32)
            episodes=int(state['episodes']); episode_return=float(state['episode_return']); episode_step=int(state['episode_step'])
    config = {'algorithm':'sparse_tabular_q','navigation':a.navigation,'seed':agent.seed,'requested_steps':a.steps,
        'candidate_count':len(agent.actions),'action_bank_sha256':agent.action_bank_sha256,
        'state_precision_decimal':agent.precision,'alpha':agent.alpha,'gamma':agent.gamma,
        'epsilon_start':agent.epsilon_start,'epsilon_end':agent.epsilon_end,
        'epsilon_decay_steps':agent.epsilon_decay_steps,'initial_q':agent.initial_q,
        'env_config':vars(env._sim.config), 'wall_cap_seconds':a.wall_cap_seconds,
            'rss_cap_bytes':int(a.rss_cap_gib*1024**3),'prior_wall_seconds':prior_elapsed}
    protocol=ROOT/('configs/mapless/experiment_astar_v1.json' if a.navigation=='astar' else 'configs/mapless/experiment_v1.json'); world=ROOT/'worlds/world.wbt'
    config['protocol_file_sha256']=hashlib.sha256(protocol.read_bytes()).hexdigest()
    config['world_file_sha256']=hashlib.sha256(world.read_bytes()).hexdigest()
    meta = run_metadata(config, run_id, 'q_learning', __import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    (out/'config.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    steps = Jsonl(out/'telemetry/steps.jsonl.gz'); samples = Jsonl(out/'telemetry/resources.jsonl.gz'); episode_log=Jsonl(out/'telemetry/episodes.jsonl.gz')
    started=time.monotonic(); last_sample=started; last_cpu_ticks=None; stop='step_budget'
    def checkpoint(path):
        agent.save(path)
        state={'environment':env.state_dict(),'observation':obs.tolist(),'episodes':episodes,
            'episode_return':episode_return,'episode_step':episode_step}
        Path(path).with_suffix('.env.json').write_text(json.dumps(state,indent=2)+'\n')
    try:
        target=agent.steps+a.steps
        while agent.steps < target:
            now=time.monotonic()
            if prior_elapsed+now-started >= a.wall_cap_seconds: stop='wall_clock_cap'; break
            rss=process_tree_metrics()[0]
            if rss >= config['rss_cap_bytes']: stop='rss_cap'; break
            if now-last_sample >= 1.:
                cpu,last_cpu_ticks=process_cpu_percent(last_cpu_ticks,now-last_sample)
                samples.write({'global_step':agent.steps,'elapsed_wall_seconds':now-started,'process_tree_rss_bytes':rss,'process_cpu_percent':cpu})
                last_sample=now
            action, qinfo=agent.act(obs)
            next_obs,reward,terminated,truncated,info=env.step(action)
            update=agent.update(obs,qinfo['action_index'],reward,next_obs,terminated)
            episode_return+=reward; episode_step+=1
            steps.write({'run_id':run_id,'algorithm':'q_learning','phase':'training','global_step':agent.steps,
                'episode':episodes,'episode_step':episode_step,'sim_time':info['simulation_time'],
                'pose':info['pose'],'goal':info['goal'],'distance_to_goal':info['distance_to_goal'],
                'bearing_to_goal':info['relative_goal_bearing'],'navigation':info.get('navigation','mapless'),
                'route_waypoint_index':info.get('route_waypoint_index'),'navigation_subgoal':info.get('navigation_subgoal'),
                'route_subgoal_distance':info.get('route_subgoal_distance'),'route_subgoal_bearing':info.get('route_subgoal_bearing'),
                'lidar_raw':info['lidar_raw'],
                'observation':obs,'action_commanded':info['commanded_velocity'],'action_executed':info['executed_velocity'],
                'wheel_velocity':info['wheel_velocity'],'reward':reward,'reward_terms':info['reward_components'],
                'collision':info['collision'],'collision_count':info['collision_count'],'success':info['success'],
                'terminated':terminated,'truncated':truncated,'termination_reason':info['termination_reason'],
                'state_key':qinfo['state_key'],'action_index':qinfo['action_index'],'epsilon':qinfo['epsilon'],
                'new_state':qinfo['new_state'],'sparse_value_array_bytes':len(agent.table)*len(agent.actions)*4,
                'visit_array_bytes':len(agent.visits)*len(agent.actions)*4,
                'q_before':update['q_before'],'q_after':update['q_after'],'td_error':update['td_error'],
                'table_entries':update['table_entries'],'unique_states':update['unique_states'],
                'unique_state_actions':update['unique_state_actions'],'state_action_visits':qinfo['state_action_visits']})
            obs=next_obs
            if terminated or truncated:
                summary={'run_id':run_id,'algorithm':'q_learning','phase':'training','episode':episodes,
                    'steps':episode_step,'return':episode_return,'success':info['success'],'collision':info['collision'],
                    'termination_reason':info['termination_reason'],'path_length':info['path_length']}
                episode_log.write(summary)
                episodes+=1; episode_step=0; episode_return=0.; obs,_=env.reset()
            if agent.steps % a.checkpoint_every == 0: checkpoint(out/f'checkpoints/q_{agent.steps:08d}.pkl')
        checkpoint(out/'checkpoints/final.pkl')
    except KeyboardInterrupt:
        stop='interrupted'; checkpoint(out/'checkpoints/interrupted.pkl')
        raise
    finally:
        elapsed=time.monotonic()-started
        (out/'termination.json').write_text(json.dumps({'reason':stop,'actual_steps':agent.steps,'elapsed_wall_seconds':elapsed,'cumulative_wall_seconds':prior_elapsed+elapsed,'episodes_completed':episodes},indent=2)+'\n')
        steps.close(); samples.close(); episode_log.close(); env.close()
    return 0


if __name__=='__main__': raise SystemExit(main())
