#!/usr/bin/env python3
"""Frozen policy evaluation on shared, pre-generated reset headings."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'controllers/micromouse'))
from mapless.env import MaplessEnv
from mapless.core import Config
from mapless.q_agent import SparseQAgent
from mapless.runtime import Jsonl, canonical_hash


def evaluate(algo, checkpoint, headings, out, label, navigation, astar_lookahead=False, astar_clearance=.087, heading_alignment_weight=0., astar_lidar_sectors=5, heading_bias_probability=0., heading_bias_width=0., waypoint_progress_bonus=0., astar_waypoint_tolerance=.2, astar_recover_to_visible_waypoint=False, astar_atomic_waypoint_advance=False, astar_transition_clearance=None, astar_recovery_clearance=None, astar_observation_profile='legacy_v1'):
    env=MaplessEnv(config=Config(heading_alignment_weight=heading_alignment_weight,waypoint_progress_bonus=waypoint_progress_bonus),navigation=navigation,
        astar_lookahead=astar_lookahead,astar_clearance=astar_clearance,astar_lidar_sectors=astar_lidar_sectors,
        astar_waypoint_tolerance=astar_waypoint_tolerance,
        astar_recover_to_visible_waypoint=astar_recover_to_visible_waypoint,
        astar_atomic_waypoint_advance=astar_atomic_waypoint_advance,
        astar_transition_clearance=astar_transition_clearance,
        astar_recovery_clearance=astar_recovery_clearance,
        astar_observation_profile=astar_observation_profile,
        training_heading_bias_probability=heading_bias_probability,
        heading_bias_half_width=heading_bias_width)
    episodes=Jsonl(out/f'{algo}_{label}_episodes.jsonl.gz'); steps=Jsonl(out/f'{algo}_{label}_steps.jsonl.gz')
    policy=SparseQAgent.load(checkpoint) if algo=='q_learning' else SAC.load(checkpoint,device='cpu')
    totals=[]
    for episode,heading in enumerate(headings):
        obs,_=env.reset(seed=episode,options={'heading':float(heading)}); ret=0.; length=0; done=False
        while not done:
            if algo=='q_learning': action,qm=policy.act(obs,explore=False)
            else: action,_=policy.predict(obs,deterministic=True); qm={}
            nxt,reward,terminated,truncated,info=env.step(action); done=terminated or truncated
            row={'algorithm':algo,'phase':'frozen_evaluation','checkpoint':str(checkpoint),'checkpoint_label':label,
                'episode':episode,'episode_step':length+1,'global_step':None,'sim_time':info['simulation_time'],
                'heading':float(heading),'pose':info['pose'],'goal':info['goal'],'distance_to_goal':info['distance_to_goal'],
                'bearing_to_goal':info['relative_goal_bearing'],'route_subgoal_distance':info.get('route_subgoal_distance'),
                'route_subgoal_bearing':info.get('route_subgoal_bearing'),'lidar_raw':info['lidar_raw'],'observation':obs,
                'navigation':info.get('navigation','mapless'),'route_waypoint_index':info.get('route_waypoint_index'),
                'navigation_subgoal':info.get('navigation_subgoal'),
                'lookahead_navigation_subgoal':info.get('lookahead_navigation_subgoal'),
                'route_furthest_waypoint_index':info.get('route_furthest_waypoint_index'),
                'route_recovery_active':info.get('route_recovery_active'),
                'route_recovery_reason':info.get('route_recovery_reason'),
                'route_validated_progress_index':info.get('route_validated_progress_index'),
                'route_advance_reason':info.get('route_advance_reason'),
                'route_advance_from':info.get('route_advance_from'),'route_advance_to':info.get('route_advance_to'),
                'route_transition_clearance_m':info.get('route_transition_clearance_m'),
                'route_recovery_clearance_m':info.get('route_recovery_clearance_m'),
                'route_observation_profile':astar_observation_profile,
                'path_length':info['path_length'],
                'action_commanded':info['commanded_velocity'],'action_executed':info['executed_velocity'],
                'wheel_velocity':info['wheel_velocity'],'reward':reward,'reward_terms':info['reward_components'],
                'collision':info['collision'],'collision_count':info['collision_count'],'success':info['success'],
                'terminated':terminated,'truncated':truncated,'termination_reason':info['termination_reason'],**qm}
            steps.write(row); ret+=reward; length+=1; obs=nxt
        summary={'algorithm':algo,'phase':'frozen_evaluation','checkpoint_label':label,'episode':episode,
            'heading':float(heading),'steps':length,'return':ret,'success':bool(info['success']),
            'collision':bool(info['collision']),'collision_count':int(info['collision_count']),
            'termination_reason':info['termination_reason'],'path_length':float(info['path_length']),
            'duration_simulated_seconds':float(info['simulation_time'])}
        episodes.write(summary); totals.append(summary)
    episodes.close(); steps.close(); env.close()
    summary={'algorithm':algo,'checkpoint_label':label,'episodes':len(totals),
        'successes':sum(x['success'] for x in totals),'success_rate':sum(x['success'] for x in totals)/len(totals),
        'collision_episodes':sum(x['collision'] for x in totals),'mean_return':float(np.mean([x['return'] for x in totals])),
        'mean_steps':float(np.mean([x['steps'] for x in totals])),'mean_path_length':float(np.mean([x['path_length'] for x in totals]))}
    (out/f'{algo}_{label}_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


def main():
    p=argparse.ArgumentParser(); p.add_argument('--q-checkpoint',default=None); p.add_argument('--sac-checkpoint',required=True)
    p.add_argument('--output',required=True); p.add_argument('--study-id',default=time.strftime('study_%Y%m%d_%H%M%S'))
    p.add_argument('--headings-seed',type=int,default=20261129); p.add_argument('--episodes',type=int,default=12); p.add_argument('--label',default='matched'); p.add_argument('--navigation',choices=['mapless','astar'],default='mapless')
    p.add_argument('--protocol-file',default=None)
    a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    protocol=ROOT/a.protocol_file if a.protocol_file else ROOT/('configs/mapless/experiment_astar_v1.json' if a.navigation=='astar' else 'configs/mapless/experiment_v1.json')
    protocol=protocol.resolve()
    if ROOT not in protocol.parents or not protocol.is_file(): raise ValueError('Protocol file must be within the repository')
    protocol_data=json.loads(protocol.read_text())
    lookahead=bool(protocol_data.get('navigation',{}).get('include_next_waypoint_lookahead',False))
    clearance=float(protocol_data.get('navigation',{}).get('clearance_m',.087))
    waypoint_tolerance=float(protocol_data.get('navigation',{}).get('waypoint_tolerance_m',.2))
    route_recovery=bool(protocol_data.get('navigation',{}).get('recover_to_visible_previous_waypoint',False))
    atomic_advance=bool(protocol_data.get('navigation',{}).get('atomic_waypoint_advance',False))
    transition_clearance=protocol_data.get('navigation',{}).get('waypoint_transition_clearance_m')
    recovery_clearance=protocol_data.get('navigation',{}).get('recovery_visibility_clearance_m')
    observation_profile=str(protocol_data.get('navigation',{}).get('observation_profile','legacy_v1'))
    lidar_sectors=int(protocol_data.get('navigation',{}).get('lidar_sector_count',5))
    heading_bias_p=float(protocol_data.get('navigation',{}).get('training_heading_bias_probability',0.))
    heading_bias_width=float(protocol_data.get('navigation',{}).get('training_heading_bias_half_width_rad',0.))
    heading_weight=float(protocol_data.get('environment',{}).get('heading_alignment_weight',0.))
    waypoint_bonus=float(protocol_data.get('environment',{}).get('waypoint_progress_bonus',0.))
    headings=np.random.default_rng(a.headings_seed).uniform(-np.pi,np.pi,size=a.episodes).tolist()
    manifest={'study_id':a.study_id,'navigation':a.navigation,'headings_seed':a.headings_seed,'headings_radians':headings,
        'headings_sha256':canonical_hash(headings),'episode_count':a.episodes,'frozen':True,
        'protocol_file':str(protocol.relative_to(ROOT)),'protocol_file_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest(),
        'astar_lookahead':lookahead,'astar_clearance_m':clearance,
        'astar_lidar_sector_count':lidar_sectors,'astar_waypoint_tolerance_m':waypoint_tolerance,
        'astar_recover_to_visible_waypoint':route_recovery,
        'astar_atomic_waypoint_advance':atomic_advance,
        'astar_transition_clearance_m':transition_clearance,
        'astar_recovery_clearance_m':recovery_clearance,
        'astar_observation_profile':observation_profile,
        'heading_alignment_weight':heading_weight,
        'training_heading_bias_probability':heading_bias_p,'training_heading_bias_half_width_rad':heading_bias_width,
        'waypoint_progress_bonus':waypoint_bonus,
        'evaluation_heading_mode':'explicit frozen headings; training curriculum is bypassed'}
    (out/'evaluation_config.json').write_text(json.dumps(manifest,indent=2)+'\n')
    result={'reset_manifest':manifest,'sac':evaluate('sac',a.sac_checkpoint,headings,out,a.label,a.navigation,
        lookahead,clearance,heading_weight,lidar_sectors,heading_bias_p,heading_bias_width,waypoint_bonus,waypoint_tolerance,route_recovery,atomic_advance,transition_clearance,recovery_clearance,observation_profile)}
    if a.q_checkpoint: result['q_learning']=evaluate('q_learning',a.q_checkpoint,headings,out,a.label,a.navigation,
        lookahead,clearance,heading_weight,lidar_sectors,heading_bias_p,heading_bias_width,waypoint_bonus,waypoint_tolerance,route_recovery,atomic_advance,transition_clearance,recovery_clearance,observation_profile)
    (out/'paired_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    return 0

if __name__=='__main__': raise SystemExit(main())
