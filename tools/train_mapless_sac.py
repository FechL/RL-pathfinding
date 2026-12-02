#!/usr/bin/env python3
"""Fresh native-continuous SAC trainer with bounded checkpoints and telemetry."""
import argparse
import hashlib
import json
import pickle
import random
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'controllers/micromouse'))
from mapless.env import MaplessEnv
from mapless.core import Config
from mapless.runtime import Jsonl, process_tree_metrics, process_cpu_percent, run_metadata


class BudgetStop(Exception):
    """Raised only after SB3 has stored the last transition at a rollout boundary."""


class EvidenceCallback(BaseCallback):
    def __init__(self, out, run_id, checkpoint_every, selection_checkpoint_every, wall_cap, rss_cap, prior_elapsed=0., verbose=0):
        super().__init__(verbose); self.out=Path(out); self.run_id=run_id
        self.checkpoint_every=checkpoint_every; self.selection_checkpoint_every=selection_checkpoint_every
        self.wall_cap=wall_cap; self.rss_cap=rss_cap
        self.steps=Jsonl(self.out/'telemetry/steps.jsonl.gz'); self.resources=Jsonl(self.out/'telemetry/resources.jsonl.gz')
        self.episodes=Jsonl(self.out/'telemetry/episodes.jsonl.gz'); self.start=None; self.last_sample=0.; self.last_cpu_ticks=None; self.stop_reason='step_budget'; self.last_checkpoint=0; self.last_selection_checkpoint=0; self.prior_elapsed=float(prior_elapsed)

    def _on_training_start(self):
        self.start=time.monotonic(); self.last_sample=self.start
        self.last_checkpoint=(int(self.num_timesteps)//self.checkpoint_every)*self.checkpoint_every

    def _on_step(self):
        now=time.monotonic(); rss=process_tree_metrics()[0]
        if self.prior_elapsed+now-self.start >= self.wall_cap: self.stop_reason='wall_clock_cap'
        if rss >= self.rss_cap: self.stop_reason='rss_cap'
        infos=self.locals.get('infos',[]); obs=self.locals.get('observations'); actions=self.locals.get('actions')
        rewards=self.locals.get('rewards'); dones=self.locals.get('dones')
        i=infos[0] if infos else {}; step=int(self.num_timesteps)
        row={'run_id':self.run_id,'algorithm':'sac','phase':'training','global_step':step,
            'episode':i.get('episode_index'),'episode_step':i.get('episode_step'),
            'sim_time':i.get('simulation_time'),'pose':i.get('pose'),'goal':i.get('goal'),
            'distance_to_goal':i.get('distance_to_goal'),'bearing_to_goal':i.get('relative_goal_bearing'),
            'navigation':i.get('navigation','mapless'),'route_waypoint_index':i.get('route_waypoint_index'),
            'navigation_subgoal':i.get('navigation_subgoal'),'lookahead_navigation_subgoal':i.get('lookahead_navigation_subgoal'),
            'route_subgoal_distance':i.get('route_subgoal_distance'),
            'route_subgoal_bearing':i.get('route_subgoal_bearing'),
            'route_furthest_waypoint_index':i.get('route_furthest_waypoint_index'),
            'route_recovery_active':i.get('route_recovery_active'),
            'route_recovery_reason':i.get('route_recovery_reason'),
            'route_validated_progress_index':i.get('route_validated_progress_index'),
            'route_advance_reason':i.get('route_advance_reason'),
            'route_advance_from':i.get('route_advance_from'),'route_advance_to':i.get('route_advance_to'),
            'route_transition_clearance_m':i.get('route_transition_clearance_m'),
            'route_recovery_clearance_m':i.get('route_recovery_clearance_m'),
            'lidar_raw':i.get('lidar_raw'),'observation':None if self.model._last_obs is None else np.asarray(self.model._last_obs)[0],
            'action_commanded':i.get('commanded_velocity'),'action_executed':i.get('executed_velocity'),
            'action_policy_normalized':None if actions is None else np.asarray(actions)[0],
            'wheel_velocity':i.get('wheel_velocity'),'reward':None if rewards is None else float(np.asarray(rewards)[0]),
            'reward_terms':i.get('reward_components'),'collision':i.get('collision'),
            'collision_count':i.get('collision_count'),'success':i.get('success'),
            'terminated':i.get('terminated'),'truncated':i.get('truncated'),
            'termination_reason':i.get('termination_reason'),'replay_occupancy':getattr(self.model.replay_buffer,'size',lambda:None)(),
            'gradient_updates':int(self.model._n_updates),
            'actor_loss':self.model.logger.name_to_value.get('train/actor_loss'),
            'critic_loss':self.model.logger.name_to_value.get('train/critic_loss'),
            'entropy_coefficient':float(self.model.log_ent_coef.exp().detach().cpu().item()) if getattr(self.model,'log_ent_coef',None) is not None else float(self.model.ent_coef)}
        self.steps.write(row)
        if i.get('episode'):
            self.episodes.write({'run_id':self.run_id,'algorithm':'sac','phase':'training',**i['episode']})
        if now-self.last_sample>=1.:
            cpu,self.last_cpu_ticks=process_cpu_percent(self.last_cpu_ticks,now-self.last_sample)
            self.resources.write({'global_step':step,'elapsed_wall_seconds':now-self.start,'process_tree_rss_bytes':rss,'process_cpu_percent':cpu})
            self.last_sample=now
        if step-self.last_checkpoint>=self.checkpoint_every: self.pending_checkpoint=True
        return True

    def _on_rollout_end(self):
        # SB3 has now stored this transition and advanced _last_obs; checkpoints are resumable.
        if getattr(self,'pending_checkpoint',False):
            self.save_checkpoint(f'sac_{self.num_timesteps:08d}')
            self.last_checkpoint=self.num_timesteps; self.pending_checkpoint=False
        if (self.selection_checkpoint_every>0 and self.num_timesteps>0
                and self.num_timesteps%self.selection_checkpoint_every==0
                and self.num_timesteps!=self.last_selection_checkpoint):
            self.save_checkpoint(f'selection_{self.num_timesteps:08d}')
            self.last_selection_checkpoint=self.num_timesteps
        if self.stop_reason!='step_budget':
            self.save_checkpoint('final'); self.finish(); raise BudgetStop(self.stop_reason)

    def save_checkpoint(self,name):
        base=self.out/'checkpoints'/name; base.parent.mkdir(parents=True,exist_ok=True)
        self.model.save(str(base)); self.model.save_replay_buffer(str(base)+'_replay.pkl')
        env_state=self.training_env.envs[0].unwrapped.state_dict()
        state={'global_step':int(self.num_timesteps),'environment_rng':env_state['rng']}
        Path(str(base)+'_state.json').write_text(json.dumps(state,indent=2)+'\n')
        with Path(str(base)+'_rng.pkl').open('wb') as f:
            pickle.dump({'numpy':np.random.get_state(),'python':random.getstate(),
                'torch':torch.get_rng_state(),'environment':env_state},f,protocol=5)

    def finish(self):
        self.save_checkpoint('final');
        Path(self.out/'termination.json').write_text(json.dumps({'reason':self.stop_reason,
            'actual_steps':int(self.num_timesteps),'elapsed_wall_seconds':time.monotonic()-self.start,
            'cumulative_wall_seconds':self.prior_elapsed+time.monotonic()-self.start,
            'gradient_updates':int(self.model._n_updates)},indent=2)+'\n')
        self.steps.close(); self.resources.close(); self.episodes.close()

    def _on_training_end(self): self.finish()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,required=True); p.add_argument('--seed',type=int,default=42); p.add_argument('--learning-starts',type=int,default=5_000); p.add_argument('--navigation',choices=['mapless','astar'],default='mapless')
    p.add_argument('--run-id',default=None); p.add_argument('--output',default=None); p.add_argument('--resume',default=None)
    p.add_argument('--checkpoint-every',type=int,default=10_000); p.add_argument('--wall-cap-seconds',type=int,default=14_400); p.add_argument('--rss-cap-gib',type=float,default=4.)
    p.add_argument('--selection-checkpoint-every',type=int,default=None)
    p.add_argument('--protocol-file',default=None)
    a=p.parse_args(); run_id=a.run_id or ('sac_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
    base=ROOT/('output/astar_guided/sac' if a.navigation=='astar' else 'output/mapless/sac')
    out=Path(a.output or base/run_id); out.mkdir(parents=True,exist_ok=True)
    np.random.seed(a.seed); random.seed(a.seed); torch.manual_seed(a.seed)
    protocol=ROOT/a.protocol_file if a.protocol_file else ROOT/('configs/mapless/experiment_astar_v1.json' if a.navigation=='astar' else 'configs/mapless/experiment_v1.json')
    protocol=protocol.resolve()
    if ROOT not in protocol.parents or not protocol.is_file(): raise ValueError('Protocol file must be within the repository')
    protocol_data=json.loads(protocol.read_text())
    selection_checkpoint_every=(a.selection_checkpoint_every if a.selection_checkpoint_every is not None
        else int(protocol_data.get('recovery',{}).get('selection_checkpoint_interval_steps',25_000)))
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
    env_config=Config(heading_alignment_weight=heading_weight,waypoint_progress_bonus=waypoint_bonus)
    env=Monitor(MaplessEnv(config=env_config,navigation=a.navigation,astar_lookahead=lookahead,
                           astar_clearance=clearance,astar_lidar_sectors=lidar_sectors,
                           astar_waypoint_tolerance=waypoint_tolerance,
                           astar_recover_to_visible_waypoint=route_recovery,
                           astar_atomic_waypoint_advance=atomic_advance,
                           astar_transition_clearance=transition_clearance,
                           astar_recovery_clearance=recovery_clearance,
                           astar_observation_profile=observation_profile,
                           training_heading_bias_probability=heading_bias_p,
                           heading_bias_half_width=heading_bias_width))
    config={'algorithm':'stable_baselines3.SAC','navigation':a.navigation,'fresh_training':not bool(a.resume),'seed':a.seed,'requested_steps':a.steps,
        'policy':'MlpPolicy','policy_kwargs':{'net_arch':[256,256]},'learning_starts':a.learning_starts,
        'buffer_size':100_000,'batch_size':256,'learning_rate':3e-4,'gamma':.99,'tau':.005,
        'train_freq':1,'gradient_steps':1,'ent_coef':'auto','env_config':vars(env.env._sim.config),
        'observation_size':int(env.observation_space.shape[0]),'astar_lookahead':lookahead,'astar_clearance_m':clearance,
        'astar_lidar_sector_count':lidar_sectors,'astar_waypoint_tolerance_m':waypoint_tolerance,
        'astar_recover_to_visible_waypoint':route_recovery,'astar_atomic_waypoint_advance':atomic_advance,
        'astar_transition_clearance_m':env.env.route.transition_clearance if a.navigation=='astar' else None,
        'astar_recovery_clearance_m':env.env.route.recovery_clearance if a.navigation=='astar' else None,
        'astar_observation_profile':observation_profile,
        'heading_alignment_weight':heading_weight,
        'waypoint_progress_bonus':waypoint_bonus,
        'training_heading_bias_probability':heading_bias_p,'training_heading_bias_half_width_rad':heading_bias_width,
        'wall_cap_seconds':a.wall_cap_seconds,'rss_cap_bytes':int(a.rss_cap_gib*1024**3)}
    config['selection_checkpoint_interval_steps']=selection_checkpoint_every
    world=ROOT/'worlds/world.wbt'
    config['protocol_file_sha256']=hashlib.sha256(protocol.read_bytes()).hexdigest()
    config['world_file_sha256']=hashlib.sha256(world.read_bytes()).hexdigest()
    commit=__import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    meta=run_metadata(config,run_id,'sac',commit); (out/'config.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    prior_elapsed=0.
    if a.resume:
        model=SAC.load(a.resume,env=env,device='cpu'); replay=str(a.resume).replace('.zip','_replay.pkl')
        previous=Path(a.resume).parent.parent/'termination.json'
        if previous.exists(): prior_elapsed=float(json.loads(previous.read_text()).get('cumulative_wall_seconds',0.))
        if Path(replay).exists(): model.load_replay_buffer(replay)
        rng_path=Path(str(a.resume).replace('.zip','_rng.pkl'))
        if Path(rng_path).exists():
            with Path(rng_path).open('rb') as f: rng=pickle.load(f)
            np.random.set_state(rng['numpy']); random.setstate(rng['python']); torch.set_rng_state(rng['torch'])
            env.env.load_state_dict(rng['environment'])
        callback=EvidenceCallback(out,run_id,a.checkpoint_every,selection_checkpoint_every,a.wall_cap_seconds,int(a.rss_cap_gib*1024**3),prior_elapsed)
        try: model.learn(total_timesteps=a.steps,reset_num_timesteps=False,callback=callback)
        except BudgetStop: pass
    else:
        model=SAC('MlpPolicy',env,learning_starts=config['learning_starts'],buffer_size=config['buffer_size'],
            batch_size=config['batch_size'],learning_rate=config['learning_rate'],gamma=config['gamma'],tau=config['tau'],
            train_freq=config['train_freq'],gradient_steps=config['gradient_steps'],ent_coef='auto',seed=a.seed,
            policy_kwargs=config['policy_kwargs'],verbose=0,device='cpu')
        callback=EvidenceCallback(out,run_id,a.checkpoint_every,selection_checkpoint_every,a.wall_cap_seconds,int(a.rss_cap_gib*1024**3),prior_elapsed)
        try: model.learn(total_timesteps=a.steps,callback=callback)
        except BudgetStop: pass
    env.close(); return 0

if __name__=='__main__': raise SystemExit(main())
