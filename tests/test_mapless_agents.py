import sys
from pathlib import Path

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'controllers/micromouse'))
from mapless.q_agent import SparseQAgent
from mapless.env import MaplessEnv
from mapless.astar import AStarRoute
from mapless.core import read_world


def test_sparse_q_updates_and_terminal_bootstrap(tmp_path):
    env=MaplessEnv(); obs,_=env.reset(seed=17)
    q=SparseQAgent(env.action_space.low,env.action_space.high,seed=17,candidates=8)
    action,meta=q.act(obs)
    next_obs,reward,term,trunc,_=env.step(action)
    result=q.update(obs,meta['action_index'],reward,next_obs,term)
    assert np.isfinite(result['td_error']) and result['unique_states']>=1
    before=q.values(q.key(next_obs)).copy()
    q.update(next_obs,0,1.,next_obs,True)
    np.testing.assert_allclose(q.values(q.key(next_obs))[0],.15)
    assert len(q.actions)==8 and q.actions.shape==(8,2)
    path=q.save(tmp_path/'checkpoint.pkl'); loaded=SparseQAgent.load(path)
    assert loaded.steps==q.steps and loaded.action_bank_sha256==q.action_bank_sha256
    np.testing.assert_array_equal(loaded.actions,q.actions)
    assert loaded.act(obs)[1]['action_index']==q.act(obs)[1]['action_index']
    env.close()


def test_q_agent_uses_finite_numeric_continuous_candidates():
    q=SparseQAgent([0.,-2.7],[.23,2.7],seed=42,candidates=64)
    assert np.all(q.actions>=np.array([0.,-2.7])) and np.all(q.actions<=np.array([.23,2.7]))
    assert np.unique(q.actions,axis=0).shape[0]>60
    assert q.actions.dtype==np.float32


def test_sparse_q_supports_scaled_26d_route_observation_checkpoint(tmp_path):
    q=SparseQAgent([0.,-2.7],[.23,2.7],seed=27,candidates=8,observation_size=26)
    obs=np.linspace(0.,1.,26,dtype=np.float32)
    action,meta=q.act(obs)
    nxt=obs.copy(); nxt[6]=.1
    q.update(obs,meta['action_index'],.25,nxt,False)
    path=q.save(tmp_path/'q26.pkl'); clone=SparseQAgent.load(path)
    assert clone.observation_size==26
    assert clone.act(obs)[1]['action_index']==q.act(obs)[1]['action_index']
    with pytest.raises(ValueError,match='26D'):
        clone.key(np.zeros(10,dtype=np.float32))


def test_environment_checkpoint_resume_exact_transition():
    a=MaplessEnv(); obs,_=a.reset(seed=51); a.step(np.array([.1,.3],np.float32))
    state=a.state_dict(); b=MaplessEnv(); b.reset(seed=99); b.load_state_dict(state)
    action=np.array([.12,-.2],np.float32)
    ax=a.step(action); bx=b.step(action)
    np.testing.assert_array_equal(ax[0],bx[0])
    assert ax[1:4]==bx[1:4]
    assert ax[4]['distance_to_goal']==bx[4]['distance_to_goal']
    a.close(); b.close()


def test_astar_route_is_deterministic_safe_and_shared():
    geom,start,goal=read_world(ROOT/'worlds/world.wbt')
    route_a=AStarRoute(geom,start,goal); route_b=AStarRoute(geom,start,goal)
    np.testing.assert_array_equal(route_a.path,route_b.path)
    assert np.allclose(route_a.path[0],start) and np.allclose(route_a.path[-1],goal)
    assert all(geom.free(a,b,route_a.clearance) for a,b in zip(route_a.path,route_a.path[1:]))
    env_a=MaplessEnv(navigation='astar'); env_b=MaplessEnv(navigation='astar')
    obs_a,info_a=env_a.reset(seed=7,options={'heading':.2}); obs_b,info_b=env_b.reset(seed=99,options={'heading':.2})
    np.testing.assert_array_equal(obs_a,obs_b)
    np.testing.assert_array_equal(info_a['navigation_subgoal'],info_b['navigation_subgoal'])
    assert info_a['navigation']=='astar'
    state=env_a.state_dict(); env_b.load_state_dict(state)
    aa=env_a.step(np.array([.08,.1],np.float32)); bb=env_b.step(np.array([.08,.1],np.float32))
    np.testing.assert_array_equal(aa[0],bb[0]); assert aa[1:4]==bb[1:4]
    env_a.close(); env_b.close()


def test_astar_lookahead_features_and_checkpoint_schema():
    env=MaplessEnv(navigation='astar',astar_lookahead=True)
    obs,info=env.reset(seed=71,options={'heading':.3})
    assert obs.shape==(13,) and env.observation_space.contains(obs)
    assert info['lookahead_navigation_subgoal'].shape==(2,)
    d=np.linalg.norm(info['lookahead_navigation_subgoal']-info['pose'][:2])
    assert obs[5]==np.float32(d/env._sim.geometry.diagonal)
    state=env.state_dict()
    compatible=MaplessEnv(navigation='astar',astar_lookahead=True)
    compatible.reset(seed=8); compatible.load_state_dict(state)
    next_obs,*_=compatible.step(np.array([.08,.1],np.float32))
    assert next_obs.shape==(13,) and np.isfinite(next_obs).all()
    incompatible=MaplessEnv(navigation='astar')
    incompatible.reset(seed=9)
    with pytest.raises(ValueError,match='observation mode'):
        incompatible.load_state_dict(state)
    wider_clearance=MaplessEnv(navigation='astar',astar_lookahead=True,astar_clearance=.15)
    wider_clearance.reset(seed=10)
    assert wider_clearance.route.clearance==pytest.approx(.15)
    with pytest.raises(ValueError,match='clearance'):
        wider_clearance.load_state_dict(state)
    env.close(); compatible.close(); incompatible.close(); wider_clearance.close()


def test_astar_high_resolution_lidar_observation():
    env=MaplessEnv(navigation='astar',astar_lookahead=True,astar_clearance=.15,astar_lidar_sectors=16)
    obs,_=env.reset(seed=83,options={'heading':-.4})
    assert obs.shape==(24,) and env.observation_space.contains(obs)
    assert np.all((obs[6:22]>=0.) & (obs[6:22]<=1.))
    state=env.state_dict()
    compatible=MaplessEnv(navigation='astar',astar_lookahead=True,astar_clearance=.15,astar_lidar_sectors=16)
    compatible.reset(seed=5); compatible.load_state_dict(state)
    next_obs,*_=compatible.step(np.array([.06,.2],np.float32))
    assert next_obs.shape==(24,) and np.isfinite(next_obs).all()
    incompatible=MaplessEnv(navigation='astar',astar_lookahead=True,astar_clearance=.15,astar_lidar_sectors=5)
    incompatible.reset(seed=5)
    with pytest.raises(ValueError,match='LiDAR observation mode'):
        incompatible.load_state_dict(state)
    env.close(); compatible.close(); incompatible.close()


def test_training_heading_curriculum_and_explicit_evaluation_heading():
    env=MaplessEnv(navigation='astar',training_heading_bias_probability=1.,heading_bias_half_width=0.)
    obs,info=env.reset(seed=91)
    target=info['navigation_subgoal']; pose=info['pose']
    expected=np.arctan2(target[1]-pose[1],target[0]-pose[0])
    assert pose[2]==pytest.approx(expected)
    explicit=.37
    _,info=env.reset(seed=92,options={'heading':explicit})
    assert info['pose'][2]==pytest.approx(explicit)
    env.close()


def test_astar_waypoint_progress_bonus_rewards_route_advance():
    from mapless.core import Config
    env=MaplessEnv(config=Config(waypoint_progress_bonus=2.),navigation='astar')
    env.reset(seed=17,options={'heading':0.})
    env._sim.pose[:2]=env.route.waypoint
    env._sim.raw_scan=env._sim.geometry.scan(env._sim.pose,env._sim.config)
    _,reward,terminated,truncated,info=env.step(np.array([0.,0.],np.float32))
    assert not terminated and not truncated
    assert info['route_waypoint_index']==2
    assert info['reward_components']['waypoint_progress']==pytest.approx(2.)
    assert reward==pytest.approx(sum(info['reward_components'].values()))
    assert info['episode_return']==pytest.approx(reward)
    env.close()


def test_astar_waypoint_tolerance_can_skip_unreachable_close_subgoal():
    strict=MaplessEnv(navigation='astar',astar_waypoint_tolerance=.2)
    buffered=MaplessEnv(navigation='astar',astar_waypoint_tolerance=.55)
    _,strict_info=strict.reset(seed=31,options={'heading':0.})
    _,buffered_info=buffered.reset(seed=31,options={'heading':0.})
    assert strict_info['route_waypoint_index']==1
    assert buffered_info['route_waypoint_index']==2
    assert strict_info['route_length']==pytest.approx(buffered_info['route_length'])
    strict.close(); buffered.close()


def test_astar_compressed_waypoints_are_swept_clear_and_locally_reachable():
    env=MaplessEnv(navigation='astar',astar_clearance=.15,astar_lidar_sectors=16)
    points=env.route.waypoints
    lengths=[]
    for a,b in zip(points,points[1:]):
        assert env._sim.geometry.free(a,b,.15)
        lengths.append(float(np.linalg.norm(b-a)))
    assert max(lengths)<=.4+1e-9
    env.close()


def test_astar_route_recovers_to_previous_visible_subgoal_after_deviation():
    env=MaplessEnv(navigation='astar',astar_clearance=.15,astar_lidar_sectors=16,
                   astar_recover_to_visible_waypoint=True)
    env.route.waypoint_index=9
    env.route.furthest_waypoint_index=9
    pose=np.array([-2.48,-1.38])
    assert not env._sim.geometry.free(pose,env.route.waypoints[9],.15)
    assert env._sim.geometry.free(pose,env.route.waypoints[7],.15)
    env.route.recover_to_visible_waypoint(pose)
    assert env.route.waypoint_index==7
    assert env.route.furthest_waypoint_index==9
    assert env.route.recovery_active
    state=env.route.state_dict()
    clone=MaplessEnv(navigation='astar',astar_clearance=.15,astar_lidar_sectors=16,
                     astar_recover_to_visible_waypoint=True)
    clone.route.load_state_dict(state)
    assert clone.route.waypoint_index==7
    assert clone.route.furthest_waypoint_index==9
    env.close(); clone.close()


def test_atomic_waypoint_advance_is_single_and_requires_swept_reachability(monkeypatch):
    env=MaplessEnv(navigation='astar',astar_clearance=.15,astar_atomic_waypoint_advance=True,
                   astar_waypoint_tolerance=.1,astar_transition_clearance=.09)
    route=env.route
    route.waypoints=np.array([[-3.,-3.],[-2.9,-3.],[-2.8,-3.],[-2.7,-3.]])
    route.waypoint_index=1; route.furthest_waypoint_index=1; route.validated_progress_index=0
    route.advance(np.array([-2.9,-3.]))
    assert route.waypoint_index==2  # one validated arrival, never multi-skips
    assert route.validated_progress_index==1
    original=route.geometry.free
    def block_next(start,end,clearance):
        if np.allclose(end,route.waypoints[route.waypoint_index+1]) and clearance==pytest.approx(.09):
            return False
        return original(start,end,clearance)
    monkeypatch.setattr(route.geometry,'free',block_next)
    route.waypoint_index=1; route.validated_progress_index=0
    route.advance(np.array([-2.9,-3.]))
    assert route.waypoint_index==1
    assert route.validated_progress_index==0
    assert route.last_advance_reason=='next_target_not_swept_reachable'
    env.close()


def test_atomic_waypoint_bonus_is_monotone_after_recovery_and_reset():
    from mapless.core import Config
    env=MaplessEnv(config=Config(waypoint_progress_bonus=2.),navigation='astar',
        astar_clearance=.15,astar_lidar_sectors=16,astar_waypoint_tolerance=.1,
        astar_recover_to_visible_waypoint=True,astar_atomic_waypoint_advance=True,
        astar_transition_clearance=.09,astar_recovery_clearance=.09)
    env.reset(seed=13,options={'heading':0.})
    env.route.waypoint_index=9; env.route.furthest_waypoint_index=9
    env.route.validated_progress_index=9
    pose=np.array([-2.48,-1.38])
    env.route.recover_to_visible_waypoint(pose)
    assert env.route.waypoint_index==7
    env._sim.pose[:2]=env.route.waypoints[7]
    env._sim.raw_scan=env._sim.geometry.scan(env._sim.pose,env._sim.config)
    _,reward,terminated,truncated,info=env.step(np.array([0.,0.],np.float32))
    assert not terminated and not truncated
    assert info['route_waypoint_index']==8
    assert info['route_validated_progress_index']==9
    assert info['reward_components']['waypoint_progress']==pytest.approx(0.)
    assert reward==pytest.approx(sum(info['reward_components'].values()))
    # A genuine, previously uncredited physical arrival earns once.
    env.route.waypoint_index=1; env.route.validated_progress_index=0
    env._sim.pose[:2]=env.route.waypoints[1]
    env._sim.raw_scan=env._sim.geometry.scan(env._sim.pose,env._sim.config)
    _,_,_,_,earned=env.step(np.array([0.,0.],np.float32))
    assert earned['route_validated_progress_index']==1
    assert earned['reward_components']['waypoint_progress']==pytest.approx(2.)
    env.reset(seed=14,options={'heading':0.})
    assert env.route.validated_progress_index==0
    env.close()


def test_terminal_collision_never_advances_or_rewards_waypoint(monkeypatch):
    from mapless.core import Config
    env=MaplessEnv(config=Config(waypoint_progress_bonus=2.),navigation='astar',
        astar_waypoint_tolerance=.1,astar_atomic_waypoint_advance=True,astar_transition_clearance=.09)
    env.reset(seed=4,options={'heading':0.})
    env._sim.pose[:2]=env.route.waypoint
    env._sim.raw_scan=env._sim.geometry.scan(env._sim.pose,env._sim.config)
    def collision_step(action,progress_target=None):
        info=env._sim.info()
        info.update(commanded_velocity=np.asarray(action),executed_velocity=np.zeros(2),
            active_substeps=0,reward_components={'collision':-100.},progress_distance_before=0.,
            progress_distance_after=0.,collision=True,collision_count=1,success=False,
            terminated=True,truncated=False,termination_reason='collision')
        return env._sim.observation(),-100.,True,False,info
    monkeypatch.setattr(env._sim,'step',collision_step)
    before=env.route.waypoint_index
    _,reward,terminated,_,info=env.step(np.array([0.,0.],np.float32))
    assert terminated and info['route_waypoint_index']==before
    assert info['route_advance_reason']=='terminal_transition_no_progress'
    assert info['reward_components']['waypoint_progress']==pytest.approx(0.)
    assert reward==pytest.approx(-100.)
    env.close()


def test_recovery_scaled_observation_conditioning_and_progress_state():
    from mapless.core import goal_relative, sectors
    env=MaplessEnv(navigation='astar',astar_lookahead=True,astar_clearance=.15,
        astar_lidar_sectors=16,astar_waypoint_tolerance=.1,
        astar_atomic_waypoint_advance=True,astar_transition_clearance=.09,
        astar_recovery_clearance=.09,astar_observation_profile='recovery_scaled_v1')
    obs,info=env.reset(seed=24,options={'heading':0.})
    assert obs.shape==(26,) and env.observation_space.shape==(26,)
    assert env.observation_space.contains(obs)
    d,_=goal_relative(info['pose'],env.route.waypoint)
    next_d,_=goal_relative(info['pose'],env.route.next_waypoint)
    assert obs[2]==pytest.approx(d/(d+.4))
    assert obs[5]==pytest.approx(next_d/(next_d+.4))
    assert obs[6]==pytest.approx(0.) and obs[7]==pytest.approx(0.)
    raw=sectors(info['lidar_raw'],env._sim.config,count=16)
    np.testing.assert_allclose(obs[8:24],raw/(raw+.24))
    env.route.validated_progress_index=5; env.route.recovery_active=True
    next_obs=env._route_observation(env._sim.observation())
    assert next_obs[6]==pytest.approx(5/(len(env.route.waypoints)-1))
    assert next_obs[7]==pytest.approx(1.)
    state=env.state_dict()
    clone=MaplessEnv(navigation='astar',astar_lookahead=True,astar_clearance=.15,
        astar_lidar_sectors=16,astar_waypoint_tolerance=.1,
        astar_atomic_waypoint_advance=True,astar_transition_clearance=.09,
        astar_recovery_clearance=.09,astar_observation_profile='recovery_scaled_v1')
    clone.reset(seed=2); clone.load_state_dict(state)
    assert clone.route.validated_progress_index==5
    incompatible=MaplessEnv(navigation='astar',astar_lookahead=True,astar_clearance=.15,
        astar_lidar_sectors=16,astar_waypoint_tolerance=.1,
        astar_atomic_waypoint_advance=True,astar_transition_clearance=.09,
        astar_recovery_clearance=.09)
    incompatible.reset(seed=3)
    with pytest.raises(ValueError,match='observation profile'):
        incompatible.load_state_dict(state)
    env.close(); clone.close(); incompatible.close()
