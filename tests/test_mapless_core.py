import math
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'controllers/micromouse'))
from mapless.core import Config, Geometry, Simulator, forward, inverse, integrate, motor_step, read_world, sectors


def fixture(tmp_path):
    path = tmp_path/'world.wbt'
    path.write_text('DEF ARENA NavigationArena { floorSize 6 6 cellSize .4 }\n'
                    'DEF MICROMOUSE Micromouse { translation -1 0 0 }\n'
                    'DEF GOAL Pose { translation 1 0 0 }\n'
                    'MazeWall { translation 0 0 0.09\nsize 0.05 1 0.18\nname "wall"\n}\n')
    return path


def test_kinematics_roundtrip_and_arc():
    c=Config()
    wheels=inverse(.15,.8,c)
    np.testing.assert_allclose(forward(wheels,c),[.15,.8])
    np.testing.assert_allclose(integrate([0,0,0],wheels,1,c),
                               [.15/.8*math.sin(.8),.15/.8*(1-math.cos(.8)),.8])
    np.testing.assert_allclose(integrate([0,0,0],inverse(.2,0,c),1,c),[.2,0,0])


def test_motor_response_and_saturation():
    c=Config(); wheels=np.zeros(2)
    for _ in range(100):
        nxt=motor_step([2.,8.],wheels,c)
        assert np.max(np.abs(nxt-wheels)) <= c.acceleration*c.subdt+1e-12
        assert np.max(np.abs(nxt)) <= c.wheel_limit+1e-12
        wheels=nxt


def test_geometry_ray_and_swept_collision(tmp_path):
    geom,start,goal=read_world(fixture(tmp_path)); c=Config()
    assert not geom.free(start,goal,c.radius)
    assert geom.free([-1,.8],[1,.8],c.radius)
    assert not geom.free([-1,0],[-2.99,0],c.radius)
    scan=geom.scan(np.array([-1.,0.,0.]),c)
    assert scan.shape==(128,) and 0 <= scan.min() <= 4
    assert abs(float(sectors(scan,c)[0])-.975)<.002
    # Parallel rays: wall above robot, straight east ray must not hit it.
    g=Geometry([[0,1,.05,.1]],[-3,3,-3,3]); c2=Config(rays=129)
    assert g.scan(np.array([-1.,0.,0.]),c2)[64]==pytest.approx(4.)


def test_reset_and_continuous_observations(tmp_path):
    g,s,t=read_world(fixture(tmp_path)); a=Simulator(g,s,t); b=Simulator(g,s,t)
    o,_=a.reset(.123); p,_=b.reset(.123)
    np.testing.assert_array_equal(o,p)
    assert o.shape==(10,) and o.dtype==np.float32
    for action in ([.123,.234],[.132,-.153],[.146,.392]):
        x=a.step(action); y=b.step(action)
        np.testing.assert_array_equal(x[0],y[0]); assert x[1:4]==y[1:4]
        assert np.all(np.abs(x[0])<=1.) and np.isfinite(x[0]).all()
        assert x[1]==pytest.approx(sum(x[4]['reward_components'].values()))
        assert 'walls' not in x[4] and 'geometry' not in x[4]
    assert np.linalg.norm(a.pose[:2]-s)>0


def test_terminal_collision_goal_and_timeout():
    c=Config(timeout=16.)
    a=Simulator(Geometry([[0,0,.05,1]],[-3,3,-3,3]),[-.2,0],[1,0],c)
    a.reset(0.)
    for _ in range(c.max_steps):
        _,_,term,trunc,info=a.step([.23,0.])
        if term or trunc: break
    assert term and not trunc and info['collision'] and info['collision_count']==1
    assert a.pose[0]<-.025-c.radius-c.margin
    with pytest.raises(RuntimeError): a.step([0.,0.])
    b=Simulator(Geometry([],[-3,3,-3,3]),[-.2,0],[.2,0],c); b.reset(0.)
    for _ in range(c.max_steps):
        _,_,term,trunc,info=b.step([.23,0.])
        if term or trunc: break
    assert term and not trunc and info['success'] and not info['collision']
    d=Simulator(Geometry([],[-3,3,-3,3]),[-1,0],[1,0],Config(timeout=.32)); d.reset(0.)
    assert d.step([0.,0.])[2:4]==(False,False)
    assert d.step([0.,0.])[2:4]==(False,True)
    with pytest.raises(ValueError): d.reset(float('nan'))
    d.reset(0.)
    with pytest.raises(ValueError): d.step([2.,0.])


def test_heading_alignment_reward_guides_turn_without_motor_override():
    geom=Geometry([],[-3,3,-3,3])
    sim=Simulator(geom,[-1.,0.],[1.,0.],Config(heading_alignment_weight=2.))
    sim.reset(math.pi)
    _,reward,term,trunc,info=sim.step([0.,-1.])
    assert not term and not trunc
    assert info['reward_components']['heading_alignment']>0
    assert reward==pytest.approx(sum(info['reward_components'].values()))
    assert info['commanded_velocity'].tolist()==[0.,-1.]


def test_actual_world_if_available():
    path=ROOT/'worlds/world.wbt'
    if not path.exists(): pytest.skip('Full repository world not mounted in local test runtime')
    geom,start,goal=read_world(path)
    assert len(geom.low)==217
    assert start==(-3.,-3.) and goal==(2.8,2.8)
    sim=Simulator(geom,start,goal)
    for heading in np.linspace(-math.pi,math.pi,12,endpoint=False):
        obs,info=sim.reset(float(heading)); assert obs.shape==(10,)
        assert np.isfinite(obs).all() and info['lidar_raw'].shape==(128,)


def test_gymnasium_adapter_if_available(tmp_path):
    gym=pytest.importorskip('gymnasium')
    from gymnasium.utils.env_checker import check_env
    from mapless.env import MaplessEnv
    env=MaplessEnv(fixture(tmp_path),Config(timeout=.32))
    check_env(env,skip_render_check=True)
    obs,_=env.reset(seed=42); obs2,_=env.reset(seed=42)
    np.testing.assert_array_equal(obs,obs2)
    assert env.action_space.shape==(2,) and env.observation_space.contains(obs)
    env.close()
