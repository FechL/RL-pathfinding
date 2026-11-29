"""Gymnasium adapter; same physical action/observation contract for Q and SAC."""
from pathlib import Path
import math
import numpy as np
import gymnasium as gym
from .core import Config, Simulator, read_world, goal_relative
from .astar import AStarRoute


class MaplessEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, world=None, config=None, *, navigation='mapless', astar_resolution=.1):
        super().__init__()
        config = config or Config()
        world = Path(world) if world is not None else Path(__file__).resolve().parents[3]/'worlds/world.wbt'
        geometry,start,goal = read_world(world)
        self._sim = Simulator(geometry,start,goal,config)
        if navigation not in ('mapless','astar'): raise ValueError('navigation must be mapless or astar')
        self.navigation=navigation
        self.route=AStarRoute(geometry,start,goal,resolution=astar_resolution) if navigation=='astar' else None
        self.action_space = gym.spaces.Box(np.array([0.,-config.w_max],dtype=np.float32),
                                           np.array([config.v_max,config.w_max],dtype=np.float32),dtype=np.float32)
        self.observation_space = gym.spaces.Box(np.array([-1.,-1.,0.,0.,0.,0.,0.,0.,-1.,-1.],dtype=np.float32),
                                                np.ones(10,dtype=np.float32),dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if set(options)-{'heading'}:
            raise ValueError('Only heading reset option supported; fixed start and goal')
        heading = float(options['heading']) if 'heading' in options else float(self.np_random.uniform(-math.pi,math.pi))
        obs,info=self._sim.reset(heading)
        if self.route:
            self.route.waypoint_index=1 if len(self.route.waypoints)>1 else 0
            self.route.advance(self._sim.pose[:2])
            obs=self._route_observation(obs)
            subgoal_d,subgoal_b=goal_relative(self._sim.pose,self.route.waypoint)
            info.update(navigation='astar',route_waypoint_index=self.route.waypoint_index,
                navigation_subgoal=self.route.waypoint.copy(),route_subgoal_distance=subgoal_d,
                route_subgoal_bearing=subgoal_b,route_length=float(sum(np.linalg.norm(b-a) for a,b in zip(self.route.path,self.route.path[1:]))))
        return obs,info

    def step(self, action):
        target=self.route.waypoint if self.route else None
        obs,reward,terminated,truncated,info=self._sim.step(action,progress_target=target)
        if self.route:
            self.route.advance(self._sim.pose[:2]); obs=self._route_observation(obs)
            subgoal_d,subgoal_b=goal_relative(self._sim.pose,self.route.waypoint)
            info.update(navigation='astar',route_waypoint_index=self.route.waypoint_index,
                navigation_subgoal=self.route.waypoint.copy(),route_subgoal_distance=subgoal_d,
                route_subgoal_bearing=subgoal_b,progress_distance_before=info['progress_distance_before'],
                progress_distance_after=info['progress_distance_after'])
        return obs,reward,terminated,truncated,info

    def _route_observation(self,observation):
        out=np.asarray(observation,dtype=np.float32).copy()
        d,b=goal_relative(self._sim.pose,self.route.waypoint)
        out[0]=np.sin(b); out[1]=np.cos(b); out[2]=d/self._sim.geometry.diagonal
        return out

    def state_dict(self):
        result={'simulator':self._sim.state_dict(),'rng':self.np_random.bit_generator.state,'navigation':self.navigation}
        if self.route: result['route']=self.route.state_dict()
        return result

    def load_state_dict(self,state):
        self._sim.load_state_dict(state['simulator'])
        self.np_random.bit_generator.state=state['rng']
        if state.get('navigation')!=self.navigation: raise ValueError('Navigation mode does not match checkpoint')
        if self.route: self.route.load_state_dict(state['route'])
