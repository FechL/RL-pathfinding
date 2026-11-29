"""Gymnasium adapter; same physical action/observation contract for Q and SAC."""
from pathlib import Path
import math
import numpy as np
import gymnasium as gym
from .core import Config, Simulator, read_world, goal_relative, sectors
from .astar import AStarRoute


class MaplessEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, world=None, config=None, *, navigation='mapless', astar_resolution=.1,
                 astar_lookahead=False, astar_clearance=.087, astar_lidar_sectors=5):
        super().__init__()
        config = config or Config()
        world = Path(world) if world is not None else Path(__file__).resolve().parents[3]/'worlds/world.wbt'
        geometry,start,goal = read_world(world)
        self._sim = Simulator(geometry,start,goal,config)
        if navigation not in ('mapless','astar'): raise ValueError('navigation must be mapless or astar')
        self.navigation=navigation
        self.astar_lookahead=bool(astar_lookahead)
        self.astar_clearance=float(astar_clearance)
        self.astar_lidar_sectors=int(astar_lidar_sectors)
        if self.astar_lookahead and navigation!='astar':
            raise ValueError('A* route lookahead requires navigation="astar"')
        if not math.isfinite(self.astar_clearance) or self.astar_clearance<=0:
            raise ValueError('A* clearance must be positive')
        if self.astar_lidar_sectors<5 or (self.astar_lidar_sectors!=5 and navigation!='astar'):
            raise ValueError('Expanded LiDAR sectors require A* navigation and at least five sectors')
        self.route=AStarRoute(geometry,start,goal,resolution=astar_resolution,
                              clearance=self.astar_clearance) if navigation=='astar' else None
        self.action_space = gym.spaces.Box(np.array([0.,-config.w_max],dtype=np.float32),
                                           np.array([config.v_max,config.w_max],dtype=np.float32),dtype=np.float32)
        low=[-1.,-1.,0.]; high=[1.,1.,1.]
        if self.astar_lookahead: low += [-1.,-1.,0.]; high += [1.,1.,1.]
        low += [0.]*self.astar_lidar_sectors+[-1.,-1.]; high += [1.]*(self.astar_lidar_sectors+2)
        self.observation_space = gym.spaces.Box(np.asarray(low,dtype=np.float32),
                                                np.asarray(high,dtype=np.float32),dtype=np.float32)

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
            if self.astar_lookahead: info['lookahead_navigation_subgoal']=self.route.next_waypoint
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
            if self.astar_lookahead: info['lookahead_navigation_subgoal']=self.route.next_waypoint
        return obs,reward,terminated,truncated,info

    def _route_observation(self,observation):
        base=np.asarray(observation,dtype=np.float32)
        d,b=goal_relative(self._sim.pose,self.route.waypoint)
        current=np.array([np.sin(b),np.cos(b),d/self._sim.geometry.diagonal],dtype=np.float32)
        parts=[current]
        if self.astar_lookahead:
            next_d,next_b=goal_relative(self._sim.pose,self.route.next_waypoint)
            parts.append(np.array([np.sin(next_b),np.cos(next_b),next_d/self._sim.geometry.diagonal],dtype=np.float32))
        lidar=sectors(self._sim.raw_scan,self._sim.config,count=self.astar_lidar_sectors)/self._sim.config.lidar_range
        parts.extend([lidar.astype(np.float32),base[-2:]])
        return np.concatenate(parts)

    def state_dict(self):
        result={'simulator':self._sim.state_dict(),'rng':self.np_random.bit_generator.state,
                'navigation':self.navigation,'astar_lookahead':self.astar_lookahead,
                'astar_clearance':self.astar_clearance,'astar_lidar_sectors':self.astar_lidar_sectors}
        if self.route: result['route']=self.route.state_dict()
        return result

    def load_state_dict(self,state):
        self._sim.load_state_dict(state['simulator'])
        self.np_random.bit_generator.state=state['rng']
        if state.get('navigation')!=self.navigation: raise ValueError('Navigation mode does not match checkpoint')
        if state.get('astar_lookahead',False)!=self.astar_lookahead: raise ValueError('A* observation mode does not match checkpoint')
        if not math.isclose(float(state.get('astar_clearance',.087)),self.astar_clearance,abs_tol=1e-9):
            raise ValueError('A* route clearance does not match checkpoint')
        if int(state.get('astar_lidar_sectors',5))!=self.astar_lidar_sectors:
            raise ValueError('A* LiDAR observation mode does not match checkpoint')
        if self.route: self.route.load_state_dict(state['route'])
