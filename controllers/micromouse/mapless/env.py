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
                 astar_lookahead=False, astar_clearance=.087, astar_lidar_sectors=5,
                 astar_waypoint_tolerance=.2,
                 astar_recover_to_visible_waypoint=False,
                 astar_atomic_waypoint_advance=False,
                 astar_transition_clearance=None,
                 astar_recovery_clearance=None,
                 astar_observation_profile='legacy_v1',
                 training_heading_bias_probability=0., heading_bias_half_width=0.):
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
        self.astar_waypoint_tolerance=float(astar_waypoint_tolerance)
        self.astar_recover_to_visible_waypoint=bool(astar_recover_to_visible_waypoint)
        self.astar_atomic_waypoint_advance=bool(astar_atomic_waypoint_advance)
        self.astar_transition_clearance=(None if astar_transition_clearance is None else float(astar_transition_clearance))
        self.astar_recovery_clearance=(None if astar_recovery_clearance is None else float(astar_recovery_clearance))
        if astar_observation_profile not in ('legacy_v1','recovery_scaled_v1'):
            raise ValueError('Unknown A* observation profile')
        if astar_observation_profile!='legacy_v1' and navigation!='astar':
            raise ValueError('Recovery observation profile requires A* navigation')
        self.astar_observation_profile=astar_observation_profile
        self.training_heading_bias_probability=float(training_heading_bias_probability)
        self.heading_bias_half_width=float(heading_bias_half_width)
        if self.astar_lookahead and navigation!='astar':
            raise ValueError('A* route lookahead requires navigation="astar"')
        if not math.isfinite(self.astar_clearance) or self.astar_clearance<=0:
            raise ValueError('A* clearance must be positive')
        if not math.isfinite(self.astar_waypoint_tolerance) or self.astar_waypoint_tolerance<=0:
            raise ValueError('A* waypoint tolerance must be positive')
        if self.astar_lidar_sectors<5 or (self.astar_lidar_sectors!=5 and navigation!='astar'):
            raise ValueError('Expanded LiDAR sectors require A* navigation and at least five sectors')
        if not 0.<=self.training_heading_bias_probability<=1. or not 0.<=self.heading_bias_half_width<=math.pi:
            raise ValueError('Invalid training heading curriculum')
        if self.training_heading_bias_probability and navigation!='astar':
            raise ValueError('Training heading curriculum requires A* navigation')
        self.route=AStarRoute(geometry,start,goal,resolution=astar_resolution,
                              clearance=self.astar_clearance,
                              waypoint_tolerance=self.astar_waypoint_tolerance,
                              recover_to_visible_previous_waypoint=self.astar_recover_to_visible_waypoint,
                              atomic_waypoint_advance=self.astar_atomic_waypoint_advance,
                              transition_clearance=self.astar_transition_clearance,
                              recovery_clearance=self.astar_recovery_clearance) if navigation=='astar' else None
        self.action_space = gym.spaces.Box(np.array([0.,-config.w_max],dtype=np.float32),
                                           np.array([config.v_max,config.w_max],dtype=np.float32),dtype=np.float32)
        low=[-1.,-1.,0.]; high=[1.,1.,1.]
        if self.astar_lookahead: low += [-1.,-1.,0.]; high += [1.,1.,1.]
        if self.astar_observation_profile=='recovery_scaled_v1':
            low += [0.,0.]; high += [1.,1.]
        low += [0.]*self.astar_lidar_sectors+[-1.,-1.]; high += [1.]*(self.astar_lidar_sectors+2)
        self.observation_space = gym.spaces.Box(np.asarray(low,dtype=np.float32),
                                                np.asarray(high,dtype=np.float32),dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if set(options)-{'heading'}:
            raise ValueError('Only heading reset option supported; fixed start and goal')
        if self.route:
            self.route.waypoint_index=1 if len(self.route.waypoints)>1 else 0
            self.route.furthest_waypoint_index=self.route.waypoint_index
            self.route.validated_progress_index=0
            self.route.recovery_active=False
        if 'heading' in options:
            heading=float(options['heading'])
        elif self.route and self.np_random.random()<self.training_heading_bias_probability:
            dx,dy=self.route.waypoint-self._sim.start
            route_heading=math.atan2(dy,dx)
            heading=route_heading+float(self.np_random.uniform(-self.heading_bias_half_width,self.heading_bias_half_width))
        else:
            heading=float(self.np_random.uniform(-math.pi,math.pi))
        obs,info=self._sim.reset(heading)
        if self.route:
            self.route.advance(self._sim.pose[:2])
            self.route.recover_to_visible_waypoint(self._sim.pose[:2])
            obs=self._route_observation(obs)
            subgoal_d,subgoal_b=goal_relative(self._sim.pose,self.route.waypoint)
            info.update(navigation='astar',route_waypoint_index=self.route.waypoint_index,
                navigation_subgoal=self.route.waypoint.copy(),route_subgoal_distance=subgoal_d,
                route_subgoal_bearing=subgoal_b,route_length=float(sum(np.linalg.norm(b-a) for a,b in zip(self.route.path,self.route.path[1:]))))
            info.update(route_furthest_waypoint_index=self.route.furthest_waypoint_index,
                        route_recovery_active=self.route.recovery_active,
                        route_recovery_reason=self.route.last_recovery_reason,
                        route_validated_progress_index=self.route.validated_progress_index,
                        route_advance_reason='reset',route_advance_from=self.route.waypoint_index,
                        route_advance_to=self.route.waypoint_index,
                        route_transition_clearance_m=self.route.transition_clearance,
                        route_recovery_clearance_m=self.route.recovery_clearance)
            if self.astar_lookahead: info['lookahead_navigation_subgoal']=self.route.next_waypoint
        return obs,info

    def step(self, action):
        if self.route: self.route.recover_to_visible_waypoint(self._sim.pose[:2])
        target=self.route.waypoint if self.route else None
        waypoint_index_before=self.route.waypoint_index if self.route else 0
        validated_progress_before=self.route.validated_progress_index if self.route else 0
        obs,reward,terminated,truncated,info=self._sim.step(action,progress_target=target)
        if self.route:
            if terminated or truncated:
                # A terminal transition cannot claim route progress. In
                # particular, a collision at a waypoint must not earn a bonus.
                self.route.last_advance_from=self.route.waypoint_index
                self.route.last_advance_to=self.route.waypoint_index
                self.route.last_advance_reason='terminal_transition_no_progress'
            else:
                self.route.advance(self._sim.pose[:2])
                self.route.recover_to_visible_waypoint(self._sim.pose[:2])
            obs=self._route_observation(obs)
            if self.astar_atomic_waypoint_advance:
                waypoint_count=max(0,self.route.validated_progress_index-validated_progress_before)
            else:
                waypoint_count=max(0,self.route.waypoint_index-waypoint_index_before)
            waypoint_bonus=waypoint_count*self._sim.config.waypoint_progress_bonus
            reward+=waypoint_bonus
            self._sim.episode_return+=waypoint_bonus
            info['reward_components']['waypoint_progress']=waypoint_bonus
            info['episode_return']=self._sim.episode_return
            subgoal_d,subgoal_b=goal_relative(self._sim.pose,self.route.waypoint)
            info.update(navigation='astar',route_waypoint_index=self.route.waypoint_index,
                navigation_subgoal=self.route.waypoint.copy(),route_subgoal_distance=subgoal_d,
                route_subgoal_bearing=subgoal_b,progress_distance_before=info['progress_distance_before'],
                progress_distance_after=info['progress_distance_after'],
                route_furthest_waypoint_index=self.route.furthest_waypoint_index,
                route_recovery_active=self.route.recovery_active,
                route_recovery_reason=self.route.last_recovery_reason,
                route_validated_progress_index=self.route.validated_progress_index,
                route_advance_reason=self.route.last_advance_reason,
                route_advance_from=self.route.last_advance_from,
                route_advance_to=self.route.last_advance_to,
                route_transition_clearance_m=self.route.transition_clearance,
                route_recovery_clearance_m=self.route.recovery_clearance)
            if self.astar_lookahead: info['lookahead_navigation_subgoal']=self.route.next_waypoint
        return obs,reward,terminated,truncated,info

    def _route_observation(self,observation):
        base=np.asarray(observation,dtype=np.float32)
        d,b=goal_relative(self._sim.pose,self.route.waypoint)
        scale_distance=lambda value: value/(value+0.4)
        current_distance=scale_distance(d) if self.astar_observation_profile=='recovery_scaled_v1' else d/self._sim.geometry.diagonal
        current=np.array([np.sin(b),np.cos(b),current_distance],dtype=np.float32)
        parts=[current]
        if self.astar_lookahead:
            next_d,next_b=goal_relative(self._sim.pose,self.route.next_waypoint)
            next_distance=scale_distance(next_d) if self.astar_observation_profile=='recovery_scaled_v1' else next_d/self._sim.geometry.diagonal
            parts.append(np.array([np.sin(next_b),np.cos(next_b),next_distance],dtype=np.float32))
        if self.astar_observation_profile=='recovery_scaled_v1':
            progress=self.route.validated_progress_index/max(1,len(self.route.waypoints)-1)
            parts.append(np.array([progress,float(self.route.recovery_active)],dtype=np.float32))
            lidar=sectors(self._sim.raw_scan,self._sim.config,count=self.astar_lidar_sectors)
            lidar=lidar/(lidar+0.24)
        else:
            lidar=sectors(self._sim.raw_scan,self._sim.config,count=self.astar_lidar_sectors)/self._sim.config.lidar_range
        parts.extend([lidar.astype(np.float32),base[-2:]])
        return np.concatenate(parts)

    def state_dict(self):
        result={'simulator':self._sim.state_dict(),'rng':self.np_random.bit_generator.state,
                'navigation':self.navigation,'astar_lookahead':self.astar_lookahead,
                'astar_clearance':self.astar_clearance,'astar_lidar_sectors':self.astar_lidar_sectors,
                'astar_waypoint_tolerance':self.astar_waypoint_tolerance,
                'astar_recover_to_visible_waypoint':self.astar_recover_to_visible_waypoint,
                'astar_atomic_waypoint_advance':self.astar_atomic_waypoint_advance,
                'astar_transition_clearance':self.astar_transition_clearance,
                'astar_recovery_clearance':self.astar_recovery_clearance,
                'astar_observation_profile':self.astar_observation_profile,
                'training_heading_bias_probability':self.training_heading_bias_probability,
                'heading_bias_half_width':self.heading_bias_half_width}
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
        if not math.isclose(float(state.get('astar_waypoint_tolerance',.2)),self.astar_waypoint_tolerance,abs_tol=1e-9):
            raise ValueError('A* waypoint tolerance does not match checkpoint')
        if bool(state.get('astar_recover_to_visible_waypoint',False))!=self.astar_recover_to_visible_waypoint:
            raise ValueError('A* route recovery mode does not match checkpoint')
        if bool(state.get('astar_atomic_waypoint_advance',False))!=self.astar_atomic_waypoint_advance:
            raise ValueError('A* atomic progress mode does not match checkpoint')
        if state.get('astar_transition_clearance')!=self.astar_transition_clearance:
            raise ValueError('A* transition clearance does not match checkpoint')
        if state.get('astar_recovery_clearance')!=self.astar_recovery_clearance:
            raise ValueError('A* recovery clearance does not match checkpoint')
        if state.get('astar_observation_profile','legacy_v1')!=self.astar_observation_profile:
            raise ValueError('A* observation profile does not match checkpoint')
        if not math.isclose(float(state.get('training_heading_bias_probability',0.)),self.training_heading_bias_probability,abs_tol=1e-9):
            raise ValueError('Training heading curriculum does not match checkpoint')
        if not math.isclose(float(state.get('heading_bias_half_width',0.)),self.heading_bias_half_width,abs_tol=1e-9):
            raise ValueError('Training heading curriculum does not match checkpoint')
        if self.route: self.route.load_state_dict(state['route'])
