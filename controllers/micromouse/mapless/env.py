"""Gymnasium adapter; same physical action/observation contract for Q and SAC."""
from pathlib import Path
import math
import numpy as np
import gymnasium as gym
from .core import Config, Simulator, read_world


class MaplessEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, world=None, config=None):
        super().__init__()
        config = config or Config()
        world = Path(world) if world is not None else Path(__file__).resolve().parents[3]/'worlds/world.wbt'
        geometry,start,goal = read_world(world)
        self._sim = Simulator(geometry,start,goal,config)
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
        return self._sim.reset(heading)

    def step(self, action):
        return self._sim.step(action)

    def state_dict(self):
        return {'simulator':self._sim.state_dict(),'rng':self.np_random.bit_generator.state}

    def load_state_dict(self,state):
        self._sim.load_state_dict(state['simulator'])
        self.np_random.bit_generator.state=state['rng']
