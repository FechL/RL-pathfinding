"""Planner-free continuous planar physics and sensor model (SI units)."""
from dataclasses import dataclass
from pathlib import Path
import math
import re
import numpy as np


@dataclass(frozen=True)
class Config:
    wheel_radius: float = .027
    axle: float = .104
    wheel_limit: float = 17.
    acceleration: float = 45.
    response: float = .08
    radius: float = .075
    margin: float = .012
    dt: float = .16
    subdt: float = .016
    timeout: float = 300.
    v_max: float = .23
    w_max: float = 2.7
    rays: int = 128
    lidar_range: float = 4.
    goal_tolerance: float = .09
    progress_weight: float = 4.
    heading_alignment_weight: float = 0.
    waypoint_progress_bonus: float = 0.
    clearance_weight: float = .45
    safe_distance: float = .24
    time_cost: float = .025  # per nominal decision
    goal_bonus: float = 120.
    collision_penalty: float = -100.

    def __post_init__(self):
        positive = (self.wheel_radius, self.axle, self.wheel_limit, self.acceleration,
                    self.response, self.radius, self.dt, self.subdt, self.timeout,
                    self.v_max, self.w_max, self.lidar_range, self.goal_tolerance,
                    self.safe_distance)
        if not all(math.isfinite(x) and x > 0 for x in positive):
            raise ValueError('Invalid positive configuration')
        if (not math.isfinite(self.margin) or self.margin < 0 or self.rays < 16
                or not isinstance(self.rays, int)):
            raise ValueError('Invalid footprint or ray count')
        for interval in (self.dt / self.subdt, self.timeout / self.dt):
            if not math.isclose(interval, round(interval), abs_tol=1e-8) or interval < 1:
                raise ValueError('Time intervals must be integer multiples')
        if not all(math.isfinite(x) and x >= 0 for x in (self.progress_weight,
                   self.heading_alignment_weight,self.waypoint_progress_bonus,self.clearance_weight,
                   self.time_cost,self.goal_bonus)) or not (
                   math.isfinite(self.collision_penalty) and self.collision_penalty <= 0):
            raise ValueError('Invalid reward coefficients')

    @property
    def max_steps(self):
        return round(self.timeout / self.dt)


def wrap(theta):
    return (theta + math.pi) % (2 * math.pi) - math.pi


def inverse(v, w, c):
    return np.array([(v - c.axle*w/2)/c.wheel_radius,
                     (v + c.axle*w/2)/c.wheel_radius], dtype=float)


def forward(wheels, c):
    left, right = wheels
    return np.array([c.wheel_radius*(left+right)/2,
                     c.wheel_radius*(right-left)/c.axle])


def motor_step(command, wheels, c):
    target = inverse(*command, c)
    target *= min(1., c.wheel_limit/max(float(np.max(np.abs(target))), 1e-12))
    delta = target - wheels
    fraction = min(-math.expm1(-c.subdt/c.response),
                   c.acceleration*c.subdt/max(float(np.max(np.abs(delta))), 1e-12))
    return wheels + fraction*delta


def integrate(pose, wheels, dt, c):
    v, w = forward(wheels, c)
    x, y, theta = pose
    # Exact constant-twist arc, numerically stable at zero angular velocity.
    half = w*dt/2
    scale = v*dt*np.sinc(half/math.pi)
    return np.array([x+scale*math.cos(theta+half),
                     y+scale*math.sin(theta+half), wrap(theta+w*dt)])


def goal_relative(pose, goal):
    dx, dy = np.asarray(goal)-pose[:2]
    return math.hypot(dx, dy), wrap(math.atan2(dy, dx)-pose[2])


def _slabs(origins, directions, low, high):
    """Ray/segment vs AABB intervals; parallel axes handled without division by zero."""
    parallel = np.abs(directions) < 1e-12
    denom = np.where(parallel, 1., directions)
    a, b = (low-origins)/denom, (high-origins)/denom
    outside = parallel & ((origins < low) | (origins > high))
    near = np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=-1)
    far = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=-1)
    return near, far, ~outside.any(axis=-1) & (far >= near)


class Geometry:
    """Simulator-private rectangular geometry; no search graph or planner."""
    def __init__(self, walls, bounds):
        walls = np.asarray(walls, dtype=float).reshape(-1, 4)
        self.bounds = np.asarray(bounds, dtype=float)
        if (self.bounds.shape != (4,) or not np.isfinite(self.bounds).all()
                or self.bounds[0] >= self.bounds[1] or self.bounds[2] >= self.bounds[3]
                or not np.isfinite(walls).all() or np.any(walls[:, 2:] <= 0)):
            raise ValueError('Invalid geometry')
        self.low = walls[:, :2]-walls[:, 2:]/2
        self.high = walls[:, :2]+walls[:, 2:]/2
        x0, x1, y0, y1 = self.bounds
        self.diagonal = math.hypot(x1-x0, y1-y0)
        # Explicit arena faces also support simple fixtures without boundary walls.
        self.ray_low = np.concatenate([self.low, [[x0,y0],[x1,y0],[x0,y0],[x0,y1]]])
        self.ray_high = np.concatenate([self.high, [[x0,y1],[x1,y1],[x1,y0],[x1,y1]]])

    def free(self, a, b, radius):
        """Conservative swept disc: expanded boxes overapproximate rounded corners."""
        a, b = np.asarray(a), np.asarray(b)
        x0, x1, y0, y1 = self.bounds
        lo, hi = np.array([x0,y0])+radius, np.array([x1,y1])-radius
        if np.any(np.minimum(a,b) <= lo) or np.any(np.maximum(a,b) >= hi):
            return False
        low, high = self.low-radius, self.high+radius
        candidate = np.all((low <= np.maximum(a,b)) & (high >= np.minimum(a,b)), axis=1)
        near, far, hit = _slabs(a, b-a, low[candidate], high[candidate])
        return not bool(np.any(hit & (far >= 0.) & (near <= 1.)))

    def scan(self, pose, c):
        angles = pose[2]+np.linspace(-math.pi/2, math.pi/2, c.rays)
        directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        origin = np.asarray(pose[:2])
        # Broad phase: a ray of length range cannot reach farther boxes.
        keep = np.all((self.ray_low <= origin+c.lidar_range) &
                      (self.ray_high >= origin-c.lidar_range), axis=1)
        near, far, hit = _slabs(origin, directions[:,None,:],
                                self.ray_low[None,keep,:], self.ray_high[None,keep,:])
        distances = np.where(hit & (far >= 0), np.maximum(near,0), c.lidar_range)
        return np.minimum(distances.min(axis=1, initial=c.lidar_range), c.lidar_range).astype(np.float32)


def read_world(path):
    """Parse the repository's generated axis-aligned MazeWall world, not a generic VRML parser."""
    text = Path(path).read_text(encoding='utf-8')
    def match(pattern):
        result = re.search(pattern, text)
        if not result:
            raise ValueError('Missing world field: '+pattern)
        return tuple(map(float, result.groups()))
    start = match(r'DEF MICROMOUSE Micromouse\s*\{\s*translation\s+(\S+)\s+(\S+)')
    goal = match(r'DEF GOAL Pose\s*\{\s*translation\s+(\S+)\s+(\S+)')
    w,h = match(r'DEF ARENA NavigationArena\s*\{\s*floorSize\s+(\S+)\s+(\S+)')
    walls = []
    for block in re.findall(r'\bMazeWall\s*\{([^{}]+)\}', text):
        if re.search(r'\brotation\b', block):
            raise ValueError('Rotated wall not supported')
        pos = re.search(r'translation\s+(\S+)\s+(\S+)\s+(\S+)', block)
        size = re.search(r'size\s+(\S+)\s+(\S+)\s+(\S+)', block)
        if not pos or not size:
            raise ValueError('Malformed MazeWall')
        walls.append(tuple(map(float, pos.groups()[:2]+size.groups()[:2])))
    if not walls or len(walls) != len(re.findall(r'\bMazeWall\s*\{',text)):
        raise ValueError('Incomplete MazeWall geometry')
    return Geometry(walls, (-w/2,w/2,-h/2,h/2)), start, goal


def sectors(scan, c, count=5):
    # Continuous minimum range per angular region, not discrete distance bins.
    angles = np.linspace(-math.pi/2, math.pi/2, len(scan))
    if not isinstance(count,int) or count<5:
        raise ValueError('LiDAR sector count must be an integer >= 5')
    if count==5:
        # Preserve the frozen 5-sector order: front, front-left, left, right, front-right.
        legacy_order=np.array([3,4,0,1,2])
        legacy=np.full(5,c.lidar_range,dtype=np.float32)
        old_bins=np.clip(np.floor(angles/(math.pi/4)+2.5).astype(int),0,4)
        np.minimum.at(legacy,legacy_order[old_bins],scan)
        return legacy
    bins = np.clip(np.floor((angles+math.pi/2)/math.pi*count).astype(int),0,count-1)
    result = np.full(count, c.lidar_range, dtype=np.float32)
    np.minimum.at(result,bins,scan)
    if count%2==0:
        half=count//2
        order=[half,half-1,*range(half+1,count),*range(half-2,-1,-1)]
    else:
        center=count//2
        order=[center,*range(center+1,count),*range(center-1,-1,-1)]
    return result[np.asarray(order,dtype=int)]


class Simulator:
    """Common transition kernel; state/geometry internal, observation numerical."""
    def __init__(self, geometry, start, goal, config=Config()):
        self.geometry, self.config = geometry, config
        self.start, self.goal = np.asarray(start,dtype=float), np.asarray(goal,dtype=float)
        r = config.radius+config.margin
        for p in (self.start,self.goal):
            if p.shape != (2,) or not np.isfinite(p).all() or not geometry.free(p,p,r):
                raise ValueError('Invalid start or goal footprint')
        if np.linalg.norm(self.goal-self.start) <= config.goal_tolerance:
            raise ValueError('Start already inside goal tolerance')
        self.finished = True

    def reset(self, heading):
        if not math.isfinite(heading):
            raise ValueError('Nonfinite heading')
        self.pose = np.array([*self.start,wrap(heading)])
        self.wheels = np.zeros(2)
        self.steps = 0
        self.path_length = self.episode_return = 0.
        self.finished = False
        self.raw_scan = self.geometry.scan(self.pose,self.config)
        return self.observation(), self.info()

    def state_dict(self):
        return {name: (value.tolist() if isinstance(value, np.ndarray) else value)
                for name, value in ((key, getattr(self, key)) for key in
                    ('pose','wheels','steps','path_length','episode_return','finished','raw_scan'))}

    def load_state_dict(self, state):
        required={'pose','wheels','steps','path_length','episode_return','finished','raw_scan'}
        if set(state)!=required: raise ValueError('Invalid simulator checkpoint schema')
        self.pose=np.asarray(state['pose'],dtype=float); self.wheels=np.asarray(state['wheels'],dtype=float)
        self.steps=int(state['steps']); self.path_length=float(state['path_length'])
        self.episode_return=float(state['episode_return']); self.finished=bool(state['finished'])
        self.raw_scan=np.asarray(state['raw_scan'],dtype=np.float32)
        if self.pose.shape!=(3,) or self.wheels.shape!=(2,) or self.raw_scan.shape!=(self.config.rays,):
            raise ValueError('Invalid simulator checkpoint dimensions')
        if not np.isfinite(self.pose).all() or not np.isfinite(self.wheels).all() or not np.isfinite(self.raw_scan).all():
            raise ValueError('Nonfinite simulator checkpoint')

    def observation(self):
        c = self.config
        d,b = goal_relative(self.pose,self.goal)
        v,w = forward(self.wheels,c)
        return np.array([math.sin(b),math.cos(b),d/self.geometry.diagonal,
                         *(sectors(self.raw_scan,c)/c.lidar_range),
                         np.clip(v/c.v_max,-1,1),np.clip(w/c.w_max,-1,1)],dtype=np.float32)

    def info(self):
        d,b = goal_relative(self.pose,self.goal)
        return dict(pose=self.pose.copy(), goal=self.goal.copy(), lidar_raw=self.raw_scan.copy(),
                    wheel_velocity=self.wheels.copy(), distance_to_goal=d, relative_goal_bearing=b,
                    actual_velocity=forward(self.wheels,self.config), episode_step=self.steps,
                    simulation_time=self.steps*self.config.dt, path_length=self.path_length,
                    episode_return=self.episode_return)

    def step(self, action, progress_target=None):
        if self.finished:
            raise RuntimeError('Reset required')
        c = self.config
        action = np.asarray(action,dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError('Expected two finite numerical velocity commands')
        # Small float32 boundary tolerance; reject material out-of-domain commands.
        lo,hi = np.array([0.,-c.w_max]),np.array([c.v_max,c.w_max])
        if np.any(action < lo-1e-6) or np.any(action > hi+1e-6):
            raise ValueError('Action outside continuous Box')
        command = np.clip(action,lo,hi)
        progress_goal=self.goal if progress_target is None else np.asarray(progress_target,dtype=float)
        if progress_goal.shape!=(2,) or not np.isfinite(progress_goal).all(): raise ValueError('Invalid progress target')
        old_d,old_b = goal_relative(self.pose,progress_goal)
        collision = success = False
        executed = np.zeros(2)
        active_substeps = 0
        for _ in range(round(c.dt/c.subdt)):
            wheels = motor_step(command,self.wheels,c)
            new = integrate(self.pose,wheels,c.subdt,c)
            v,w = forward(wheels,c)
            # Arc deviation from chord <= |v*w|*dt^2/8, add conservative margin.
            arc_pad = abs(v*w)*c.subdt**2/8
            if not self.geometry.free(self.pose[:2],new[:2],c.radius+c.margin+arc_pad):
                collision = True
                self.wheels[:] = 0.
                break
            self.pose,self.wheels = new,wheels
            self.path_length += abs(v)*c.subdt
            executed += np.array([v,w])*c.subdt/c.dt
            active_substeps += 1
            if goal_relative(self.pose,self.goal)[0] <= c.goal_tolerance:
                success = True
                self.wheels[:] = 0.
                break
        self.steps += 1
        self.raw_scan = self.geometry.scan(self.pose,c)
        d,_ = goal_relative(self.pose,self.goal)
        new_progress_d,new_progress_b=goal_relative(self.pose,progress_goal)
        clearance_deficit = max(0., c.safe_distance-float(self.raw_scan.min()))/c.safe_distance
        terms = dict(progress=c.progress_weight*(old_d-new_progress_d),
                     heading_alignment=c.heading_alignment_weight*(math.cos(new_progress_b)-math.cos(old_b)),
                     clearance=-c.clearance_weight*clearance_deficit**2,
                     time=-c.time_cost, goal=c.goal_bonus if success else 0.,
                     collision=c.collision_penalty if collision else 0.)
        reward = sum(terms.values())
        self.episode_return += reward
        terminated = bool(success or collision)
        truncated = bool(not terminated and self.steps >= c.max_steps)
        self.finished = terminated or truncated
        info = self.info()
        info.update(commanded_velocity=command, executed_velocity=executed,
                    active_substeps=active_substeps, reward_components=terms,
                    progress_distance_before=old_d,progress_distance_after=new_progress_d,
                    collision=collision, collision_count=int(collision), success=success,
                    terminated=terminated,truncated=truncated,
                    termination_reason='collision' if collision else 'goal' if success else 'timeout' if truncated else None)
        return self.observation(), float(reward), terminated, truncated, info
