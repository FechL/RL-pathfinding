"""Shared grid A* navigation route; never produces motor actions."""
from __future__ import annotations

import heapq
import math

import numpy as np


class AStarRoute:
    def __init__(self, geometry, start, goal, *, clearance=.087, resolution=.1,
                 waypoint_spacing=.4, waypoint_tolerance=.2,
                 recover_to_visible_previous_waypoint=False,
                 atomic_waypoint_advance=False, transition_clearance=None,
                 recovery_clearance=None):
        if resolution<=0 or waypoint_spacing<=0 or waypoint_tolerance<=0:
            raise ValueError('Planner distances must be positive')
        self.geometry=geometry; self.start=np.asarray(start,dtype=float); self.goal=np.asarray(goal,dtype=float)
        self.clearance=float(clearance); self.resolution=float(resolution)
        x0,x1,y0,y1=geometry.bounds
        nx=int(round((x1-x0)/resolution)); ny=int(round((y1-y0)/resolution))
        if not math.isclose(nx*resolution,x1-x0,abs_tol=1e-7) or not math.isclose(ny*resolution,y1-y0,abs_tol=1e-7):
            raise ValueError('Grid resolution must divide arena dimensions')
        self.origin=np.array([x0,y0]); self.nx,self.ny=nx,ny
        self.waypoint_tolerance=float(waypoint_tolerance)
        self.recover_to_visible_previous_waypoint=bool(recover_to_visible_previous_waypoint)
        self.atomic_waypoint_advance=bool(atomic_waypoint_advance)
        self.transition_clearance=float(clearance if transition_clearance is None else transition_clearance)
        self.recovery_clearance=float(clearance if recovery_clearance is None else recovery_clearance)
        if (not math.isfinite(self.transition_clearance) or self.transition_clearance<=0
                or not math.isfinite(self.recovery_clearance) or self.recovery_clearance<=0):
            raise ValueError('Waypoint transition and recovery clearances must be positive')
        source=self._index(self.start); target=self._index(self.goal)
        self.path=self._search(source,target)
        self.waypoints=self._compress(self.path,float(waypoint_spacing))
        self.waypoint_index=1 if len(self.waypoints)>1 else 0
        self.furthest_waypoint_index=self.waypoint_index
        self.validated_progress_index=0
        self.recovery_active=False
        self.last_advance_reason='not_checked'
        self.last_advance_from=self.waypoint_index
        self.last_advance_to=self.waypoint_index
        self.last_recovery_reason='not_checked'

    def _index(self,point):
        ij=np.rint((np.asarray(point)-self.origin)/self.resolution).astype(int)
        if np.any(ij<0) or ij[0]>self.nx or ij[1]>self.ny:
            raise ValueError('Route endpoint outside grid')
        snapped=self.origin+ij*self.resolution
        if not np.allclose(snapped,point,atol=1e-6):
            raise ValueError('Route endpoint is not aligned to the configured grid')
        return int(ij[0]),int(ij[1])

    def _point(self,node): return self.origin+np.asarray(node,dtype=float)*self.resolution

    def _search(self,source,target):
        open_heap=[(0.,0.,source)]; came={}; cost={source:0.}; serial=0
        neighbors=((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1))
        while open_heap:
            _,g,node=heapq.heappop(open_heap)
            if g>cost.get(node,float('inf'))+1e-12: continue
            if node==target:
                out=[node]
                while node in came: node=came[node]; out.append(node)
                out.reverse(); path=[self._point(p) for p in out]
                return np.asarray(path,dtype=np.float64)
            p=self._point(node)
            for dx,dy in neighbors:
                nxt=(node[0]+dx,node[1]+dy)
                if not (0<=nxt[0]<=self.nx and 0<=nxt[1]<=self.ny): continue
                q=self._point(nxt)
                if not self.geometry.free(p,q,self.clearance): continue
                step=self.resolution*math.hypot(dx,dy); ng=g+step
                if ng+1e-12>=cost.get(nxt,float('inf')): continue
                came[nxt]=node; cost[nxt]=ng; serial+=1
                h=float(np.linalg.norm(self._point(target)-q))
                heapq.heappush(open_heap,(ng+h,ng,nxt))
        raise ValueError('A* found no collision-free route')

    def _compress(self,path,spacing):
        # Keep each policy subgoal reachable by a straight, collision-free
        # segment. Sampling the A* polyline by arc length alone can put two
        # consecutive waypoints on opposite sides of a wall at a corner.
        selected=[path[0]]; anchor=0
        while anchor<len(path)-1:
            farthest=None; arc_length=0.
            for candidate in range(anchor+1,len(path)):
                arc_length+=float(np.linalg.norm(path[candidate]-path[candidate-1]))
                if arc_length>spacing+1e-9: break
                if self.geometry.free(path[anchor],path[candidate],self.clearance):
                    farthest=candidate
            if farthest is None:
                # Consecutive raw A* grid edges already passed the same
                # swept-clearance check in _search.
                farthest=anchor+1
            selected.append(path[farthest]); anchor=farthest
        return np.asarray(selected,dtype=np.float64)

    @property
    def waypoint(self): return self.waypoints[self.waypoint_index].copy()

    @property
    def next_waypoint(self):
        """Next route point for policy lookahead; this never emits a motor action."""
        index=min(self.waypoint_index+1,len(self.waypoints)-1)
        return self.waypoints[index].copy()

    def advance(self,position):
        p=np.asarray(position,dtype=float)
        before=self.waypoint_index
        if self.atomic_waypoint_advance:
            if before<len(self.waypoints)-1 and np.linalg.norm(p-self.waypoints[before])<=self.waypoint_tolerance:
                proposed=self.waypoints[before+1]
                if self.geometry.free(p,proposed,self.transition_clearance):
                    self.waypoint_index=before+1
                    # Count only the waypoint physically reached. The new active
                    # target is not progress until the robot reaches it.
                    self.validated_progress_index=max(self.validated_progress_index,before)
                    self.last_advance_reason='validated_arrival'
                else:
                    self.last_advance_reason='next_target_not_swept_reachable'
            else:
                self.last_advance_reason='outside_arrival_tolerance'
        else:
            while self.waypoint_index<len(self.waypoints)-1 and np.linalg.norm(p-self.waypoints[self.waypoint_index])<=self.waypoint_tolerance:
                self.waypoint_index+=1
            if self.waypoint_index>before:
                self.validated_progress_index=max(self.validated_progress_index,self.waypoint_index-1)
                self.last_advance_reason='legacy_index_advance'
            else:
                self.last_advance_reason='outside_arrival_tolerance'
        self.last_advance_from=before
        self.last_advance_to=self.waypoint_index
        self.furthest_waypoint_index=max(self.furthest_waypoint_index,self.waypoint_index)
        return self.waypoint

    def recover_to_visible_waypoint(self,position):
        """Backtrack to the closest earlier route point visible from the robot."""
        self.recovery_active=False
        if not self.recover_to_visible_previous_waypoint:
            self.last_recovery_reason='recovery_disabled'
            return self.waypoint
        p=np.asarray(position,dtype=float)
        if self.geometry.free(p,self.waypoints[self.waypoint_index],self.recovery_clearance):
            self.recovery_active=self.waypoint_index<self.furthest_waypoint_index
            self.last_recovery_reason='current_target_reachable'
            return self.waypoint
        for index in range(self.waypoint_index-1,-1,-1):
            if self.geometry.free(p,self.waypoints[index],self.recovery_clearance):
                self.waypoint_index=index
                self.recovery_active=index<self.furthest_waypoint_index
                self.last_recovery_reason='backtracked_to_visible_target'
                return self.waypoint
        self.last_recovery_reason='no_visible_route_waypoint'
        return self.waypoint

    def state_dict(self):
        return {'waypoint_index':self.waypoint_index,
                'furthest_waypoint_index':self.furthest_waypoint_index,
                'validated_progress_index':self.validated_progress_index}

    def load_state_dict(self,state):
        index=int(state['waypoint_index'])
        if not 0<=index<len(self.waypoints): raise ValueError('Invalid A* route checkpoint index')
        self.waypoint_index=index
        furthest=int(state.get('furthest_waypoint_index',index))
        if not index<=furthest<len(self.waypoints): raise ValueError('Invalid A* furthest waypoint checkpoint index')
        self.furthest_waypoint_index=furthest
        validated=int(state.get('validated_progress_index',min(index,furthest)))
        if not 0<=validated<len(self.waypoints): raise ValueError('Invalid validated waypoint progress checkpoint index')
        self.validated_progress_index=validated
