"""Shared grid A* navigation route; never produces motor actions."""
from __future__ import annotations

import heapq
import math

import numpy as np


class AStarRoute:
    def __init__(self, geometry, start, goal, *, clearance=.087, resolution=.1,
                 waypoint_spacing=.4, waypoint_tolerance=.2,
                 recover_to_visible_previous_waypoint=False):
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
        source=self._index(self.start); target=self._index(self.goal)
        self.path=self._search(source,target)
        self.waypoints=self._compress(self.path,float(waypoint_spacing))
        self.waypoint_index=1 if len(self.waypoints)>1 else 0
        self.furthest_waypoint_index=self.waypoint_index
        self.recovery_active=False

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
        while self.waypoint_index<len(self.waypoints)-1 and np.linalg.norm(p-self.waypoints[self.waypoint_index])<=self.waypoint_tolerance:
            self.waypoint_index+=1
        self.furthest_waypoint_index=max(self.furthest_waypoint_index,self.waypoint_index)
        return self.waypoint

    def recover_to_visible_waypoint(self,position):
        """Backtrack to the closest earlier route point visible from the robot."""
        self.recovery_active=False
        if not self.recover_to_visible_previous_waypoint:
            return self.waypoint
        p=np.asarray(position,dtype=float)
        if self.geometry.free(p,self.waypoints[self.waypoint_index],self.clearance):
            self.recovery_active=self.waypoint_index<self.furthest_waypoint_index
            return self.waypoint
        for index in range(self.waypoint_index-1,-1,-1):
            if self.geometry.free(p,self.waypoints[index],self.clearance):
                self.waypoint_index=index
                self.recovery_active=index<self.furthest_waypoint_index
                return self.waypoint
        return self.waypoint

    def state_dict(self):
        return {'waypoint_index':self.waypoint_index,
                'furthest_waypoint_index':self.furthest_waypoint_index}

    def load_state_dict(self,state):
        index=int(state['waypoint_index'])
        if not 0<=index<len(self.waypoints): raise ValueError('Invalid A* route checkpoint index')
        self.waypoint_index=index
        furthest=int(state.get('furthest_waypoint_index',index))
        if not index<=furthest<len(self.waypoints): raise ValueError('Invalid A* furthest waypoint checkpoint index')
        self.furthest_waypoint_index=furthest
