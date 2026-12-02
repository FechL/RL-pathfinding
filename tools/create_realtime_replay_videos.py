#!/usr/bin/env python3
"""Make deterministic real-time videos by replaying logged commands in v12b kinematics."""
from __future__ import annotations

import bisect
import argparse
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'controllers/micromouse'))
from mapless.core import Config, read_world, motor_step, forward, integrate, wrap, goal_relative
from mapless.astar import AStarRoute

OUT=ROOT/'output/astar_guided/recovery_v12/videos/realtime'
EVAL=ROOT/'output/astar_guided/recovery_v12/final_evaluations/benchmark_12'
WORLD=ROOT/'worlds/world.wbt'
PROTOCOL=ROOT/'configs/mapless/experiment_astar_sac_recovery_v12b_final_comparison.json'
LOCK_DIR=ROOT/'output/astar_guided/recovery_v12/locked_policy_v12b_step25k'
LOCK=LOCK_DIR/'sac_v12b_step25000_locked.zip'
SAC_STEPS=EVAL/'sac_v12b_locked_25k_steps.jsonl.gz'
SAC_EPS=EVAL/'sac_v12b_locked_25k_episodes.jsonl.gz'
Q_STEPS=EVAL/'q_learning_v12b_locked_25k_steps.jsonl.gz'
Q_EPS=EVAL/'q_learning_v12b_locked_25k_episodes.jsonl.gz'
SCENE=1920,1080
FPS=30
SIM_SPEEDS={'SAC_Final_Realtime.mp4':1.,'SAC_Final_2x.mp4':2.,'SAC_Final_5x.mp4':5.}

def sha(p:Path)->str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def read_rows(path):
    with gzip.open(path,'rt') as f:
        return [json.loads(line) for line in f if line.strip()]

def point_rect_dist(p,lo,hi):
    q=np.maximum(lo,np.minimum(hi,p))
    return float(np.linalg.norm(p-q))

def seg_seg_dist(a,b,c,d):
    """Exact Euclidean minimum distance between two closed 2-D segments."""
    r=b-a; s=d-c; den=r[0]*s[1]-r[1]*s[0]
    q=c-a
    if abs(den)>1e-14:
        t=(q[0]*s[1]-q[1]*s[0])/den
        u=(q[0]*r[1]-q[1]*r[0])/den
        if 0.<=t<=1. and 0.<=u<=1.: return 0.
    def pseg(p,x,y):
        v=y-x; vv=float(v@v)
        t=0. if vv==0 else float(np.clip((p-x)@v/vv,0.,1.))
        return float(np.linalg.norm(p-(x+t*v)))
    return min(pseg(a,c,d),pseg(b,c,d),pseg(c,a,b),pseg(d,a,b))

def segment_rect_dist(a,b,lo,hi):
    """Exact segment-to-AABB distance, independent of simulator's expanded-box test."""
    delta=b-a; t0,t1=0.,1.
    for axis in range(2):
        if abs(delta[axis])<1e-15:
            if a[axis]<lo[axis] or a[axis]>hi[axis]: break
        else:
            u0=(lo[axis]-a[axis])/delta[axis]; u1=(hi[axis]-a[axis])/delta[axis]
            t0=max(t0,min(u0,u1)); t1=min(t1,max(u0,u1))
            if t0<=t1: continue
            break
    else:
        if t0<=t1: return 0.
    corners=(np.array([lo[0],lo[1]]),np.array([lo[0],hi[1]]),np.array([hi[0],lo[1]]),np.array([hi[0],hi[1]]))
    edges=((corners[0],corners[1]),(corners[0],corners[2]),(corners[1],corners[3]),(corners[2],corners[3]))
    return min(point_rect_dist(a,lo,hi),point_rect_dist(b,lo,hi),*(seg_seg_dist(a,b,c,d) for c,d in edges))

def segment_all_rects_dist(a,b,lows,highs):
    """Vectorized exact distances from one segment to every axis-aligned wall AABB."""
    a=np.asarray(a,float); b=np.asarray(b,float); d=b-a
    entering=np.full(len(lows),-np.inf); leaving=np.full(len(lows),np.inf)
    hit=np.ones(len(lows),bool)
    for axis in range(2):
        if abs(d[axis])<1e-15:
            hit &= (a[axis]>=lows[:,axis])&(a[axis]<=highs[:,axis])
        else:
            u=(lows[:,axis]-a[axis])/d[axis]; v=(highs[:,axis]-a[axis])/d[axis]
            entering=np.maximum(entering,np.minimum(u,v)); leaving=np.minimum(leaving,np.maximum(u,v))
    intersects=hit&(leaving>=np.maximum(entering,0.))&(entering<=1.)
    qa=np.maximum(lows,np.minimum(highs,a)); qb=np.maximum(lows,np.minimum(highs,b))
    dist2=np.minimum(np.sum((qa-a)**2,axis=1),np.sum((qb-b)**2,axis=1))
    dd=float(d@d)
    if dd>1e-24:
        for x in (0,1):
            for y in (0,1):
                corner=np.column_stack((highs[:,0] if x else lows[:,0],highs[:,1] if y else lows[:,1]))
                t=np.clip(np.sum((corner-a)*d,axis=1)/dd,0.,1.)
                near=a+t[:,None]*d
                dist2=np.minimum(dist2,np.sum((corner-near)**2,axis=1))
    dist=np.sqrt(np.maximum(dist2,0.)); dist[intersects]=0.
    return dist

@dataclass
class MotionSegment:
    t0:float
    t1:float
    pose0:np.ndarray
    wheels:np.ndarray
    v:float
    w:float
    action_index:int

class Replay:
    def __init__(self,algorithm,rows,episode_row,geom,start,goal,config,route):
        self.algorithm=algorithm; self.rows=rows; self.episode=episode_row
        self.geom=geom; self.start=np.asarray(start,float); self.goal=np.asarray(goal,float); self.c=config; self.route=route
        assert len(rows)==int(episode_row['steps'])
        self.heading=float(episode_row['heading'])
        self.initial_pose=np.array([*self.start,wrap(self.heading)],float)
        self.pose=self.initial_pose.copy(); self.wheels=np.zeros(2); self.segments=[]; self.poses=[self.initial_pose.copy()]
        self.pose_times=[0.]; self.collisions=0; self.goal_reached=False; self.max_pose_error=0.; self.max_wheel_error=0.
        self.min_clearance=float('inf'); self.min_clearance_time=None; self.wall_checks=0; self.substep_checks=0; self.collision_attempt_clearance=None; self.replay_events=[]
        self.total_time=float(episode_row['duration_simulated_seconds'])
        self.replay()

    def exact_clearance(self,a,b,arc_pad):
        rr=self.c.radius+self.c.margin+arc_pad
        # All 217 original MazeWall boxes are checked at every accepted 16 ms interval.
        wall_dist=segment_all_rects_dist(a,b,self.geom.low,self.geom.high)
        dmin=float(np.min(wall_dist-rr,initial=float('inf')))
        x0,x1,y0,y1=self.geom.bounds
        bound=min(a[0]-x0,b[0]-x0,x1-a[0],x1-b[0],a[1]-y0,b[1]-y0,y1-a[1],y1-b[1])-rr
        dmin=min(dmin,float(bound)); self.wall_checks+=len(self.geom.low); self.substep_checks+=1
        return dmin

    def commit_clearance(self,gap):
        self.substep_checks+=1
        if gap<self.min_clearance:
            self.min_clearance=gap; self.min_clearance_time=self._active_time

    def replay(self):
        c=self.c
        for action_i,row in enumerate(self.rows):
            command=np.asarray(row['action_commanded'],float)
            t0=(action_i)*c.dt
            active=0; collided=False; goal=False
            for sub_i in range(round(c.dt/c.subdt)):
                next_wheels=motor_step(command,self.wheels,c)
                candidate=integrate(self.pose,next_wheels,c.subdt,c)
                v,w=forward(next_wheels,c)
                arc_pad=abs(float(v*w))*c.subdt**2/8.
                self._active_time=t0+(sub_i+1)*c.subdt
                gap=self.exact_clearance(self.pose[:2],candidate[:2],arc_pad)
                # Match the original simulator's accepted transition semantics; failed candidates are not moved.
                if not self.geom.free(self.pose[:2],candidate[:2],c.radius+c.margin+arc_pad):
                    collided=True; self.collision_attempt_clearance=gap; self.wheels[:]=0.; self.replay_events.append({'step':action_i+1,'substep':sub_i+1,'event':'collision_rejected','attempted_clearance_m':gap})
                    break
                self.commit_clearance(gap)
                self.segments.append(MotionSegment(self._active_time-c.subdt,self._active_time,self.pose.copy(),next_wheels.copy(),float(v),float(w),action_i))
                self.pose,self.wheels=candidate,next_wheels; active+=1
                self.poses.append(self.pose.copy()); self.pose_times.append(self._active_time)
                if goal_relative(self.pose,self.goal)[0]<=c.goal_tolerance:
                    goal=True; self.wheels[:]=0.; break
            self.collisions+=int(collided); self.goal_reached|=goal
            expected=np.asarray(row['pose'],float)
            pose_error=float(np.linalg.norm(expected[:2]-self.pose[:2]))
            theta_error=abs(wrap(float(expected[2]-self.pose[2])))
            self.max_pose_error=max(self.max_pose_error,pose_error,theta_error)
            self.max_wheel_error=max(self.max_wheel_error,float(np.max(np.abs(np.asarray(row['wheel_velocity'],float)-self.wheels))))
            if bool(row['collision'])!=collided: raise RuntimeError(f'{self.algorithm}: replay collision disagrees at step {action_i+1}')
            if bool(row['success'])!=goal: raise RuntimeError(f'{self.algorithm}: replay goal flag disagrees at step {action_i+1}')
            if pose_error>2e-7 or theta_error>2e-7 or self.max_wheel_error>2e-7:
                raise RuntimeError(f'{self.algorithm}: command kinematics do not reproduce telemetry at step {action_i+1}; pose={pose_error}, theta={theta_error}, wheel={self.max_wheel_error}')
            if self.collisions or self.goal_reached:
                if action_i!=len(self.rows)-1: raise RuntimeError(f'{self.algorithm}: unexpected terminal before final logged row')
        if bool(self.episode['success'])!=self.goal_reached or bool(self.episode['collision'])!=bool(self.collisions):
            raise RuntimeError(f'{self.algorithm}: summary does not agree with reconstructed episode')
        self.final_pose=self.pose.copy(); self.end_time=self.total_time

    def state_at(self,t):
        t=float(np.clip(t,0.,self.end_time))
        if not self.segments or t<=0: return self.initial_pose.copy()
        starts=[s.t0 for s in self.segments]
        j=min(len(self.segments)-1,max(0,bisect.bisect_right(starts,t+1e-12)-1))
        seg=self.segments[j]
        if t>=seg.t1: return self.poses[j+1].copy()
        return integrate(seg.pose0,seg.wheels,max(0.,t-seg.t0),self.c)

    def trail_at(self,t):
        t=float(np.clip(t,0.,self.end_time)); j=bisect.bisect_right(self.pose_times,t+1e-12)
        pts=[p[:2] for p in self.poses[:max(j,1)]]
        p=self.state_at(t)
        if not pts or np.linalg.norm(np.asarray(pts[-1])-p[:2])>1e-9: pts.append(p[:2])
        return np.asarray(pts,float)

    def velocity_at(self,t):
        t=float(np.clip(t,0.,self.end_time))
        if t<=0 or (self.collisions and t>=self.end_time-1e-9) or (self.goal_reached and t>=self.end_time-1e-9): return (0.,0.)
        ends=[s.t1 for s in self.segments]
        j=min(len(self.segments)-1,max(0,bisect.bisect_left(ends,t-1e-12)))
        v,w=forward(self.segments[j].wheels,self.c)
        return float(v),float(w)

    def row_at(self,t):
        # Rows describe the post-decision state; route state changes only at each 160 ms boundary.
        done=min(len(self.rows),max(0,int(math.floor((float(t)+1e-10)/self.c.dt))))
        if done==0: return None
        return self.rows[done-1]

    def active_subgoal(self,t):
        row=self.row_at(t)
        if row is not None and row.get('navigation_subgoal') is not None:
            return np.asarray(row['navigation_subgoal'],float),int(row.get('route_waypoint_index') or 0)
        return self.route.waypoints[self.route.waypoint_index].copy(),int(self.route.waypoint_index)

    def metrics_at(self,t,speed):
        row=self.row_at(t)
        if row is None:
            collisions=0; status='RUNNING'
        else:
            collisions=int(row['collision_count'])
            status='GOAL REACHED' if bool(row['success']) else 'COLLISION' if bool(row['collision']) else 'RUNNING'
        v,w=self.velocity_at(t)
        return {'elapsed':min(float(t),self.end_time),'playback_speed':speed,'v':v,'omega':w,'collision_count':collisions,'goal_status':status}

def draw_text(img,text,xy,scale=.68,color=(235,240,245),thickness=2):
    cv2.putText(img,str(text),xy,cv2.FONT_HERSHEY_SIMPLEX,scale,(12,17,23),thickness+3,cv2.LINE_AA)
    cv2.putText(img,str(text),xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,thickness,cv2.LINE_AA)

class Renderer:
    def __init__(self,geom,start,goal,route,config):
        self.geom=geom; self.start=np.asarray(start,float); self.goal=np.asarray(goal,float); self.route=route; self.c=config
        self.x0,self.x1,self.y0,self.y1=geom.bounds

    def map_point(self,p,box):
        x,y,w,h=box; sc=min(w/(self.x1-self.x0),h/(self.y1-self.y0)); cx=x+w/2; cy=y+h/2
        return int(round(cx+(float(p[0])-(self.x0+self.x1)/2)*sc)),int(round(cy-(float(p[1])-(self.y0+self.y1)/2)*sc))

    def draw_map(self,img,replay,t,box,panel_title,speed,freeze_after_end=False):
        x,y,w,h=box; center=self.map_point((0.,0.),box); sc=min(w/(self.x1-self.x0),h/(self.y1-self.y0))
        # Draw the original maze wall rectangles exactly from world.wbt.
        for lo,hi in zip(self.geom.low,self.geom.high):
            a=self.map_point(lo,box); b=self.map_point(hi,box)
            cv2.rectangle(img,a,b,(51,61,73),-1,cv2.LINE_AA)
        bounds_a=self.map_point((self.x0,self.y0),box); bounds_b=self.map_point((self.x1,self.y1),box)
        cv2.rectangle(img,bounds_a,bounds_b,(145,160,174),2,cv2.LINE_AA)
        # A* route and compressed subgoal sequence; no motor commands are derived from it.
        routepts=np.asarray([self.map_point(p,box) for p in self.route.waypoints],np.int32)
        if len(routepts)>1: cv2.polylines(img,[routepts],False,(75,133,120),2,cv2.LINE_AA)
        for i,p in enumerate(self.route.waypoints):
            u=self.map_point(p,box); r=4 if i not in (0,len(self.route.waypoints)-1) else 6
            cv2.circle(img,u,r,(78,159,149),1,cv2.LINE_AA)
        g=self.map_point(self.goal,box); cv2.circle(img,g,max(7,int(.04*sc)),(45,184,89),-1,cv2.LINE_AA)
        s=self.map_point(self.start,box); cv2.circle(img,s,max(5,int(.026*sc)),(80,126,245),2,cv2.LINE_AA)

        tt=min(float(t),replay.end_time); pose=replay.state_at(tt); trail=replay.trail_at(tt)
        pathpts=np.asarray([self.map_point(p,box) for p in trail],np.int32)
        if len(pathpts)>1: cv2.polylines(img,[pathpts],False,(250,193,83),3,cv2.LINE_AA)
        subgoal,waypoint_index=replay.active_subgoal(tt); sg=self.map_point(subgoal,box)
        cv2.drawMarker(img,sg,(50,224,236),cv2.MARKER_DIAMOND,18,3,cv2.LINE_AA)
        origin=self.map_point(pose[:2],box)
        # Sensor geometry follows the frozen 128-ray scan convention: heading +/- 90 degrees.
        lidar=self.geom.scan(pose,self.c)
        for i in range(0,len(lidar),4):
            angle=pose[2]-math.pi/2+i*math.pi/(len(lidar)-1)
            end=self.map_point((pose[0]+float(lidar[i])*math.cos(angle),pose[1]+float(lidar[i])*math.sin(angle)),box)
            cv2.line(img,origin,end,(92,160,197),1,cv2.LINE_AA)
        # The simulated robot footprint is a 0.075 m radius disc; arrow shows its true heading.
        radius_px=max(2,int(round(self.c.radius*sc)))
        cv2.circle(img,origin,radius_px,(35,112,249),-1,cv2.LINE_AA)
        cv2.circle(img,origin,radius_px,(244,247,250),2,cv2.LINE_AA)
        arrow_len=max(9,int(round(.22*sc)))
        tip=(int(round(origin[0]+arrow_len*math.cos(pose[2]))),int(round(origin[1]-arrow_len*math.sin(pose[2]))))
        cv2.arrowedLine(img,origin,tip,(253,253,253),3,cv2.LINE_AA,tipLength=.28)
        if replay.collisions and tt>=replay.end_time-1e-8:
            cv2.drawMarker(img,origin,(30,30,245),cv2.MARKER_TILTED_CROSS,28,4,cv2.LINE_AA)
        draw_text(img,panel_title,(x,y-12),.64)
        metrics=replay.metrics_at(tt,speed)
        return {'pose':pose,'subgoal':subgoal,'waypoint_index':waypoint_index,'metrics':metrics,'scale_px_per_m':sc,'robot_radius_px':radius_px}

    def single_frame(self,replay,t,speed):
        img=np.full((1080,1920,3),(24,31,40),np.uint8)
        draw_text(img,f"{replay.algorithm.upper()} FINAL POLICY | {speed:g}x PLAYBACK",(64,48),.92,(245,248,251),2)
        bx=(52,110,1010,900)
        info=self.draw_map(img,replay,t,bx,'Original maze | A* navigation subgoals | SAC motor control',speed)
        m=info['metrics']; px=1125; yy=150
        draw_text(img,'EPISODE 0 | BENCHMARK | FROZEN CHECKPOINT',(px,yy),.62,(113,211,244)); yy+=60
        draw_text(img,f"Simulation time  {m['elapsed']:7.2f} / {replay.end_time:.2f} s",(px,yy),.64); yy+=54
        draw_text(img,f"Playback speed    {speed:.0f}x  |  output 30 FPS",(px,yy),.64); yy+=54
        draw_text(img,f"Linear velocity    {m['v']:+.3f} m/s",(px,yy),.64); yy+=54
        draw_text(img,f"Angular velocity   {m['omega']:+.3f} rad/s",(px,yy),.64); yy+=54
        draw_text(img,f"Collision count    {m['collision_count']}",(px,yy),.64); yy+=54
        col=(82,225,126) if m['goal_status']=='GOAL REACHED' else (250,190,78)
        draw_text(img,f"Goal status         {m['goal_status']}",(px,yy),.64,col); yy+=68
        sg=info['subgoal'];
        draw_text(img,f"A* active subgoal   WP {info['waypoint_index']:02d}/{len(self.route.waypoints)-1}",(px,yy),.64,(83,226,231)); yy+=54
        draw_text(img,f"Subgoal (x, y)      ({sg[0]:+.2f}, {sg[1]:+.2f}) m",(px,yy),.61); yy+=76
        draw_text(img,f"Robot footprint     radius {self.c.radius:.3f} m ({2*self.c.radius:.3f} m diameter)",(px,yy),.52,(204,214,225)); yy+=54
        draw_text(img,'LiDAR: 128 rays over +/-90 deg; 32 shown',(px,yy),.52,(157,189,208)); yy+=42
        draw_text(img,f"World walls: {len(self.geom.low)} original AABBs | swept-clearance checked",(px,yy),.47,(157,189,208))
        # Legend and source data, kept away from the maze frame.
        draw_text(img,'Blue ring: start   Green: true goal   Cyan diamond: current A* subgoal',(54,1045),.46,(183,199,213),1)
        draw_text(img,'Recorded successful benchmark episode 0; deterministic locked SAC; no retraining',(1122,1045),.45,(183,199,213),1)
        return img

    def comparison_frame(self,sac,q,t):
        img=np.full((1080,1920,3),(24,31,40),np.uint8)
        draw_text(img,'Q-LEARNING vs SAC | MATCHED FROZEN BENCHMARK EPISODE 0 | 1x',(48,45),.88,(245,248,251),2)
        q_time=min(float(t),q.end_time)
        q_info=self.draw_map(img,q,q_time,(24,125,920,820),'Q-LEARNING | finite numerical action candidates',1.)
        sac_info=self.draw_map(img,sac,t,(976,125,920,820),'SAC | locked continuous-action policy',1.)
        for info,replay,x in [(q_info,q,60),(sac_info,sac,1010)]:
            m=info['metrics']; yy=991
            title='SAC' if replay is sac else 'Q-LEARNING'
            draw_text(img,f"{title}   t={m['elapsed']:.2f}s   v={m['v']:+.3f} m/s   omega={m['omega']:+.3f} rad/s",(x,yy),.54,(238,244,249),1)
            yy+=35
            status=m['goal_status']
            frozen=' | FROZEN AFTER COLLISION' if replay is q and t>=q.end_time and q.collisions else ''
            draw_text(img,f"collision count={m['collision_count']}   goal={status}{frozen}",(x,yy),.52,(255,148,132) if status=='COLLISION' else (96,228,142) if status=='GOAL REACHED' else (205,215,225),1)
        draw_text(img,f"Shared heading {sac.heading:+.4f} rad | original start (-3,-3) | true goal (+2.8,+2.8)",(48,1070),.40,(170,190,207),1)
        return img

def video_times(duration,speed):
    n=max(1,int(round(duration/speed*FPS)))
    return np.linspace(0.,duration,n,dtype=float)

def encode_video(path,times,frame_fn):
    tmp=path.with_name(path.stem+'.partial.mp4'); log=path.with_suffix('.ffmpeg.log')
    cmd=['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    with log.open('wb') as err:
        p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=err)
        try:
            for i,t in enumerate(times):
                frame=frame_fn(float(t))
                if frame.shape!=(1080,1920,3) or frame.dtype!=np.uint8: raise ValueError('Invalid frame raster')
                p.stdin.write(frame.tobytes())
                if i and i%300==0: print(f'{path.name}: rendered {i}/{len(times)} frames',flush=True)
            p.stdin.close(); rc=p.wait()
        except BaseException:
            if p.poll() is None: p.kill(); p.wait()
            raise
    if rc!=0: raise RuntimeError(f'ffmpeg returned {rc}; see {log}')
    os.replace(tmp,path); log.unlink(missing_ok=True)

def ffprobe(path):
    raw=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration','-show_entries','format=duration,size','-of','json',str(path)],text=True)
    return json.loads(raw)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-existing',action='store_true',help='reconstruct, decode and manifest already-rendered videos without re-encoding')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=json.loads(PROTOCOL.read_text()); final=json.loads((EVAL/'evaluation_config.json').read_text())
    config=json.loads((ROOT/'output/astar_guided/recovery_v12/v12b/astar_sac_seed42_v12b_scaled_25k/config.json').read_text())
    c=Config(**config['config']['env_config'])
    geom,start,goal=read_world(WORLD)
    route=AStarRoute(geom,start,goal,clearance=final['astar_clearance_m'],resolution=.1,waypoint_spacing=.4,
       waypoint_tolerance=final['astar_waypoint_tolerance_m'],recover_to_visible_previous_waypoint=final['astar_recover_to_visible_waypoint'],
       atomic_waypoint_advance=final['astar_atomic_waypoint_advance'],transition_clearance=final['astar_transition_clearance_m'],recovery_clearance=final['astar_recovery_clearance_m'])
    sac_all=read_rows(SAC_STEPS); q_all=read_rows(Q_STEPS)
    sac_rows=[r for r in sac_all if int(r['episode'])==0]; q_rows=[r for r in q_all if int(r['episode'])==0]
    sac_episode=next(r for r in read_rows(SAC_EPS) if int(r['episode'])==0)
    q_episode=next(r for r in read_rows(Q_EPS) if int(r['episode'])==0)
    if not sac_episode['success'] or sac_episode['collision'] or sac_episode['termination_reason']!='goal': raise RuntimeError('SAC benchmark episode 0 is not a clean goal success')
    if q_episode['success'] or not q_episode['collision']: raise RuntimeError('Q benchmark episode 0 is not the logged collision example')
    if sac_episode['heading']!=q_episode['heading']: raise RuntimeError('Paired heading mismatch')
    for data in (sac_rows,q_rows):
        if not data or data[0]['episode_step']!=1 or any(int(b['episode_step'])!=int(a['episode_step'])+1 for a,b in zip(data,data[1:])): raise RuntimeError('Incomplete or out-of-order episode telemetry')
    sac=Replay('sac',sac_rows,sac_episode,geom,start,goal,c,route)
    q=Replay('q_learning',q_rows,q_episode,geom,start,goal,c,route)
    if sac.min_clearance<=0: raise RuntimeError(f'SAC swept footprint clearance failed: {sac.min_clearance:.6f} m at t={sac.min_clearance_time}')
    if q.min_clearance<=0: raise RuntimeError(f'Q actual swept path clearance failed: {q.min_clearance:.6f} m at t={q.min_clearance_time}')
    if not sac.goal_reached or sac.collisions!=0 or q.collisions!=1: raise RuntimeError('Unexpected replay terminal outcomes')
    renderer=Renderer(geom,start,goal,route,c)
    sources=[WORLD,PROTOCOL,LOCK,LOCK_DIR/'lock_manifest.json',SAC_STEPS,SAC_EPS,Q_STEPS,Q_EPS,
       ROOT/'output/astar_guided/recovery_v12/v12b/astar_sac_seed42_v12b_scaled_25k/config.json',
       ROOT/'tools/create_realtime_replay_videos.py']
    videos={}
    for name,speed in SIM_SPEEDS.items():
        path=OUT/name; times=video_times(sac.end_time,speed)
        if not args.validate_existing:
            encode_video(path,times,lambda t,sp=speed:renderer.single_frame(sac,t,sp))
        videos[name]=inspect_video(path,len(times),sac.end_time/speed)
    cmp_path=OUT/'Q_Learning_vs_SAC_Realtime.mp4'; cmp_times=video_times(sac.end_time,1.)
    if not args.validate_existing:
        encode_video(cmp_path,cmp_times,lambda t:renderer.comparison_frame(sac,q,t))
    videos[cmp_path.name]=inspect_video(cmp_path,len(cmp_times),sac.end_time)
    manifest={'schema':'micromouse-realtime-replay-v1','created_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
      'source':{'branch':'research/mapless-q-sac','published_locked_checkpoint':str(LOCK.relative_to(ROOT)),
        'checkpoint_sha256':sha(LOCK),'checkpoint_was_loaded_or_modified':False,
        'sac_log':str(SAC_STEPS.relative_to(ROOT)),'sac_log_sha256':sha(SAC_STEPS),
        'q_log':str(Q_STEPS.relative_to(ROOT)),'q_log_sha256':sha(Q_STEPS),
        'world_file':str(WORLD.relative_to(ROOT)),'world_sha256':sha(WORLD),
        'protocol_file':str(PROTOCOL.relative_to(ROOT)),'protocol_sha256':sha(PROTOCOL),
        'source_sac_eval_run':'locked v12b deterministic benchmark episode 0','source_q_eval_run':'matched v12b deterministic benchmark episode 0'},
      'simulation':{'control_interval_seconds':c.dt,'kinematics_substep_seconds':c.subdt,'substeps_per_control':round(c.dt/c.subdt),
        'video_fps':FPS,'canvas_px':list(SCENE),'robot_footprint_model':'disc; radius .075 m plus .012 m collision margin; heading arrow length .22 m',
        'lidar':'recomputed from original world at each rendered pose using 128 rays; angles heading-90deg + i*180deg/127; every fourth ray drawn',
        'astar_waypoints_m':route.waypoints.tolist(),'original_wall_count':int(len(geom.low)),'goal_xy_m':list(goal),'start_xy_m':list(start)},
      'episodes':{'sac':episode_report(sac),'q_learning':episode_report(q)},
      'independent_swept_footprint_check':{'method':'Exact segment-to-AABB distance against every original world wall per accepted 16 ms kinematic interval; robot radius plus configured margin plus constant-twist arc-deviation bound. Arena boundary clearance checked separately.',
        'wall_boxes_checked_by_episode':{'sac':sac.wall_checks,'q_learning':q.wall_checks},'sac_substeps_checked':sac.substep_checks,'sac_min_clearance_m':sac.min_clearance,
        'sac_min_clearance_time_s':sac.min_clearance_time,'sac_pass':sac.min_clearance>0,
        'q_committed_substeps_checked':q.substep_checks,'q_committed_path_min_clearance_m':q.min_clearance,
        'q_min_clearance_time_s':q.min_clearance_time,'q_pass_before_logged_collision':q.min_clearance>0,
        'q_rejected_collision_attempt_clearance_m':q.collision_attempt_clearance,
        'q_collision_attempt_not_moved_or_drawn_through_wall':True},
      'playback':{**videos,'comparison_q_panel_freezes_at_collision':True,'comparison_clock_follows_sac_simulation_time':True}}
    mp=OUT/'validation_manifest.json'; mp.write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'outputs':videos,'sac_clearance_m':sac.min_clearance,'sac_max_reconstruction_error':sac.max_pose_error,
      'q_clearance_m':q.min_clearance,'q_max_reconstruction_error':q.max_pose_error,'manifest':str(mp.relative_to(ROOT))},indent=2))

def episode_report(r):
    return {'episode':int(r.episode['episode']),'heading_rad':r.heading,'success':bool(r.episode['success']),
      'collision_count':int(r.episode['collision_count']),'termination_reason':r.episode['termination_reason'],
      'logged_control_steps':len(r.rows),'sim_duration_s':r.total_time,'reconstructed_end_pose':r.final_pose.tolist(),
      'goal_distance_at_end_m':goal_relative(r.final_pose,r.goal)[0],'max_pose_error_vs_log':r.max_pose_error,
      'max_wheel_error_vs_log':r.max_wheel_error,'replayed_accepted_substeps':r.substep_checks,'rejected_collision_substeps':r.collisions,
      'endpoint_reconstruction_pass':r.max_pose_error<=2e-7 and r.max_wheel_error<=2e-7}

def inspect_video(path,expected_frames,target_duration):
    probe=ffprobe(path); stream=probe['streams'][0]; cap=cv2.VideoCapture(str(path)); decoded=0
    while True:
        ok,_=cap.read()
        if not ok: break
        decoded+=1
    cap.release()
    fps_num,fps_den=map(int,stream['avg_frame_rate'].split('/')); fps=fps_num/fps_den
    duration=float(probe['format']['duration']); frames=int(stream['nb_frames'])
    if (int(stream['width']),int(stream['height']))!=(1920,1080) or abs(fps-FPS)>1e-9 or frames!=expected_frames or decoded!=expected_frames:
        raise RuntimeError(f'Video validation failed: {path.name}: {stream} decoded={decoded}')
    if abs(duration-target_duration)>1./FPS+1e-4: raise RuntimeError(f'Duration mismatch {path.name}: {duration} vs {target_duration}')
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(path),'-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    return {'path':str(path.relative_to(ROOT)),'sha256':sha(path),'bytes':path.stat().st_size,
      'width':int(stream['width']),'height':int(stream['height']),'fps':fps,'frames':frames,'decoded_frames':decoded,
      'duration_s':duration,'target_sim_playback_duration_s':target_duration,'codec':stream['codec_name'],'decode_pass':True}

if __name__=='__main__': main()
