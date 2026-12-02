#!/usr/bin/env python3
"""Reconcile A*-guided run telemetry and produce figures, summaries and videos."""
import gzip, hashlib, json, math, sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'controllers/micromouse'))
from mapless.core import read_world
from mapless.astar import AStarRoute

OUT=ROOT/'output/astar_guided'
ART=OUT/'analysis/study_v1'
VID=OUT/'videos/study_v1'
FIG=ART/'figures'
Q=OUT/'q_learning/astar_q_seed42_v1_50k'
S50=OUT/'sac/astar_sac_seed42_v1_matched50k'
S100=OUT/'sac/astar_sac_seed42_v1_extended100k'
E50=OUT/'comparison/study_v1/matched_50k'
E100=OUT/'comparison/study_v1/extended_100k'
for d in [ART,VID,FIG]: d.mkdir(parents=True,exist_ok=True)

def rows(path):
    with gzip.open(path,'rt') as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def episode_summary(p):
    return json.loads(p.read_text())

def gather_training(path, stride=250):
    selected=[]; count=0; rewards=[]; xs=[]; ys=[]; actions=[]; td=[]; eps=[]; unique=[]; qsize=[]; losses=[]; ent=[]
    prev_sim=-1.; episode=0; episode_reward=0.
    for r in rows(path):
        count+=1; sim=r.get('sim_time')
        if r.get('algorithm')=='sac' and sim is not None and sim+1e-8 < prev_sim: episode+=1
        elif r.get('algorithm')=='q_learning': episode=r.get('episode') or episode
        if sim is not None: prev_sim=sim
        reward=r.get('reward'); episode_reward+=float(reward or 0.)
        if count%stride==0 or r.get('terminated') or r.get('truncated'):
            selected.append((episode,r))
        if reward is not None: rewards.append((int(r.get('global_step') or count),float(reward)))
        pose=r.get('pose'); command=r.get('action_executed')
        if pose: xs.append(pose[0]); ys.append(pose[1])
        if command: actions.append(command)
        if r.get('td_error') is not None: td.append(float(r['td_error']))
        if r.get('epsilon') is not None: eps.append(float(r['epsilon']))
        if r.get('unique_states') is not None: unique.append((count,int(r['unique_states'])))
        if r.get('unique_state_actions') is not None: qsize.append((count,int(r['unique_state_actions'])))
        if r.get('actor_loss') is not None: losses.append((count,float(r['actor_loss']),float(r.get('critic_loss') or 0)))
        if r.get('entropy_coefficient') is not None: ent.append((count,float(r['entropy_coefficient'])))
    return {'rows':count,'selected':selected,'rewards':rewards,'xs':xs,'ys':ys,'actions':actions,'td':td,'epsilon':eps,'unique':unique,'qsize':qsize,'losses':losses,'entropy':ent}

q=gather_training(Q/'telemetry/steps.jsonl.gz')
s50=gather_training(S50/'telemetry/steps.jsonl.gz')
s100=gather_training(S100/'telemetry/steps.jsonl.gz')
eval_specs=[('matched',E50),('extended',E100)]
ev={}
for label,d in eval_specs:
    ev[label]={}
    for algo in ['q_learning','sac']:
        ep=episode_summary(d/f'{algo}_{label}_50k_episodes.json') if False else None
        # Exact file names use evaluator labels.
        lab='matched_50k' if label=='matched' else 'extended_100k'
        epfile=d/f'{algo}_{lab}_episodes.jsonl.gz'
        stepfile=d/f'{algo}_{lab}_steps.jsonl.gz'
        ep_rows=list(rows(epfile)); sm=json.loads((d/f'{algo}_{lab}_summary.json').read_text())
        frame=[]
        for i,r in enumerate(rows(stepfile)):
            if i%20==0 or r.get('terminated') or r.get('truncated'): frame.append(r)
        ev[label][algo]={'episodes':ep_rows,'summary':sm,'frames':frame,'step_rows':sum(e['steps'] for e in ep_rows)}

# Reconcile step and episode totals; evaluation rows are exact complete logs.
for name,data,expected in [('Q50',q,50000),('SAC50',s50,50000),('SAC100_extension',s100,50000)]:
    if data['rows']!=expected: raise RuntimeError(f'{name}: telemetry rows {data["rows"]} != expected {expected}')
for label in ev:
    for algo in ev[label]:
        x=ev[label][algo]
        if sum(int(e['steps']) for e in x['episodes'])!=x['step_rows']:
            raise RuntimeError(f'{label}/{algo}: step/episode reconciliation failed')

# Training charts.
plt.figure(figsize=(8,4.5))
for name,d in [('Q-Learning 50k',q),('SAC 50k',s50),('SAC 100k',s100)]:
    a=np.asarray(d['rewards'],dtype=float)
    if len(a):
        window=1000; xx=[]; yy=[]
        for i in range(window,len(a)+window,window):
            z=a[max(0,i-window):min(i,len(a))]
            if len(z): xx.append(min(i,len(a))); yy.append(float(z[:,1].mean()))
        plt.plot(xx,yy,label=name)
plt.xlabel('Training step'); plt.ylabel('Mean reward per 1,000 decisions'); plt.legend(); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(FIG/'training_reward.png',dpi=160); plt.close()
plt.figure(figsize=(8,4.5))
if q['unique']: plt.plot(*np.asarray(q['unique']).T,label='Unique states')
if q['qsize']: plt.plot(*np.asarray(q['qsize']).T,label='Visited state-action pairs')
plt.xlabel('Q-Learning step'); plt.ylabel('Count'); plt.legend(); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(FIG/'q_table_growth.png',dpi=160); plt.close()
plt.figure(figsize=(8,4.5))
for name,d in [('SAC matched 50k',s50),('SAC extended to 100k',s100)]:
    if d['losses']:
        a=np.asarray(d['losses']); plt.plot(a[:,0],a[:,1],alpha=.8,label=f'{name} actor loss')
plt.xlabel('Global training step'); plt.ylabel('Actor loss (SB3 logged)'); plt.legend(); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(FIG/'sac_actor_loss.png',dpi=160); plt.close()
plt.figure(figsize=(8,4.5))
for label in ['matched','extended']:
    for algo in ['q_learning','sac']:
        er=ev[label][algo]['episodes']; y=[int(x['steps']) for x in er]
        name='Q-Learning' if algo=='q_learning' else 'SAC'
        stage='matched' if label=='matched' else 'extended'
        plt.plot(np.arange(1,len(y)+1),y,marker='o',ms=3,label=f'{name} {stage}')
plt.xlabel('Paired episode'); plt.ylabel('Decisions to terminal'); plt.legend(); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(FIG/'evaluation_steps.png',dpi=160); plt.close()
plt.figure(figsize=(8,4.5))
for name,d in [('SAC matched',s50),('SAC extended',s100)]:
    a=np.asarray(d['actions'],dtype=float)
    if len(a): plt.scatter(a[::30,0],a[::30,1],s=8,alpha=.35,label=name)
plt.xlabel('Linear velocity (m/s)'); plt.ylabel('Angular velocity (rad/s)'); plt.legend(); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(FIG/'continuous_actions.png',dpi=160); plt.close()

# Maze drawing and MP4s use only logged poses, executed actions and sensor scans.
geom,start,goal=read_world(ROOT/'worlds/world.wbt')
route=AStarRoute(geom,start,goal)
W=720; PAD=48; x0,x1,y0,y1=geom.bounds; scale=(W-2*PAD)/max(x1-x0,y1-y0)
def xy(p): return (int(PAD+(p[0]-x0)*scale),int(W-PAD-(p[1]-y0)*scale))
def base_frame():
    im=np.full((W,W,3),248,np.uint8)
    for lo,hi in zip(geom.low,geom.high): cv2.rectangle(im,xy(lo),xy(hi),(205,210,216),-1)
    cv2.rectangle(im,xy((x0,y0)),xy((x1,y1)),(80,85,95),2)
    pts=np.array([xy(p) for p in route.path],np.int32); cv2.polylines(im,[pts],False,(205,226,240),2)
    cv2.circle(im,xy(goal),9,(45,170,65),-1); cv2.circle(im,xy(start),6,(70,70,230),-1)
    return im
def frame_for(r,trail,title):
    im=base_frame(); pts=[xy(p) for p in trail]
    if len(pts)>1: cv2.polylines(im,[np.asarray(pts,np.int32)],False,(190,90,30),2)
    p=r.get('pose');
    if p:
        center=xy(p[:2]); cv2.circle(im,center,7,(25,35,220),-1)
        rays=r.get('lidar_raw') or []
        if rays:
            angles=np.linspace(-math.pi/2,math.pi/2,len(rays))+p[2]
            for d,a in zip(rays[::8],angles[::8]):
                end=xy((p[0]+d*math.cos(a),p[1]+d*math.sin(a))); cv2.line(im,center,end,(205,205,205),1)
        act=r.get('action_executed') or [0,0]
        sub=r.get('navigation_subgoal')
        cv2.putText(im,f'{title} | ep {r.get("episode")} step {r.get("episode_step")} | a=({act[0]:.2f},{act[1]:.2f})',(22,28),cv2.FONT_HERSHEY_SIMPLEX,.52,(20,20,20),1,cv2.LINE_AA)
        cv2.putText(im,f'reward {float(r.get("reward") or 0):.2f} | collision {bool(r.get("collision"))} | goal dist {float(r.get("distance_to_goal") or 0):.2f} m',(22,52),cv2.FONT_HERSHEY_SIMPLEX,.48,(20,20,20),1,cv2.LINE_AA)
        if r.get('unique_states') is not None:
            cv2.putText(im,f'Q table: states {r["unique_states"]:,} | visited state-action pairs {r.get("unique_state_actions",0):,}',(22,76),cv2.FONT_HERSHEY_SIMPLEX,.48,(20,20,20),1,cv2.LINE_AA)
        if sub: cv2.circle(im,xy(sub),5,(20,150,230),-1)
    return im
def save_video(name,sequence,source,description,fps=24):
    path=VID/name; fourcc=cv2.VideoWriter_fourcc(*'mp4v'); writer=cv2.VideoWriter(str(path),fourcc,fps,(W,W))
    if not writer.isOpened(): raise RuntimeError('Could not open video writer '+str(path))
    mapping=[]; trail=[]; prev_run=None; prev_ep=None
    for idx,item in enumerate(sequence):
        label,r=item if isinstance(item,tuple) else ('',item)
        if r.get('pose'):
            if prev_run!=label or prev_ep!=r.get('episode'): trail=[]
            prev_run=label; prev_ep=r.get('episode')
            trail.append(r['pose'][:2])
        writer.write(frame_for(r,trail,label or description)); mapping.append({'frame':idx,'run':label,'global_step':r.get('global_step'),'episode':r.get('episode'),'episode_step':r.get('episode_step'),'heading':r.get('heading')})
    writer.release()
    if not mapping: raise RuntimeError('No frames for '+name)
    manifest={'video':name,'description':description,'frame_count':len(mapping),'fps':fps,'duration_seconds':len(mapping)/fps,'frame_mapping':mapping,'sources':{str(p.relative_to(ROOT)):sha(p) for p in source},'sha256':sha(path)}
    (VID/(name+'.manifest.json')).write_text(json.dumps(manifest,indent=2)+'\n')

# Keep every completed training episode's terminal frame and sample long runs at 250 steps.
training=[]
for label,d,path in [('Q 50k',q,Q/'telemetry/steps.jsonl.gz'),('SAC matched 50k',s50,S50/'telemetry/steps.jsonl.gz'),('SAC extended',s100,S100/'telemetry/steps.jsonl.gz')]:
    for ep,r in d['selected']: training.append((label,r))
save_video('training_comparison.mp4',training,[Q/'telemetry/steps.jsonl.gz',S50/'telemetry/steps.jsonl.gz',S100/'telemetry/steps.jsonl.gz'],'Episode-end frames for every recorded episode plus 250-step samples; source logs are complete')
for label,episodes in [('matched',ev['matched']),('extended',ev['extended'])]:
    sequence=[]
    for algo in ['q_learning','sac']:
        sequence.extend([(f'{label} {algo}',r) for r in episodes[algo]['frames']])
    save_video('evaluation_'+label+'.mp4',sequence,[E50/'q_learning_matched_50k_steps.jsonl.gz',E50/'sac_matched_50k_steps.jsonl.gz'] if label=='matched' else [E100/'q_learning_extended_100k_steps.jsonl.gz',E100/'sac_extended_100k_steps.jsonl.gz'],f'Frozen evaluation trajectories sampled every twentieth decision and at episode endings')
# Named visualization set required by the research protocol.
save_video('evaluation_side_by_side.mp4',[(f'{a} {al}',r) for al in ['matched','extended'] for a in ['q_learning','sac'] for r in ev[al][a]['frames']],[E50/'q_learning_matched_50k_steps.jsonl.gz',E50/'sac_matched_50k_steps.jsonl.gz',E100/'q_learning_extended_100k_steps.jsonl.gz',E100/'sac_extended_100k_steps.jsonl.gz'],'Frozen matched and extended evaluation trajectories; every twentieth decision and episode endings')
qframes=[('Q table growth',r) for _,r in q['selected']]
save_video('q_table_growth.mp4',qframes,[Q/'telemetry/steps.jsonl.gz'],'Q-Learning table counts are available in the source telemetry; frames show actual episode-end and sampled poses')
acts=[]
for label,d in [('SAC matched',s50),('SAC extended',s100)]: acts.extend([(label,r) for _,r in d['selected']])
save_video('continuous_action_comparison.mp4',acts,[S50/'telemetry/steps.jsonl.gz',S100/'telemetry/steps.jsonl.gz'],'Actual SAC executed continuous actions, sampled every 250 decisions and episode endings')
traj=[(f'{a} {al}',r) for al in ['matched','extended'] for a in ['q_learning','sac'] for r in ev[al][a]['frames']]
save_video('trajectory_comparison.mp4',traj,[E50/'q_learning_matched_50k_steps.jsonl.gz',E50/'sac_matched_50k_steps.jsonl.gz',E100/'q_learning_extended_100k_steps.jsonl.gz',E100/'sac_extended_100k_steps.jsonl.gz'],'Logged frozen-evaluation trajectories')

resource={}
for name,path in [('Q50',Q/'telemetry/resources.jsonl.gz'),('SAC50',S50/'telemetry/resources.jsonl.gz'),('SAC100',S100/'telemetry/resources.jsonl.gz')]:
    a=list(rows(path)); resource[name]={'samples':len(a),'peak_rss_bytes':max((int(x['process_tree_rss_bytes']) for x in a),default=None),'mean_cpu_percent':float(np.mean([x['process_cpu_percent'] for x in a if x.get('process_cpu_percent') is not None])) if any(x.get('process_cpu_percent') is not None for x in a) else None}
summary={'protocol_sha256':sha(ROOT/'configs/mapless/experiment_astar_v1.json'),'world_sha256':sha(ROOT/'worlds/world.wbt'),'training':{'q_50k_rows':q['rows'],'sac_matched_rows':s50['rows'],'sac_extension_rows':s100['rows'],'sac_total_steps':100000,'sac_extension_termination':episode_summary(S100/'termination.json'),'resources':resource},'evaluations':{label:{algo:data['summary'] for algo,data in results.items()} for label,results in ev.items()},'training_telemetry_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [Q/'telemetry/steps.jsonl.gz',S50/'telemetry/steps.jsonl.gz',S100/'telemetry/steps.jsonl.gz']},'evaluation_heading_hash':json.loads((E50/'evaluation_config.json').read_text())['headings_sha256'],'figures':{},'videos':{}}
for p in FIG.glob('*.png'): summary['figures'][p.name]={'sha256':sha(p),'bytes':p.stat().st_size}
for p in VID.glob('*.mp4'): summary['videos'][p.name]={'sha256':sha(p),'bytes':p.stat().st_size}
(ART/'analysis_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({'training_frames':len(training),'figures':len(summary['figures']),'videos':len(summary['videos']),'eval':summary['evaluations'],'resource':resource},indent=2))
