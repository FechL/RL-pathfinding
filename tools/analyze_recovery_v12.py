#!/usr/bin/env python3
"""Reconcile v12b telemetry and create evidence-derived figures and videos."""
import gzip, hashlib, json, math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'output/astar_guided/recovery_v12'
RUNS = {
    'sac': BASE / 'v12b/astar_sac_seed42_v12b_scaled_25k',
    'q_learning': BASE / 'q_learning/q_learning_seed42_v12b_matched25k',
}
EVALS = {name: BASE / f'final_evaluations/{name}_12' for name in ('benchmark','heldout','confirmation')}
ART = BASE / 'analysis'
FIG = ART / 'figures'
VID = BASE / 'videos'
for d in (FIG, VID): d.mkdir(parents=True, exist_ok=True)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def rows(path):
    with gzip.open(path,'rt') as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def summarize_training(algo, directory):
    data=list(rows(directory/'telemetry/steps.jsonl.gz'))
    episodes=list(rows(directory/'telemetry/episodes.jsonl.gz'))
    resources=list(rows(directory/'telemetry/resources.jsonl.gz'))
    result={'steps':len(data),'episode_rows':len(episodes),'episodes':episodes,
            'successes':sum(bool(x.get('success')) for x in data),
            'collisions':sum(bool(x.get('collision')) for x in data),
            'max_validated_waypoint':max((int(x.get('route_validated_progress_index') or 0) for x in data),default=0),
            'resources':{'samples':len(resources),
             'peak_rss_bytes':max((int(x.get('process_tree_rss_bytes') or 0) for x in resources),default=None),
             'mean_cpu_percent':float(np.mean([x['process_cpu_percent'] for x in resources if x.get('process_cpu_percent') is not None])) if any(x.get('process_cpu_percent') is not None for x in resources) else None},
            'telemetry_sha256':sha(directory/'telemetry/steps.jsonl.gz')}
    if len(data)!=25000: raise ValueError(f'{algo} training rows {len(data)} != 25000')
    return data,result

train={}; train_summary={}
for algo,path in RUNS.items(): train[algo],train_summary[algo]=summarize_training(algo,path)

eval_data={}; eval_summary={}
for split,directory in EVALS.items():
    eval_data[split]={}; eval_summary[split]={}
    for algo in ('q_learning','sac'):
        label='v12b_locked_25k'
        ep_path=directory/f'{algo}_{label}_episodes.jsonl.gz'
        step_path=directory/f'{algo}_{label}_steps.jsonl.gz'
        summary=json.loads((directory/f'{algo}_{label}_summary.json').read_text())
        episodes=list(rows(ep_path)); steps=list(rows(step_path))
        if sum(int(e['steps']) for e in episodes)!=len(steps): raise ValueError(f'{split}/{algo}: episode/step mismatch')
        if len(episodes)!=12: raise ValueError(f'{split}/{algo}: expected 12 episodes')
        eval_data[split][algo]={'episodes':episodes,'steps':steps,'summary':summary,
          'episode_sha256':sha(ep_path),'step_sha256':sha(step_path)}
        eval_summary[split][algo]=summary

selection=json.loads((BASE/'v12b/selection_25k_seed20261202/sac_v12b_step25k_summary.json').read_text())
protocol=ROOT/'configs/mapless/experiment_astar_sac_recovery_v12b_final_comparison.json'
world=ROOT/'worlds/world.wbt'
summary={'study':'A*-guided v12b recovery','candidate':'locked SAC step 25,000',
 'protocol_sha256':sha(protocol),'world_sha256':sha(world),'training':train_summary,
 'selection_only':selection,'evaluations':eval_summary,
 'acceptance':{split:{'sac_successes':eval_summary[split]['sac']['successes'],
                      'sac_collisions':eval_summary[split]['sac']['collision_episodes'],
                      'passes':eval_summary[split]['sac']['successes']>=10 and eval_summary[split]['sac']['collision_episodes']==0}
              for split in EVALS},
 'artifacts':{'figures':{},'videos':{}},
 'evaluation_hashes':{split:{algo:{'episodes':eval_data[split][algo]['episode_sha256'],'steps':eval_data[split][algo]['step_sha256']} for algo in ('q_learning','sac')} for split in EVALS}}
summary['acceptance']['all_sets_pass']=all(x['passes'] for x in summary['acceptance'].values())

def rolling(a, width=500):
    x=np.asarray(a,float); out=[]
    for i in range(width,len(x)+width,width): out.append((min(i,len(x)),float(np.mean(x[max(0,i-width):min(i,len(x))]))))
    return np.asarray(out)

# Actual training reward, Q table coverage, and SAC update/action diagnostics.
fig,ax=plt.subplots(figsize=(8.2,4.8))
for algo,label,color in [('q_learning','Q-Learning','tab:orange'),('sac','SAC','tab:blue')]:
    curve=rolling([r['reward'] for r in train[algo]])
    ax.plot(curve[:,0],curve[:,1],label=label,color=color)
ax.set(xlabel='Training environment steps',ylabel='Mean reward per 500 steps',title='Training reward (25,000 matched steps)'); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(FIG/'training_reward.png',dpi=170); plt.close(fig)

q=train['q_learning']; fig,ax=plt.subplots(figsize=(8.2,4.8))
ax.plot([r['global_step'] for r in q],[r['unique_states'] for r in q],label='Unique states')
ax.plot([r['global_step'] for r in q],[r['unique_state_actions'] for r in q],label='Visited state-action pairs')
ax.set(xlabel='Training steps',ylabel='Sparse table count',title='Tabular Q coverage'); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(FIG/'q_table_growth.png',dpi=170); plt.close(fig)

s=train['sac']; fig,axs=plt.subplots(2,1,figsize=(8.2,6.0),sharex=True)
valid=[r for r in s if r.get('actor_loss') is not None]
if valid:
    axs[0].plot([r['global_step'] for r in valid],[r['actor_loss'] for r in valid],label='Actor loss',lw=.8)
    axs[0].plot([r['global_step'] for r in valid],[r['critic_loss'] for r in valid],label='Critic loss',lw=.8,alpha=.7)
    axs[0].legend()
axs[0].set_ylabel('Logged loss'); axs[0].grid(alpha=.2)
axs[1].plot([r['global_step'] for r in s],[r['action_executed'][0] for r in s],label='v (m/s)',alpha=.7)
axs[1].plot([r['global_step'] for r in s],[r['action_executed'][1] for r in s],label='omega (rad/s)',alpha=.7)
axs[1].set(xlabel='Training steps',ylabel='Executed action',title='SAC update losses and continuous motor actions'); axs[1].legend(); axs[1].grid(alpha=.2); fig.tight_layout(); fig.savefig(FIG/'sac_losses_actions.png',dpi=170); plt.close(fig)

fig,axs=plt.subplots(1,2,figsize=(9,4.6))
for algo,label,color in [('q_learning','Q-Learning','tab:orange'),('sac','SAC','tab:blue')]:
    d=train[algo]; axs[0].hist([r['action_executed'][0] for r in d],bins=35,alpha=.55,label=label,color=color)
    axs[1].hist([r['action_executed'][1] for r in d],bins=35,alpha=.55,label=label,color=color)
axs[0].set(xlabel='v (m/s)',ylabel='Logged decisions',title='Linear actions'); axs[1].set(xlabel='omega (rad/s)',ylabel='Logged decisions',title='Angular actions')
for ax in axs: ax.grid(alpha=.2); ax.legend()
fig.suptitle('Executed training action distributions'); fig.tight_layout(); fig.savefig(FIG/'action_distributions.png',dpi=170); plt.close(fig)

labels=['Benchmark','Held-out','Confirmation']; x=np.arange(3); width=.34
fig,ax=plt.subplots(figsize=(8.2,4.8))
for j,(algo,label,color) in enumerate([('q_learning','Q-Learning','tab:orange'),('sac','SAC','tab:blue')]):
    succ=[eval_summary[split][algo]['successes'] for split in EVALS]
    ax.bar(x+(j-.5)*width,succ,width,label=label,color=color)
ax.axhline(10,color='black',ls='--',lw=1,label='Acceptance threshold: 10/12')
ax.set(xticks=x,xticklabels=labels,ylabel='Goal successes / 12',ylim=(0,12.5),title='Frozen original-start evaluation'); ax.legend(ncol=3,fontsize=8); ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(FIG/'frozen_successes.png',dpi=170); plt.close(fig)

fig,axs=plt.subplots(1,2,figsize=(9,4.7))
for algo,label,color in [('q_learning','Q-Learning','tab:orange'),('sac','SAC','tab:blue')]:
    vals=[eval_summary[z][algo]['mean_steps'] for z in EVALS]; axs[0].plot(labels,vals,marker='o',label=label,color=color)
    vals=[eval_summary[z][algo]['mean_path_length'] for z in EVALS]; axs[1].plot(labels,vals,marker='o',label=label,color=color)
axs[0].set(ylabel='Mean decisions to terminal',title='Episode length'); axs[1].set(ylabel='Mean path length (m)',title='Travel distance')
for ax in axs: ax.grid(alpha=.25); ax.legend()
fig.tight_layout(); fig.savefig(FIG/'frozen_steps_path.png',dpi=170); plt.close(fig)

# Reconstruct video frames from logged actual poses/actions and maze geometry.
import sys
sys.path.insert(0,str(ROOT/'controllers/micromouse'))
from mapless.core import read_world
geom,start,goal=read_world(world)
W=512; PAD=32; xmin,xmax,ymin,ymax=geom.bounds; scale=(W-2*PAD)/max(xmax-xmin,ymax-ymin)
def xy(p): return (int(PAD+(p[0]-xmin)*scale),int(W-PAD-(p[1]-ymin)*scale))
def base_frame():
    im=np.full((W,W,3),248,np.uint8)
    for lo,hi in zip(geom.low,geom.high): cv2.rectangle(im,xy(lo),xy(hi),(208,215,220),-1)
    cv2.rectangle(im,xy((xmin,ymin)),xy((xmax,ymax)),(65,75,85),2)
    cv2.circle(im,xy(goal),8,(50,165,55),-1); cv2.circle(im,xy(start),7,(40,50,220),-1)
    return im
def put(im,text,y,color=(35,45,55)): cv2.putText(im,text,(PAD,y),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
def save_video(name, specs, source_paths, note):
    path=VID/name; fps=12; writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(W,W))
    if not writer.isOpened(): raise RuntimeError(f'Cannot open video {path}')
    count=0; current={}
    for title,record,episode_key in specs:
        ep=record.get('episode',0); key=(title,ep)
        if key not in current: current[key]=[]
        pose=record.get('pose')
        if pose: current[key].append(tuple(pose[:2]))
        im=base_frame(); pts=[xy(p) for p in current[key]]
        if len(pts)>1: cv2.polylines(im,[np.asarray(pts,np.int32)],False,(40,125,210),2)
        if pose: cv2.circle(im,xy(pose[:2]),7,(30,40,215),-1)
        rays=record.get('lidar_raw') or []
        if pose and rays:
            angle0=pose[2]
            for k,d in enumerate(rays[::8]):
                a=angle0-math.pi/2+k*2*math.pi/len(rays)
                cv2.line(im,xy(pose[:2]),xy((pose[0]+d*math.cos(a),pose[1]+d*math.sin(a))),(190,195,195),1)
        action=record.get('action_executed') or [0,0]
        put(im,title,24); put(im,f"Episode {ep} step {record.get('episode_step')} | v={action[0]:.3f} m/s  omega={action[1]:.3f} rad/s",47)
        put(im,f"validated waypoint {record.get('route_validated_progress_index',0)} | collision={record.get('collision',False)} | success={record.get('success',False)}",69)
        if record.get('unique_states') is not None:
            put(im,f"unique states={record['unique_states']} | state-action pairs={record.get('unique_state_actions',0)}",91)
        writer.write(im); count+=1
    writer.release()
    meta={'file':name,'frames':count,'fps':fps,'sampling':'training every 200 decisions plus episode endings; evaluation every 40 decisions plus episode endings','source_note':note,
          'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in source_paths},'video_sha256':sha(path),'bytes':path.stat().st_size}
    return meta

training_specs=[]
for algo in ('q_learning','sac'):
    selected={}
    for i,r in enumerate(train[algo]):
        if i%200==0 or r.get('terminated') or r.get('truncated'): selected[i]=r
    training_specs += [(algo+' training',r,algo) for r in selected.values()]
training_meta=save_video('training_comparison.mp4',training_specs,[RUNS[a]/'telemetry/steps.jsonl.gz' for a in RUNS],'Actual logged training trajectories, sampled; see frame sampling declaration')

def eval_specs_for(splits,algos,stride=40):
    out=[]
    for split in splits:
        for algo in algos:
            steps=eval_data[split][algo]['steps']; selected={}
            for i,r in enumerate(steps):
                if i%stride==0 or r.get('terminated') or r.get('truncated'): selected[i]=r
            out += [(f'{split} {algo}',r,(split,algo)) for r in selected.values()]
    return out
eval_paths=[EVALS[s]/f'{a}_v12b_locked_25k_steps.jsonl.gz' for s in EVALS for a in ('q_learning','sac')]
vmeta={}
vmeta['training_comparison.mp4']=training_meta
def save_side_by_side(path):
    out=VID/'evaluation_side_by_side.mp4'; writer=cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*'mp4v'),12,(2*W,W))
    if not writer.isOpened(): raise RuntimeError('Cannot open side-by-side evaluation video')
    count=0
    for split in EVALS:
      qeps=eval_data[split]['q_learning']['episodes']; seps=eval_data[split]['sac']['episodes']
      for episode in range(12):
        qrows=[r for r in eval_data[split]['q_learning']['steps'] if r.get('episode')==episode]
        srows=[r for r in eval_data[split]['sac']['steps'] if r.get('episode')==episode]
        if not qrows or not srows: raise ValueError(f'missing paired frozen episode {split}/{episode}')
        qmax=max(int(r.get('episode_step') or 0) for r in qrows); smax=max(int(r.get('episode_step') or 0) for r in srows)
        horizon=max(qmax,smax); sample=sorted(set(range(1,horizon+1,80))|{horizon})
        for step in sample:
          panels=[]
          for algo,records,label in [('q_learning',qrows,'Q-Learning'),('sac',srows,'SAC')]:
            record=max((r for r in records if int(r.get('episode_step') or 0)<=step),key=lambda r:int(r.get('episode_step') or 0),default=records[0])
            im=base_frame(); trail=[xy(r['pose'][:2]) for r in records if int(r.get('episode_step') or 0)<=step and r.get('pose')]
            if len(trail)>1: cv2.polylines(im,[np.asarray(trail,np.int32)],False,(40,125,210),2)
            pose=record.get('pose')
            if pose: cv2.circle(im,xy(pose[:2]),7,(30,40,215),-1)
            action=record.get('action_executed') or [0,0]
            put(im,f'{split.title()} | {label}',24)
            put(im,f"episode {episode+1}/12 | step {record.get('episode_step')} | v={action[0]:.3f} | omega={action[1]:.3f}",47)
            put(im,f"progress {record.get('route_validated_progress_index',0)} | collision={record.get('collision',False)} | goal={record.get('success',False)}",69)
            panels.append(im)
          writer.write(np.hstack(panels)); count+=1
    writer.release()
    meta={'file':'evaluation_side_by_side.mp4','frames':count,'fps':12,'sampling':'Paired original-start episodes; synchronized by episode step, sampled every 80 decisions and at each episode end',
      'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in eval_paths},'video_sha256':sha(out),'bytes':out.stat().st_size}
    return meta
vmeta['evaluation_side_by_side.mp4']=save_side_by_side(eval_paths)
vmeta['trajectory_comparison.mp4']=save_video('trajectory_comparison.mp4',eval_specs_for(['benchmark','heldout','confirmation'],['q_learning','sac'],40),eval_paths,'All frozen trajectories; every 40 logged decisions and episode endings')
vmeta['q_table_growth.mp4']=save_video('q_table_growth.mp4',[("Q-Learning table",r,'q_learning') for i,r in enumerate(train['q_learning']) if i%200==0 or r.get('terminated') or r.get('truncated')],[RUNS['q_learning']/'telemetry/steps.jsonl.gz'],'Q table size/counts are plotted in q_table_growth.png; frames show actual Q training states')
vmeta['continuous_action_comparison.mp4']=save_video('continuous_action_comparison.mp4',[("SAC continuous action",r,'sac') for i,r in enumerate(train['sac']) if i%200==0 or r.get('terminated') or r.get('truncated')],[RUNS['sac']/'telemetry/steps.jsonl.gz'],'Actual SAC motor outputs sampled every 200 training decisions')

for p in FIG.glob('*.png'): summary['artifacts']['figures'][p.name]={'sha256':sha(p),'bytes':p.stat().st_size}
summary['artifacts']['videos']=vmeta
(ART/'analysis_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({'acceptance':summary['acceptance'],'training':{k:{a:v for a,v in x.items() if a!='episodes'} for k,x in train_summary.items()},'figures':len(summary['artifacts']['figures']),'videos':{k:v['frames'] for k,v in vmeta.items()}},indent=2))
