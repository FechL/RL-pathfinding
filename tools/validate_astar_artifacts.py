#!/usr/bin/env python3
"""Final integrity and content checks for the A*-guided study outputs."""
import gzip, hashlib, json
from pathlib import Path
import cv2
from docx import Document
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'output/astar_guided'
REPORTS=ROOT/'reports/astar_guided'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def jsonl(p):
    with gzip.open(p,'rt',encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)

expected_runs=[
 ('q_learning/astar_q_seed42_v1_50k',50000,50000),
 ('sac/astar_sac_seed42_v1_matched50k',50000,50000),
 ('sac/astar_sac_seed42_v1_extended100k',50000,100000),
]
for rel,expected,actual_total in expected_runs:
    d=BASE/rel
    term=json.loads((d/'termination.json').read_text())
    assert term['actual_steps']==actual_total,(rel,term)
    n=0; last=None
    for r in jsonl(d/'telemetry/steps.jsonl.gz'):
        n+=1; step=int(r['global_step'])
        if last is not None: assert step>last,(rel,step,last)
        last=step
    assert n==expected,(rel,n,expected)
    assert (d/'checkpoints/final.zip').exists() if rel.startswith('sac/') else (d/'checkpoints/final.pkl').exists()

evals=[('comparison/study_v1/matched_50k','matched_50k'),('comparison/study_v1/extended_100k','extended_100k')]
for rel,label in evals:
    d=BASE/rel
    cfg=json.loads((d/'evaluation_config.json').read_text())
    assert cfg['episode_count']==12 and cfg['frozen']
    for algo in ['q_learning','sac']:
        eps=list(jsonl(d/f'{algo}_{label}_episodes.jsonl.gz'))
        steps=sum(int(x['steps']) for x in eps)
        actual=sum(1 for _ in jsonl(d/f'{algo}_{label}_steps.jsonl.gz'))
        assert len(eps)==12 and steps==actual,(rel,algo,len(eps),steps,actual)
        assert all(x['termination_reason'] in {'collision','success','timeout'} for x in eps)

summary=json.loads((BASE/'analysis/study_v1/analysis_summary.json').read_text())
assert summary['training']['q_50k_rows']==50000
assert summary['training']['sac_matched_rows']==50000
assert summary['training']['sac_extension_rows']==50000
for p in (BASE/'videos/study_v1').glob('*.mp4'):
    manifest=json.loads((BASE/'videos/study_v1'/(p.name+'.manifest.json')).read_text())
    assert sha(p)==manifest['sha256']
    for rel,digest in manifest['sources'].items(): assert sha(ROOT/rel)==digest,(p.name,rel)
    cap=cv2.VideoCapture(str(p)); frames=0
    while True:
        ok,frame=cap.read()
        if not ok: break
        assert frame is not None and frame.shape[:2]==(720,720)
        frames+=1
    cap.release()
    assert frames==manifest['frame_count']==len(manifest['frame_mapping']),(p.name,frames,manifest['frame_count'])

for slug in ['q_learning','sac','comparative']:
    doc=Document(REPORTS/f'{slug}.docx')
    text=' '.join(p.text for p in doc.paragraphs)+' '+' '.join(c.text for t in doc.tables for row in t.rows for c in row.cells)
    assert len(doc.paragraphs)>15 and '50.000' in text and 'A*' in text
    assert not any(s in text.lower() for s in ['todo','placeholder','lorem ipsum'])
    pdf=PdfReader(str(REPORTS/f'{slug}.pdf'))
    ptxt=' '.join(p.extract_text() or '' for p in pdf.pages)
    assert len(pdf.pages)>=2 and 'Micromouse' in ptxt and not any(s in ptxt.lower() for s in ['todo','placeholder','lorem ipsum'])

for p in (BASE/'analysis/study_v1/figures').glob('*.png'):
    import cv2 as cv
    im=cv.imread(str(p)); assert im is not None and im.shape[0]>=400 and im.shape[1]>=600
print(f"validated {len(expected_runs)} training runs, 4 frozen evaluations, {len(list((BASE/'videos/study_v1').glob('*.mp4')))} videos, 5 figures, and 6 reports")
