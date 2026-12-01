#!/usr/bin/env python3
"""Validate the frozen v12b evidence bundle without changing experiment data."""
import gzip, hashlib, json
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import cv2
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'output/astar_guided/recovery_v12'
SUMMARY=json.loads((BASE/'analysis/analysis_summary.json').read_text())
REPORTS=ROOT/'reports/astar_guided/recovery_v12'
result={'acceptance':SUMMARY['acceptance'],'evaluation_sets':{},'videos':{},'reports':{},'figures':{},'all_checks_pass':False}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
for split,algos in SUMMARY['evaluation_hashes'].items():
    result['evaluation_sets'][split]={}
    directory=BASE/f'final_evaluations/{split}_12'
    for algo,hashes in algos.items():
        label='v12b_locked_25k'; ep=directory/f'{algo}_{label}_episodes.jsonl.gz'; st=directory/f'{algo}_{label}_steps.jsonl.gz'
        with gzip.open(ep,'rt') as f: episodes=[json.loads(x) for x in f if x.strip()]
        with gzip.open(st,'rt') as f: n=sum(1 for x in f if x.strip())
        assert sha(ep)==hashes['episodes'] and sha(st)==hashes['steps']
        assert len(episodes)==12 and sum(int(x['steps']) for x in episodes)==n
        result['evaluation_sets'][split][algo]={'episodes':len(episodes),'step_rows':n,'hashes_match':True,'episode_steps_reconcile':True}
for name,info in SUMMARY['artifacts']['figures'].items():
    p=BASE/f'analysis/figures/{name}'; assert p.is_file() and sha(p)==info['sha256']; result['figures'][name]={'bytes':p.stat().st_size,'sha256_match':True}
for name,info in SUMMARY['artifacts']['videos'].items():
    p=BASE/f'videos/{name}'; assert p.is_file() and sha(p)==info['video_sha256']
    cap=cv2.VideoCapture(str(p)); frames=0
    while True:
        ok,_=cap.read()
        if not ok: break
        frames+=1
    w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
    assert frames==info['frames'] and frames>0
    if name=='evaluation_side_by_side.mp4': assert w==1024 and h==512
    result['videos'][name]={'decoded_frames':frames,'width':w,'height':h,'sha256_match':True}
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
for stem in ('q_learning','sac','comparative_analysis'):
    doc=REPORTS/f'{stem}.docx'; pdf=REPORTS/f'{stem}.pdf'
    with ZipFile(doc) as z:
        root=ET.fromstring(z.read('word/document.xml'))
        text=' '.join(t.text or '' for t in root.findall('.//w:t',ns))
        media=[n for n in z.namelist() if n.startswith('word/media/')]
    assert len(text)>2000 and 'Referensi' in text and len(media)>0
    reader=PdfReader(str(pdf)); pdf_text=' '.join((p.extract_text() or '') for p in reader.pages)
    assert len(reader.pages)>=2 and len(pdf_text)>2000 and 'Referensi' in pdf_text
    assert 'TBD' not in text and 'TODO' not in text and 'TBD' not in pdf_text
    result['reports'][stem]={'docx_bytes':doc.stat().st_size,'docx_text_chars':len(text),'embedded_images':len(media),'docx_package_valid':True,'pdf_pages':len(reader.pages),'pdf_text_chars':len(pdf_text),'pdf_valid':True}
assert SUMMARY['acceptance']['all_sets_pass']
result['all_checks_pass']=True
out=BASE/'validation/artifact_validation.json'; out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
