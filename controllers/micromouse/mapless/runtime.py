"""Shared run metadata, JSONL telemetry, and process-tree resource sampling."""
from __future__ import annotations

import hashlib
import gzip
from importlib.metadata import PackageNotFoundError, version
import json
import os
import platform
import time
from pathlib import Path
import os
import re

import numpy as np


def canonical_hash(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


class Jsonl:
    def __init__(self, path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = (gzip.open(self.path, 'at', encoding='utf-8', compresslevel=6)
                     if self.path.suffix=='.gz' else self.path.open('a',encoding='utf-8',buffering=1))
    def write(self, row):
        def conv(v):
            if isinstance(v, (np.ndarray,)): return v.tolist()
            if isinstance(v, (np.integer,)): return int(v)
            if isinstance(v, (np.floating,)): return float(v)
            if isinstance(v, (np.bool_,)): return bool(v)
            if isinstance(v, tuple): return list(v)
            raise TypeError(type(v).__name__)
        self.file.write(json.dumps(row, default=conv, allow_nan=False)+'\n')
    def close(self): self.file.close()


def process_tree_rss_bytes(root=None):
    return process_tree_metrics(root)[0]


def process_tree_metrics(root=None):
    """Return aggregate RSS bytes and CPU clock ticks for this process tree (Linux /proc)."""
    root = os.getpid() if root is None else int(root)
    children = {}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit(): continue
        try:
            stat = (entry/'stat').read_text()
            tail = stat[stat.rfind(')')+2:].split()
            children.setdefault(int(tail[1]), []).append(int(entry.name))
        except (OSError, ValueError, IndexError): continue
    pids=[root]
    for pid in pids: pids.extend(children.get(pid,()))
    rss=ticks=0
    for pid in pids:
        try:
            tail=(Path('/proc')/str(pid)/'stat').read_text(); fields=tail[tail.rfind(')')+2:].split()
            ticks += int(fields[11])+int(fields[12])
            status=(Path('/proc')/str(pid)/'status').read_text()
            match=re.search(r'^VmRSS:\s+(\d+)\s+kB',status,re.M)
            if match: rss += int(match.group(1))*1024
        except (OSError,ValueError,IndexError): pass
    return rss,ticks


def process_cpu_percent(previous_ticks, elapsed):
    ticks=process_tree_metrics()[1]
    try: hz=os.sysconf('SC_CLK_TCK')
    except (ValueError,AttributeError): hz=100
    percent=None if previous_ticks is None or elapsed<=0 else max(0.,(ticks-previous_ticks)/hz/elapsed*100.)
    return percent,ticks


def run_metadata(config, run_id, algorithm, commit):
    try:
        memory=next((int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemTotal:')),None)
    except OSError: memory=None
    packages={}
    for package in ('numpy','gymnasium','stable-baselines3','torch','matplotlib','pytest'):
        try: packages[package]=version(package)
        except PackageNotFoundError: packages[package]=None
    return {'run_id': run_id, 'algorithm': algorithm, 'config': config,
        'config_sha256': canonical_hash(config), 'source_commit': commit,
        'dependency_versions':packages,
        'python': platform.python_version(), 'platform': platform.platform(),
        'cpu_model':platform.processor() or None,'logical_cpu_count':os.cpu_count(),'system_memory_bytes':memory,
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'resource_sampling': 'process plus recursive child RSS; one-second interval',
        'rss_bytes_initial': process_tree_rss_bytes()}
