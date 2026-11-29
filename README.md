# Micromouse — Mapless Q-Learning vs SAC

**Status: Stage A complete; Stage B core implemented and validated; Gymnasium integration gate pending.**

Penelitian aktif membandingkan Tabular Q-Learning (aproksimasi numerik terbatas, limited training) dan Soft Actor-Critic (continuous control, matched budget + extended training). Robot menerima koordinat goal dan observasi sensor, tanpa DFS, A*, BFS, waypoint, route replay, expert warm-start, atau akses peta istimewa. Gerak memakai model differential drive dan pasangan kecepatan linear/angular numerik.

## Mulai dari sini

- [AGENTS.md](AGENTS.md): aturan wajib untuk agent.
- [Spesifikasi penelitian](docs/MAPLESS_RESEARCH_SPEC.md): metodologi dan kontrak eksperimen.
- [Rencana implementasi](docs/IMPLEMENTATION_PLAN.md): tahapan, pengujian dan acceptance checklist.
- [Rencana pembersihan](docs/REPOSITORY_CLEANUP.md): pemisahan eksperimen historis.

## Status kode dan eksperimen

Kode/controller/trainer/test lama terisolasi di `legacy/` (referensi source saja). Model, laporan dan output historis tersedia di branch arsip, bukan di working tree aktif. `bash run.sh --help` hanya menampilkan status; `train`/`sim` ditolak sampai implementasi mapless tersedia. Webots controller juga fail closed. Belum ada training mapless; pengujian inti environment telah lulus.

Arsip sumber dan artefak: [snapshot 04c729a](https://github.com/rafli5131/RL-pathfinding/tree/04c729a5a2f35eba971625c723cf8fe28fd59f7c), termasuk [README lama](https://github.com/rafli5131/RL-pathfinding/blob/04c729a5a2f35eba971625c723cf8fe28fd59f7c/README.md). Branch arsip terverifikasi: `archive/pre-mapless-2026-11-29`. Output baru ditempatkan hanya di `output/mapless/` dengan run ID baru.

Baca [audit source](docs/REPOSITORY_AUDIT.md). Ekstrak helper fisika/sensor bersama ke modul aktif dengan tes; jangan mengimpor planner atau source legacy saat runtime. Jangan menyimpulkan Q-Learning gagal atau SAC berhasil sebelum pengukuran aktual tersedia.

## Goal-driven development
Baca [GOALS](GOALS.md), [PLAN](PLAN.md), [PROJECT_STATUS](PROJECT_STATUS.md), [protokol](docs/EXPERIMENT_PROTOCOL.md), [keputusan](docs/DECISIONS.md), [deliverables](docs/DELIVERABLES.md) dan [master prompt](MASTER_PROMPT.md). Gunakan Goal Codex dari GOAL.txt; START_HERE menjelaskan cara mulai.

## Next milestone
Complete the remaining Stage B Gymnasium integration gate in [PLAN.md](PLAN.md), then Stage C. `micromouse-codex-kit/` is the original bootstrap snapshot; root docs supersede its status. Select `research/mapless-q-sac` in Codex and paste root [GOAL.txt](GOAL.txt). No merge master.

## Shared environment (Stage B)

Source: `controllers/micromouse/mapless/core.py` (NumPy mathematical transition kernel), `env.py` (Gymnasium adapter). See [mathematical model](docs/MATHEMATICAL_MODEL.md), [system architecture](docs/SYSTEM_ARCHITECTURE.md) and [validation record](docs/STAGE_B_VALIDATION.md). Actual local tests: 6 passed, 1 skipped because Gymnasium is unavailable; original world blob hash matched. No training and no Webots physics validation. To complete integration on the local machine, install declared dependencies into a project virtual environment and run `python -m pytest -q tests` with the real world present. Do not proceed to training until the Gymnasium checker passes. `run.sh` remains a guard for unimplemented training/sim modes.
