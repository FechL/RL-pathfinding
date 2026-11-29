# Micromouse — Mapless Q-Learning vs SAC

**Status: Stage A — repository preparation complete; Stage B — shared environment pending.**

Penelitian aktif membandingkan Tabular Q-Learning (aproksimasi numerik terbatas, limited training) dan Soft Actor-Critic (continuous control, matched budget + extended training). Robot menerima koordinat goal dan observasi sensor, tanpa DFS, A*, BFS, waypoint, route replay, expert warm-start, atau akses peta istimewa. Gerak memakai model differential drive dan pasangan kecepatan linear/angular numerik.

## Mulai dari sini

- [AGENTS.md](AGENTS.md): aturan wajib untuk agent.
- [Spesifikasi penelitian](docs/MAPLESS_RESEARCH_SPEC.md): metodologi dan kontrak eksperimen.
- [Rencana implementasi](docs/IMPLEMENTATION_PLAN.md): tahapan, pengujian dan acceptance checklist.
- [Rencana pembersihan](docs/REPOSITORY_CLEANUP.md): pemisahan eksperimen historis.

## Status kode dan eksperimen

Kode/controller/trainer/test lama terisolasi di `legacy/` (referensi source saja). Model, laporan dan output historis tersedia di branch arsip, bukan di working tree aktif. `bash run.sh --help` hanya menampilkan status; `train`/`sim` ditolak sampai implementasi mapless tersedia. Webots controller juga fail closed. Tidak ada training atau tes navigasi mapless yang telah dijalankan.

Arsip sumber dan artefak: [snapshot 04c729a](https://github.com/rafli5131/RL-pathfinding/tree/04c729a5a2f35eba971625c723cf8fe28fd59f7c), termasuk [README lama](https://github.com/rafli5131/RL-pathfinding/blob/04c729a5a2f35eba971625c723cf8fe28fd59f7c/README.md). Branch arsip terverifikasi: `archive/pre-mapless-2026-11-29`. Output baru ditempatkan hanya di `output/mapless/` dengan run ID baru.

Baca [audit source](docs/REPOSITORY_AUDIT.md). Ekstrak helper fisika/sensor bersama ke modul aktif dengan tes; jangan mengimpor planner atau source legacy saat runtime. Jangan menyimpulkan Q-Learning gagal atau SAC berhasil sebelum pengukuran aktual tersedia.

## Goal-driven development
Baca [GOALS](GOALS.md), [PLAN](PLAN.md), [PROJECT_STATUS](PROJECT_STATUS.md), [protokol](docs/EXPERIMENT_PROTOCOL.md), [keputusan](docs/DECISIONS.md), [deliverables](docs/DELIVERABLES.md) dan [master prompt](MASTER_PROMPT.md). Gunakan Goal Codex dari GOAL.txt; START_HERE menjelaskan cara mulai.

## Next milestone
Stage B in [PLAN.md](PLAN.md): mathematical continuous environment. `micromouse-codex-kit/` is the original bootstrap snapshot; root docs supersede its status. Select `research/mapless-q-sac` in Codex and paste root [GOAL.txt](GOAL.txt). No merge master.
