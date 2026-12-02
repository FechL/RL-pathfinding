# Micromouse — Mapless Q-Learning vs SAC

**Status: spesifikasi disetujui, implementasi dan eksperimen baru belum selesai.**

Penelitian aktif membandingkan Tabular Q-Learning (aproksimasi numerik terbatas, limited training) dan Soft Actor-Critic (continuous control, matched budget + extended training). Robot menerima koordinat goal dan observasi sensor, tanpa DFS, A*, BFS, waypoint, route replay, expert warm-start, atau akses peta istimewa. Gerak memakai model differential drive dan pasangan kecepatan linear/angular numerik.

## Mulai dari sini

- [AGENTS.md](AGENTS.md): aturan wajib untuk agent.
- [Spesifikasi penelitian](docs/MAPLESS_RESEARCH_SPEC.md): metodologi dan kontrak eksperimen.
- [Rencana implementasi](docs/IMPLEMENTATION_PLAN.md): tahapan, pengujian dan acceptance checklist.
- [Rencana pembersihan](docs/REPOSITORY_CLEANUP.md): pemisahan eksperimen historis.

## Status kode dan eksperimen

CLI `run.sh`, controller, trainer, checkpoint, tes dan laporan yang sudah ada merupakan implementasi historis sampai audit dependensi dan tes mapless selesai. Jangan menjalankan CLI lama sebagai eksperimen baru atau menggunakan hasil lama untuk mendukung klaim mapless. Belum ada perintah training mapless yang terverifikasi.

Arsip sumber dan artefak: [snapshot 04c729a](https://github.com/rafli5131/RL-pathfinding/tree/04c729a5a2f35eba971625c723cf8fe28fd59f7c), termasuk [README lama](https://github.com/rafli5131/RL-pathfinding/blob/04c729a5a2f35eba971625c723cf8fe28fd59f7c/README.md). Branch arsip yang direncanakan: `archive/pre-mapless-2026-11-29`. Output baru ditempatkan hanya di `output/mapless/` dengan run ID baru.

Jangan menghapus kode bersama sebelum audit import dan tes. Jangan menyimpulkan Q-Learning gagal atau SAC berhasil sebelum pengukuran aktual tersedia.

## Goal-driven development
Baca [GOALS](GOALS.md), [PLAN](PLAN.md), [PROJECT_STATUS](PROJECT_STATUS.md), [protokol](docs/EXPERIMENT_PROTOCOL.md), [keputusan](docs/DECISIONS.md), [deliverables](docs/DELIVERABLES.md) dan [master prompt](MASTER_PROMPT.md). Gunakan Goal Codex dari GOAL.txt; START_HERE menjelaskan cara mulai.
