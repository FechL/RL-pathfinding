# Rencana implementasi agent

Status: PENDING. Jangan menandai selesai tanpa bukti.

1. Audit repository aktual dan baca spesifikasi kanonik. Baseline audit menemukan `tools/lidar_drl_env.py` memakai `LidarMazeSearch`, `set_waypoint`, dan recovery; `controllers/micromouse/lidar_drl.py` mengimpor `ACTION_VW`, `safe_actions`, `STOP_ACTION`; `tools/train_lidar_drl.py` memakai `remove_backtracking` dan fase replay. Ini bukan SAC mapless yang disetujui. `run.sh train --algorithm sac` lama mengaktifkan warm-start. Jangan jalankan command tersebut sebagai eksperimen baru.
2. Buat jalur aktif terisolasi yang diusulkan: `controllers/micromouse/mapless/` (environment, observations, dynamics, reward, Q agent, SAC adapter), `configs/mapless/`, `tools/train_mapless_q.py`, `tools/train_mapless_sac.py`, `tools/evaluate_mapless.py`, `tools/analyze_mapless.py`, `tests/test_mapless_*.py`. Reuse sensor/geometri/kinematika yang telah diaudit; jangan reuse planner. Nama path ini rencana, bukan file tersedia.
3. Implementasikan environment Gymnasium bersama dengan reset/step, Box observation/action, continuous actuation, goal termination, collision, truncation, logging. Tidak boleh import planner/maze_search atau membaca route model. Pastikan reward bukan jarak ke waypoint. Uji goal relative geometry, wrap angle, wheel limits, integration, LiDAR, collision, reset determinism, action continuum, no privileged map, reward parity. Uji kontrol tidak mengganti aksi dengan katalog atau hidden steering.
4. Implementasikan sparse tabular baseline dan SAC fresh training. Uji Q update, unseen-key behavior, revisit accounting, finite candidate max, seed reproducibility, SAC action scaling, deterministic eval, save/load, no updates during eval. Uji termination/truncation dan exact budget. Jalankan smoke test kecil dengan output `smoke/`, jangan gunakan sebagai hasil final.
5. Freeze config dan protocol (candidate count, precision, seeds, budget, resource caps, success criterion, reward coefficients). Catat keputusan dan reason. Train Q terbatas dan SAC matched; bila stop cap dini, gunakan actual matched steps. SAC extended terpisah. Checkpoint/resume harus menjaga counters dan RNG; partial episode diberi status, tidak dihitung dua kali. Jangan melakukan tuning selektif setelah melihat perbandingan.
6. Evaluasi frozen checkpoints pada paired resets; output semua episode termasuk gagal. Jika SAC belum berhasil, laporkan dan diagnosis dead-end/partial observation tanpa mengarang hasil. Perubahan observation/reward/curriculum menjadi eksperimen baru dan, jika dibandingkan, berlaku bagi kedua metode.
7. Generate grafik: reward dan success vs steps, collision, duration, path length, Q-table growth, unique/revisit, policy footprint, RSS/CPU/wall time, action distributions dan trajectories; SAC losses dan replay occupancy; TD error Q terpisah (jangan menyamakan skala loss). Evaluasi pada matched budget dan extended sebagai kelompok terpisah. Video lengkap dari actual telemetry; validasi manifest dan hash. Jangan membuat video rekaan.
8. Tulis tiga laporan DOCX/PDF dengan metodologi, persamaan, hasil aktual, keterbatasan, referensi teori (Watkins & Dayan 1992; Sutton & Barto 2018; Haarnoja et al. 2018 SAC; Tai et al. 2017 mapless navigation). Gunakan link artefak yang benar. Pastikan format laporan lama hanya sebagai template. Update README dan perintah CLI setelah tes lulus. Jangan mengubah Canva tanpa instruksi.

## Acceptance checklist
- [ ] Tidak ada planner/waypoint/route replay dalam active call graph.
- [ ] Continuous observation/action domain dan shared dynamics terbukti lewat tes.
- [ ] Tabular approximation disebut eksplisit; Q stop reason dan matched step budget tercatat.
- [ ] SAC dilatih dari awal; actual outcomes tersedia.
- [ ] Semua metrics direkonsiliasi dengan telemetry, video, config dan hashes.
- [ ] Tiga laporan DOCX/PDF dan grafik aktual tersedia, bukan placeholder.
- [ ] Legacy dipisahkan dan README/AGENTS tidak mengarahkan agent ke run lama.
- [ ] Commit identity/permissions diverifikasi sebelum push.

## Handoff after Stage A
Follow root PLAN.md, PROJECT_STATUS.md and docs/REPOSITORY_AUDIT.md. Do not repeat archive creation or cleanup. Shared candidate code is under legacy/controllers/micromouse and legacy/tools. Extract tested pure helpers into new active modules; do not import legacy planners. Stage B onward pending.

## Stage B checkpoint
Core transition kernel and adapter implemented; six tests pass against matching original world, Gymnasium test skipped because dependency absent. Complete the integration gate in root PLAN.md, then Stage C. Reference docs/MATHEMATICAL_MODEL.md and docs/SYSTEM_ARCHITECTURE.md. No new algorithm, training, Webots or report verification yet.
