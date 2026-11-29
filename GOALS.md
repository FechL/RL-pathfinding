# GOALS — outcome contract

Status: Stage A verified; Stage B core and Gymnasium integration verified; A* route integration and smoke verified; final A*-guided Q vs SAC training and artifacts are pending. Prior mapless results remain exploratory. Hanya beri tanda selesai dengan bukti aktual yang dapat diperiksa.

## Research scope (LATEST USER CORRECTION — 29 November 2026)
Tabular Q-Learning versus SAC tetap menjadi dua learned motion controllers. A* supplies one shared route and current route subgoal for navigation; it does not command or smooth motor actions. The resulting condition is A*-guided, not mapless. Both methods use the same A* route, resets, observations, environment, rewards, dynamics, bounds and evaluation. Prior mapless Q/SAC results are a separate exploratory condition and must never be pooled with A*-guided results. Q is a limited sparse numerical approximation, not native continuous-action Q-learning. Q need not converge; SAC is matched first and may be extended. The study tests a hypothesis without guaranteeing an outcome.

## Acceptance criteria
- [x] Akun dan repository terverifikasi; arsip remote yang cocok dengan snapshot awal tersedia; branch riset terpisah, master aman.
- [x] README/AGENTS dan dokumentasi kanonik menjelaskan hanya penelitian aktif; keluaran historis dipisah tanpa kehilangan data.
- [x] Shared continuous environment and A* route integration tested; same safe route/subgoals feed both controllers while motor actions remain learned. 11 tests passed and actual-world Gymnasium check passed.
- [ ] Q sparse numerical baseline dan SAC fresh training dapat berjalan, save/load, resume, dan evaluasi frozen.
- [x] A*-guided config v1 frozen before final runs, with resource caps, stop rules and separate smoke paths.
- [ ] Q limited training menghasilkan log langkah aktual, Q-table entries, unique states/revisits, resource monitoring dan termination reason.
- [ ] SAC matched-budget checkpoint tepat pada steps aktual Q; extended run dan hasil evaluasi dilaporkan terpisah, tanpa menjamin sukses.
- [ ] Paired frozen evaluation mencakup seluruh percobaan, termasuk collision, timeout, dan gagal.
- [ ] Telemetry, checkpoints, grafik, videos dan frame mappings dapat dilacak ke config, seed, commit, versi dependency dan hashes.
- [ ] Tiga laporan akademik (Q, SAC, comparison) masing-masing DOCX dan PDF, dengan persamaan, hasil nyata, referensi, caveat dan link bukti.
- [ ] Tes, data reconciliation, integritas file/video, serta render laporan diperiksa; kegagalan dan blocker dicatat.
- [ ] Commit/push branch research melalui akun sah; verifikasi remote SHA dan author/committer nyata. Tidak merge master.
- [ ] PROJECT_STATUS.md mencerminkan kondisi faktual akhir; goal complete hanya bila semua acceptance criteria terpenuhi atau laporkan status incomplete bila batas/izin menghalangi.

## Non-goals
DDQN, NAF, additional learned algorithms, planner-controlled motor actions, maze redesign to improve outcomes, pooling mapless evidence with A*-guided results, fabricated results, hardware deployment, merge master, Canva edits without instruction.
