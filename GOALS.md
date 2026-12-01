# GOALS — outcome contract

Status: v12b SAC full-route navigation acceptance VERIFIED on the frozen kinematic A*-guided protocol and published to `research/mapless-q-sac`. The checked v1 items below remain historical evidence, separate from v12 recovery results.

## Research scope (LATEST USER CORRECTION — 29 November 2026)
Tabular Q-Learning versus SAC tetap menjadi dua learned motion controllers. A* supplies one shared route and current route subgoal for navigation; it does not command or smooth motor actions. The resulting condition is A*-guided, not mapless. Both methods use the same A* route, resets, observations, environment, rewards, dynamics, bounds and evaluation. Prior mapless Q/SAC results are a separate exploratory condition and must never be pooled with A*-guided results. Q is a limited sparse numerical approximation, not native continuous-action Q-learning. Q need not converge; SAC is matched first and may be extended. The study tests a hypothesis without guaranteeing an outcome.

## Acceptance criteria
- [x] Akun dan repository terverifikasi; arsip remote yang cocok dengan snapshot awal tersedia; branch riset terpisah, master aman.
- [x] README/AGENTS dan dokumentasi kanonik menjelaskan hanya penelitian aktif; keluaran historis dipisah tanpa kehilangan data.
- [x] Shared continuous environment and A* route integration tested; same safe route/subgoals feed both controllers while motor actions remain learned. 11 tests passed and actual-world Gymnasium check passed.
- [x] Q sparse numerical baseline dan SAC fresh training dapat berjalan, save/load, resume, dan evaluasi frozen.
- [x] A*-guided config v1 frozen before final runs, with resource caps, stop rules and separate smoke paths.
- [x] Q limited training menghasilkan log langkah aktual, Q-table entries, unique states/revisits, resource monitoring dan termination reason.
- [x] SAC matched-budget checkpoint tepat pada steps aktual Q; extended run dan hasil evaluasi dilaporkan terpisah, tanpa menjamin sukses.
- [x] Paired frozen evaluation mencakup seluruh percobaan, termasuk collision, timeout, dan gagal.
- [x] Telemetry, checkpoints, grafik, videos dan frame mappings dapat dilacak ke config, seed, commit, versi dependency dan hashes.
- [x] Tiga laporan akademik (Q, SAC, comparison) masing-masing DOCX dan PDF, dengan persamaan, hasil nyata, referensi, caveat dan link bukti.
- [x] Tes, data reconciliation, integritas file/video, serta render laporan diperiksa; kegagalan dan blocker dicatat.
- [x] Commit/push branch research melalui akun sah; verifikasi remote SHA dan author/committer nyata. Tidak merge master.
- [x] Historical v1 status and artifact publication recorded; not a claim that SAC reached goal.

## Non-goals
DDQN, NAF, additional learned algorithms, planner-controlled motor actions, maze redesign to improve outcomes, pooling mapless evidence with A*-guided results, fabricated results, hardware deployment, merge master, Canva edits without instruction.

## Active navigation acceptance (2026-12-01)
- [x] Actual full-route SAC success from original start to original goal.
- [x] Locked deterministic checkpoint achieved 12/12 successes and zero collision in benchmark, historical held-out and new confirmation set per [recovery README](docs/SAC_RECOVERY_V12_README.md).
- [x] Fair limited Q and matched SAC evidence on the compatible 25k final protocol; three DOCX/PDF reports and actual telemetry/graphs/videos created. Q's negative result is reported without tuning.
- [x] Final artifact hashes and remote identity/commit verified. Branch head: `e3fea370cd67a1682b33262c3cf8230601f17970`; author and committer `rafliansyah <81957852+rafli5131@users.noreply.github.com>`; authenticated GitHub login `rafli5131`. Fast-forward push only; master untouched.
- Limitation: all success criteria are for the documented kinematic simulator. Webots physics and physical robot transfer remain untested.
