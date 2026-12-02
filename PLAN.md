# PLAN — execution checklist

Baca AGENTS.md, GOALS.md, docs/MAPLESS_RESEARCH_SPEC.md, docs/EXPERIMENT_PROTOCOL.md dan docs/IMPLEMENTATION_PLAN.md. PLAN adalah checklist hidup; PROJECT_STATUS adalah log bukti. Jangan reset checklist saat resume. Perbarui setelah tiap milestone.

## A. Bootstrap, audit dan cleanup
- [x] Audit remote HEAD, account, permissions, tree dan dependensi utama; baseline kit f71b72c. Audit working tree lokal tetap dilakukan Codex sebelum perubahan berikutnya.
- [x] Verifikasi arsip remote snapshot sebelum penghapusan; buat/reuse branch `research/mapless-q-sac` hanya jika ancestry/status sesuai. Jika branch kerja sudah ada, resume dari status yang ada.
- [x] Instal dokumen kanonik, README aktif dan AGENTS; tulis docs/REPOSITORY_AUDIT.md dan dependency/legacy inventory. Pisahkan output/model/laporan historis; source lama di legacy/ sebagai referensi; world/protos tetap di root. CLI/Webots default fail closed sampai Stage B/C. Jangan menjalankan script publikasi lama yang meminta persetujuan tambahan.
- [x] Commit milestone Stage A setelah pemeriksaan tree/diff; bukti SHA adalah commit Stage A yang dipublikasikan (lihat PROJECT_STATUS.md).

## B. Shared mathematical environment
- [x] Audit world, geometry, LiDAR, motor constants and active dependency graph; document SYSTEM_ARCHITECTURE.md and MATHEMATICAL_MODEL.md. Original world hash verified; surrogate parameters distinguished from physical robot specs.
- [x] Implement core transition kernel and Gymnasium Box adapter: continuous observation/action, differential-drive, collision, reset, reward and termination; Gymnasium integration verified below. A* was added later as a separate shared high-level route condition.
- [x] Run core unit tests (6 passed), original-world reset test, 120-step random-action integrity check, static import audit and compileall. See docs/STAGE_B_VALIDATION.md. These are not training results.
- [x] Install declared test/training dependencies in `.venv`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests` => 11 passed, 0 skipped, exit 0; actual-world Gymnasium `check_env` passed. Plain pytest first exposed an unrelated globally installed ROS plugin requiring PyYAML; disabling third-party plugin autoload isolated project tests. Gymnasium warns the physical Box bounds are asymmetric; bounds retained by protocol. Webots physics remains a separate validation scope.

## C. Q dan SAC
- [x] Latest user correction implemented: shared `AStarRoute` supplies a common route subgoal and subgoal-progress reward; learned policies still choose continuous motor commands. Actual-world route is deterministic and every segment passes swept clearance. A*-guided Gymnasium checker and route checkpoint resume pass. Tests: 11 passed, 0 skipped; `check_env` passed. Active evidence goes under `output/astar_guided/`.
- [x] Sparse numerical Q agent with finite candidates, epsilon/TD, sparse table metrics and safe resume; tested.
- [x] Fresh SAC implementation with continuous actor/twin critics/replay/entropy, frozen action mode, checkpoint/replay/RNG/counters; tested through gradient-updating smoke and resume.
- [x] Per-step telemetry, process resource monitoring, checkpoints and resume implemented; final runs reconciled. Analysis generator creates five figures, seven MP4s with frame mapping/hash manifests, and summary metrics under `output/astar_guided/`.
- [x] Mapless smoke Q/SAC/resume preserved separately under `output/mapless/smoke/`; A*-guided smoke under `output/astar_guided/smoke/`. The latter has Q 1,000 steps, SAC 1,000 steps/500 updates, 2-episode paired smoke evaluation. Smoke is not final evidence.

## D. Freeze protocol dan training
- [x] Freeze config v1 before final runs: `configs/mapless/experiment_v1.json`, SHA256 `77d16f36cd22ec4ec4488da973d20d237f47dc98f64b9e2861712e64fda4ddc0`; run configs record commit, world/config hashes, CPU/memory, and dependency versions.
- [x] EXPLORATORY MAPLESS CONDITION (superseded as active scope): Q limited training reached 100,000 actual steps (resume from checkpoint at 20,000; cumulative training wall 531.3 s, stop `step_budget`). First attempt's uncheckpointed 8,887 rows are preserved separately and excluded.
- [x] EXPLORATORY MAPLESS CONDITION: SAC matched fresh training reached exactly 100,000 steps, 95,000 gradient updates, 1,551.5 s training wall, 423 MB observed peak RSS.
- [x] EXPLORATORY MAPLESS CONDITION: frozen matched evaluation at 100k used 12 shared seeded headings; Q 0/12 success, 12/12 collision; SAC 0/12 success, 0 collision, 12/12 timeout. Extended SAC continued to 250k with no success, then was stopped at safe checkpoint 260k after scope correction; preserve separate.
- [x] Freeze A*-guided config after route smoke: `configs/mapless/experiment_astar_v1.json`, SHA256 `2c49a6c28e34b46f32b58c9cdd7d38b5f9d5e21c2478501bec372b3fe192938b`; seed 42; Q planned 50k; SAC matched 50k, total cap 100k; 12 paired headings; same resource limits/stopping rule. A*-guided smoke Q 1k and SAC 1k/500 updates, both exact step accounting; two-episode frozen evaluator and gzip validation passed. Smoke outcomes are not final evidence.
- [x] A*-guided Q reached 50,000 steps in 146.65 s. SAC matched reached 50,000 steps/45,000 updates in 643.55 s; extension reached 100,000 total/95,000 updates in 1,471.68 s cumulative. Frozen 12-heading evaluation: Q 0/12 success, 12/12 collisions; SAC matched 0/12, 1/12 collision; SAC extended 0/12, 0/12 collisions. Stop at frozen 100k cap; success criterion 10/12 with zero collision was unmet.

## E. Analysis dan deliverables
- [x] Reconcile raw telemetry, summaries dan metrics. Generate reward, Q growth, SAC actor loss, evaluation steps, continuous actions, resource metrics; bedakan matched vs extended.
- [x] Render training/evaluation video komparatif dengan frame-to-step, source hashes dan playback audit. Training videos include terminal frames of every logged episode plus 250-step samples; frozen-eval videos include every twentieth decision and every terminal. Sampling is recorded in each manifest.
- [x] Buat 3 DOCX + 3 PDF dengan layout akademik bersih karena tidak ada template penelitian khusus; render dan inspeksi semua halaman. Kesimpulan memakai hasil aktual dan keterbatasan.
- [x] Jalankan tes dan artifact validation final; perbarui README, GOALS, PLAN, PROJECT_STATUS. Tests: 11 passed, 1 Gymnasium Box advisory. Validator: 3 training segments, 4 frozen evaluations, 7 full-decode MP4s, 5 figures, 6 reports.
- [x] Commit/push hanya research branch dengan akun sah, verifikasi remote, jangan merge master. Artifact commit `13908dd13ccb43f1de313bd8b03caa0481452bd5` appeared on remote with verified author/committer `rafli5131`; final status sync is recorded in this commit.

## Recovery
Setiap milestone catat current HEAD, last completed step, output run ID, config hash, checkpoints, test command+exit status, next action. Resume dari checkpoint lengkap dan cek counters. Jangan menghapus run parsial; pisahkan dan jangan double-count. Jika resource cap, izin, atau dependensi tak teratasi, simpan hasil parsial, jelaskan stopping condition. Jangan diam-diam mengubah scope atau menjalankan pekerjaan di luar batas.


## Recovery v2 milestone — 29 November 2026
- [x] Resume SAC v1 extended 100k ke global step 200k memakai protokol v2 terpisah; 195,000 gradient updates, tambahan wall 1,654.9 s, kumulatif 3,126.6 s, peak RSS sampel 425,234,432 byte, stop `step_budget`. Config SHA `98adf759f43995218c4efcf86ac7b497f89d79bab85492e1ce51eecbe2cbc295`.
- [x] Frozen benchmark seed 20261129: SAC 0/12 success, 12/12 collision. Frozen held-out seed 20261201: 0/12 success, 12/12 collision. Checkpoint diagnostics at 120k and 160k: each 0/4 success, 0/4 collision, four timeouts; diagnostic only. Recovery v2 does not meet acceptance rule and does not alter v1 evidence.
- [x] Tests after trainer protocol-selection change: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests` => 11 passed, exit 0 (one existing asymmetric Box advisory). All training/evaluation gzip data and shard record ranges validated.
- [ ] SAC recovery is not successful. Do not extend the same unchanged policy further; any follow-up requires a new, explicit reward/waypoint/training protocol and fresh evaluation.


## Recovery v3/v4 waypoint diagnosis — 30 November 2026
- [x] v3 added current + next A* waypoint features (13-D observation), SAC-only and fresh-training protocol; 12 tests passed and actual-world Gymnasium check passed.
- [x] v3 stopped at the safe 80k checkpoint after 81,537 telemetry rows: 659 terminal events, 652 collisions, 0 successes; collisions recurred at waypoint 7/8. This is a partial diagnostic, not a completed experiment. Complete telemetry rows and checkpoint are preserved under `output/astar_guided/sac/astar_sac_seed42_v3_lookahead200k/`.
- [x] Freeze v4 with route clearance 0.15 m (0.063 m beyond the 0.087 m footprint), next-waypoint lookahead retained, fresh policy and replay buffer. Actual-world A* route exists at this clearance; tests => 12 passed.
- [ ] Train/evaluate v4 before considering SAC successful.


## Recovery v4/v5 steering signal — 30 November 2026
- [x] v4 tested 0.15 m A* clearance with 13-D lookahead; stopped at checkpoint 40k after 46,715 rows, 584 episode endings, 574 collision episodes, 10 timeouts, 0 successes. This is partial diagnostic evidence; checkpoint/telemetry retained.
- [x] Diagnosis: at waypoint 7 the controller repeatedly commanded near-zero forward speed while turning; distance progress alone supplied no direct signal for the required rotation.
- [x] Freeze v5 with additive heading-alignment potential-difference reward weight 2.0, v4 clearance, and lookahead. Tests: 13 passed; fresh SAC training/evaluation pending.
- [ ] Run v5 from scratch and evaluate benchmark + held-out headings.


## Recovery v5/v6 observation resolution — 30 November 2026
- [x] v5 heading alignment potential shaping verified by unit test and recorded in telemetry. The run stopped at checkpoint 20k after 27,529 rows showed 586 terminal events: 585 collisions, 1 timeout, 0 successes.
- [x] Diagnosed that five broad lidar minima sectors were not resolving local corridor openings; freeze v6 with 16 forward sectors, retaining v5 heading shaping, v4 clearance and waypoint lookahead.
- [x] Tests: 14 passed, 0 skipped; high-resolution observation checkpoint-schema tests pass. Fresh v6 SAC training/evaluation pending.
- [ ] Run v6 to budget and evaluate benchmark + held-out headings.


## Recovery v6/v7 reset curriculum — 30 November 2026
- [x] v6 16-sector run stopped at checkpoint 20k after telemetry through step 24,149 showed 556 episode endings: 554 collisions, 2 timeouts, 0 successes.
- [x] Freeze v7 training reset mixture: 75% route-aligned start headings with ±30° jitter, 25% uniformly random. Frozen benchmark and held-out evaluation continue to use explicit uniformly random headings.
- [x] Tests: 15 passed; curriculum reset and explicit-heading bypass tests pass. Fresh v7 SAC training/evaluation pending.
- [ ] Run v7 to 200k and evaluate frozen benchmark plus held-out headings.


## Recovery v7/v8 waypoint feedback — 30 November 2026
- [x] v7 stopped at checkpoint 60k after 60,472 telemetry rows: 410 episode endings, 398 collisions, 12 timeouts, 0 successes. Route-aligned reset mixture and richer observations still stalled at waypoint 7.
- [x] Freeze v8 with an additional reward of +2 per physical A* waypoint advance; action selection remains SAC continuous motor control. Tests: 16 passed, 0 skipped.
- [x] v8 fresh SAC reached 200k steps / 195k updates (3,210.3 s, stop `step_budget`). Frozen benchmark: 0/12 success, 2 collisions; held-out: 0/12 success, 5 collisions. Waypoint 7 remained the terminal stall. v8 did not meet the acceptance rule.
- [x] Freeze v9 with 0.55 m subgoal tolerance based on v8's measured 0.52–0.59 m waypoint-7 stall distance. Tests: 17 passed; actual-world Gymnasium `check_env` passed, 24-D observation and initial reset advanced to waypoint 2.
- [x] v9 checkpoint 20k diagnostic: 0/4 successes, 3 collision episodes and 1 timeout; mean path 1.336 m. Diagnostic only; continue the frozen run to its budget and evaluate both full frozen sets.
- [x] v9 checkpoint 30k diagnostic: 0/4 successes or collisions, all four timed out at waypoint 3 (0.74–0.87 m away); mean path 4.275 m and mean commanded forward speed about 0.014 m/s. Safety improved, navigation remains stalled; diagnostic only.
- [x] v9 checkpoint 50k diagnostic: 0/4 successes or collisions; all four timed out at waypoint 3, mean path 5.209 m. Stopped after the 60k resumable checkpoint once route-geometry audit found 19/36 compressed waypoint segments swept through walls at 0.15 m clearance; telemetry after 60k is excluded.
- [x] Fix A* subgoal compression with line-of-sight and swept-clearance checks; actual maze now has 42 locally reachable segments, all collision-free and <=0.4 m. Tests: 18 passed; actual-world Gymnasium `check_env` passed; fresh SAC smoke reached 1,000 steps and 500 gradient updates, with two-heading evaluator smoke completing.
- [x] v10 checkpoint 20k diagnostic: four headings averaged 2.222 m before collision (0/4 success); at 30k, 0/4 collisions but all timed out after 4.544 m. At 50k, the deterministic policy collapsed to near-zero actions at waypoint 7 and timed out in all four headings (mean path 2.394 m). Continue the frozen training budget; no success claim.
- [x] v10 stopped at the 100k checkpoint after four-heading evaluation found 0/4 successes, 0 collisions and four timeouts. All four robots ended near waypoint 7 with waypoint 9 occluded and waypoint 7 visible. Checkpoint 100k had 95k updates; post-checkpoint telemetry excluded.
- [x] Freeze v11 route recovery: when the active A* waypoint is occluded, backtrack the shared route target to the nearest earlier visible A* waypoint. The action remains continuous SAC output. Tests: 19 passed; actual-world Gymnasium checker passed; a replay of the measured pose returns waypoint 7 with recovery active; smoke SAC reached 1k steps / 500 updates and evaluation completed.
- [x] v11 checkpoint 20k diagnostic: 0/4 successes, 4 collision episodes, mean path 2.910 m. Diagnostic only; continue the frozen SAC budget.
- [x] v11 checkpoint 30k diagnostic: 0/4 successes, 4 collision episodes, mean path 3.663 m. Diagnostic only; continue the frozen SAC budget.
- [x] v11 checkpoint 50k diagnostic: 0/4 successes, 4 collision episodes, mean path 5.654 m. Travel distance improved; collision-free success remains unmet.
- [x] v11 checkpoint 100k diagnostic: 0/4 successes, 4 collision episodes, mean path 12.540 m. All four reached the same late-route point (waypoint 32) before collision; continue to the frozen 200k cap.
- [x] v11 checkpoint 150k diagnostic regressed: 0/4 successes, 4 collision episodes; three runs stopped near 3.25 m and one at 10.925 m. Finish the already-frozen 200k run and evaluate both 12-heading sets.
- [x] v11 fresh SAC training completed at exactly 200k steps / 195k gradient updates, 3,421.7 s, stop `step_budget`; peak sampled process-tree RSS 437,424,128 bytes. Four ordered telemetry shards reconcile to 200,000 rows; final policy/replay/RNG checkpoint preserved.
- [x] Finish frozen v11 12-heading benchmark and held-out evaluation. Complete reruns in recovery v12 R0 scored 0/12 success, with 10/12 and 11/12 collision episodes respectively; the interrupted historical partial logs remain excluded. v11 does not pass navigation.
- [x] Fresh v11 training already completed; final evaluation remains pending above. Do not retrain from scratch merely to close this checklist.

## Active recovery v12 — 1 December 2026
See [SAC recovery README](docs/SAC_RECOVERY_V12_README.md) for ordered gates and stopping criteria. Previous stages and v1 artifacts are historical evidence, not navigation acceptance.
- [x] R0: finish v11 200k frozen eval, forensic telemetry audit and separate route-feasibility diagnostic. Re-ran both original 12-heading sets to new output paths; v11 scored 0/12 success with 10/12 benchmark collisions and 11/12 held-out collisions. Forensic summary and diagnostic-only A* tracking result are stored under `output/astar_guided/recovery_v12/R0/`; tracker reached the real goal 12/12 with no collision, which proves route feasibility only and is not learned-policy evidence. See `PROJECT_STATUS.md`.
- [x] R1: regression-test and fix physical progress reward / atomic target switching / recovery. v12a adds one-waypoint-at-a-time advancement, a 0.10 m physical arrival tolerance, swept reachability at 0.09 m (0.087 m envelope + 3 mm margin), monotone validated progress, no terminal-transition bonuses, and explicit recovery/blocked reasons; old protocols retain legacy defaults. Regression suite 22 passed and actual-world Gymnasium check passed. v12a diagnostic tracker reached the real goal 12/12 with zero collision. Frozen config SHA `10c55ad08e230209ac7e894b21f13e8bff5dedb4a281782fc522803a71ede829`; smoke details in PROJECT_STATUS.
- [x] R2: freeze and test observation scaling; reward/discount ablations are not needed yet. v12b changed only distance/LiDAR conditioning and visible progress/recovery state, keeping rewards/gamma/resets fixed. Tests 23 passed and actual-world Gymnasium check passed; the fresh 25k checkpoint reached 12/12 goal successes with zero collisions on the pre-frozen selection set. Policy locked before final sets; details/hashes in PROJECT_STATUS.md.
- [x] R3: exploring-start curriculum not needed at this stage; original-start v12b selection set passed 12/12. Keep final evaluation on original starts and do not introduce curriculum.
- [x] R4 evaluation: lock the v12b SAC step-25k policy before final sets; train Q on the same v12b protocol for 25k steps; finish matched benchmark, held-out and new confirmation. Locked SAC reached 12/12 true-goal success and zero collision on every set; Q reached 0/12 and 12/12 collisions per set. Full results in `output/astar_guided/recovery_v12/final_evaluations/`.
- [x] Navigation acceptance verified: SAC exceeds the required >=10/12 successes and has zero collisions on all three 12-episode original-start sets.
- [x] Generate six telemetry-derived graphs, five decoded telemetry-derived videos, and three Indonesian DOCX/PDF report pairs; reconcile episode/step counts and validate artifact hashes. PDF pages were rendered and visually inspected. DOCX package structure/media verified; DOCX-to-PDF visual render could not run because LibreOffice exits 1 in this workspace.
- [x] R4 publish: verified GitHub login `rafli5131` and admin repository permission; committed intended recovery-v12 artifacts as `e3fea370cd67a1682b33262c3cf8230601f17970`; fast-forward push reached the research branch. GitHub reports matching author and committer `rafliansyah <81957852+rafli5131@users.noreply.github.com>`. Master was untouched.
