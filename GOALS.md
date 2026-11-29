# GOALS — outcome contract

Status: Stage A verified; Stage B core verified, Gymnasium integration pending; experiments PENDING. Hanya beri tanda selesai dengan bukti aktual yang dapat diperiksa.

## Research scope (CONFIRMED)
Tabular Q-Learning versus SAC saja, goal-conditioned mapless Micromouse, observasi numerik kontinu, aksi environment Box dua dimensi (v, omega), differential-drive kinematics, tanpa DFS/BFS/A*/waypoint/rute eksternal. Q adalah aproksimasi tabular terbatas, bukan continuous-action native. Q tidak harus konvergen; SAC dilatih pada matched steps dan boleh extended. Tujuan adalah menguji hipotesis, bukan memastikan hasil tertentu.

## Acceptance criteria
- [x] Akun dan repository terverifikasi; arsip remote yang cocok dengan snapshot awal tersedia; branch riset terpisah, master aman.
- [x] README/AGENTS dan dokumentasi kanonik menjelaskan hanya penelitian aktif; keluaran historis dipisah tanpa kehilangan data.
- [ ] Shared mapless environment, continuous dynamics, sensing, reward dan reset teruji; active call graph bebas planner dan kontrol tersembunyi. Core tests verified (6 passed); remaining Gymnasium integration gate pending.
- [ ] Q sparse numerical baseline dan SAC fresh training dapat berjalan, save/load, resume, dan evaluasi frozen.
- [ ] Config eksperimen dibekukan sebelum final runs; resource caps dan stop rules diterapkan; smoke terpisah.
- [ ] Q limited training menghasilkan log langkah aktual, Q-table entries, unique states/revisits, resource monitoring dan termination reason.
- [ ] SAC matched-budget checkpoint tepat pada steps aktual Q; extended run dan hasil evaluasi dilaporkan terpisah, tanpa menjamin sukses.
- [ ] Paired frozen evaluation mencakup seluruh percobaan, termasuk collision, timeout, dan gagal.
- [ ] Telemetry, checkpoints, grafik, videos dan frame mappings dapat dilacak ke config, seed, commit, versi dependency dan hashes.
- [ ] Tiga laporan akademik (Q, SAC, comparison) masing-masing DOCX dan PDF, dengan persamaan, hasil nyata, referensi, caveat dan link bukti.
- [ ] Tes, data reconciliation, integritas file/video, serta render laporan diperiksa; kegagalan dan blocker dicatat.
- [ ] Commit/push branch research melalui akun sah; verifikasi remote SHA dan author/committer nyata. Tidak merge master.
- [ ] PROJECT_STATUS.md mencerminkan kondisi faktual akhir; goal complete hanya bila semua acceptance criteria terpenuhi atau laporkan status incomplete bila batas/izin menghalangi.

## Non-goals
DDQN, NAF, algoritma ketiga, navigasi dibantu planner, desain ulang maze agar hasil bagus, menggunakan hasil historis sebagai bukti baru, manipulasi hasil, deployment hardware nyata, merge master, mengubah Canva tanpa instruksi.
