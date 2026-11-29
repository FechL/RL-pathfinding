# PLAN — execution checklist

Baca AGENTS.md, GOALS.md, docs/MAPLESS_RESEARCH_SPEC.md, docs/EXPERIMENT_PROTOCOL.md dan docs/IMPLEMENTATION_PLAN.md. PLAN adalah checklist hidup; PROJECT_STATUS adalah log bukti. Jangan reset checklist saat resume. Perbarui setelah tiap milestone.

## A. Bootstrap, audit dan cleanup
- [x] Audit remote HEAD, account, permissions, tree dan dependensi utama; baseline kit f71b72c. Audit working tree lokal tetap dilakukan Codex sebelum perubahan berikutnya.
- [x] Verifikasi arsip remote snapshot sebelum penghapusan; buat/reuse branch `research/mapless-q-sac` hanya jika ancestry/status sesuai. Jika branch kerja sudah ada, resume dari status yang ada.
- [x] Instal dokumen kanonik, README aktif dan AGENTS; tulis docs/REPOSITORY_AUDIT.md dan dependency/legacy inventory. Pisahkan output/model/laporan historis; source lama di legacy/ sebagai referensi; world/protos tetap di root. CLI/Webots default fail closed sampai Stage B/C. Jangan menjalankan script publikasi lama yang meminta persetujuan tambahan.
- [x] Commit milestone Stage A setelah pemeriksaan tree/diff; bukti SHA adalah commit Stage A yang dipublikasikan (lihat PROJECT_STATUS.md).

## B. Shared mathematical environment
- [ ] Audit world, geometry, LiDAR, motor constants dan dependency graph; buat SYSTEM_ARCHITECTURE.md dan MATHEMATICAL_MODEL.md dari kode aktual.
- [ ] Implementasikan Gymnasium Box observation/action, goal-relative observation, differential-drive dynamics, collision, reset, reward dan termination. Tidak ada DFS/waypoint/recovery otomatis.
- [ ] Unit tests geometry, kinematics, continuous action scaling, sensor, reproducibility, reward, terminal/truncation, no privileged map. Audit active runtime call graph.

## C. Q dan SAC
- [ ] Sparse Q agent numerical keys, finite numeric candidates, epsilon/TD update, metrics dan safe resume. Catat precision dan action bank.
- [ ] SAC dari awal, actor/twin critics, replay/entropy, frozen evaluation, checkpoint dengan replay/RNG/counters.
- [ ] Telemetry per step, resource sampling, plot/video renderer dan validators. Uji frame mapping dan checkpoint.
- [ ] Jalankan smoke kedua metode, verifikasi exact step accounting, shared environment, no planner; jangan campur smoke dengan final.

## D. Freeze protocol dan training
- [ ] Audit konfigurasi final; tulis config/hash, bounds, seed, success criterion, budget, hardware dan dependency. Gunakan batas pada EXPERIMENT_PROTOCOL; tidak perlu approval tambahan dalam batas yang dipilih saat user menjalankan Goal.
- [ ] Q limited run; checkpoint, log cap/stop reason. Jangan memaksa gagal.
- [ ] SAC matched run dengan checkpoint pada steps aktual Q; kemudian extended sampai kriteria sukses atau cap. Checkpoint saat interupsi. Tidak melampaui cap.
- [ ] Frozen paired eval di setiap checkpoint yang ditetapkan; semua episode disimpan. Jika tidak berhasil, laporkan apa adanya.

## E. Analysis dan deliverables
- [ ] Reconcile raw telemetry, summaries dan metrics. Plot reward/success/steps/time/RAM/CPU, Q growth/revisit, SAC losses/replay, continuous actions/trajectory. Bedakan matched vs extended.
- [ ] Render semua episode dan video komparatif dengan manifest frame-to-step, hashes dan audit playback.
- [ ] Buat 3 DOCX + 3 PDF sesuai template yang tersedia, jika tidak ada gunakan layout akademik bersih; cek PDF/Word dan render tiap halaman. Tulis kesimpulan dari bukti, bukan target.
- [ ] Jalankan tests dan artifact validation final; perbarui docs, README, GOALS, PLAN, PROJECT_STATUS.
- [ ] Commit/push hanya research branch dengan akun sah, verifikasi remote, jangan merge master; final handoff link artifacts dan keterbatasan.

## Recovery
Setiap milestone catat current HEAD, last completed step, output run ID, config hash, checkpoints, test command+exit status, next action. Resume dari checkpoint lengkap dan cek counters. Jangan menghapus run parsial; pisahkan dan jangan double-count. Jika resource cap, izin, atau dependensi tak teratasi, simpan hasil parsial, jelaskan stopping condition. Jangan diam-diam mengubah scope atau menjalankan pekerjaan di luar batas.
