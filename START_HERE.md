# MULAI DI SINI — Micromouse Codex Kit

**Hanya satu alur utama.** Paket ini berisi dokumentasi, prompt dan target kerja, bukan hasil penelitian baru.

1. Buka clone `rafli5131/RL-pathfinding` di Codex Desktop atau Codex CLI lokal (disarankan pada komputer yang memiliki environment training dan Webots).
2. Stage A sudah dikerjakan. Dokumen root kanonik tersedia pada branch `research/mapless-q-sac` di repository pribadi. Pilih branch tersebut di Codex; untuk clone lokal jalankan `git fetch origin` lalu `git switch research/mapless-q-sac` (atau `git switch --track origin/research/mapless-q-sac` jika belum ada branch lokal). Jangan ekstrak ZIP atau menimpa README secara manual. Jangan instal ulang dokumen kit; root sudah kanonik.
3. Baca batas anggaran dalam `docs/EXPERIMENT_PROTOCOL.md`. Angka SAC adalah default yang diusulkan, bukan keputusan dosen. Jika ingin mengubahnya, edit sebelum memulai Goal. Menjalankan Goal berarti memilih batas lokal tersebut untuk eksperimen; tidak mengizinkan pembelian compute, perubahan izin, instalasi global, atau tindakan di luar scope.
4. Buka root `GOAL.txt`, salin **satu baris lengkap** ke kotak input Codex dalam thread aktif, lalu kirim. Tidak perlu mengirim MASTER_PROMPT.md atau prompt inisialisasi secara terpisah karena Goal menyuruh agent membaca semuanya.
5. Pantau `PROJECT_STATUS.md` dan `PLAN.md` yang diperbarui agent. Gunakan `/goal` untuk status, `/goal pause` untuk jeda, `/goal resume` untuk melanjutkan goal yang paused dalam thread yang sama. Jika thread baru atau goal hilang, jalankan Goal lagi setelah memastikan dokumen kanonik ada di root. Agent wajib membaca checkpoint, bukan memulai ulang.

## Jika /goal belum tersedia

Cek `codex --version`. Dokumentasi resmi mencatat fitur Goals tersedia sejak 0.128.0. Untuk CLI npm, perbarui sendiri bila diperlukan: `npm install -g @openai/codex@latest`. Jika memakai app/IDE, gunakan fitur Goal yang tersedia pada klien tersebut. Jika tidak tersedia, salin prompt fallback pada `PROMPTS.md`; mode biasa tidak menjamin kelanjutan otomatis lintas turn.

## GitHub dan compute

Akun target adalah `rafli5131` (rafliansyah); repository dimiliki `rafli5131`. Integrasi sebelumnya gagal HTTP 403 pada upstream FechL; archive branch pada repository pribadi sudah berhasil dibuat dan Stage A telah menyiapkan branch riset. Codex tetap wajib memeriksa kredensial Git/gh lokal dan izin tulis aktual. Jangan menyalin token ke prompt. Jika tidak punya izin, simpan hasil lokal dan laporkan blocker; jangan menghapus artefak sebelum branch arsip remote terverifikasi. Jangan menimpa perubahan pengguna atau merge master. Identitas sah harus diverifikasi, bukan dipalsukan; metadata integrasi yang benar tidak boleh disembunyikan.

Goal berlaku pada thread, bukan global memory. Batas sesi, usage, persetujuan tool, proses komputer, dan resource tetap berlaku. Goal tidak menjamin pekerjaan berlangsung ketika komputer mati atau sesi tidak tersedia. Simpan checkpoint untuk pemulihan.

Referensi: https://developers.openai.com/cookbook/examples/codex/using_goals_in_codex

## Apa yang harus dihasilkan

Kode dan tes, eksperimen Q-Learning terbatas, SAC matched + extended, telemetry asli, grafik, semua video episode, 3 DOCX + 3 PDF, serta branch penelitian dan status yang terverifikasi. Jika eksperimen tidak berhasil, laporan tetap harus menyatakan hasil sebenarnya. Jangan menganggap dokumen kit sebagai bukti implementasi.

## Latest checkpoint — 2026-12-01
Stage A–C complete; v1 baseline published, v11 training 200k finished, final frozen evaluation pending. Read [SAC recovery README](docs/SAC_RECOVERY_V12_README.md), then paste the updated root GOAL.txt. The recovery contract specifies cumulative caps and acceptance; no need to reinstall kit or restart training.
