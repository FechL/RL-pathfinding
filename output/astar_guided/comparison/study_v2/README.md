# SAC recovery v2 — hasil aktual

Protokol: `configs/mapless/experiment_astar_recovery_v2.json` (SHA-256 `98adf759f43995218c4efcf86ac7b497f89d79bab85492e1ce51eecbe2cbc295`). Checkpoint v1 100k dilanjutkan 100k langkah; total global step 200,000 dan 195,000 gradient updates. Waktu tambahan 1,654.9 s; waktu kumulatif 3,126.6 s; peak RSS sampel 425,234,432 byte. Berhenti pada `step_budget`, bukan resource cap.

| Evaluasi beku | Heading seed | SAC sukses | SAC collision | Return rata-rata | Langkah rata-rata |
|---|---:|---:|---:|---:|---:|
| Benchmark | 20261129 | 0/12 | 12/12 | -110.45 | 218.2 |
| Held-out | 20261201 | 0/12 | 12/12 | -109.83 | 211.9 |

Kesimpulan: recovery ini gagal dan menunjukkan policy SAC memburuk dibanding checkpoint 100k pada evaluasi deterministik. Hasil v1 tetap tidak berubah. Pemeriksaan diagnostik checkpoint 120k dan 160k pada empat heading terpisah juga menghasilkan 0/4 sukses (masing-masing 0/4 tabrakan dan timeout); ini bukan hasil evaluasi utama.

Telemetri training lengkap dibagi menjadi empat gzip shard agar tiap file di bawah batas GitHub 100 MB. Gabungkan isi hasil dekompresi berdasarkan nomor shard; rentang global step berurutan 100001–200000. File `steps.jsonl.gz` asli tetap tersedia lokal dan tidak dimasukkan ke commit karena ukurannya 141 MB. Ringkasan, manifest evaluasi, episode, telemetry resource, dan checkpoint akhir dipertahankan terpisah.
