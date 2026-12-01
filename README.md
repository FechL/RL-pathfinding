# Micromouse — Q-Learning vs SAC dengan navigasi A*

Studi membandingkan **Tabular Q-Learning** dan **Soft Actor-Critic (SAC)** untuk mengendalikan gerak robot Micromouse. A* menghitung rute aman dan menyediakan subgoal yang sama untuk keduanya; pada setiap langkah, Q-Learning atau SAC tetap memilih aksi motor linear/angular kontinu. Hasil eksplorasi mapless terdahulu disimpan terpisah dan tidak dicampur dengan studi A*-guided.

## Status

Stage A–C tersedia dan teruji menurut catatan repository. Studi v1 selesai sebagai baseline negatif (Q dan SAC 0/12). SAC v11 selesai 200k steps / 195k updates; evaluasi final 12+12 belum selesai. Diagnostik 100k mencapai waypoint 32 tetapi seluruhnya collision; 150k mengalami regresi. **Target SAC mencapai goal belum terverifikasi.** Fokus aktif adalah recovery v12, bukan mengulang fondasi.

## Recovery v12 — mulai di sini

Baca [README rancangan perbaikan SAC v12](docs/SAC_RECOVERY_V12_README.md). Dokumen tersebut mengatur diagnosis v11, reward waypoint anti-duplikasi, target switching yang aman, normalisasi lokal, curriculum, evaluasi, checkpoint selection, resource cap dan acceptance akhir. Ini rencana yang belum diimplementasikan. Jalankan satu [GOAL.txt](GOAL.txt) setelah memilih branch riset. Jangan mengulang Stage A–C atau melatih v11 ulang tanpa alasan.

## Mulai

- [Aturan agent](AGENTS.md)
- [Tujuan](GOALS.md) dan [rencana](PLAN.md)
- [Protokol eksperimen](docs/EXPERIMENT_PROTOCOL.md)
- [Spesifikasi riset](docs/MAPLESS_RESEARCH_SPEC.md)
- [Konfigurasi A*-guided v1](configs/mapless/experiment_astar_v1.json)

Source aktif berada di `controllers/micromouse/mapless/`; trainer dan evaluator ada di `tools/`. Artefak final ditulis ke `output/astar_guided/`. Run sebelumnya di `output/mapless/` adalah kondisi eksplorasi terpisah.

## Validasi

Aktifkan virtual environment proyek, lalu jalankan tes:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests
```

Plugin autoload dimatikan karena plugin ROS global pada mesin ini membutuhkan PyYAML yang tidak termasuk dependensi proyek.

Generator analisis/video dan laporan: `tools/analyze_astar_guided.py` dan `tools/create_astar_reports.py`. Dependensi artefak tambahan tercantum di `requirements-reports.txt`.
