# Micromouse — Q-Learning vs SAC dengan navigasi A*

Studi membandingkan **Tabular Q-Learning** dan **Soft Actor-Critic (SAC)** untuk mengendalikan gerak robot Micromouse. A* menghitung rute aman dan menyediakan subgoal yang sama untuk keduanya; pada setiap langkah, Q-Learning atau SAC tetap memilih aksi motor linear/angular kontinu. Hasil eksplorasi mapless terdahulu disimpan terpisah dan tidak dicampur dengan studi A*-guided.

## Status

Stage A–C tersedia dan teruji menurut catatan repository. Studi v1 dan v11 tetap disimpan sebagai baseline historis negatif. Recovery v12b mencapai goal asli menggunakan policy SAC yang dikunci pada 25k training steps: 12/12 sukses tanpa collision pada benchmark, held-out, dan confirmation, dengan evaluasi start asli. Q-Learning matched 25k mendapat 0/12 sukses dan 12/12 collision pada setiap set. Hasil berlaku untuk simulator kinematik dan konfigurasi penelitian ini; Webots serta robot fisik belum divalidasi.

## Recovery v12 — mulai di sini

Baca [kontrak recovery SAC v12](docs/SAC_RECOVERY_V12_README.md) untuk kriteria, batas resource, dan hasil langkah per langkah. Recovery v12a/v12b, Q matched, final evaluation, video, grafik, dan laporan berada di `output/astar_guided/recovery_v12/` serta `reports/astar_guided/recovery_v12/`. Checkpoint SAC final yang dibekukan dan hasil tiap set dicatat di [PROJECT_STATUS.md](PROJECT_STATUS.md).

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

Generator analisis/video dan laporan recovery: `tools/analyze_recovery_v12.py` dan `tools/create_recovery_v12_reports.py`. Generator historis v1 tetap tersedia terpisah. Dependensi artefak tambahan tercantum di `requirements-reports.txt`.
