# Micromouse — Q-Learning vs SAC dengan navigasi A*

Studi membandingkan **Tabular Q-Learning** dan **Soft Actor-Critic (SAC)** untuk mengendalikan gerak robot Micromouse. A* menghitung rute aman dan menyediakan subgoal yang sama untuk keduanya; pada setiap langkah, Q-Learning atau SAC tetap memilih aksi motor linear/angular kontinu. Hasil eksplorasi mapless terdahulu disimpan terpisah dan tidak dicampur dengan studi A*-guided.

## Status

Environment Gymnasium dan integrasi A* telah divalidasi pada maze asli. Run final Q-Learning 50 ribu langkah, SAC matched 50 ribu langkah, SAC extended 100 ribu langkah, dan evaluasi frozen 12 episode telah selesai. Keduanya meraih 0/12 sukses; SAC extended mencatat 0/12 tabrakan sementara Q mencatat 12/12. Tes dan validasi seluruh artefak lokal lulus; publikasi branch riset sedang dilakukan. Artefak, grafik, video, serta laporan ada di `output/astar_guided/` dan `reports/astar_guided/`; ringkasan bukti ada di [PROJECT_STATUS.md](PROJECT_STATUS.md).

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
