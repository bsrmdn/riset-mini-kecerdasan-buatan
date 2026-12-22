# Panduan Reproduksi Eksperimen — MK TIF1347 Kecerdasan Buatan

Repositori ini berisi pipeline eksperimen modular berbasis Python 3.12 dan `uv` untuk riset:

> **Perbandingan Bayesian Network dan Multi-Layer Perceptron (PyTorch) untuk Prediksi Risiko Diabetes pada Data Kesehatan Tidak Seimbang: Analisis Akurasi, Kalibrasi Probabilitas, dan Interpretabilitas**

*(Dokumen instruksi tugas asli tetap dipertahankan tanpa perubahan di [README.md](README.md).)*

---

## 1. Struktur Repositori

```text
AI-paper/
├── dataset/                                     # Letakkan CSV Kaggle di sini (diabaikan Git)
│   └── diabetes_012_health_indicators_BRFSS2015.csv
├── proposal/                                    # Luaran Milestone 1 (Proposal 1 halaman)
├── references/                                  # PDF literatur inti terunduh
├── paper/
│   └── abstract.md                              # Abstrak IEEE Bahasa Inggris (terisi angka empiris)
├── presentation/                                # Slide presentasi progres
├── reports/
│   ├── milestone2_eksperimen_awal.md            # Laporan progres Milestone 2 (EDA + 4 Baseline)
│   └── eksperimen_utama.md                      # Laporan lengkap Lintas Rumpun C × E (9 model)
├── src/diabetes_risk/                           # Paket Python modular
│   ├── config.py                                # Path, seed (5 seed), daftar fitur, batas bin klinis
│   ├── data.py                                  # Loader, validasi skema, stratified split 70/15/15
│   ├── preprocessing.py                         # ClinicalDiscretizer (WHO/klinis) & StandardScaler
│   ├── metrics.py                               # Macro-F1, PR-AUC, ROC-AUC, Brier, ECE (15 bin), tuning τ*
│   ├── eda.py                                   # Ringkasan EDA + 4 grafik 300 DPI
│   ├── baselines.py                             # 4 varian baseline (5 seed) + FN error analysis + 3 grafik
│   ├── bayesian_network.py                      # Hill-Climb + BIC (pgmpy), BDeu, exact MB inference, DAG plot
│   ├── mlp.py                                   # PyTorch MLP (21→128→64→1) + Temperature Scaling + pos_weight
│   └── comparison.py                            # Perbandingan 9 model, uji statistik berpasangan, 4 grafik
├── scripts/
│   ├── run_eda.py                               # Menjalankan EDA saja
│   ├── run_baselines.py                         # Menjalankan 4 baseline 5 seed saja
│   ├── run_bn.py                                # Menjalankan Bayesian Network 5 seed saja
│   ├── run_mlp.py                               # Menjalankan PyTorch MLP 5 seed saja
│   ├── run_comparison.py                        # Menggabungkan hasil & uji statistik berpasangan
│   ├── run_all_milestone2.py                    # Menjalankan pipeline Milestone 2 (EDA + Baseline)
│   └── run_all_experiments.py                   # Menjalankan SELURUH pipeline (EDA → Comparison)
├── tests/
│   ├── test_pipeline.py                         # Unit test split, binning WHO, ECE, determinisme
│   └── test_main_experiments.py                 # Unit test exact BN vs VE, MB collider, MLP, TS, stats
├── outputs/                                     # Artefak hasil eksperimen (JSON, CSV, NPZ, PNG)
│   ├── eda/
│   ├── baselines/
│   ├── bayesian_network/
│   ├── mlp/
│   ├── comparison/
│   └── figures/
├── pyproject.toml                               # Konfigurasi paket & dependensi
└── uv.lock                                      # Versi paket terkunci untuk reproduktibilitas
```

---

## 2. Prasyarat & Dataset

1. **Python 3.12** dan **[uv](https://docs.astral.sh/uv/)** terpasang.
2. GPU NVIDIA dengan dukungan CUDA bersifat opsional — skrip MLP otomatis menggunakan `cuda` bila tersedia dan jatuh kembali ke `cpu` bila tidak tersedia.
3. Unduh **Diabetes Health Indicators Dataset** (Alex Teboul, 2021 — lisensi CC0: Public Domain) dari Kaggle:
   https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
4. Ekstrak berkas `diabetes_012_health_indicators_BRFSS2015.csv` (253.680 baris × 22 kolom, 0 nilai hilang) ke folder:
   ```text
   dataset/diabetes_012_health_indicators_BRFSS2015.csv
   ```

---

## 3. Instalasi Lingkungan

Jalankan dari root repositori:

```bash
uv sync --python 3.12
```

- Dependensi inti: `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `torch` (CUDA 13.2 pada PyPI standar), `pgmpy` (`1.1.2`), dan `networkx`.
- Pada koneksi jaringan lambat/tidak stabil saat mengunduh *wheel* CUDA PyTorch, gunakan:
  ```bash
  UV_CONCURRENT_DOWNLOADS=1 UV_HTTP_TIMEOUT=300 uv sync --python 3.12
  ```
- *(Catatan: `scikit-learn 1.10+` mencetak `FutureWarning` untuk argumen `C=1.0` pada `LogisticRegression`; parameter `C=1.0` tetap dipertahankan agar kompatibel dengan `scikit-learn 1.5–1.9` pada Google Colab dan Kaggle.)*

---

## 4. Menjalankan Pengujian & Reproduksi Penuh

### Uji Unit (11 Pengujian)
```bash
uv run --no-sync pytest -v
```

### Jalankan Seluruh Pipeline Riset (1 Perintah)
```bash
uv run --no-sync python scripts/run_all_experiments.py
```

### Atau Jalankan Per Tahap
```bash
uv run --no-sync python scripts/run_eda.py
uv run --no-sync python scripts/run_baselines.py
uv run --no-sync python scripts/run_bn.py
uv run --no-sync python scripts/run_mlp.py
uv run --no-sync python scripts/run_comparison.py
```

---

## 5. Artefak yang Dihasilkan

- **EDA (`outputs/eda/`):** `dataset_overview.json`, `feature_summary.csv`, `risk_rate_by_feature.csv`.
- **Baseline 5 seed (`outputs/baselines/`):** `per_seed_results.csv`, `summary_results.csv`, `fn_error_analysis_per_seed.csv`, `fn_error_analysis.csv`, `experiment_metadata.json`.
- **Bayesian Network 5 seed (`outputs/bayesian_network/`):** `per_seed_results.csv`, `summary_results.csv`, `bn_structure_per_seed.json`, `dag_edges_stability.csv`, `markov_blanket_stability.csv`, `fn_error_analysis_per_seed.csv`, `fn_error_analysis.csv`, `seed42_test_probs.npz`, `experiment_metadata.json`.
- **PyTorch MLP 5 seed (`outputs/mlp/`):** `per_seed_results.csv`, `summary_results.csv`, `temperature_summary.csv`, `training_curves_seed42.csv`, `fn_error_analysis_per_seed.csv`, `fn_error_analysis.csv`, `seed42_test_probs.npz`, `experiment_metadata.json`.
- **Perbandingan & Uji Statistik (`outputs/comparison/`):** `all_models_per_seed.csv`, `all_models_summary.csv`, `statistical_tests.csv`, `fn_comparison_summary.csv`.
- **Grafik 300 DPI (`outputs/figures/`, 12 berkas):**
  - EDA: `eda_class_distribution.png`, `eda_feature_risk_rates.png`, `eda_correlation_heatmap.png`, `eda_numeric_distributions.png`.
  - Baseline: `baseline_pr_roc_curves.png`, `baseline_reliability_diagram.png`, `baseline_metrics_comparison.png`.
  - Utama (C × E): `bn_dag_markov_blanket.png`, `main_pr_roc_curves.png`, `main_reliability_calibration.png`, `main_metrics_tradeoff.png`, `main_fn_error_profiles.png`.
