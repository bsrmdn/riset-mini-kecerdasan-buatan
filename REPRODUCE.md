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
├── paper/                                       # Draf abstrak & paper IEEE
├── presentation/                                # Slide presentasi progres
├── reports/
│   └── milestone2_eksperimen_awal.md            # Laporan progres Milestone 2
├── src/diabetes_risk/                           # Paket Python modular (reusable untuk BN & MLP)
│   ├── config.py                                # Path, seed (5 seed), daftar fitur, batas bin klinis
│   ├── data.py                                  # Loader, validasi skema, stratified split 70/15/15
│   ├── preprocessing.py                         # ClinicalDiscretizer (WHO/klinis) & StandardScaler
│   ├── metrics.py                               # Macro-F1, PR-AUC, ROC-AUC, Brier, ECE (15 bin), tuning τ*
│   ├── eda.py                                   # Ringkasan EDA + 4 grafik 300 DPI
│   └── baselines.py                             # 4 varian baseline (5 seed) + FN error analysis + 3 grafik
├── scripts/
│   ├── run_eda.py                               # Menjalankan EDA saja
│   ├── run_baselines.py                         # Menjalankan 4 baseline 5 seed saja
│   └── run_all_milestone2.py                    # Menjalankan seluruh pipeline Milestone 2
├── tests/
│   └── test_pipeline.py                         # Unit test anti-leakage, binning, ECE, determinisme
├── outputs/                                     # Artefak hasil eksperimen (JSON, CSV, PNG)
│   ├── eda/
│   ├── baselines/
│   └── figures/
├── pyproject.toml                               # Konfigurasi paket & dependensi
└── uv.lock                                      # Versi paket terkunci untuk reproduktibilitas
```

---

## 2. Prasyarat & Dataset

1. **Python 3.12** dan **[uv](https://docs.astral.sh/uv/)** terpasang.
2. Unduh **Diabetes Health Indicators Dataset** (Alex Teboul, 2021 — lisensi CC0: Public Domain) dari Kaggle:
   https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
3. Ekstrak berkas `diabetes_012_health_indicators_BRFSS2015.csv` (253.680 baris × 22 kolom, 0 nilai hilang) ke folder:
   ```text
   dataset/diabetes_012_health_indicators_BRFSS2015.csv
   ```

---

## 3. Instalasi Lingkungan

Jalankan dari root repositori:

```bash
uv sync --python 3.12
```

*(Catatan: `scikit-learn 1.10+` menampilkan `FutureWarning` untuk argumen `C=1.0` pada `LogisticRegression`; parameter `C=1.0` tetap dipertahankan agar kompatibel dengan versi `scikit-learn 1.5–1.9` seperti pada Google Colab dan Kaggle.)*

---

## 4. Menjalankan Pengujian & Reproduksi Milestone 2

### Uji Unit (Anti-Leakage, Binning Klinis, ECE, Determinisme)
```bash
uv run --no-sync pytest -v
```

### Jalankan Seluruh Pipeline Milestone 2 (1 Perintah)
```bash
uv run --no-sync python scripts/run_all_milestone2.py
```

Atau jalankan secara terpisah:
```bash
uv run --no-sync python scripts/run_eda.py
uv run --no-sync python scripts/run_baselines.py
```

---

## 5. Artefak yang Dihasilkan

- **EDA (`outputs/eda/`):** `dataset_overview.json`, `feature_summary.csv`, `risk_rate_by_feature.csv`.
- **Baseline 5 seed (`outputs/baselines/`):** `per_seed_results.csv`, `summary_results.csv`, `fn_error_analysis_per_seed.csv`, `fn_error_analysis.csv`, `experiment_metadata.json`.
- **Grafik 300 DPI (`outputs/figures/`):**
  - `eda_class_distribution.png`
  - `eda_feature_risk_rates.png`
  - `eda_correlation_heatmap.png`
  - `eda_numeric_distributions.png`
  - `baseline_pr_roc_curves.png`
  - `baseline_reliability_diagram.png`
  - `baseline_metrics_comparison.png`

---

## 6. Protokol Integrasi Model Lanjutan (Tahap Berikutnya)

Modul `src/diabetes_risk/` sudah dirancang agar metode utama lintas rumpun berikutnya memakai **pembagian data, transformasi, dan metrik yang identik**:

- **Bayesian Network (`pgmpy` — Rumpun C):** Gunakan `make_stratified_splits(..., seed)` dan `ClinicalDiscretizer().fit(X_train)` agar ruang variabel diskret sama persis dengan `CategoricalNB`.
- **Multi-Layer Perceptron (`PyTorch` — Rumpun E) + Temperature Scaling:** Gunakan `make_stratified_splits(..., seed)` dan `build_continuous_scaler().fit(X_train)` agar input kontinu dan kalibrasi *post-hoc* di *validation set* terukur secara adil terhadap `LogisticRegression`.
- **Evaluasi Terpadu:** Semua prediksi probabilitas diuji lewat `tune_threshold_macro_f1()` (hanya di *validation set*) dan `evaluate_predictions()` (di *test set* terkunci) dengan `SEEDS = (42, 123, 456, 789, 2026)` dan `ECE_N_BINS = 15`.
