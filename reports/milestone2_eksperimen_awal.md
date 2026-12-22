# Laporan Progres Eksperimen Awal (Milestone 2)

**MK TIF1347 Kecerdasan Buatan**

| Identitas | Keterangan |
| --- | --- |
| **Judul Penelitian** | *Perbandingan Bayesian Network dan Multi-Layer Perceptron (PyTorch) untuk Prediksi Risiko Diabetes pada Data Kesehatan Tidak Seimbang: Analisis Akurasi, Kalibrasi Probabilitas, dan Interpretabilitas* |
| **Kelompok / Kelas** | `[Nomor Kelompok]` \| `Kecerdasan Buatan` |
| **Anggota Kelompok** | `Bastiar Ramadan / L200240209`, `Ahmad Zacky Syafa / L200240187` |
| **Tautan Repositori** | `https://github.com/bsrmdn/riset-mini-kecerdasan-buatan` |
| **Status Milestone 2** | EDA lengkap selesai, 4 varian *baseline* (5 *random seed*) selesai, unit test lulus (`6/6 passed`) |

---

## 1. Eksplorasi Data (EDA)

Dataset **Diabetes Health Indicators Dataset** ([berkas `diabetes_012_health_indicators_BRFSS2015.csv`](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset), lisensi **CC0: Public Domain**) bersumber dari survei anonim CDC BRFSS 2015 dan telah diverifikasi langsung melalui pipeline `src/diabetes_risk/eda.py`.

### 1.1 Ringkasan Skala, Kualitas Data, dan Target

| Properti | Nilai |
| --- | --- |
| Jumlah sampel total | **253.680** baris |
| Jumlah fitur / kolom mentah | **21** fitur (14 biner, 4 ordinal, 3 numerik/cacah) / 22 kolom mentah |
| Nilai hilang (*missing values*) | **0** |
| Profil baris identik (*exact duplicates*) | **23.899** baris (**9,42%**): 23.648 kelas `0` dan 251 kelas `1` |
| Jumlah baris unik | **229.781** baris |
| Kelas asli `Diabetes_012` | `0` (Tidak Diabetes): **213.703 (84,24%)**; `1` (Prediabetes): **4.631 (1,83%)**; `2` (Diabetes): **35.346 (13,93%)** |
| Target biner penuh (`Diabetes_binary = (Diabetes_012 > 0)`) | `0`: **213.703 (84,24%)** vs `1` (Berisiko): **39.977 (15,76%)** |
| Target biner jika dideduplikasi | `0`: 190.055 (82,71%) vs `1`: 39.726 (17,29%) |

Seluruh **253.680** sampel dipertahankan agar distribusi prior populasi $P(Y) = 0{,}1576$ tetap utuh untuk evaluasi kalibrasi probabilitas (profil baris identik mencerminkan responden berbeda yang menjawab kombinasi fitur diskret yang sama). Efek duplikat terhadap prior (+1,53 poin persentase jika dihapus) dicatat sebagai bagian dari keterbatasan data survei.

![Distribusi Kelas Asli dan Target Biner](../outputs/figures/eda_class_distribution.png)

### 1.2 Korelasi Fitur & Prevalensi Risiko Utama

Dari uji korelasi Spearman terhadap `Diabetes_binary` (`outputs/eda/feature_summary.csv`), faktor dengan hubungan monoton terkuat adalah persepsi kesehatan umum (`GenHlth`), hipertensi (`HighBP`), indeks massa tubuh (`BMI`), kesulitan berjalan (`DiffWalk`), dan kolesterol tinggi (`HighChol`). Tabel berikut merangkum 8 fitur teratas berdasarkan `|Spearman ρ|` serta faktor protektif utama:

| Fitur | Tipe | Rata-rata Kelas `0` | Rata-rata Kelas `1` | Spearman $\rho$ |
| --- | --- | --- | --- | --- |
| `GenHlth` (1–5) | Ordinal | 2,37 | 3,25 | **+0,2957** |
| `HighBP` (0/1) | Biner | 0,3711 | 0,7383 | **+0,2703** |
| `BMI` (12–98) | Numerik | 27,74 | 31,80 | **+0,2351** |
| `DiffWalk` (0/1) | Biner | 0,1323 | 0,3604 | **+0,2222** |
| `HighChol` (0/1) | Biner | 0,3792 | 0,6644 | **+0,2103** |
| `Age` (1–13) | Ordinal | 7,79 | 9,34 | **+0,1859** |
| `HeartDiseaseorAttack` (0/1) | Biner | 0,0718 | 0,2137 | **+0,1769** |
| `Income` (1–8) | Ordinal | 6,21 | 5,23 | **−0,1724** |
| `PhysHlth` (0–30 hari) | Cacah | 3,58 | 7,77 | **+0,1609** |
| `Education` (1–6) | Ordinal | 5,11 | 4,75 | **−0,1267** |
| `PhysActivity` (0/1) | Biner | 0,7791 | 0,6361 | **−0,1214** |

Strata klinis menunjukkan peningkatan prevalensi risiko diabetes yang konsisten (`outputs/eda/risk_rate_by_feature.csv`):
- **Hipertensi (`HighBP`):** 7,22% (`0`) melonjak menjadi **27,12%** (`1`).
- **Kolesterol tinggi (`HighChol`):** 9,18% (`0`) menjadi **24,69%** (`1`).
- **Penyakit jantung (`HeartDiseaseorAttack`):** 13,68% (`0`) menjadi **35,75%** (`1`).
- **Kategori BMI WHO:** `<18,5` (**6,30%**), `18,5–24,9` (**6,70%**), `25,0–29,9` (**13,03%**), `30,0–34,9` (**21,69%**), dan `≥35,0` (**32,99%**).
- **Skala `GenHlth`:** `1 Excellent` (**3,21%**), `2 Very good` (**8,53%**), `3 Good` (**20,07%**), `4 Fair` (**34,26%**), hingga `5 Poor` (**40,80%**).

![Prevalensi Risiko Diabetes Berdasarkan Faktor Utama](../outputs/figures/eda_feature_risk_rates.png)

![Korelasi Spearman Fitur dan Matriks Top-10](../outputs/figures/eda_correlation_heatmap.png)

![Distribusi Fitur Numerik dan Ordinal Berdasarkan Status Risiko](../outputs/figures/eda_numeric_distributions.png)

---

## 2. Protokol Eksperimen Anti-Leakage & Desain Baseline

Seluruh eksperimen dijalankan pada Python **3.12.11** (`scikit-learn 1.10.0`, `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, CPU 16 *thread*; metadata lengkap tersimpan di `outputs/baselines/experiment_metadata.json`).

- **Pembagian data:** *Stratified Split* **70% Train (177.576) / 15% Validation (38.052) / 15% Test (38.052)**, diulang pada **5 *random seed*** `(42, 123, 456, 789, 2026)`.
- **Pencegahan kebocoran data:** `ClinicalDiscretizer` (BMI 5 kategori WHO; `MentHlth`/`PhysHlth` 4 bin klinis `0`, `1–7`, `8–14`, `15–30`; pemetaan kategori ke `0..K-1`) dan `StandardScaler` di-*fit* **hanya pada data Train**.
- **Pemilihan ambang batas keputusan ($\tau^*$):** Untuk setiap *seed* dan model, grid search $\tau \in [0{,}05, 0{,}95]$ (langkah `0,005`) untuk memaksimalkan *Macro-F1* dilakukan **hanya pada Validation set**.
- **Evaluasi terkunci:** Test set hanya dipakai satu kali per *seed* untuk mengukur seluruh metrik diskriminasi (*Macro-F1*, *Pos-F1*, *PR-AUC*, *ROC-AUC*, *Recall+*, *Precision+*, *Accuracy*) dan kalibrasi probabilitas (*Brier Score* dan *ECE* 15 bin seragam).

Empat varian *baseline* diuji pada *split* yang identik:
1. **`CategoricalNB`** (`alpha=1.0`, `min_categories` dari Train) — *baseline* utama Rumpun C memakai fitur diskret WHO/klinis yang konsisten dengan Bayesian Network mendatang.
2. **`GaussianNB`** — pembanding Naive Bayes kontinu dengan fitur terstandardisasi.
3. **`LogisticRegression`** (`C=1.0`, `solver='lbfgs'`, `max_iter=1000`, `class_weight=None`) — *baseline* linear utama yang menjaga prior populasi asli untuk kalibrasi.
4. **`LogisticRegression (balanced)`** (`class_weight='balanced'`) — pembanding tambahan untuk mengukur secara empiris dampak pembobotan kelas terhadap *Recall* vs kalibrasi probabilitas (*Brier* & *ECE*).

---

## 3. Hasil Eksperimen Awal Baseline (5 Seed, Mean ± SD)

Seluruh angka berikut diambil langsung dari `outputs/baselines/summary_results.csv`.

### 3.1 Metrik Independen Ambang Batas & Kalibrasi Probabilitas

| Model | PR-AUC | ROC-AUC | Brier Score ↓ | ECE (15 bin) ↓ | Waktu Latih (s) | Waktu Infer. (s) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `CategoricalNB` | 0,4147 ± 0,0028 | 0,8071 ± 0,0014 | 0,1502 ± 0,0010 | 0,1208 ± 0,0015 | 0,0818 ± 0,0054 | 0,0129 ± 0,0004 |
| `GaussianNB` | 0,3668 ± 0,0027 | 0,7803 ± 0,0017 | 0,2001 ± 0,0007 | 0,1845 ± 0,0010 | 0,0352 ± 0,0021 | 0,0042 ± 0,0004 |
| `LogisticRegression` | **0,4322 ± 0,0013** | 0,8186 ± 0,0017 | **0,1084 ± 0,0003** | **0,0143 ± 0,0009** | 0,1140 ± 0,0137 | 0,0030 ± 0,0013 |
| `LogisticRegression (balanced)` | 0,4306 ± 0,0012 | **0,8191 ± 0,0017** | 0,1786 ± 0,0004 | 0,2383 ± 0,0009 | 0,1769 ± 0,0277 | 0,0028 ± 0,0008 |

### 3.2 Metrik Berbasis Ambang Batas (`default_0.50` vs `val_tuned_f1`)

| Model | Mode Ambang | $\tau$ | Macro-F1 | Pos-F1 | Recall+ | Precision+ | Accuracy |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `CategoricalNB` | `default_0.50` | 0,5000 ± 0,0000 | 0,6668 ± 0,0019 | 0,4534 ± 0,0025 | 0,5174 ± 0,0026 | 0,4035 ± 0,0038 | 0,8034 ± 0,0020 |
| `CategoricalNB` | `val_tuned_f1` | 0,4650 ± 0,0440 | 0,6672 ± 0,0020 | 0,4575 ± 0,0067 | 0,5375 ± 0,0242 | 0,3987 ± 0,0042 | 0,7992 ± 0,0040 |
| `GaussianNB` | `default_0.50` | 0,5000 ± 0,0000 | 0,6433 ± 0,0013 | 0,4336 ± 0,0024 | 0,5668 ± 0,0046 | 0,3511 ± 0,0016 | 0,7666 ± 0,0008 |
| `GaussianNB` | `val_tuned_f1` | 0,5850 ± 0,0930 | 0,6447 ± 0,0026 | 0,4312 ± 0,0019 | 0,5464 ± 0,0219 | 0,3566 ± 0,0072 | 0,7729 ± 0,0078 |
| `LogisticRegression` | `default_0.50` | 0,5000 ± 0,0000 | 0,5972 ± 0,0030 | 0,2795 ± 0,0059 | 0,1872 ± 0,0052 | **0,5515 ± 0,0018** | **0,8479 ± 0,0003** |
| `LogisticRegression` | `val_tuned_f1` | 0,2710 ± 0,0042 | **0,6807 ± 0,0014** | 0,4757 ± 0,0020 | 0,5399 ± 0,0059 | 0,4251 ± 0,0036 | 0,8124 ± 0,0019 |
| `LogisticRegression (balanced)` | `default_0.50` | 0,5000 ± 0,0000 | 0,6450 ± 0,0013 | 0,4717 ± 0,0014 | **0,7658 ± 0,0014** | 0,3408 ± 0,0015 | 0,7296 ± 0,0016 |
| `LogisticRegression (balanced)` | `val_tuned_f1` | 0,6640 ± 0,0108 | 0,6805 ± 0,0021 | **0,4777 ± 0,0054** | 0,5538 ± 0,0232 | 0,4205 ± 0,0074 | 0,8092 ± 0,0049 |

![Kurva PR dan ROC Empat Baseline](../outputs/figures/baseline_pr_roc_curves.png)

![Reliability Diagram Empat Baseline](../outputs/figures/baseline_reliability_diagram.png)

![Ringkasan Perbandingan Diskriminasi dan Kalibrasi Baseline](../outputs/figures/baseline_metrics_comparison.png)

---

## 4. Analisis Kritis Awal & Profil *False Negative*

### 4.1 Temuan Kunci Diskriminasi vs Kalibrasi

1. **Dampak ambang batas vs kualitas ranking pada data tidak seimbang:** Pada ambang baku `0,50`, `LogisticRegression` standar terlihat buruk di *Macro-F1* (`0,5972`) dan *Recall+* (`0,1872`), meskipun memiliki *PR-AUC* terbaik (`0,4322`) dan *Accuracy* tertinggi (`0,8479`). Setelah ambang batas dioptimalkan hanya di *validation set* ($\tau^* = 0{,}2710 \pm 0{,}0042$), *Macro-F1* melonjak menjadi **0,6807 ± 0,0014** dan *Recall+* naik ke **0,5399 ± 0,0059** tanpa merusak kalibrasi (*ECE* tetap **0,0143**).
2. **Kerusakan kalibrasi akibat `class_weight='balanced'`:** Dibanding `LogisticRegression` standar, varian *balanced* memberikan kemampuan pemeringkatan yang hampir identik (*PR-AUC* `0,4306` vs `0,4322`, *ROC-AUC* `0,8191` vs `0,8186`, *Macro-F1* ter-tuning `0,6805` vs `0,6807`), tetapi merusak kalibrasi probabilitas secara drastis akibat pergeseran prior (*Brier* naik dari `0,1084` ke `0,1786`; *ECE* melonjak **16,7×** dari `0,0143` ke `0,2383`). Kurva reliabilitasnya berada jauh di bawah garis diagonal sempurna di seluruh rentang probabilitas.
3. **Keunggulan representasi diskret WHO/klinis pada Naive Bayes:** `CategoricalNB` mengungguli `GaussianNB` di seluruh metrik utama (*PR-AUC* `0,4147` vs `0,3668`, *ROC-AUC* `0,8071` vs `0,7803`, *Macro-F1* `0,6672` vs `0,6447`, *Brier* `0,1502` vs `0,2001`, *ECE* `0,1208` vs `0,1845`). Namun, kedua varian Naive Bayes tetap *overconfident* pada probabilitas tinggi (terlihat dari *reliability diagram* yang mendatar di bawah garis diagonal) akibat asumsi independensi kondisional antar fitur yang berkorelasi erat (seperti `GenHlth`–`PhysHlth` $\rho = 0{,}45$ dan `GenHlth`–`DiffWalk` $\rho = 0{,}42$). Temuan ini secara langsung memotivasi pengujian **Bayesian Network** terstruktur (Hill-Climb + BIC).

### 4.2 Profil Awal Kasus *False Negative* (Test Set, Mean 5 Seed)

Dari `outputs/baselines/fn_error_analysis.csv` (pada rata-rata 5.997 kasus positif per *test set*), pada mode `val_tuned_f1`:

| Indikator Profil | `CategoricalNB` FN (2.773,4; 46,25%) | `CategoricalNB` TP (3.223,6) | `LogisticRegression` FN (2.759,0; 46,01%) | `LogisticRegression` TP (3.238,0) |
| --- | :---: | :---: | :---: | :---: |
| Rata-rata `BMI` | 29,90 | 33,44 | 29,11 | 34,09 |
| Proporsi `HighBP = 1` | 57,0% | 88,8% | 52,4% | 92,6% |
| Proporsi `HighChol = 1` | 52,4% | 79,2% | 49,0% | 82,0% |
| Rata-rata `GenHlth` (1–5) | 2,63 | 3,80 | 2,65 | 3,78 |
| Rata-rata `Age` (1–13) | 8,98 | 9,67 | 8,84 | 9,79 |
| Proporsi `DiffWalk = 1` | 7,7% | 60,7% | 16,9% | 52,6% |
| Rata-rata `PhysHlth` (hari) | 2,23 | 12,59 | 4,33 | 10,75 |
| Proporsi `HeartDiseaseorAttack = 1` | 6,8% | 33,7% | 9,4% | 31,4% |

Pasien berisiko yang terlewat (*false negative*) umumnya tampak "lebih sehat" secara survei (BMI di ambang *overweight* 29–30, skor `GenHlth` ~2,6, jarang melaporkan gangguan mobilitas atau sakit fisik berkepanjangan), menegaskan keterbatasan intrinsik data survei *partially observable* tanpa parameter biokimia langsung (glukosa darah puasa/HbA1c).

---

## 5. Verifikasi Reproduktibilitas & Rencana Tahap Berikutnya

- **Verifikasi otomatis:** `uv run --no-sync pytest -v` menghasilkan **6 passed** (menguji *disjointness* & stratifikasi 5 *seed*, batas bin WHO/klinis, *train-only fitting* & kategori *unseen* pada `ClinicalDiscretizer`, sifat matematis `ECE`, tuning ambang batas, serta determinisme *end-to-end*).
- **Langkah selanjutnya (Eksperimen Utama Lintas Rumpun C × E):**
  1. Menambahkan **Bayesian Network (`pgmpy`)** memakai `make_stratified_splits` & `ClinicalDiscretizer` yang sama (*Hill-Climb + BIC* dengan `max_indegree` dibatasi, *Bayesian Estimator / BDeu*) untuk melihat apakah pemodelan ketergantungan antar fitur menurunkan *ECE* dibanding `CategoricalNB` (`0,1208`) dan menghasilkan DAG / *Markov Blanket* yang bermakna secara klinis.
  2. Menambahkan **Multi-Layer Perceptron (`PyTorch`) + *post-hoc Temperature Scaling*** memakai `build_continuous_scaler` yang sama untuk menguji apakah interaksi non-linear mampu melampaui *baseline* `LogisticRegression` (*PR-AUC* `0,4322`, *Macro-F1* `0,6807`, *ECE* `0,0143`).
  3. Melengkapi minimal 10 referensi (saat ini 3 PDF inti di `references/`) dan menyusun draf paper IEEE 4–6 halaman.
