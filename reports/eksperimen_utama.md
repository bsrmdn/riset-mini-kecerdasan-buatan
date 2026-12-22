# Laporan Hasil Eksperimen Utama — Lintas Rumpun C × E

**MK TIF1347 Kecerdasan Buatan**

| Identitas | Keterangan |
| --- | --- |
| **Judul Penelitian** | *Perbandingan Bayesian Network dan Multi-Layer Perceptron (PyTorch) untuk Prediksi Risiko Diabetes pada Data Kesehatan Tidak Seimbang: Analisis Akurasi, Kalibrasi Probabilitas, dan Interpretabilitas* |
| **Kelompok / Kelas** | `[Nomor Kelompok]` \| `[Kelas / Program Studi / Institusi]` |
| **Anggota Kelompok** | `[Nama Anggota 1 / NIM]`, `[Nama Anggota 2 / NIM]`, `[Nama Anggota 3 / NIM (opsional)]` |
| **Lingkungan Komputasi** | Python `3.12.11`, `pgmpy 1.1.2`, `networkx 3.7`, `torch 2.16.0+cu132` (**NVIDIA GeForce RTX 3050 6GB**), `scikit-learn 1.10.0`, CPU 16 *thread* |
| **Tautan Reproduksi** | [REPRODUCE.md](../REPRODUCE.md) • Laporan sebelumnya: [milestone2_eksperimen_awal.md](milestone2_eksperimen_awal.md) |
| **Status Pengujian** | **11/11 unit test lulus** (`pytest`), seluruh 9 konfigurasi model selesai pada 5 *random seed* |

---

## 1. Ringkasan Protokol Eksperimen (Identik dengan Milestone 2)

Seluruh model (*baseline*, **Bayesian Network**, dan **PyTorch MLP**) diuji secara adil pada *split* terstratifikasi yang identik (**70% Train = 177.576 / 15% Validation = 38.052 / 15% Test = 38.052**, prior kelas positif **15,76%**, 5.997 kasus positif per *test set*) diulang pada **5 *random seed*** `(42, 123, 456, 789, 2026)`:

- **Pra-pemrosesan bebas bocor (*fit* hanya di Train):** `ClinicalDiscretizer` (BMI 5 kategori WHO; `MentHlth`/`PhysHlth` 4 kategori klinis) untuk `CategoricalNB` dan `BayesianNetwork`; `StandardScaler` untuk `GaussianNB`, `LogisticRegression`, dan seluruh varian `MLP`.
- **Bayesian Network (`pgmpy 1.1.2`):** *Structure learning* `HillClimbSearch` + skor `BIC` (`max_indegree=3`) pada penuh 177.576 baris *Train*; *parameter learning* `DiscreteBayesianEstimator` (`prior_type="BDeu"`, `equivalent_sample_size=10.0`); inferensi posterior eksak berbasis faktorisasi *Markov Blanket* terfaktorisasi log-space (terverifikasi cocok dengan `VariableElimination` hingga `atol=1e-10`).
- **PyTorch MLP (`21 → 128 → 64 → 1`):** `BatchNorm1d + ReLU + Dropout(0.2)`, `AdamW(lr=1e-3, weight_decay=1e-4)`, *batch size* `512`, maks. `40` *epoch*, *early stopping* (`patience=6`, `min_delta=1e-5`) pada *validation loss*. Diuji dalam dua skema loss: tanpa bobot (`BCEWithLogitsLoss`) dan *ablation* `pos_weight = n_neg / n_pos = 5,3456` (dihitung dari `y_train` saja). Masing-masing dievaluasi sebelum dan sesudah kalibrasi *post-hoc* **Temperature Scaling** (optimasi 1D skalar tunggal $T > 0$ pada *validation logits* untuk meminimalkan *unweighted binary NLL*).
- **Ambang batas & evaluasi terkunci:** Ambang optimal $\tau^*$ dicari pada *Validation set* untuk memaksimalkan *Macro-F1*. *Test set* hanya dibuka saat evaluasi akhir (*Brier Score* dan *ECE* 15 bin seragam).

---

## 2. Perbandingan Terpadu 9 Konfigurasi Model (5 Seed, Mean ± SD)

Seluruh angka berikut diambil langsung dari `outputs/comparison/all_models_summary.csv`.

### 2.1 Metrik Independen Ambang Batas, Kalibrasi Probabilitas, dan Efisiensi

| Model | PR-AUC ↑ | ROC-AUC ↑ | Brier Score ↓ | ECE (15 bin) ↓ | Waktu Latih (s) | Waktu Infer. (s) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `CategoricalNB` | 0,4147 ± 0,0028 | 0,8071 ± 0,0014 | 0,1502 ± 0,0010 | 0,1208 ± 0,0015 | 0,0818 ± 0,0054 | 0,0129 ± 0,0004 |
| `GaussianNB` | 0,3668 ± 0,0027 | 0,7803 ± 0,0017 | 0,2001 ± 0,0007 | 0,1845 ± 0,0010 | 0,0352 ± 0,0021 | 0,0042 ± 0,0004 |
| `LogisticRegression` | 0,4322 ± 0,0013 | 0,8186 ± 0,0017 | 0,1084 ± 0,0003 | 0,0143 ± 0,0009 | 0,1140 ± 0,0137 | 0,0030 ± 0,0013 |
| `LogisticRegression (balanced)` | 0,4306 ± 0,0012 | 0,8191 ± 0,0017 | 0,1786 ± 0,0004 | 0,2383 ± 0,0009 | 0,1769 ± 0,0277 | 0,0028 ± 0,0008 |
| **`BayesianNetwork` (HC+BIC, BDeu)** | 0,4334 ± 0,0127 | 0,8101 ± 0,0091 | 0,1088 ± 0,0016 | 0,0059 ± 0,0011 | 5,3422 ± 0,2162 | **0,0021 ± 0,0002** |
| `MLP (PyTorch)` | **0,4588 ± 0,0037** | **0,8263 ± 0,0019** | **0,1058 ± 0,0004** | 0,0053 ± 0,0013 | 17,9119 ± 4,0495 | 0,0048 ± 0,0011 |
| **`MLP + Temp. Scaling`** | **0,4588 ± 0,0037** | **0,8263 ± 0,0019** | **0,1058 ± 0,0004** | **0,0049 ± 0,0011** | 17,9119 ± 4,0495 | 0,0048 ± 0,0011 |
| `MLP (pos_weight)` | 0,4575 ± 0,0045 | 0,8262 ± 0,0019 | 0,1780 ± 0,0012 | 0,2331 ± 0,0030 | 14,0517 ± 3,0911 | 0,0045 ± 0,0007 |
| `MLP (pos_weight) + Temp. Scaling` | 0,4575 ± 0,0045 | 0,8262 ± 0,0019 | 0,1765 ± 0,0012 | 0,2381 ± 0,0033 | 14,0517 ± 3,0911 | 0,0045 ± 0,0007 |

### 2.2 Metrik Berbasis Ambang Batas (`val_tuned_f1` dari Validation Set)

| Model | $\tau^*$ (Val) | Macro-F1 ($\tau^*$) | Pos-F1 ($\tau^*$) | Recall+ ($\tau^*$) | Precision+ ($\tau^*$) | Accuracy ($\tau^*$) | Macro-F1 ($\tau=0,50$) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CategoricalNB` | 0,4650 ± 0,0440 | 0,6672 ± 0,0020 | 0,4575 ± 0,0067 | 0,5375 ± 0,0242 | 0,3987 ± 0,0042 | 0,7992 ± 0,0040 | **0,6668 ± 0,0019** |
| `GaussianNB` | 0,5850 ± 0,0930 | 0,6447 ± 0,0026 | 0,4312 ± 0,0019 | 0,5464 ± 0,0219 | 0,3566 ± 0,0072 | 0,7729 ± 0,0078 | 0,6433 ± 0,0013 |
| `LogisticRegression` | 0,2710 ± 0,0042 | 0,6807 ± 0,0014 | 0,4757 ± 0,0020 | 0,5399 ± 0,0059 | 0,4251 ± 0,0036 | 0,8124 ± 0,0019 | 0,5972 ± 0,0030 |
| `LogisticRegression (balanced)` | 0,6640 ± 0,0108 | 0,6805 ± 0,0021 | 0,4777 ± 0,0054 | **0,5538 ± 0,0232** | 0,4205 ± 0,0074 | 0,8092 ± 0,0049 | 0,6450 ± 0,0013 |
| `BayesianNetwork` | 0,2820 ± 0,0076 | 0,6764 ± 0,0065 | 0,4710 ± 0,0101 | 0,5404 ± 0,0173 | 0,4176 ± 0,0119 | 0,8085 ± 0,0056 | 0,5966 ± 0,0098 |
| `MLP (PyTorch)` | 0,3060 ± 0,0065 | **0,6886 ± 0,0019** | **0,4869 ± 0,0027** | 0,5378 ± 0,0168 | **0,4451 ± 0,0062** | **0,8210 ± 0,0028** | 0,6067 ± 0,0078 |
| `MLP + Temp. Scaling` | 0,3030 ± 0,0076 | 0,6884 ± 0,0021 | 0,4868 ± 0,0030 | 0,5402 ± 0,0185 | 0,4434 ± 0,0067 | 0,8202 ± 0,0031 | 0,6067 ± 0,0078 |
| `MLP (pos_weight)` | 0,6880 ± 0,0115 | 0,6877 ± 0,0011 | 0,4867 ± 0,0032 | 0,5507 ± 0,0236 | 0,4365 ± 0,0092 | 0,8168 ± 0,0054 | 0,6381 ± 0,0020 |
| `MLP (pos_weight) + Temp. Scaling` | 0,6690 ± 0,0119 | 0,6879 ± 0,0008 | 0,4868 ± 0,0035 | 0,5465 ± 0,0232 | 0,4393 ± 0,0095 | 0,8182 ± 0,0053 | 0,6381 ± 0,0020 |

![Kurva PR dan ROC Lintas Paradigma](../outputs/figures/main_pr_roc_curves.png)

![Reliability Diagram Lintas Paradigma](../outputs/figures/main_reliability_calibration.png)

![Perbandingan Terpadu Diskriminasi dan Kalibrasi](../outputs/figures/main_metrics_tradeoff.png)

---

## 3. Uji Statistik Berpasangan (Paired *t*-test, 5 Seed)

Hasil lengkap termasuk statistik Wilcoxon tersimpan di `outputs/comparison/statistical_tests.csv`. Karena $n = 5$ *seed*, nilai $p$ disajikan berdampingan dengan besaran efek praktis ($\Delta = A - B$ dan *Cohen's* $d_z$).

| Pasangan (A vs B) | Metrik | $\Delta (A - B)$ | *Cohen's* $d_z$ | $p$ (*t*-test) | Signifikan ($\alpha=0,05$) |
| --- | --- | :---: | :---: | :---: | :---: |
| `BayesianNetwork` vs `CategoricalNB` | `macro_f1` ($\tau^*$) | +0,0092 | +1,35 | 0,0388 | Ya |
| `BayesianNetwork` vs `CategoricalNB` | `pr_auc` | +0,0187 | +1,64 | 0,0216 | Ya |
| `BayesianNetwork` vs `CategoricalNB` | `roc_auc` | +0,0031 | +0,37 | 0,4512 | Tidak |
| `BayesianNetwork` vs `CategoricalNB` | `brier_score` ↓ | **−0,0415** | −23,18 | 8,29×10⁻⁷ | Ya |
| `BayesianNetwork` vs `CategoricalNB` | `ece` ↓ | **−0,1149** | −51,74 | 3,35×10⁻⁸ | Ya |
| `MLP + Temp. Scaling` vs `LogisticRegression` | `macro_f1` ($\tau^*$) | +0,0077 | +3,42 | 0,0016 | Ya |
| `MLP + Temp. Scaling` vs `LogisticRegression` | `pr_auc` | **+0,0266** | +7,73 | 6,58×10⁻⁵ | Ya |
| `MLP + Temp. Scaling` vs `LogisticRegression` | `roc_auc` | +0,0076 | +6,62 | 1,21×10⁻⁴ | Ya |
| `MLP + Temp. Scaling` vs `LogisticRegression` | `brier_score` ↓ | −0,0026 | −7,31 | 8,21×10⁻⁵ | Ya |
| `MLP + Temp. Scaling` vs `LogisticRegression` | `ece` ↓ | −0,0094 | −11,05 | 1,59×10⁻⁵ | Ya |
| `MLP + Temp. Scaling` vs `BayesianNetwork` | `macro_f1` ($\tau^*$) | +0,0120 | +2,13 | 0,0088 | Ya |
| `MLP + Temp. Scaling` vs `BayesianNetwork` | `pr_auc` | +0,0254 | +2,53 | 0,0048 | Ya |
| `MLP + Temp. Scaling` vs `BayesianNetwork` | `roc_auc` | +0,0161 | +2,10 | 0,0093 | Ya |
| `MLP + Temp. Scaling` vs `BayesianNetwork` | `brier_score` ↓ | −0,0030 | −2,33 | 0,0065 | Ya |
| `MLP + Temp. Scaling` vs `BayesianNetwork` | `ece` ↓ | −0,0011 | −0,54 | **0,2956** | **Tidak** |
| `MLP + Temp. Scaling` vs `MLP (PyTorch)` | `brier_score` ↓ | −0,000008 | −1,41 | 0,0343 | Ya |
| `MLP + Temp. Scaling` vs `MLP (PyTorch)` | `ece` ↓ | −0,0004 | −0,62 | 0,2355 | Tidak |
| `MLP (pw) + TS` vs `MLP (pw)` | `brier_score` ↓ | −0,0015 | −6,80 | 1,09×10⁻⁴ | Ya |
| `MLP (pw) + TS` vs `MLP (pw)` | `ece` ↓ | **+0,0050** | +14,52 | 5,37×10⁻⁶ | Ya (memburuk) |
| `MLP (pw) + TS` vs `MLP + Temp. Scaling` | `brier_score` ↓ | +0,0707 | +58,17 | 2,10×10⁻⁸ | Ya (memburuk) |
| `MLP (pw) + TS` vs `MLP + Temp. Scaling` | `ece` ↓ | **+0,2332** | +54,68 | 2,68×10⁻⁸ | Ya (memburuk) |

---

## 4. Analisis Interpretabilitas Struktural Bayesian Network

Dari `outputs/bayesian_network/bn_structure_per_seed.json`, `dag_edges_stability.csv`, dan `markov_blanket_stability.csv`:

- **Kompleksitas & stabilitas graf:** Rata-rata DAG memiliki **55–58 *edge*** (total 88 *edge* unik; **36 *edge* konsisten 5/5 *seed*** dan **52 *edge* muncul ≥ 3/5 *seed***) dengan **2.089–2.414 parameter** independen. Waktu *structure learning* sangat cepat (**4,86–5,37 detik/seed**), dan inferensi eksak *Markov Blanket* menjadi **yang tercepat dari seluruh 9 model** (**0,0021 ± 0,0002 detik** untuk 38.052 sampel uji).
- **Reduksi fitur otomatis via *Markov Blanket*:** Dari 21 fitur, **8 fitur identik selalu masuk ke *Markov Blanket* `Diabetes_binary` pada 5/5 *seed*** (1 fitur lain, `PhysHlth`, muncul hanya pada seed 789):
  - **Parent dominan:** `GenHlth` (5/5 Parent), `HighBP` (3/5 Parent, 2/5 Child), `Age` (3/5 Parent, 2/5 Spouse).
  - **Child dominan:** `BMI` (5/5 Child), `HighChol` (5/5 Child), `HvyAlcoholConsump` (5/5 Child).
  - **Spouse dominan (*collider*):** `Smoker` (5/5 Spouse), `Income` (4/5 Spouse, 1/5 Parent).
- **Catatan kehati-hatian kausal:** Arah *edge* seperti `Diabetes_binary → BMI` atau `Diabetes_binary → HighChol` **tidak boleh ditafsirkan sebagai hubungan sebab-akibat medis**, karena *Hill-Climb + BIC* hanya mempelajari struktur ekuivalensi statistik (*Markov equivalence*) dari data survei potong-lintang. Hal ini menjelaskan mengapa `HighBP` bertukar peran antara *Parent* (3/5) dan *Child* (2/5) antar *seed*, sekaligus memicu simpangan baku PR-AUC BN yang lebih lebar (`± 0,0127`) dibanding `LogisticRegression` (`± 0,0013`).
- **Nilai ilmiah utama:** Hanya dengan mengondisikan **8 fitur *Markov Blanket*** tersebut, `BayesianNetwork` menurunkan **ECE sebesar 20,4×** dibanding `CategoricalNB` (`0,1208 → 0,0059`, $p = 3,35 \times 10^{-8}$) dan mencapai tingkat kalibrasi yang **secara statistik setara dengan `MLP + Temp. Scaling`** (`0,0059` vs `0,0049`, $p = 0,2956$).

![DAG Konsensus dan Stabilitas Markov Blanket Bayesian Network](../outputs/figures/bn_dag_markov_blanket.png)

---

## 5. Analisis Kalibrasi *Temperature Scaling* & *Ablation* `pos_weight` pada MLP

Dari `outputs/mlp/temperature_summary.csv`:

| Varian Pelatihan | $T$ Optimal (Mean ± SD) | Val NLL Sebelum → Sesudah TS | Best Epoch (Mean ± SD) | ECE Test Sebelum → Sesudah TS |
| --- | :---: | :---: | :---: | :---: |
| `MLP (PyTorch)` (tanpa bobot) | **0,9911 ± 0,0050** | 0,3389 → 0,3389 | 14,4 ± 4,4 | 0,0053 → **0,0049** |
| `MLP (pos_weight = 5,3456)` | **1,1394 ± 0,0170** | 0,5206 → 0,5186 | 9,8 ± 3,3 | 0,2331 → **0,2381** |

Dua temuan penting yang bernilai ilmiah tinggi:
1. **MLP tabular dangkal sudah terkalibrasi sangat baik:** Berbeda dari jaringan konvolusional dalam (*ResNet/DenseNet*) yang sangat *overconfident* pada Guo et al. (2017), `MLP (PyTorch)` berarsitektur dangkal dengan *early stopping*, *Dropout(0.2)*, dan *weight decay* menghasilkan suhu optimal $T \approx 0,991$ dan ECE sangat rendah (`0,0053`). *Temperature Scaling* hanya menggeser ECE tipis menjadi `0,0049` (tidak signifikan, $p = 0,2355$).
2. **Keterbatasan 1-skalar *Temperature Scaling* terhadap *prior shift* `pos_weight`:** Pembobotan `pos_weight = 5,3456` mendorong *logit* ke atas sebesar $\approx +\ln(5,3456) \approx +1,68$. Meskipun *ranking* tidak berubah (`PR-AUC 0,4575` vs `0,4588`), `ECE` meledak menjadi `0,2331` (**44× lebih buruk** daripada MLP tanpa bobot). Penyetelan satu skalar $z/T$ ($T \approx 1,14$) **tidak dapat menghilangkan pergeseran aditif (intersep)** akibat perubahan prior — sehingga hanya sedikit menurunkan Brier (`0,1780 → 0,1765`) sementara **ECE justru naik sedikit** (`0,2331 → 0,2381`, $p = 5,37 \times 10^{-6}$). Untuk kasus `pos_weight`, koreksi *prior-shift* (menambahkan bias $-\ln(\text{pos\_weight})$ atau *Platt scaling* 2-parameter) wajib dilakukan.

---

## 6. Analisis Kesalahan *False Negative* Lintas Model (Mean 5 Seed, $\tau^*$ Val)

Dari `outputs/comparison/fn_comparison_summary.csv` (pada rata-rata 5.997 kasus positif per *test set*):

| Model | FN (Jumlah / %) | TP | BMI (FN / TP) | HighBP (FN / TP) | GenHlth (FN / TP) | PhysHlth (FN / TP) | Age (FN / TP) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CategoricalNB` | 2.773,4 (46,25%) | 3.223,6 | 29,90 / 33,44 | 57,0% / 88,8% | 2,63 / 3,80 | 2,23 / 12,59 | 8,98 / 9,67 |
| `BayesianNetwork` | 2.756,4 (45,96%) | 3.240,6 | 29,04 / 34,15 | 53,1% / 91,9% | 2,65 / 3,78 | 4,05 / 10,98 | 9,31 / 9,38 |
| `LogisticRegression` | 2.759,0 (46,01%) | 3.238,0 | 29,11 / 34,09 | 52,4% / 92,6% | 2,65 / 3,78 | 4,33 / 10,75 | 8,84 / 9,79 |
| `MLP + Temp. Scaling` | 2.757,6 (45,98%) | 3.239,4 | 28,78 / 34,37 | 54,4% / 90,8% | 2,71 / 3,73 | 4,53 / 10,58 | 9,05 / 9,60 |

Seluruh empat model lintas paradigma **gagal pada profil pasien yang hampir identik**: pasien berisiko yang secara survei tampak "lebih sehat" (rata-rata `BMI` ~28,8–29,9, `GenHlth` ~2,6–2,7, `PhysHlth` hanya 2,2–4,5 hari sakit fisik/bulan, dan hampir separuhnya tanpa hipertensi). Hal ini menegaskan batas informasi intrinsik lingkungan *partially observable* tanpa indikator biokimia langsung (glukosa darah puasa/HbA1c), bukan semata kelemahan kapasitas model.

![Profil Pasien False Negative vs True Positive Lintas Model](../outputs/figures/main_fn_error_profiles.png)

---

## 7. Kesimpulan Awal & Langkah Menuju Paper Final

1. **Jawaban RQ1 (Diskriminasi):** `MLP (PyTorch)` / `MLP + Temp. Scaling` meraih performa diskriminasi tertinggi secara signifikan (**PR-AUC `0,4588 ± 0,0037`**, **ROC-AUC `0,8263 ± 0,0019`**, **Macro-F1 `0,6884–0,6886`**) mengungguli `LogisticRegression`, `BayesianNetwork`, dan `CategoricalNB` ($p < 0,01$). `BayesianNetwork` secara signifikan mengungguli `CategoricalNB` pada *PR-AUC* (`+0,0187`, $p = 0,0216$) dan *Macro-F1* (`+0,0092`, $p = 0,0388$).
2. **Jawaban RQ2 (Kalibrasi & *Temperature Scaling*):** `MLP + Temp. Scaling` mencatat kalibrasi terbaik (**ECE `0,0049 ± 0,0011`**, **Brier `0,1058 ± 0,0004`**), namun `BayesianNetwork` mencapai ECE yang **secara statistik setara** (`0,0059 ± 0,0011`, $p = 0,2956$) dan **20,4× lebih baik** dari `CategoricalNB`. *Temperature Scaling* 1-skalar terbukti **gagal mengoreksi *prior shift*** akibat `pos_weight` (ECE tetap `0,2381`).
3. **Jawaban RQ3 (Interpretabilitas & *False Negative*):** `BayesianNetwork` mereduksi dependensi inferensi menjadi **8 fitur *Markov Blanket*** stabil (5/5 *seed*) dengan waktu inferensi tercepat (`0,0021 s`), namun rentan variasi orientasi *edge* antar *seed* (*PR-AUC* SD `0,0127`) dan tidak bersifat kausal. Seluruh model tetap melewatkan ~46% pasien positif berprofil gejala ringan (*partially observable*).
4. **Langkah penulisan paper final:** Melengkapi ≥ 7 referensi tambahan (total ≥ 10 referensi, ≥ 6 jurnal/prosiding), menyusun naskah IEEE 4–6 halaman beserta *CRediT statement* dan *Acknowledgment* AI generatif, serta menggunakan draf abstrak terisi angka di [paper/abstract.md](../paper/abstract.md).
