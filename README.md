# Perbandingan Bayesian Network dan Multi-Layer Perceptron (PyTorch) untuk Skrining Status Diabetes pada Data Kesehatan Tidak Seimbang

**Tugas Riset Mini — MK TIF1347 Kecerdasan Buatan (Lintas Rumpun C × E)**  
Program Studi Teknik Informatika, Fakultas Komunikasi dan Informatika (FKI)  
Universitas Muhammadiyah Surakarta (UMS) | 2026

| Nama | NIM | Peran Utama |
| --- | --- | --- |
| Bastiar Ramadan | L200240209 | Konseptualisasi, metodologi, pipeline Python (EDA, baseline, BN, MLP, sensitivitas), uji otomatis, visualisasi |
| Ahmad Zacky Syafa | L200240187 | Kurasi & eksplorasi data, tinjauan pustaka, analisis statistik & *error analysis* FN, penyuntingan akhir |

> **Catatan:** Ketentuan tugas asli dari dosen diarsipkan utuh tanpa perubahan di [docs/Ketentuan_Tugas.md](docs/Ketentuan_Tugas.md).

---

## Ringkasan Penelitian

Penelitian lintas rumpun **penalaran probabilistik (C)** × **deep learning (E)** ini membandingkan *Bayesian Network* (`pgmpy`, *Hill-Climb* + BIC `max_indegree=3`, BDeu `ess=10`) dan *PyTorch Multi-Layer Perceptron* (`21→128→64→1` + *Temperature Scaling* + ablasi `pos_weight`) terhadap empat *baseline* (`CategoricalNB`, `GaussianNB`, `LogisticRegression`, dan `LogisticRegression balanced`) untuk **skrining awal status prediabetes/diabetes potong-lintang** (*cross-sectional*, `Diabetes_binary = (Diabetes_012 > 0)`, 15,76% positif) pada 253.680 sampel CDC BRFSS 2015.

Seluruh pra-pemrosesan di-*fit* hanya pada data latih (*train-only fitting*) lintas lima *random seed* (`42, 123, 456, 789, 2026`) dengan *split* 70%/15%/15%, dilengkapi koreksi multi-uji **Holm-Bonferroni** (keluarga utama 14 hipotesis & 36 uji arsip), interval kepercayaan 95%, uji ekuivalensi **TOST** ($\pm 0{,}005$ ECE), *paired bootstrap* pada 38.052 sampel uji independen (`seed 42`), analisis ambang skrining alternatif, dan **uji sensitivitas 5 seed terhadap tumpang tindih profil 21-fitur (`group_by_profile` & `deduplicated`)**.

---

## Berkas Utama & Tautan Cepat

- **Paper final (PDF, 7 hal. IEEE):** [paper/AI2026_Bastiar_AhmadZacky_DiabetesRisk_BN_MLP.pdf](paper/AI2026_Bastiar_AhmadZacky_DiabetesRisk_BN_MLP.pdf)
- **Sumber LaTeX (self-contained Overleaf):** [paper/main.tex](paper/main.tex) | [paper/references.bib](paper/references.bib)
- **Panduan reproduksi lengkap:** [REPRODUCE.md](REPRODUCE.md)
- **Notebook Google Colab (T4 GPU, `pgmpy==1.1.2` + verifikasi SHA-256):** [notebooks/diabetes_risk_colab.ipynb](notebooks/diabetes_risk_colab.ipynb)
- **Peer review & tanggapan (maks. 1 hal.):** [peer-review/response_to_reviewers.pdf](peer-review/response_to_reviewers.pdf) | [peer-review/response_to_reviewers.md](peer-review/response_to_reviewers.md) | [peer-review/Peer_Review_Riset_Mini_Diabetes_BN_MLP.pdf](peer-review/Peer_Review_Riset_Mini_Diabetes_BN_MLP.pdf)
- **Ketentuan tugas dosen (arsip asli):** [docs/Ketentuan_Tugas.md](docs/Ketentuan_Tugas.md)

---

## Dataset & Integritas

- **Sumber:** [Diabetes Health Indicators Dataset (Alex Teboul, 2021)](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) — turunan survei anonim CDC BRFSS 2015, lisensi **CC0: Public Domain**.
- **Berkas:** `dataset/diabetes_012_health_indicators_BRFSS2015.csv` (253.680 baris × 22 kolom, 0 nilai hilang; diabaikan Git).
- **SHA-256:** `a971809d0786d2d7d7f6070f83dfe8af9d860ea33a79e0e2701c8a49f78f9861`

---

## Ringkasan Hasil Utama (5 Seed, Mean ± SD)

`PR-AUC` dihitung sebagai **Average Precision (AP)** (`scikit-learn`).

| Model | AP (PR-AUC) | ROC-AUC | Macro-F1 ($\tau^*$) | Brier Score $\downarrow$ | ECE (15 bin) $\downarrow$ | Infer. / Perangkat |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `CategoricalNB` | 0,4147 ± 0,0028 | 0,8071 ± 0,0014 | 0,6672 ± 0,0020 | 0,1502 ± 0,0010 | 0,1208 ± 0,0015 | 0,0129 s (CPU) |
| `LogisticRegression` | 0,4322 ± 0,0013 | 0,8186 ± 0,0017 | 0,6807 ± 0,0014 | 0,1084 ± 0,0003 | 0,0143 ± 0,0009 | 0,0030 s (CPU) |
| `BayesianNetwork` (HC+BIC) | 0,4334 ± 0,0127 | 0,8101 ± 0,0091 | 0,6764 ± 0,0065 | 0,1088 ± 0,0016 | 0,0059 ± 0,0011 | **0,0021 s (CPU)** |
| **`MLP + Temp. Scaling`** | **0,4588 ± 0,0037** | **0,8263 ± 0,0019** | **0,6884 ± 0,0021** | **0,1058 ± 0,0004** | **0,0049 ± 0,0011** | 0,0048 s (GPU) |
| `MLP (pos_weight) + TS` | 0,4575 ± 0,0045 | 0,8262 ± 0,0019 | 0,6879 ± 0,0008 | 0,1765 ± 0,0012 | 0,2381 ± 0,0033 | 0,0045 s (GPU) |

- **Uji statistik & ekuivalensi:** 8/14 hipotesis utama tetap signifikan setelah koreksi **Holm-14** (`11/36` untuk seluruh uji arsip). Kalibrasi `MLP + TS` vs `BN` terbukti ekuivalen dalam margin $\pm 0{,}005$ ECE (`TOST p = 0,0054`).
- **Uji sensitivitas profil identik (`0%` tumpang tindih 21-fitur, 5 seed):** Di bawah `group_by_profile`, AP/Macro-F1/ECE tetap stabil (`BN`: `0,4346` / `0,6771` / `0,0050`; `MLP+TS`: `0,4589` / `0,6871` / `0,0057`), dan urutan model tetap identik pada data `deduplicated` (229.781 baris unik).

---

## Reproduksi Cepat

```bash
uv sync --python 3.12
uv run --no-sync pytest -v                          # 14/14 pengujian unit
uv run --no-sync python scripts/run_all_experiments.py
uv run --no-sync python scripts/run_sensitivity.py
```

Lihat [REPRODUCE.md](REPRODUCE.md) untuk rincian lingkungan, struktur folder, dan semua artefak keluaran.
