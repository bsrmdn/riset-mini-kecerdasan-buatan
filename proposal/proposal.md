# Proposal Riset Mini — Milestone 1

**MK TIF1347 Kecerdasan Buatan**

> Catatan: Versi Word siap cetak 1 halaman A4 tersedia di [proposal.docx](proposal.docx) (arsip versi LaTeX tersedia di [proposal.tex](proposal.tex)).

| Identitas | Keterangan |
| --- | --- |
| **Kelompok / Kelas** | `[Nomor Kelompok]` \| `[Kelas / Program Studi / Institusi]` |
| **Anggota Kelompok** | `[Nama Anggota 1 / NIM]`, `[Nama Anggota 2 / NIM]`, `[Nama Anggota 3 / NIM (opsional)]` |

---

## 1. Judul Penelitian

**Perbandingan Bayesian Network dan Multi-Layer Perceptron (PyTorch) untuk Prediksi Risiko Diabetes pada Data Kesehatan Tidak Seimbang: Analisis Akurasi, Kalibrasi Probabilitas, dan Interpretabilitas**

## 2. Rumpun Topik

Lintas Rumpun **C (Penalaran Probabilistik — Bayesian Network)** × **E (Deep Learning — Multi-Layer Perceptron / PyTorch)**. Kombinasi ini membandingkan model graf probabilistik yang eksplisit dengan jaringan saraf non-linear pada data yang sama.

## 3. Rumusan Masalah

Skrining diabetes berbasis survei menghadapi ketidakseimbangan kelas tanpa uji laboratorium [3]; MLP rentan *overconfident* [2], sedangkan Bayesian Network memberi struktur probabilistik yang transparan [1]. Penelitian ini menjawab:

1. Bagaimana performa klasifikasi (*Macro-F1*, *PR-AUC*, *ROC-AUC*, *Recall*) Bayesian Network dan MLP PyTorch dibanding *baseline* Naive Bayes dan Logistic Regression?
2. Bagaimana kalibrasi probabilitas (*Brier Score*, *ECE*) kedua model, serta sejauh mana *Temperature Scaling* memperbaiki kalibrasi MLP?
3. Bagaimana *trade-off* interpretabilitas DAG dan *Markov Blanket* pada Bayesian Network dibanding *black-box* MLP, serta profil pasien yang memicu *false negative*?

## 4. Tautan Dataset Kaggle

***Diabetes Health Indicators Dataset*** (Alex Teboul, 2021) — https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset

Berkas `diabetes_012_health_indicators_BRFSS2015.csv` dari survei anonim CDC BRFSS 2015 (lisensi **CC0: Public Domain**) berisi **253.680 sampel** dan **21 fitur**. Target dirumuskan biner: `Diabetes_binary = (Diabetes_012 > 0)` (**39.977 berisiko / 15,76%** vs **213.703 negatif / 84,24%**). Seluruh 253.680 sampel dipertahankan untuk menjaga prior $P(Y)$ bagi evaluasi kalibrasi (mencatat 23.899 profil identik); diskretisasi dan standardisasi hanya di-*fit* pada data latih.

## 5. Metode Utama dan Baseline

| Peran | Metode & Pustaka | Ringkasan Pendekatan |
| --- | --- | --- |
| **Baseline 1** | Naive Bayes (`scikit-learn`) | Model probabilistik dengan asumsi independensi fitur. |
| **Baseline 2** | Logistic Regression (`scikit-learn`) | Model linear terkalibrasi sebagai pembanding MLP. |
| **Metode Utama 1 (C)** | Bayesian Network (`pgmpy`) | Hill-Climb + BIC (`max_indegree` dibatasi), BDeu, analisis DAG & *Markov Blanket*. |
| **Metode Utama 2 (E)** | MLP (`PyTorch`) | Tabular (*Linear + Norm + ReLU + Dropout*, `BCEWithLogitsLoss`) + *Temperature Scaling* [2]. |

Validasi menggunakan *Stratified Split* **70% Train / 15% Validation / 15% Test** pada **5 *random seed*** (rata-rata ± simpangan baku), dengan *test set* dikunci penuh.

## 6. Referensi Awal

1. N. Friedman, D. Geiger, and M. Goldszmidt, "Bayesian Network Classifiers," *Machine Learning*, vol. 29, no. 2–3, pp. 131–163, 1997, doi: 10.1023/A:1007465528199.
2. C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On Calibration of Modern Neural Networks," in *Proc. 34th Int. Conf. Machine Learning (ICML)*, Sydney, Australia, PMLR, vol. 70, pp. 1321–1330, 2017.
3. V. Raghupathi and W. Raghupathi, "Preventive Healthcare: A Neural Network Analysis of Behavioral Habits and Chronic Diseases," *Healthcare*, vol. 5, no. 1, art. 8, Feb. 2017, doi: 10.3390/healthcare5010008.
