# Catatan Bacaan & Verifikasi Referensi (14 Entri)

Daftar berikut merangkum seluruh **14 referensi** yang digunakan pada naskah IEEE [main.tex](../paper/main.tex) dan basis data BibTeX [references.bib](../paper/references.bib). Seluruh referensi terdiri atas **12 artikel jurnal/prosiding**, **1 buku teks kuliah**, dan **1 dataset Kaggle** — memenuhi ketentuan `README.md` (≥ 10 referensi, ≥ 6 jurnal/prosiding).

> **Catatan Integritas Akademik:** Sebanyak **9 artikel jurnal/prosiding** tersedia sebagai berkas PDF utuh yang telah diverifikasi dengan `pdfinfo` di folder ini (plus 1 lampiran suplemen `guo17a-supp.pdf`). Lima referensi klasik/berbayar/dataset dicatat dengan DOI/ISBN/URL resmi untuk verifikasi langsung oleh penulis sebelum pengumpulan akhir.

| Kunci BibTeX | Sitasi Ringkas | Tipe | Berkas Lokal / Akses | Peran dalam Paper |
| --- | --- | --- | --- | --- |
| `friedman1997` | Friedman, Geiger, & Goldszmidt (1997), *Machine Learning* 29(2–3):131–163 | Jurnal | `Bayesian_Network_Classifiers.pdf` (33 hal.) | Teori BN Classifier, kelemahan asumsi independensi Naive Bayes, & justifikasi struktur DAG (Bab I, II, III, V). |
| `guo2017` | Guo, Pleiss, Sun, & Weinberger (2017), *ICML*, PMLR 70:1321–1330 | Prosiding | `guo17a.pdf` (10 hal.) + `guo17a-supp.pdf` (4 hal.) | *Overconfidence* jaringan saraf, ECE, *Reliability Diagram*, & *Temperature Scaling* (Bab I, II, III, IV, V). |
| `raghupathi2017` | Raghupathi & Raghupathi (2017), *Healthcare* 5(1):8 | Jurnal | `healthcare-05-00008.pdf` (13 hal.) | Analisis jaringan saraf faktor risiko perilaku & penyakit kronis pada CDC BRFSS (Bab I, II). |
| `heckerman1995` | Heckerman, Geiger, & Chickering (1995), *Machine Learning* 20(3):197–243 | Jurnal | `heckerman1995_bn_learning.pdf` (48 hal.) | Fondasi *score-based structure learning* BN dan prior BDeu dengan *equivalent sample size* (Bab II, III). |
| `elkan2001` | Elkan (2001), *IJCAI-01*, hal. 973–977 | Prosiding | `elkan2001_cost_sensitive.pdf` (6 hal.) | Analisis matematis pergeseran probabilitas/prior akibat pembobotan kelas *cost-sensitive* (Bab II, III, V). |
| `niculescu2005` | Niculescu-Mizil & Caruana (2005), *ICML*, hal. 625–632 | Prosiding | `niculescu2005_calibration.pdf` (8 hal.) | Perbandingan empiris kalibrasi Naive Bayes, Logistic Regression, & Neural Network + *Platt scaling* (Bab II, V, VI). |
| `saito2015` | Saito & Rehmsmeier (2015), *PLOS ONE* 10(3):e0118432 | Jurnal | `saito2015_pr_roc.pdf` (21 hal.) | Alasan ilmiah mengapa kurva *Precision–Recall* & PR-AUC lebih informatif dibanding ROC pada data tidak seimbang (Bab II, IV). |
| `ankan2024` | Ankan & Textor (2024), *JMLR* 25(265):1–8 | Jurnal | `ankan2024_pgmpy.pdf` (8 hal.) | Pustaka resmi `pgmpy` untuk *structure learning* & estimasi parameter BN (Bab III, IV). |
| `paszke2019` | Paszke dkk. (2019), *NeurIPS* 32:8024–8035 | Prosiding | `paszke2019_pytorch.pdf` (12 hal.) | Kerangka *deep learning* PyTorch yang dipakai untuk MLP & pelatihan CUDA (Bab III, IV). |
| `xie2019` | Xie, Nikolayeva, Luo, & Li (2019), *Preventing Chronic Disease* 16:E130 | Jurnal | DOI: `10.5888/pcd16.190109` *(PMC memblokir `curl` non-browser)* | Studi *benchmark* ML prediksi diabetes tipe-2 pada BRFSS 2014 (138.146 responden; NN AUC 0,7949) (Bab II, V). |
| `schwarz1978` | Schwarz (1978), *Annals of Statistics* 6(2):461–464 | Jurnal | DOI: `10.1214/aos/1176344136` *(berbayar/redirect)* | Landasan formal skor *Bayesian Information Criterion* (BIC) dengan penalti kompleksitas $\frac{1}{2}d\ln N$ (Bab III). |
| `brier1950` | Brier (1950), *Monthly Weather Review* 78(1):1–3 | Jurnal | DOI: `10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2` | Definisi asli *Brier Score* sebagai *proper scoring rule* evaluasi probabilitas (Bab IV). |
| `russell2020` | Russell & Norvig (2020), *Artificial Intelligence: A Modern Approach*, ed. ke-4, Pearson | Buku | ISBN: `978-0134610993` | Kerangka agen cerdas **PEAS**, taksonomi sifat lingkungan, dan sifat *Markov Blanket* pada BN (Bab I, III). |
| `teboul2021` | Teboul (2021), *Diabetes Health Indicators Dataset*, Kaggle | Dataset | https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset | Dataset utama CDC BRFSS 2015 (253.680 sampel, 21 fitur, lisensi CC0: Public Domain) (Bab III). |

## Ringkasan Sintesis untuk Bab II (*Related Work*)

1. **Prediksi Risiko Diabetes Berbasis Survei BRFSS (`raghupathi2017`, `xie2019`, `teboul2021`):** Menunjukkan potensi skrining non-invasif skala besar, tetapi mayoritas studi memprioritaskan diskriminasi (akurasi/ROC-AUC) tanpa mengevaluasi kalibrasi probabilitas maupun *trade-off* interpretabilitas graf.
2. **Bayesian Network untuk Klasifikasi & Pembelajaran Struktur (`friedman1997`, `heckerman1995`, `schwarz1978`, `ankan2024`):** Memodelkan ketergantungan bersyarat secara eksplisit melalui DAG & *Markov Blanket* untuk mengatasi bias independensi Naive Bayes; skor BIC dan prior BDeu memberi keseimbangan antara kecocokan data dan kompleksitas graf.
3. **Kalibrasi Probabilitas, Evaluasi Kelas Tidak Seimbang, & *Prior Shift* (`brier1950`, `elkan2001`, `niculescu2005`, `saito2015`, `guo2017`):** Menekankan PR-AUC dibanding ROC-AUC saat kelas minoritas rendah, menjelaskan mengapa pembobotan kelas menggeser probabilitas posterior, dan menunjukkan bahwa *Temperature Scaling* 1-skalar dirancang untuk *overconfidence* kapasitas model — bukan pergeseran intersep prior.
