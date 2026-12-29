# Tugas Riset Mini — MK TIF1347 Kecerdasan Buatan

Tanggal direlease: Rabu, 25 November 2026
Deadline final: Ahad, 20 Desember 2026, pukul 23:59 WIB

## Deskripsi Tugas

Mahasiswa melakukan riset mini yang menerapkan minimal satu metode dari materi kuliah pada dataset Kaggle, lalu melaporkannya sebagai paper ilmiah berformat IEEE Conference. Tugas ini meniru siklus riset nyata: merumuskan masalah, meninjau literatur, bereksperimen secara terukur, dan menulis temuan secara jujur.

**Capaian pembelajaran.** Setelah menyelesaikan tugas ini, mahasiswa mampu:

1. Merumuskan masalah AI yang spesifik, terukur, dan relevan dengan materi kuliah.
2. Memilih dan menjustifikasi metode AI (search, logika, probabilistik, atau deep learning) yang sesuai dengan karakteristik masalah.
3. Merancang eksperimen yang adil: baseline, pembagian data, metrik evaluasi, dan pengulangan.
4. Menganalisis hasil secara kritis, termasuk keterbatasan dan kasus gagal.
5. Menulis paper ilmiah sesuai konvensi IEEE, termasuk sitasi dan reproduktibilitas.

## Ketentuan Umum

| Aspek | Ketentuan |
| --- | --- |
| Bentuk kerja | Kelompok 2–3 mahasiswa; kontribusi tiap anggota dicantumkan di akhir paper (CRediT statement singkat) |
| Dataset | Wajib dari Kaggle (kaggle.com/datasets atau data kompetisi Kaggle); tautan dan lisensi dicantumkan di paper |
| Metode | Minimal satu metode dari materi kuliah sebagai metode utama, dibandingkan dengan minimal satu baseline |
| Format paper | Template IEEE Conference (dua kolom, A4/Letter), LaTeX via Overleaf atau MS Word |
| Panjang | 4–6 halaman termasuk gambar dan tabel; referensi boleh di halaman tambahan |
| Bahasa | Bahasa Indonesia atau Bahasa Inggris (abstrak wajib dalam Bahasa Inggris) |
| Referensi | Minimal 10 referensi; minimal 6 di antaranya artikel jurnal/prosiding (bukan blog atau notebook Kaggle) |
| Kode | Repositori **GitHub** publik atau **notebook Kaggle** publik atau **Google Colab** publik yang bisa dijalankan ulang dari awal sampai akhir |
| Similarity | Maksimal 20% (Turnitin atau alat setara), di luar daftar pustaka |
| Penggunaan AI generatif | Boleh untuk membantu coding dan penyuntingan bahasa; wajib diungkapkan di bagian Acknowledgment. Tidak boleh untuk mengarang hasil, referensi, atau analisis |

Template resmi tersedia di [IEEE Conference Templates](https://www.ieee.org/conferences/publishing/templates.html); versi Overleaf dapat dicari dengan kata kunci "IEEE Conference Template".

## Ruang Lingkup Topik

Setiap kelompok memilih satu dari lima rumpun di bawah ini; metode utama harus berasal dari rumpun tersebut. Materi Pengantar AI, Sejarah AI, dan Intelligent Agents tidak dijadikan rumpun sendiri, tetapi wajib dipakai di Pendahuluan dan Metodologi: jelaskan masalah sebagai agen (PEAS dan jenis lingkungannya).

| Rumpun | Materi terkait | Contoh judul riset | Contoh dataset Kaggle |
| --- | --- | --- | --- |
| A. Search & optimasi | Solving Problems by Searching; Search in Complex Environments | Perbandingan BFS, A\* (beberapa heuristik), dan backtracking + MRV pada penyelesaian Sudoku | [1 Million Sudoku Games](https://www.kaggle.com/datasets/bryanpark/sudoku) |
|  |  | Simulated annealing vs algoritma genetika untuk TSP berskala besar dengan penalti langkah | [Traveling Santa 2018 – Prime Paths](https://www.kaggle.com/c/traveling-santa-2018-prime-paths) |
|  |  | Minimax dengan alpha-beta vs MCTS sebagai agen permainan Connect Four | [ConnectX](https://www.kaggle.com/competitions/connectx) (lingkungan simulasi) |
| B. Logika & representasi pengetahuan | Logical Agents; First-Order Logic | Sudoku sebagai masalah SAT: perbandingan DPLL/CDCL dengan backtracking | 1 Million Sudoku Games |
|  |  | Ekstraksi aturan logika dari data tabular dan perbandingannya dengan decision tree (interpretabilitas vs akurasi) | Mushroom Classification (UCI, tersedia di Kaggle) |
| C. Penalaran probabilistik | Probabilistic Reasoning (Bayesian) | Bayesian network vs Naive Bayes untuk prediksi risiko stroke pada data tidak seimbang | Stroke Prediction Dataset |
| D. Penalaran probabilistik temporal | Probabilistic Reasoning over Time | Hidden Markov Model untuk memprediksi kategori kualitas udara harian Jakarta; dibandingkan dengan baseline persistensi | [Air Quality Index in Jakarta (2010–2025)](https://www.kaggle.com/datasets/senadu34/air-quality-index-in-jakarta-2010-2021) |
|  |  | HMM vs LSTM untuk pengenalan aktivitas manusia dari sensor ponsel | Human Activity Recognition with Smartphones |
| E. Deep learning | Deep Learning (ANN); DL for NLP; DL for Computer Vision | MLP vs logistic regression pada deteksi penipuan kartu kredit yang sangat tidak seimbang | Credit Card Fraud Detection |
|  |  | Naive Bayes + TF-IDF vs IndoBERT untuk analisis sentimen ulasan berbahasa Indonesia | Dataset ulasan/tweet berbahasa Indonesia di Kaggle (mis. ulasan Tokopedia) |
|  |  | CNN dari nol vs transfer learning (ResNet/EfficientNet) untuk deteksi pneumonia pada citra X-ray | Chest X-Ray Images (Pneumonia) |
|  |  | Klasifikasi varietas beras dengan CNN ringan untuk perangkat edge | Rice Image Dataset |

Contoh di atas hanya ilustrasi; kelompok boleh mengusulkan judul dan dataset lain selama memenuhi kriteria dataset di bawah. Setiap judul dalam satu kelas harus unik; kombinasi dataset dan metode yang sama tidak boleh dipakai dua kelompok.

**Kombinasi lintas rumpun dianjurkan.** Misalnya, Bayesian network vs MLP pada data yang sama, atau A\* dengan heuristik yang dipelajari oleh ANN. Kombinasi seperti ini mendapat nilai lebih pada aspek kebaruan.

## Kriteria Dataset Kaggle

Dataset diajukan di proposal dan harus disetujui dosen sebelum eksperimen dimulai. Dataset layak dipakai jika memenuhi semua syarat berikut:

1. **Sumber jelas.** Halaman Kaggle mencantumkan asal data (instansi, publikasi, atau proses pengumpulan) dan lisensinya mengizinkan penggunaan akademik.
2. **Ukuran memadai.** Cukup untuk pembagian train/validation/test yang bermakna (sebagai patokan: ≥ 1.000 sampel untuk data tabular/teks, ≥ 500 citra per kelas untuk CV). Untuk rumpun search/logika, cukup banyak instans masalah untuk uji statistik.
3. **Bukan dataset "mainan" tanpa tantangan.** Hindari Iris, Titanic, MNIST, dan sejenisnya kecuali dipakai sebagai pembanding tambahan.
4. **Bisa diolah dengan sumber daya mahasiswa.** Eksperimen harus selesai dengan GPU gratis Kaggle/Colab; jika dataset terlalu besar, jelaskan strategi subsampling.
5. **Etis.** Data sensitif (kesehatan, wajah, data pribadi) hanya boleh jika sudah dianonimkan oleh penyedianya; bahas implikasi etisnya di paper.

Di paper, dataset dikutip sebagai referensi (nama pengunggah, judul, tahun, URL) dan dideskripsikan: jumlah sampel, fitur/kelas, distribusi kelas, dan langkah pra-pemrosesan.

## Struktur Paper (IEEE Conference)

Paper mengikuti urutan bagian berikut. Proporsi halaman adalah panduan untuk paper 6 halaman.

| Bagian | Isi wajib | Proporsi |
| --- | --- | --- |
| Judul, penulis, afiliasi | Judul spesifik (metode + masalah + data), nama, program studi, email | — |
| Abstract & Index Terms | 150–250 kata dalam Bahasa Inggris: masalah, metode, data, hasil utama dengan angka, kesimpulan; 4–6 kata kunci | — |
| I. Introduction | Latar belakang, rumusan masalah, alasan memilih metode, kontribusi dalam 2–3 butir, deskripsi masalah sebagai agen (PEAS) | \~0,75 hal. |
| II. Related Work | Minimal 5 karya terkait, dikelompokkan per pendekatan; posisi riset ini terhadap karya tersebut | \~0,75 hal. |
| III. Methodology | Dataset dan pra-pemrosesan; formulasi masalah; metode utama dan baseline (persamaan, pseudocode, atau diagram arsitektur); desain eksperimen | \~1,5 hal. |
| IV. Experimental Setup | Pembagian data, hyperparameter, metrik evaluasi beserta alasannya, perangkat keras, jumlah pengulangan/seed | \~0,5 hal. |
| V. Results and Discussion | Tabel/gambar hasil, perbandingan dengan baseline, analisis kesalahan, ablation study (jika relevan), keterbatasan | \~1,75 hal. |
| VI. Conclusion | Jawaban atas rumusan masalah dan saran riset lanjutan | \~0,25 hal. |
| Acknowledgment | Pengungkapan penggunaan alat AI generatif; tautan kode | — |
| Author Contributions | Peran tiap anggota (konseptualisasi, kode, eksperimen, penulisan) | — |
| References | Gaya sitasi IEEE bernomor \[1\], \[2\], …; minimal 10 entri | — |

**Standar eksperimen minimum:**

- Pembagian data yang tidak bocor (test set tidak dipakai untuk tuning).
- Hasil dilaporkan sebagai rata-rata ± simpangan baku dari minimal 3 kali run (seed berbeda) atau k-fold cross-validation.
- Metrik sesuai masalah: macro-F1/AUC untuk data tidak seimbang; panjang jalur, node expanded, dan waktu untuk search; log-likelihood atau akurasi filtering untuk model temporal.
- Gambar dan tabel diberi nomor, judul, dan dirujuk di teks.

## Luaran dan Jadwal

Tugas berjalan 6 minggu dengan empat titik pengumpulan; minggu 1 dihitung sejak tugas diumumkan. Tanggal persis diisi dosen.

| Minggu | Milestone | Luaran yang dikumpulkan | Bobot |
| --- | --- | --- | --- |
| 1 | Proposal | 1 halaman: judul, rumusan masalah, rumpun topik, tautan dataset Kaggle, metode utama dan baseline, 3 referensi awal | 10% |
| 2 | Eksperimen awal | Progress report singkat: EDA dataset, baseline sudah berjalan beserta hasil awalnya, tautan repositori | 10% |
| 3 | Draf paper | Draf lengkap format IEEE (PDF) untuk peer review antarkelompok; tiap kelompok mereview 1 paper kelompok lain memakai formulir review | 10% |
| 4 | Final | Paper final (PDF), tanggapan atas review (maks. 1 halaman), kode, dan presentasi 10 menit + 5 menit tanya jawab | 70% |

**Berkas final yang dikumpulkan:**

- [ ] Paper final PDF dengan nama `AI2026_Kelompok<No>_<JudulSingkat>.pdf`
- [ ] Source LaTeX/Word
- [ ] Tautan repositori GitHub, notebook Kaggle, atau Google Colab publik, dengan README berisi cara menjalankan ulang
- [ ] Slide presentasi
- [ ] Laporan similarity (turnitin)
- [ ] Tanggapan atas review peer

## Rubrik Penilaian Final

Komponen final (70% nilai tugas) dinilai dengan skala 0–100 per kriteria, lalu dikalikan bobotnya.

| Kriteria | Bobot | Sangat baik (85–100) | Cukup (60–84) | Kurang (< 60) |
| --- | --- | --- | --- | --- |
| Rumusan masalah & kebaruan | 10% | Masalah spesifik dan terukur; kontribusi jelas dan berbeda dari notebook Kaggle yang ada | Masalah jelas tetapi kontribusi kurang tegas | Masalah kabur atau meniru karya yang sudah ada |
| Kesesuaian dengan materi kuliah | 15% | Metode dijelaskan dengan benar memakai konsep dan notasi kuliah; formulasi agen (PEAS) tepat | Metode benar tetapi kaitan dengan konsep kuliah dangkal | Metode di luar materi atau dijelaskan keliru |
| Tinjauan pustaka | 10% | ≥ 10 referensi relevan, mayoritas jurnal/prosiding; disintesis, bukan sekadar dirangkum | Referensi cukup tetapi hanya dirangkum satu per satu | Referensi kurang atau tidak kredibel |
| Desain eksperimen | 20% | Baseline adil, tidak ada kebocoran data, metrik tepat, ada pengulangan/uji statistik | Eksperimen berjalan tetapi ada kelemahan desain kecil | Tanpa baseline, ada kebocoran data, atau metrik tidak sesuai |
| Analisis & pembahasan | 20% | Menjelaskan mengapa hasil terjadi; ada analisis kesalahan dan keterbatasan | Hasil dilaporkan dengan interpretasi terbatas | Hanya menyajikan angka tanpa analisis |
| Kualitas penulisan & format IEEE | 10% | Template, sitasi, gambar, dan tabel sesuai IEEE; bahasa ilmiah runtut | Ada beberapa pelanggaran format atau bahasa | Format tidak sesuai atau sulit dibaca |
| Reproduktibilitas kode | 10% | Kode rapi, README jelas, hasil di paper bisa direproduksi | Kode bisa dijalankan dengan sedikit perbaikan | Kode tidak lengkap atau tidak bisa dijalankan |
| Presentasi & tanya jawab | 5% | Semua anggota memahami dan mampu menjawab detail teknis | Sebagian anggota menguasai materi | Tidak mampu menjelaskan pekerjaannya sendiri |

Nilai individu dapat disesuaikan berdasarkan pernyataan kontribusi, hasil tanya jawab, dan riwayat commit di repositori. **Presentasi bersifat wajib** dan nilai akhir tidak akan diberikan jika tidak hadir tanpa alasan sah.

## Integritas Akademik dan FAQ

Pelanggaran berikut berakibat nilai 0 untuk komponen terkait dan dapat dilaporkan ke program studi:

- Menyalin notebook Kaggle atau paper orang lain tanpa atribusi, termasuk menyalin kode lalu mengklaim hasilnya sebagai temuan sendiri.
- Memalsukan atau "mempercantik" angka hasil eksperimen.
- Mencantumkan referensi yang tidak ada atau tidak dibaca (periksa setiap referensi yang disarankan alat AI).
- Menggunakan test set untuk memilih model atau hyperparameter.

Memakai notebook Kaggle sebagai titik awal diperbolehkan asalkan dikutip, dan kontribusi kelompok di atasnya dijelaskan secara eksplisit.

**FAQ**

- **Bolehkah memakai dataset dari luar Kaggle sebagai tambahan?** Boleh sebagai data uji tambahan, tetapi dataset utama tetap dari Kaggle.
- **Hasil metode kami lebih buruk dari baseline. Apakah nilainya turun?** Tidak, selama eksperimen benar dan analisisnya menjelaskan penyebabnya. Hasil negatif yang jujur tetap bernilai ilmiah.
- **Bolehkah memakai model pretrained (BERT, ResNet, dsb.)?** Boleh untuk rumpun E, dengan syarat ada perbandingan dan penjelasan apa yang di-fine-tune.
- **Bahasa Indonesia atau Inggris?** Keduanya boleh; abstrak tetap Bahasa Inggris. Paper berbahasa Inggris yang baik dapat diarahkan ke konferensi nasional/internasional setelah perkuliahan. Kelas internasional wajib menulis paper berbahasa Inggris.
- **Apakah boleh mengganti dataset setelah proposal disetujui?** Boleh satu kali, paling lambat minggu ke-2, dengan persetujuan dosen.
- **Bahasa pemrograman apa yang boleh dipakai?** 
Python, penggunaan library pandas, scikit-learn, dan PyTorch sangat dianjurkan. Untuk Deep Learning, pastikan menggunakan PyTorch agar seragam.
