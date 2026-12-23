"""Generate a print-ready A4 PDF of the 12-slide presentation script & Q&A guide.

Visual identity matches presentation/progress_riset_ai.pptx (Navy #1B365D,
Teal #0E7C7B, Amber #B45309, Green #15803D, clean NotoSans Unicode typography).
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "presentation" / "naskah_presentasi.pdf"

# Brand palette matching progress_riset_ai.pptx
NAVY = colors.HexColor("#1B365D")
TEAL = colors.HexColor("#0E7C7B")
TEAL_SOFT = colors.HexColor("#E6F4F4")
MINT = colors.HexColor("#99F6E4")
AMBER = colors.HexColor("#B45309")
AMBER_BRIGHT = colors.HexColor("#F59E0B")
AMBER_SOFT = colors.HexColor("#FFFBEB")
AMBER_BORDER = colors.HexColor("#FDE68A")
GREEN = colors.HexColor("#15803D")
GREEN_SOFT = colors.HexColor("#ECFDF5")
GREEN_BORDER = colors.HexColor("#86EFAC")
BLUE_SOFT = colors.HexColor("#EFF6FF")
BLUE_BORDER = colors.HexColor("#BFDBFE")
CANVAS_BG = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
BORDER_LIGHT = colors.HexColor("#E2E8F0")
TXT_DARK = colors.HexColor("#1E293B")
TXT_BODY = colors.HexColor("#334155")
TXT_MUTED = colors.HexColor("#64748B")
WHITE = colors.white

PAGE_W, PAGE_H = A4
MARGIN_X = 1.7 * cm
MARGIN_TOP = 1.9 * cm
MARGIN_BOT = 1.7 * cm
CONTENT_W = PAGE_W - 2 * MARGIN_X


def _register_fonts() -> tuple[str, str, str, str]:
    dj_dir = Path("/usr/share/fonts/TTF")
    pdfmetrics.registerFont(TTFont("AppSans", str(dj_dir / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("AppSans-Bold", str(dj_dir / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("AppSans-Italic", str(dj_dir / "DejaVuSans-Oblique.ttf")))
    pdfmetrics.registerFont(TTFont("AppSans-BoldItalic", str(dj_dir / "DejaVuSans-BoldOblique.ttf")))
    pdfmetrics.registerFontFamily(
        "AppSans",
        normal="AppSans",
        bold="AppSans-Bold",
        italic="AppSans-Italic",
        boldItalic="AppSans-BoldItalic",
    )
    return "AppSans", "AppSans-Bold", "AppSans-Italic", "AppSans-BoldItalic"


class NumberedCanvas(canvas.Canvas):
    """Canvas adding crisp running header (pages 2+) and 'Halaman X dari Y' footer."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict] = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int):
        page_num = self._pageNumber
        self.saveState()
        # Subtle top accent bar on all pages
        self.setFillColor(NAVY)
        self.rect(0, PAGE_H - 0.16 * cm, PAGE_W, 0.16 * cm, fill=1, stroke=0)

        if page_num > 1:
            self.setFont("AppSans-Bold", 7.8)
            self.setFillColor(TEAL)
            self.drawString(MARGIN_X, PAGE_H - 1.15 * cm, "NASKAH PRESENTASI  •  MK TIF1347 KECERDASAN BUATAN")
            self.setFont("AppSans", 7.8)
            self.setFillColor(TXT_MUTED)
            self.drawRightString(PAGE_W - MARGIN_X, PAGE_H - 1.15 * cm, "Bayesian Network × PyTorch MLP (BRFSS 2015)")
            self.setStrokeColor(BORDER_LIGHT)
            self.setLineWidth(0.6)
            self.line(MARGIN_X, PAGE_H - 1.32 * cm, PAGE_W - MARGIN_X, PAGE_H - 1.32 * cm)

        # Footer on all pages
        self.setStrokeColor(BORDER_LIGHT)
        self.setLineWidth(0.6)
        self.line(MARGIN_X, 1.22 * cm, PAGE_W - MARGIN_X, 1.22 * cm)
        self.setFont("AppSans", 7.8)
        self.setFillColor(TXT_MUTED)
        self.drawString(MARGIN_X, 0.80 * cm, "Pendamping Slide: presentation/progress_riset_ai.pptx  (12 Slide • ~10 Menit + 5 Menit Q&A)")
        self.setFont("AppSans-Bold", 7.8)
        self.setFillColor(NAVY)
        self.drawRightString(PAGE_W - MARGIN_X, 0.80 * cm, f"Halaman {page_num} dari {total_pages}")
        self.restoreState()


SLIDES_DATA: list[dict] = [
    {
        "num": 1,
        "title": "Cover",
        "duration": "~30 detik",
        "speaker": "Pembicara 1",
        "cue": "Tampilkan slide judul dengan tenang sebelum mulai.",
        "accent": NAVY,
        "paragraphs": [
            "Selamat pagi/siang Bapak/Ibu dosen dan teman-teman sekalian. Kami dari Kelompok <b>[Nomor Kelompok]</b>, "
            "yang beranggotakan <b>[Nama Anggota 1]</b>, <b>[Nama Anggota 2]</b>, dan <b>[Nama Anggota 3]</b>.",
            "Hari ini kami akan memaparkan progres eksperimen riset mini mata kuliah Kecerdasan Buatan dengan judul "
            "<i>“Perbandingan Bayesian Network dan Multi-Layer Perceptron (PyTorch) untuk Prediksi Risiko Diabetes pada "
            "Data Kesehatan Tidak Seimbang: Analisis Akurasi, Kalibrasi Probabilitas, dan Interpretabilitas”</i>.",
            "Topik ini menggabungkan dua rumpun kuliah, yaitu <b>Rumpun C (Penalaran Probabilistik)</b> dan "
            "<b>Rumpun E (Deep Learning)</b>, pada data survei CDC BRFSS 2015 sebanyak 253.680 sampel. Per hari ini, "
            "seluruh eksperimen utama 5 <i>seed</i> sudah selesai, sehingga progres kami berada di kisaran <b>75 persen</b>.",
        ],
    },
    {
        "num": 2,
        "title": "Latar Belakang & Rumusan Masalah",
        "duration": "~50 detik",
        "speaker": "Pembicara 1",
        "cue": "Arahkan perhatian ke kartu motivasi kiri, lalu tiga kartu RQ di kanan.",
        "accent": TEAL,
        "paragraphs": [
            "Masuk ke latar belakang. Skrining awal risiko diabetes dari data survei perilaku dan demografi jauh lebih "
            "murah dibanding tes laboratorium seperti glukosa darah atau HbA1c. Tapi masalahnya ada dua: pertama, datanya "
            "<b>tidak seimbang</b>, kelas berisiko hanya 15,76 persen. Kedua, ada dilema klasik antar-model: "
            "<i>deep learning</i> seperti MLP kuat menangkap pola non-linear, namun bersifat <i>black-box</i> dan sering "
            "terlalu percaya diri (<i>overconfident</i>). Sebaliknya, <i>Bayesian Network</i> lebih transparan karena "
            "memodelkan ketergantungan antar-fitur dalam bentuk graf berarah atau DAG.",
            "Dari sini kami merumuskan tiga pertanyaan penelitian:",
        ],
        "bullets": [
            ("RQ1 (Diskriminasi): ", "Bagaimana perbandingan performa klasifikasi — Macro-F1, PR-AUC, ROC-AUC, dan Recall — antara BN dan MLP terhadap baseline Naive Bayes dan Logistic Regression?"),
            ("RQ2 (Kalibrasi): ", "Bagaimana kualitas kalibrasi probabilitas (Brier Score dan ECE) keduanya, dan apakah Temperature Scaling 1-skalar mampu memperbaiki kalibrasi MLP, termasuk saat memakai pos_weight?"),
            ("RQ3 (Interpretabilitas & Kesalahan): ", "Bagaimana trade-off interpretabilitas DAG dan Markov Blanket pada BN dibanding black-box MLP, serta pasien seperti apa yang paling sering terlewat sebagai false negative?"),
        ],
    },
    {
        "num": 3,
        "title": "Formulasi Agen Cerdas (PEAS)",
        "duration": "~45 detik",
        "speaker": "Pembicara 1",
        "cue": "Tunjuk kotak 2×2 PEAS, lalu strip 5 karakteristik lingkungan di bawah.",
        "accent": NAVY,
        "paragraphs": [
            "Sesuai materi kuliah <i>Intelligent Agents</i>, kami memformulasikan sistem skrining ini dengan kerangka <b>PEAS</b>:",
        ],
        "bullets": [
            ("Performance Measure (P): ", "Diukur dari metrik kelas minoritas (Macro-F1, PR-AUC, ROC-AUC, Recall+), kualitas kalibrasi (Brier Score dan ECE 15 bin), serta waktu latih dan inferensi."),
            ("Environment (E): ", "Data survei populasi CDC BRFSS 2015 tanpa hasil uji laboratorium langsung."),
            ("Actuators (A): ", "Keluaran berupa probabilitas risiko P(Diabetes_binary = 1 | x) dan keputusan klasifikasi biner."),
            ("Sensors (S): ", "Vektor 21 indikator klinis, perilaku, dan demografi pasien."),
        ],
        "after_paragraphs": [
            "Di bagian bawah, ada lima karakteristik lingkungannya: <b><i>partially observable</i></b> karena tidak ada data "
            "HbA1c atau glukosa darah, <b><i>stochastic</i></b> karena profil gejala sama bisa punya status berbeda, "
            "<b><i>episodic</i></b> karena tiap responden independen, <b><i>static</i></b> saat inferensi, dan <b><i>discrete</i></b>.",
        ],
    },
    {
        "num": 4,
        "title": "Dataset & Temuan EDA Lengkap",
        "duration": "~55 detik",
        "speaker": "Pembicara 1",
        "cue": "Tunjuk 4 kartu KPI di atas, lalu grafik distribusi kelas (kiri) dan prevalensi risiko (kanan).",
        "accent": TEAL,
        "paragraphs": [
            "Dataset Kaggle yang kami gunakan berasal dari survei anonim CDC BRFSS 2015 berlisensi CC0 Public Domain. "
            "Jumlahnya <b>253.680 sampel</b>, <b>21 fitur</b>, dan <b>0 nilai hilang</b>.",
            "Di grafik kiri terlihat distribusi kelas aslinya: 84,24% tidak diabetes, 1,83% prediabetes, dan 13,93% diabetes. "
            "Untuk fokus skrining dini, kami menggabungkan prediabetes dan diabetes menjadi satu kelas berisiko sebesar "
            "<b>15,76%</b> atau 39.977 sampel. Kami juga sengaja mempertahankan seluruh 253.680 sampel — termasuk 23.899 "
            "baris profil identik — agar distribusi <i>prior</i> populasi tetap utuh untuk evaluasi kalibrasi.",
            "Di grafik kanan, terlihat sinyal klinis yang kuat: prevalensi risiko melonjak hampir 4 kali lipat pada penderita "
            "hipertensi (27,1% vs 7,2%), meningkat tajam sesuai kategori BMI WHO hingga 33% pada obesitas tingkat II+, dan "
            "mencapai 40,8% pada responden dengan persepsi kesehatan umum <i>Poor</i> (GenHlth = 5).",
        ],
    },
    {
        "num": 5,
        "title": "Arsitektur & Protokol Anti-Leakage",
        "duration": "~55 detik",
        "speaker": "Pembicara 2",
        "cue": "Transisi ke Pembicara 2 (bila 3 orang). Jelaskan alur 4 langkah di atas, lalu tabel 4 kelompok model.",
        "accent": NAVY,
        "paragraphs": [
            "Agar perbandingan lintas rumpun benar-benar adil, seluruh <b>9 konfigurasi model</b> dijalankan pada protokol "
            "<i>anti-leakage</i> yang identik di <b>5 random seed</b> (42, 123, 456, 789, 2026):",
        ],
        "bullets": [
            ("1. Stratified Split: ", "70% Train (177.576), 15% Validation (38.052), dan 15% Test (38.052)."),
            ("2. Fit di Train Saja: ", "Semua pra-pemrosesan — diskretisasi klinis WHO untuk NB/BN dan StandardScaler untuk LogReg/MLP — hanya di-fit pada data Train."),
            ("3. Tuning di Validation: ", "Early stopping, pencarian ambang batas optimal τ* (Macro-F1), dan suhu T Temperature Scaling hanya di-fit di Validation."),
            ("4. Uji Final Terkunci: ", "Test set dikunci penuh dan hanya dipakai sekali untuk evaluasi akhir."),
        ],
        "after_paragraphs": [
            "Di tabel bawah terangkum empat kelompok model kami: <i>baseline</i> Naive Bayes (CategoricalNB & GaussianNB), "
            "<i>baseline</i> linear (LogisticRegression standar & balanced), metode utama Rumpun C <b>Bayesian Network</b> "
            "(pgmpy, Hill-Climb + BIC, max_indegree = 3, BDeu), dan metode utama Rumpun E <b>MLP PyTorch</b> "
            "(21→128→64→1, dilatih di GPU RTX 3050 CUDA) dengan Temperature Scaling serta <i>ablation</i> pos_weight.",
        ],
    },
    {
        "num": 6,
        "title": "Hasil Eksperimen Utama (RQ1)",
        "duration": "~1 menit 5 detik",
        "speaker": "Pembicara 2",
        "cue": "Tunjuk tabel metrik di kiri, lalu kurva PR/ROC di kanan.",
        "accent": TEAL,
        "paragraphs": [
            "Ini adalah hasil perbandingan 5 <i>seed</i> untuk menjawab <b>RQ1</b>.",
            "Pertama, dari sisi diskriminasi, <b>MLP PyTorch</b> — baik sebelum maupun sesudah Temperature Scaling — menjadi "
            "yang tertinggi di semua metrik: <b>PR-AUC 0,4588</b>, <b>ROC-AUC 0,8263</b>, <b>Macro-F1 0,6884–0,6886</b>, "
            "dan <b>Brier Score 0,1058</b>. Uji <i>paired t-test</i> lintas 5 <i>seed</i> menunjukkan keunggulan MLP atas "
            "Logistic Regression dan Bayesian Network signifikan secara statistik dengan <i>p</i> &lt; 0,01.",
            "Kedua, jika membandingkan sesama model probabilistik, <b>Bayesian Network</b> mengungguli <i>baseline</i> "
            "CategoricalNB secara signifikan pada PR-AUC (0,4334 vs 0,4147, <i>p</i> = 0,0216) maupun Macro-F1 (0,6764 vs "
            "0,6672, <i>p</i> = 0,0388), bahkan sedikit melampaui rata-rata PR-AUC Logistic Regression (0,4322).",
            "Namun, angka yang paling menarik justru muncul di kolom paling kanan, yaitu <b>ECE</b>, yang akan kita bedah "
            "di slide berikutnya.",
        ],
    },
    {
        "num": 7,
        "title": "Analisis Kalibrasi & Ablation (RQ2)",
        "duration": "~1 menit 5 detik",
        "speaker": "Pembicara 2",
        "cue": "Tunjuk Reliability Diagram 2×3 di kiri, lalu bahas 3 kartu temuan di kanan satu per satu.",
        "accent": NAVY,
        "paragraphs": [
            "Slide ini menjawab <b>RQ2</b> lewat <i>Reliability Diagram</i> 15 bin. Semakin dekat kurva ke garis "
            "putus-putus diagonal, semakin jujur estimasi probabilitas modelnya. Ada tiga temuan kunci di sini:",
        ],
        "bullets": [
            ("1. Lompatan kalibrasi Bayesian Network: ", "Pada panel kiri atas, CategoricalNB sangat overconfident dengan ECE 0,1208 karena mengasumsikan seluruh fitur independen. Begitu relasi antar-fitur dimodelkan oleh Bayesian Network, kurvanya langsung menempel di diagonal dan ECE turun 20,4 kali lipat menjadi 0,0059 (p = 3,35×10<sup>−8</sup>). Bahkan secara statistik, kalibrasi BN setara dengan MLP + Temperature Scaling (0,0049, p = 0,296)."),
            ("2. MLP tabular dangkal sudah terkalibrasi baik: ", "Berbeda dari deep ResNet di paper Guo 2017, MLP 2 hidden layer kami dengan Dropout, AdamW, dan early stopping menghasilkan suhu optimal T = 0,991, sehingga Temperature Scaling hanya menggeser ECE tipis dari 0,0053 ke 0,0049."),
            ("3. Temuan ablation pos_weight: ", "Panel kanan bawah menunjukkan bahwa melatih MLP dengan pos_weight = 5,35 memang menaikkan Recall default, tetapi menggeser logit ke atas sebesar +ln(5,35) ≈ +1,68 sehingga ECE melonjak ke 0,2331 (44× lebih buruk). Temperature Scaling 1-skalar (T = 1,139) gagal memperbaiki prior shift ini — ECE justru naik sedikit ke 0,2381 — karena membagi logit dengan skalar T tidak bisa mengoreksi pergeseran intersep prior."),
        ],
    },
    {
        "num": 8,
        "title": "Interpretabilitas Struktural BN (RQ3)",
        "duration": "~55 detik",
        "speaker": "Pembicara 2",
        "cue": "Tunjuk DAG konsensus kiri, lalu diagram batang stabilitas Markov Blanket kanan.",
        "accent": TEAL,
        "paragraphs": [
            "Untuk <b>RQ3</b> dari sisi interpretabilitas, ini adalah DAG konsensus Bayesian Network yang kami pelajari "
            "dari 5 <i>seed</i>, dengan 36 <i>edge</i> yang selalu muncul di 5/5 <i>seed</i>.",
            "Di sebelah kanan terlihat kekuatan utamanya: dari 21 fitur, BN secara otomatis mereduksi inferensi ke "
            "<b>8 fitur Markov Blanket</b> yang konsisten 100% di seluruh 5 <i>seed</i> — yaitu GenHlth, HighBP, dan Age "
            "sebagai <i>parent</i> dominan; BMI, HighChol, dan HvyAlcoholConsump sebagai <i>child</i>; serta Smoker dan "
            "Income sebagai <i>spouse</i>.",
            "Karena inferensi cukup memakai 8 fitur Markov Blanket ini — dan implementasi eksak <i>log-space</i> kami "
            "sudah diverifikasi cocok dengan VariableElimination hingga toleransi 10<sup>−10</sup> — BN menjadi model "
            "dengan <b>waktu inferensi paling cepat</b>, hanya <b>0,0021 detik</b> untuk 38.052 sampel uji.",
            "Satu catatan jujur yang penting kami tekankan di paper: arah panah seperti Diabetes → BMI <b>bukanlah hubungan "
            "sebab-akibat medis</b>, melainkan ekuivalensi statistik (<i>Markov equivalence</i>) pada data survei "
            "potong-lintang. Variasi arah <i>edge</i> antar-<i>seed</i> inilah yang membuat simpangan baku PR-AUC BN "
            "(±0,0127) lebih lebar dibanding MLP (±0,0037).",
        ],
    },
    {
        "num": 9,
        "title": "Analisis Kesalahan False Negative (RQ3)",
        "duration": "~50 detik",
        "speaker": "Pembicara 3",
        "cue": "Transisi ke Pembicara 3 (bila 3 orang). Bandingkan batang merah (FN) vs hijau (TP).",
        "accent": NAVY,
        "paragraphs": [
            "Selanjutnya kami melakukan <i>error analysis</i> pada kasus <b>False Negative</b> — yaitu pasien yang "
            "sebenarnya berisiko diabetes, tetapi diprediksi negatif oleh model.",
            "Temuan yang cukup mengejutkan adalah konsistensinya lintas paradigma: pada ambang optimal τ*, seluruh model "
            "— baik CategoricalNB, BayesianNetwork, LogisticRegression, maupun MLP + Temp. Scaling — sama-sama melewatkan "
            "sekitar <b>46 persen</b> kasus positif (sekitar 2.756 hingga 2.773 dari 5.997 pasien berisiko di <i>test set</i>).",
            "Jika dilihat profil fiturnya, pasien False Negative (batang merah) secara konsisten tampak “lebih sehat” di "
            "survei dibanding True Positive (batang hijau): rata-rata BMI mereka 28,8–29,9 dibanding 33,4–34,4; proporsi "
            "hipertensi hanya 52–57% dibanding 89–93%; dan hari sakit fisik hanya 2–4 hari dibanding 10–12 hari. Artinya, "
            "kemacetan False Negative ini bukan semata soal arsitektur model, melainkan batas intrinsik lingkungan "
            "<b><i>partially observable</i></b> tanpa pemeriksaan laboratorium.",
        ],
    },
    {
        "num": 10,
        "title": "Literatur & Reproduktibilitas",
        "duration": "~45 detik",
        "speaker": "Pembicara 3",
        "cue": "Tunjuk 3 kartu PDF referensi di atas, lalu strip hijau reproduktibilitas di bawah.",
        "accent": TEAL,
        "paragraphs": [
            "Dari sisi tinjauan pustaka, kami sudah mengunduh dan menelaah 3 artikel inti di folder <i>references/</i>: "
            "Friedman dkk. (1997) untuk teori <i>Bayesian Network Classifiers</i>, Guo dkk. (2017) untuk kalibrasi "
            "<i>neural network</i> dan Temperature Scaling, serta Raghupathi &amp; Raghupathi (2017) untuk studi penyakit "
            "kronis pada data CDC BRFSS. Saat ini kuota referensi masih <b>3 dari minimal 10</b>, sehingga kami perlu "
            "menambah minimal 7 artikel jurnal/prosiding terverifikasi untuk draf paper IEEE.",
            "Di sisi reproduktibilitas kode, seluruh pipeline sudah dikunci menggunakan <i>uv</i> (Python 3.12, torch "
            "2.16.0+cu132, pgmpy 1.1.2), dilengkapi <b>11 unit test pytest yang semuanya lulus</b>, bisa dijalankan ulang "
            "dari awal sampai akhir lewat satu perintah <i>run_all_experiments.py</i>, dan menghasilkan 12 grafik 300 DPI. "
            "Abstrak Bahasa Inggris di <i>paper/abstract.md</i> juga sudah diperbarui dengan angka hasil 5 <i>seed</i> "
            "sepanjang <b>237 kata</b> sesuai batas IEEE.",
        ],
    },
    {
        "num": 11,
        "title": "Dashboard Progress Riset",
        "duration": "~40 detik",
        "speaker": "Pembicara 3",
        "cue": "Tunjuk bilah progres 75%, kartu hijau (selesai), lalu kartu amber (sisa ~25%).",
        "accent": NAVY,
        "paragraphs": [
            "Ini ringkasan progres nyata di repositori kami saat ini, sekitar <b>75 persen selesai</b>.",
            "Di sisi hijau yang sudah tuntas dan terverifikasi: Proposal Milestone 1, EDA dan 4 <i>baseline</i> Milestone 2, "
            "eksperimen utama 5 <i>seed</i> untuk Bayesian Network dan PyTorch MLP CUDA beserta <i>ablation</i> pos_weight, "
            "uji statistik berpasangan, 12 grafik 300 DPI, 11/11 unit test, panduan REPRODUCE.md, serta abstrak IEEE terisi angka.",
            "Sisa sekitar <b>25 persen</b> yang menjadi fokus tahap finalisasi kami adalah: melengkapi minimal 7 referensi "
            "jurnal/prosiding tambahan, menulis naskah lengkap Paper IEEE 4–6 halaman beserta <i>CRediT statement</i> dan "
            "<i>Acknowledgment</i> penggunaan AI, pengecekan <i>similarity</i> Turnitin (≤ 20%) dan tanggapan <i>peer review</i>, "
            "serta finalisasi identitas kelompok dan repositori publik.",
        ],
    },
    {
        "num": 12,
        "title": "Kesimpulan & Penutup",
        "duration": "~40 detik",
        "speaker": "Pembicara 3",
        "cue": "Bacakan 3 poin kesimpulan dengan intonasi tegas, lalu buka sesi tanya jawab.",
        "accent": TEAL,
        "paragraphs": [
            "Sebagai penutup, tiga jawaban utama atas rumusan masalah kami adalah:",
        ],
        "bullets": [
            ("RQ1: ", "MLP + Temp. Scaling unggul signifikan pada diskriminasi (PR-AUC 0,4588, ROC-AUC 0,8263, Macro-F1 0,6884) dan Brier Score (0,1058)."),
            ("RQ2: ", "BayesianNetwork memangkas ECE 20,4 kali lipat dibanding Naive Bayes hingga setara secara statistik dengan MLP terkalibrasi (0,0059 vs 0,0049), sementara 1-skalar Temperature Scaling terbukti tidak mampu memperbaiki prior shift akibat pos_weight."),
            ("RQ3: ", "BN menawarkan interpretabilitas ringkas lewat 8 fitur Markov Blanket stabil dan inferensi tercepat (0,0021 detik), sedangkan seluruh model sama-sama menghadapi batas partially observable (~46% False Negative bergejala ringan)."),
        ],
        "after_paragraphs": [
            "Sekian pemaparan progres dari kelompok kami. Terima kasih atas perhatiannya, kami sangat terbuka terhadap "
            "masukan, kritik, dan pertanyaan dari Bapak/Ibu dosen serta teman-teman.",
        ],
    },
]

QA_DATA: list[tuple[str, str]] = [
    (
        "1. Kenapa 23.899 baris duplikat tidak dihapus? Bukankah bisa menyebabkan data leakage?",
        "Di survei BRFSS, semua fitur bersifat diskret/ordinal, sehingga responden berbeda yang sama-sama sehat "
        "(mis. usia muda, BMI 22, tidak hipertensi) wajar menghasilkan vektor fitur identik — 23.648 dari 23.899 "
        "baris identik itu memang ada di kelas 0. Jika dihapus, <i>prior</i> kelas positif bergeser dari 15,76% ke "
        "17,29%, padahal fokus utama riset kami adalah <b>kalibrasi probabilitas</b> yang bergantung pada <i>prior</i> "
        "populasi asli. Fakta duplikat ini kami catat secara transparan di bagian keterbatasan paper.",
    ),
    (
        "2. Kenapa MLP (pos_weight) + Temperature Scaling ECE-nya malah memburuk (0,2331 → 0,2381)?",
        "Pembobotan pos_weight = 5,35 menggeser <i>logit</i> secara aditif sekitar +ln(5,35) ≈ +1,68 (<i>prior shift</i>). "
        "Temperature Scaling versi Guo dkk. (2017) hanya membagi <i>logit</i> dengan satu skalar z/T, sehingga tidak "
        "bisa menggeser intersep <i>prior</i>. Untuk kasus <i>class-weighted</i>, solusinya adalah koreksi bias "
        "−ln(pos_weight) atau Platt scaling 2 parameter — atau cukup melatih MLP tanpa bobot lalu menyetel ambang τ* "
        "di <i>validation set</i> seperti yang terbukti optimal di eksperimen kami.",
    ),
    (
        "3. Di DAG Bayesian Network, kenapa panahnya Diabetes → BMI dan Diabetes → HighChol? Bukannya secara medis obesitas memicu diabetes?",
        "Benar secara medis. Namun Hill-Climb + BIC adalah metode berbasis skor pada data observasional potong-lintang "
        "(<i>cross-sectional</i>), sehingga graf yang dihasilkan merepresentasikan <b>kelas ekuivalensi Markov</b> "
        "(dependensi probabilistik), bukan kausalitas biologis. Karena itu kami berhati-hati tidak mengklaim "
        "kausalitas, dan menyoroti <b>anggota Markov Blanket</b> yang terbukti stabil 5/5 <i>seed</i>.",
    ),
    (
        "4. Kenapa inferensi Bayesian Network sangat cepat (0,0021 detik untuk 38.052 baris)? Apakah itu aproksimasi?",
        "Bukan aproksimasi, melainkan <b>eksak secara matematis</b>. Karena seluruh 21 fitur teramati saat pengujian, "
        "berdasarkan sifat Markov Blanket, P(Y | x) hanya bergantung pada CPD target P(Y | Pa(Y)) dan CPD anak-anaknya "
        "∏<sub>C∈Ch(Y)</sub> P(C | Pa(C)). Kami memvektorisasi perhitungan ini dalam <i>log-space</i> dan sudah "
        "mengujinya di pytest melawan pgmpy.inference.VariableElimination dengan selisih di bawah 10<sup>−10</sup>.",
    ),
    (
        "5. Bagaimana memastikan tidak ada data leakage saat memilih ambang τ* dan melatih diskretisasi?",
        "ClinicalDiscretizer dan StandardScaler hanya di-fit pada 70% data Train. Pencarian ambang τ* (<i>grid search "
        "Macro-F1</i>) dan parameter suhu T hanya dilakukan pada 15% Validation set. Data Test 15% terkunci penuh "
        "sampai evaluasi akhir, dan kami menulis unit test khusus di <i>tests/test_pipeline.py</i> untuk memastikan "
        "indeks Train/Val/Test saling lepas (<i>disjoint</i>) di seluruh 5 <i>seed</i>.",
    ),
]


def build_pdf() -> Path:
    _register_fonts()

    st_kicker = ParagraphStyle("kicker", fontName="AppSans-Bold", fontSize=8.5, textColor=MINT, leading=11)
    st_hero_title = ParagraphStyle("hero_title", fontName="AppSans-Bold", fontSize=17.5, textColor=WHITE, leading=22, spaceBefore=3, spaceAfter=4)
    st_hero_sub = ParagraphStyle("hero_sub", fontName="AppSans-Italic", fontSize=10, textColor=colors.HexColor("#E2E8F0"), leading=13.5)

    st_sec = ParagraphStyle("sec", fontName="AppSans-Bold", fontSize=11.5, textColor=NAVY, leading=14, spaceBefore=10, spaceAfter=4)
    st_tbl_hdr = ParagraphStyle("th", fontName="AppSans-Bold", fontSize=8.6, textColor=WHITE, leading=11, alignment=TA_LEFT)
    st_tbl_cell = ParagraphStyle("td", fontName="AppSans", fontSize=8.4, textColor=TXT_BODY, leading=11.2, alignment=TA_LEFT)

    st_slide_hdr = ParagraphStyle("sh", fontName="AppSans-Bold", fontSize=10.5, textColor=WHITE, leading=13)
    st_slide_meta = ParagraphStyle("sm", fontName="AppSans-Bold", fontSize=8.0, textColor=colors.HexColor("#E2E8F0"), leading=10.5, alignment=TA_RIGHT)
    st_cue = ParagraphStyle("cue", fontName="AppSans-Italic", fontSize=8.1, textColor=TEAL, leading=10.5, spaceBefore=2, spaceAfter=3)
    st_body = ParagraphStyle("body", fontName="AppSans", fontSize=8.7, textColor=TXT_BODY, leading=12.6, alignment=TA_JUSTIFY, spaceAfter=3.8)
    st_bullet = ParagraphStyle("bul", fontName="AppSans", fontSize=8.5, textColor=TXT_BODY, leading=12.1, leftIndent=12, firstLineIndent=-8, spaceAfter=2.2, alignment=TA_JUSTIFY)

    st_qa_q = ParagraphStyle("qa_q", fontName="AppSans-Bold", fontSize=8.7, textColor=NAVY, leading=11.8, spaceAfter=2.2)
    st_qa_a = ParagraphStyle("qa_a", fontName="AppSans", fontSize=8.4, textColor=TXT_BODY, leading=12.0, alignment=TA_JUSTIFY)

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=MARGIN_TOP,
        bottomMargin=MARGIN_BOT,
        title="Naskah Presentasi — Riset Mini MK TIF1347 Kecerdasan Buatan",
        author="Kelompok Riset AI (CDC BRFSS 2015)",
    )

    story = []

    # Title banner (matching PPTX hero slide)
    banner_tbl = Table(
        [[
            Paragraph("MK TIF1347 KECERDASAN BUATAN  •  NASKAH PRESENTASI &amp; PANDUAN Q&amp;A", st_kicker),
        ], [
            Paragraph("Perbandingan Bayesian Network dan Multi-Layer Perceptron (PyTorch) untuk Prediksi Risiko Diabetes", st_hero_title),
        ], [
            Paragraph(
                "Pendamping resmi slide <b>progress_riset_ai.pptx</b> (12 Slide • Target ~9,5–10 Menit + 5 Menit Tanya Jawab) • "
                "Status Riset: Eksperimen Selesai (~75%, 23 Desember 2026)",
                st_hero_sub,
            ),
        ]],
        colWidths=[CONTENT_W],
    )
    banner_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("LINEBEFORE", (0, 0), (0, -1), 5, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 16),
        ("RIGHTPADDING", (0, 0), (-1, -1), 16),
        ("TOPPADDING", (0, 0), (-1, 0), 14),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
        ("TOPPADDING", (0, 1), (-1, 1), 2),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 2),
        ("TOPPADDING", (0, 2), (-1, 2), 2),
        ("BOTTOMPADDING", (0, 2), (-1, 2), 14),
    ]))
    story.append(banner_tbl)
    story.append(Spacer(1, 10))

    # Speaker distribution box
    split_tbl = Table(
        [
            [
                Paragraph("Pembagian Pembicara (Opsi 3 Orang)", st_tbl_hdr),
                Paragraph("Cakupan Slide", st_tbl_hdr),
                Paragraph("Fokus Materi", st_tbl_hdr),
                Paragraph("Est. Durasi", st_tbl_hdr),
            ],
            [
                Paragraph("<b>Pembicara 1</b>", st_tbl_cell),
                Paragraph("Slide 1 – 4", st_tbl_cell),
                Paragraph("Pengantar, Latar Belakang, RQ, PEAS, &amp; EDA BRFSS 2015", st_tbl_cell),
                Paragraph("~2 mnt 50 dtk", st_tbl_cell),
            ],
            [
                Paragraph("<b>Pembicara 2</b>", st_tbl_cell),
                Paragraph("Slide 5 – 8", st_tbl_cell),
                Paragraph("Protokol Anti-Leakage, Diskriminasi, Kalibrasi, &amp; DAG BN", st_tbl_cell),
                Paragraph("~4 mnt 00 dtk", st_tbl_cell),
            ],
            [
                Paragraph("<b>Pembicara 3</b>", st_tbl_cell),
                Paragraph("Slide 9 – 12", st_tbl_cell),
                Paragraph("Error Analysis FN, Literatur, Reproduktibilitas, Progres, &amp; Penutup", st_tbl_cell),
                Paragraph("~2 mnt 55 dtk", st_tbl_cell),
            ],
        ],
        colWidths=[3.4 * cm, 2.4 * cm, 9.2 * cm, CONTENT_W - 15.0 * cm],
    )
    split_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("BACKGROUND", (0, 1), (-1, 1), WHITE),
        ("BACKGROUND", (0, 2), (-1, 2), CANVAS_BG),
        ("BACKGROUND", (0, 3), (-1, 3), WHITE),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    story.append(split_tbl)
    story.append(Paragraph(
        "<i>Catatan untuk kelompok 2 orang: Pembicara 1 membawakan Slide 1–6 (~4,5–5 menit), Pembicara 2 membawakan Slide 7–12 (~4,5–5 menit).</i>",
        ParagraphStyle("note", fontName="AppSans-Italic", fontSize=8.0, textColor=TXT_MUTED, leading=11, spaceBefore=4, spaceAfter=6),
    ))

    story.append(Paragraph("BAGIAN 1 — NASKAH LENGKAP PER SLIDE (SLIDE 1–12)", st_sec))

    for sl in SLIDES_DATA:
        accent = sl["accent"]
        hdr_tbl = Table(
            [[
                Paragraph(f"SLIDE {sl['num']:02d}  —  {sl['title']}", st_slide_hdr),
                Paragraph(f"{sl['speaker']}  •  {sl['duration']}", st_slide_meta),
            ]],
            colWidths=[CONTENT_W * 0.68, CONTENT_W * 0.32],
        )
        hdr_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), accent),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 9),
            ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))

        inner_items = [Paragraph(f"Arahan visual: {sl['cue']}", st_cue)]
        for para in sl.get("paragraphs", []):
            inner_items.append(Paragraph(para, st_body))
        for lead, body in sl.get("bullets", []):
            inner_items.append(Paragraph(f"• <b>{lead}</b>{body}", st_bullet))
        for para in sl.get("after_paragraphs", []):
            inner_items.append(Paragraph(para, st_body))

        body_tbl = Table([[inner_items]], colWidths=[CONTENT_W])
        body_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), WHITE),
            ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
            ("LINEBEFORE", (0, 0), (0, -1), 2.5, accent),
            ("LEFTPADDING", (0, 0), (-1, -1), 11),
            ("RIGHTPADDING", (0, 0), (-1, -1), 11),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))

        story.append(KeepTogether([hdr_tbl, body_tbl, Spacer(1, 8)]))

    # Section 2: Q&A Cheat Sheet on its own dedicated final page
    story.append(PageBreak())
    qa_banner = Table(
        [[Paragraph("BAGIAN 2 — PERSIAPAN TANYA JAWAB (5 MENIT Q&amp;A)", st_slide_hdr)]],
        colWidths=[CONTENT_W],
    )
    qa_banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), AMBER),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 5.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
    ]))
    story.append(qa_banner)
    story.append(Spacer(1, 6))

    for q_text, a_text in QA_DATA:
        card = Table(
            [[
                [Paragraph(q_text, st_qa_q), Paragraph(a_text, st_qa_a)],
            ]],
            colWidths=[CONTENT_W],
        )
        card.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), AMBER_SOFT),
            ("BOX", (0, 0), (-1, -1), 0.6, AMBER_BORDER),
            ("LINEBEFORE", (0, 0), (0, -1), 3.0, AMBER_BRIGHT),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(KeepTogether([card, Spacer(1, 6)]))

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Saved presentation script PDF to {OUT_PDF}")
    return OUT_PDF


if __name__ == "__main__":
    build_pdf()
