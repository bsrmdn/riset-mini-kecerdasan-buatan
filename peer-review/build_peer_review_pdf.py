"""Build formal 1-page A4 thesis-style peer review PDF for PRDECT-ID group."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OUT_PATH = Path(__file__).resolve().parent / "Peer_Review_PRDECT_ID_IndoBERT_NB.pdf"
FONT_DIR = Path("/usr/share/fonts/liberation")


def register_fonts() -> str:
    family = "LiberationSerif"
    pdfmetrics.registerFont(TTFont(family, str(FONT_DIR / "LiberationSerif-Regular.ttf")))
    pdfmetrics.registerFont(TTFont(f"{family}-Bold", str(FONT_DIR / "LiberationSerif-Bold.ttf")))
    pdfmetrics.registerFont(TTFont(f"{family}-Italic", str(FONT_DIR / "LiberationSerif-Italic.ttf")))
    pdfmetrics.registerFont(
        TTFont(f"{family}-BoldItalic", str(FONT_DIR / "LiberationSerif-BoldItalic.ttf"))
    )
    registerFontFamily(
        family,
        normal=family,
        bold=f"{family}-Bold",
        italic=f"{family}-Italic",
        boldItalic=f"{family}-BoldItalic",
    )
    return family


def build_pdf(out_path: Path = OUT_PATH) -> Path:
    font = register_fonts()

    # Match the margins of the other group's peer review PDF:
    # ~1.76 cm (50 pt) left/right, ~1.55 cm (44 pt) top/bottom.
    # Printable area on A4: 495.28 pt x 753.89 pt (17.47 cm x 26.60 cm).
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=50,
        topMargin=44,
        rightMargin=50,
        bottomMargin=44,
        title="Lembar Peer Review Antarkelompok — PRDECT-ID",
        author="Bastiar Ramadan; Ahmad Zacky Syafa",
    )

    s_title = ParagraphStyle(
        "Title",
        fontName=f"{font}-Bold",
        fontSize=13.5,
        leading=16.0,
        alignment=TA_CENTER,
        spaceAfter=2.0,
        textColor=colors.black,
    )
    s_subtitle = ParagraphStyle(
        "Subtitle",
        fontName=font,
        fontSize=9.2,
        leading=11.2,
        alignment=TA_CENTER,
        spaceAfter=4.0,
        textColor=colors.black,
    )
    s_meta = ParagraphStyle(
        "Meta",
        fontName=font,
        fontSize=9.3,
        leading=11.6,
        alignment=TA_LEFT,
        spaceAfter=3.5,
        textColor=colors.black,
    )
    s_h = ParagraphStyle(
        "Heading",
        fontName=f"{font}-Bold",
        fontSize=10.2,
        leading=12.0,
        alignment=TA_LEFT,
        spaceBefore=5.5,
        spaceAfter=2.2,
        textColor=colors.black,
    )
    s_body = ParagraphStyle(
        "Body",
        fontName=font,
        fontSize=9.35,
        leading=11.1,
        alignment=TA_JUSTIFY,
        spaceAfter=2.2,
        textColor=colors.black,
    )
    s_item = ParagraphStyle(
        "Item",
        fontName=font,
        fontSize=9.25,
        leading=10.9,
        alignment=TA_JUSTIFY,
        leftIndent=11.5,
        firstLineIndent=-11.5,
        spaceAfter=2.8,
        textColor=colors.black,
    )
    s_tbl_h = ParagraphStyle(
        "TableHeader",
        fontName=f"{font}-Bold",
        fontSize=8.9,
        leading=10.6,
        alignment=TA_LEFT,
        textColor=colors.black,
    )
    s_tbl = ParagraphStyle(
        "TableCell",
        fontName=font,
        fontSize=8.45,
        leading=10.0,
        alignment=TA_LEFT,
        textColor=colors.black,
    )
    s_footer = ParagraphStyle(
        "Footer",
        fontName=f"{font}-Italic",
        fontSize=8.5,
        leading=10.2,
        alignment=TA_JUSTIFY,
        spaceBefore=3.0,
        textColor=colors.black,
    )

    story = [
        Paragraph("LEMBAR PEER REVIEW ANTARKELOMPOK", s_title),
        Paragraph(
            "MK TIF1347 Kecerdasan Buatan — Teknik Informatika, FKI UMS · 29 Desember 2026",
            s_subtitle,
        ),
        HRFlowable(width="100%", thickness=1.1, color=colors.black, spaceAfter=1.2, spaceBefore=0),
        HRFlowable(width="100%", thickness=0.4, color=colors.black, spaceAfter=3.5, spaceBefore=0),
        Paragraph(
            "<b>Judul:</b> <i>Klasifikasi Emosi dan Sentimen Ulasan Produk Tokopedia: "
            "Perbandingan IndoBERT dan Naive Bayes + TF-IDF pada Dataset PRDECT-ID</i> (Rumpun E)<br/>"
            "<b>Penulis:</b> Ikhsan Yusuf Hidayat (L200240175), Yoga Putra Aditama (L200240184), "
            "Alam Firmansyah (L200240212)<br/>"
            "<b>Penelaah:</b> Bastiar Ramadan (L200240209), Ahmad Zacky Syafa (L200240187)<br/>"
            "<b>Objek:</b> Paper_PRDECT_ID_IEEE_Revisi.pdf (6 hal. IEEE, abstrak 191 kata, "
            "15 referensi) dan repo PREDECT-ID-AI2026 (commit e1f0ff0).",
            s_meta,
        ),
        Paragraph("1. Ringkasan Penilaian dan Rekomendasi Keputusan", s_h),
        Paragraph(
            "<b>Keputusan: Revisi Minor–Mayor sebelum finalisasi.</b> Kekuatan utama meliputi "
            "higiene data ketat (SHA-256, 5.400 → 5.261 teks unik, pemisahan tugas Emosi/Sentimen), "
            "audit luring 100% lolos (<i>verify.py</i>/<i>audit_paper.py</i>: 23.700 prediksi, "
            "30 run, 6 bootstrap cocok hingga 10<super>−11</super>), PEAS dan persamaan akurat, "
            "serta analisis galat polaritas yang jujur (778/845 = 92,1% galat emosi P1 tetap satu polaritas). "
            "Catatan utama berfokus pada adaptasi IndoBERT, uji P1 vs. LR dan grid baseline, "
            "tumpang tindih produk uji, serta kelengkapan CRediT dan bukti run Colab.",
            s_body,
        ),
        Paragraph("2. Penilaian Berdasarkan Rubrik MK TIF1347", s_h),
    ]

    rubric_rows = [
        [
            Paragraph("Kriteria (Bobot)", s_tbl_h),
            Paragraph("Status", s_tbl_h),
            Paragraph("Alasan Singkat dan Bukti Telaah", s_tbl_h),
        ],
        [
            Paragraph("Rumusan &amp; kebaruan (10%)", s_tbl),
            Paragraph("<b>Baik</b>", s_tbl),
            Paragraph(
                "3 kontribusi terukur, ablasi bigram &amp; polaritas jelas; pertajam kebaruan atas [11].",
                s_tbl,
            ),
        ],
        [
            Paragraph("Materi kuliah (15%)", s_tbl),
            Paragraph("<b>Sangat Baik</b>", s_tbl),
            Paragraph(
                "PEAS (<i>Table II</i>), sifat lingkungan (III.B), dan pers. (1)–(6) akurat.",
                s_tbl,
            ),
        ],
        [
            Paragraph("Tinjauan pustaka (10%)", s_tbl),
            Paragraph("<b>Baik–SB</b>", s_tbl),
            Paragraph(
                "15 referensi (12 jurnal/prosiding, 2 data, 1 pracetak), tersintesis per tema.",
                s_tbl,
            ),
        ],
        [
            Paragraph("Desain eksperimen (20%)", s_tbl),
            Paragraph("<b>Perlu Revisi</b>", s_tbl),
            Paragraph(
                "Anti-kebocoran teks kuat; namun 6 epoch CPU terbatas, tanpa P1 vs. LR &amp; grid mentok.",
                s_tbl,
            ),
        ],
        [
            Paragraph("Analisis &amp; bahasan (20%)", s_tbl),
            Paragraph("<b>Baik</b>", s_tbl),
            Paragraph(
                "Polaritas, kasus 329/849 &amp; asimetri sentimen kuat; lengkapi <i>Table VII</i> (<i>n</i> = 83).",
                s_tbl,
            ),
        ],
        [
            Paragraph("Penulisan &amp; IEEE (10%)", s_tbl),
            Paragraph("<b>Baik</b>", s_tbl),
            Paragraph(
                "6 hal. IEEEtran rapi, abstrak 191 kata; rapikan label bahasa, desimal &amp; sumbu <i>Fig. 1</i>.",
                s_tbl,
            ),
        ],
        [
            Paragraph("Reproduktibilitas (10%)", s_tbl),
            Paragraph("<b>Baik</b>", s_tbl),
            Paragraph(
                "<i>verify.py</i> lolos luring; simpan output Colab, samakan thread &amp; hapus placeholder.",
                s_tbl,
            ),
        ],
        [
            Paragraph("Presentasi &amp; Q&amp;A (5%)", s_tbl),
            Paragraph("<b>Belum Dinilai</b>", s_tbl),
            Paragraph(
                "Slide <i>Presentasi_PRDECT_ID_Revisi.pptx</i> tersedia; dinilai saat presentasi.",
                s_tbl,
            ),
        ],
    ]

    rubric_table = Table(rubric_rows, colWidths=[4.10 * cm, 2.35 * cm, 11.02 * cm], repeatRows=1)
    rubric_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDEDED")),
                ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.black),
                ("LINEBELOW", (0, 1), (-1, -2), 0.35, colors.HexColor("#999999")),
                ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
                ("TOPPADDING", (0, 0), (-1, -1), 2.7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.7),
            ]
        )
    )
    story.append(rubric_table)

    story.append(Paragraph("3. Masukan Mayor dan Saran Tindak Lanjut", s_h))
    majors = [
        (
            "1.",
            "<b>Adaptasi parsial IndoBERT (6 epoch CPU) &amp; kesimpulan LEM.</b> "
            "Dalam <i>src/features.py</i> dan <i>src/finetune.py</i>, 11 blok awal serta atensi blok 12 "
            "dibekukan; hanya proyeksi kedua FFN terakhir (70.661 param Emosi; 66.050 Sentimen) dilatih "
            "6 epoch CPU tanpa <i>scheduler</i>. Pada <i>seed</i> 71 Emosi, P1 (0,6172) dan LEM (0,4916) "
            "masih memuncak di epoch ke-6 (belum konvergen), dan SD P1 cukup besar (0,0324; <i>Love</i> ± 0,113). "
            "Disarankan uji konfirmasi <i>full fine-tuning</i>/LoRA atensi di GPU Colab T4 atau tambah epoch "
            "agar penurunan LEM (0,5082 vs. LR 0,5465; Sentimen 0,9056 vs. NB 0,9555) tidak akibat <i>under-adaptation</i>.",
        ),
        (
            "2.",
            "<b>Ketiadaan uji P1 vs. LR &amp; grid baseline di batas tepi.</b> "
            "LR melampaui NB (Emosi 0,5465 vs. 0,5212) dan P1 pada <i>Fear</i> (0,436 vs. 0,424), namun "
            "<i>Table V</i> belum menguji <b>P1 vs. LR</b>. Pada <i>validation_baseline.csv</i>, NB Emosi "
            "selalu memilih α = 0,01 (batas bawah), LR Sentimen C = 10 (batas atas), dan NB_uni Sentimen α = 1. "
            "Tambahkan kontras P1 vs. LR di bootstrap, perluas grid α/C hingga optimum interior, serta "
            "pertimbangkan ablasi <i>class weighting</i> untuk Emosi (<i>Happy</i> 33,2% vs. <i>Anger</i> 12,6%).",
        ),
        (
            "3.",
            "<b>Tumpang tindih produk (89,5%) &amp; baris komplemen <i>Table VII</i>.</b> "
            "Sebanyak 707/790 ulasan uji berasal dari produk yang muncul di data latih. Meski dicatat di Bag. V.F, "
            "<i>Table VII</i> belum menampilkan komplemennya <i>Produk belum dikenal</i> (<i>n</i> = 83, "
            "<i>Audit_angka.txt</i>: NB 47,4%, LR 43,8%, P1 34,9%, LEM 45,4%). Lonjakan galat NB/LR (+5–6 poin) "
            "vs. stabilitas P1 (34,9% vs. 35,7%) penting ditampilkan, idealnya disertai uji <i>product-grouped split</i>.",
        ),
        (
            "4.",
            "<b>Kelengkapan CRediT, dokumentasi AI, &amp; bukti run Colab.</b> "
            "Secara konstruktif, pada <i>Author Contributions</i> (hal. 6) ketiga anggota baru mencantumkan "
            "<i>Software</i>/<i>Data curation</i>/<i>Visualization</i> tanpa peran <i>Conceptualization</i>, "
            "<i>Formal analysis</i>, dan <i>Writing</i>; <i>Verifikasi_referensi.md</i> juga masih memuat "
            "<i>placeholder</i> terkait pembacaan sumber lengkap. Selain itu, 29 sel "
            "<i>PRDECT_ID_Colab.ipynb</i> kosong output dan thread CPU berbeda (P1: 6; LEM: 1). "
            "Disarankan menyelaraskan CRediT aktual, membersihkan catatan <i>placeholder</i>, menyamakan thread, "
            "dan menyimpan output run bersih Colab.",
        ),
    ]
    for num, text in majors:
        story.append(Paragraph(f"<b>{num}</b> {text}", s_item))

    story.append(Paragraph("4. Catatan Minor", s_h))
    story.append(
        Paragraph(
            "(a) <b>Label bahasa:</b> <i>TABLE</i>/<i>Fig. 1</i> (Inggris) vs. <i>Tabel</i>/<i>Gambar 1</i> "
            "(Indonesia). (b) <b>Desimal:</b> <i>Table III</i> mencampur titik (0.01, 0.1, 0.5) dan koma "
            "(0,1; 0,01). (c) <b>Presisi &amp; SD:</b> <i>Table IV</i> 3 desimal vs. teks 4 desimal; "
            "<i>Table VI</i> perlu ± SD (<i>Love</i> P1: 0,613 ± 0,113). (d) <b>Visual <i>Fig. 1</i>:</b> "
            "tambahkan label sumbu <i>Aktual</i>/<i>Prediksi</i>, tanda “%”, atau <i>colorbar</i>. "
            "(e) <b>Batas 96 token:</b> 82 ulasan P1 (1,56%) dan 95 LEM (1,81%) terpotong; uji 128/256 token di GPU.",
            s_body,
        )
    )

    story.append(Spacer(1, 2))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#555555"), spaceAfter=1.5))
    story.append(
        Paragraph(
            "<b>Batas Pemeriksaan:</b> Verifikasi angka berbasis CSV tersimpan (bukan latih ulang penuh). "
            "Laporan <i>similarity</i> (Turnitin), presentasi langsung, dan pemeriksaan manual seluruh 15 "
            "naskah referensi primer berada di luar cakupan telaah ini.",
            s_footer,
        )
    )

    doc.build(story)
    return out_path


if __name__ == "__main__":
    p = build_pdf()
    print(f"Generated: {p} ({p.stat().st_size} bytes)")
