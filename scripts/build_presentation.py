"""Generate the updated 12-slide progress presentation (progress_riset_ai.pptx).

Preserves the exact visual design system of the original deck (16:9 widescreen,
Navy/Teal/Green/Amber/Slate palette, Calibri + Consolas typography) and populates
all verified 5-seed empirical results and 300-DPI figures dynamically from outputs/.
"""

import json
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT_PPTX = ROOT / "presentation" / "progress_riset_ai.pptx"
FIGURES = ROOT / "outputs" / "figures"

# Preserved color palette
NAVY = RGBColor(0x1B, 0x36, 0x5D)
DARK_CARD = RGBColor(0x10, 0x23, 0x3F)
TEAL = RGBColor(0x0E, 0x7C, 0x7B)
TEAL_SOFT = RGBColor(0xE6, 0xF4, 0xF4)
MINT = RGBColor(0x99, 0xF6, 0xE4)
GREEN = RGBColor(0x15, 0x80, 0x3D)
GREEN_SOFT = RGBColor(0xEC, 0xFD, 0xF5)
GREEN_BORDER = RGBColor(0x86, 0xEF, 0xAC)
AMBER = RGBColor(0xB4, 0x53, 0x09)
AMBER_BRIGHT = RGBColor(0xF5, 0x9E, 0x0B)
AMBER_SOFT = RGBColor(0xFF, 0xFB, 0xEB)
GOLD = RGBColor(0xFC, 0xD3, 0x4D)
GOLD_BORDER = RGBColor(0xFD, 0xE6, 0x8A)
RED = RGBColor(0xDC, 0x26, 0x26)
RED_SOFT = RGBColor(0xFE, 0xF2, 0xF2)
RED_BORDER = RGBColor(0xFC, 0xA5, 0xA5)
BLUE_SOFT = RGBColor(0xEF, 0xF6, 0xFF)
BLUE_BORDER = RGBColor(0xBF, 0xDB, 0xFE)
CANVAS = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
BORDER_LIGHT = RGBColor(0xE2, 0xE8, 0xF0)
TXT_DARK = RGBColor(0x1E, 0x29, 0x3B)
TXT_BODY = RGBColor(0x33, 0x41, 0x55)
TXT_MUTED = RGBColor(0x47, 0x55, 0x69)
TXT_FOOTER = RGBColor(0x64, 0x74, 0x8B)
TXT_LIGHT = RGBColor(0x94, 0xA3, 0xB8)

FONT_MAIN = "Calibri"
FONT_MONO = "Consolas"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
TOTAL_SLIDES = 12


def _fmt_id(val: float, decimals: int = 4) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def _fmt_int_id(val: int) -> str:
    return f"{val:,}".replace(",", ".")


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: RGBColor | None = WHITE,
    border_color: RGBColor | None = BORDER,
    border_pt: float = 0.75,
    rounded: bool = False,
    radius: float = 0.04,
):
    stype = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(stype, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and shape.adjustments:
        shape.adjustments[0] = radius
    if fill_color is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_color
    if border_color is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(border_pt)
    shape.shadow.inherit = False
    return shape


def _add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    size: float = 11,
    color: RGBColor = TXT_BODY,
    bold: bool = False,
    italic: bool = False,
    font_name: str = FONT_MAIN,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    line_spacing: float = 1.15,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    if text:
        r = p.add_run()
        r.text = text
        r.font.name = font_name
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb


def _add_bullets(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    items: list[tuple[str, str]],
    size: float = 9.5,
    lead_color: RGBColor = TXT_DARK,
    body_color: RGBColor = TXT_BODY,
    space_after: float = 4.0,
    line_spacing: float = 1.12,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        if lead:
            r0 = p.add_run()
            r0.text = lead
            r0.font.name = FONT_MAIN
            r0.font.size = Pt(size)
            r0.font.bold = True
            r0.font.color.rgb = lead_color
        if body:
            r1 = p.add_run()
            r1.text = body
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(size)
            r1.font.color.rgb = body_color
    return tb


def _add_picture_fit(
    slide,
    img_path: Path,
    x: float,
    y: float,
    box_w: float,
    box_h: float,
):
    """Place PNG centered inside (x, y, box_w, box_h) preserving exact aspect ratio."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    img_aspect = iw / ih
    box_aspect = box_w / box_h
    if img_aspect >= box_aspect:
        target_w = box_w
        target_h = box_w / img_aspect
    else:
        target_h = box_h
        target_w = box_h * img_aspect
    px = x + (box_w - target_w) / 2.0
    py = y + (box_h - target_h) / 2.0
    return slide.shapes.add_picture(
        str(img_path),
        Inches(px),
        Inches(py),
        width=Inches(target_w),
        height=Inches(target_h),
    )


def _setup_content_slide(prs, kicker: str, title: str, page_num: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide, CANVAS)
    _add_rect(slide, 0, 0, 13.333, 0.08, fill_color=NAVY, border_color=None)
    _add_textbox(slide, 0.55, 0.20, 10.5, 0.24, kicker.upper(), size=9, color=TEAL, bold=True)
    _add_textbox(slide, 0.55, 0.43, 12.23, 0.48, title, size=22.5, color=NAVY, bold=True)
    _add_rect(slide, 0.55, 0.98, 12.23, 0.015, fill_color=BORDER, border_color=None)

    _add_rect(slide, 0.55, 6.98, 12.23, 0.012, fill_color=BORDER_LIGHT, border_color=None)
    _add_textbox(
        slide,
        0.55,
        7.04,
        10.5,
        0.28,
        "MK TIF1347 Kecerdasan Buatan  |  Prediksi Risiko Diabetes (Bayesian Network × PyTorch MLP)",
        size=8.8,
        color=TXT_FOOTER,
    )
    _add_textbox(
        slide,
        11.65,
        7.04,
        1.13,
        0.28,
        f"{page_num:02d} / {TOTAL_SLIDES:02d}",
        size=8.8,
        color=NAVY,
        bold=True,
        align=PP_ALIGN.RIGHT,
    )
    return slide


def _set_cell(cell, text: str, size: float = 8.4, color: RGBColor = TXT_BODY, bold: bool = False,
              align=PP_ALIGN.LEFT, fill: RGBColor | None = None, font_name: str = FONT_MAIN):
    if fill is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.06)
    cell.margin_right = Inches(0.06)
    cell.margin_top = Inches(0.03)
    cell.margin_bottom = Inches(0.03)
    tf = cell.text_frame
    tf.word_wrap = True
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        p.line_spacing = 1.08
        r = p.add_run()
        r.text = line
        r.font.name = font_name
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color


def _load_metrics() -> dict:
    overview = json.loads((ROOT / "outputs" / "eda" / "dataset_overview.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(ROOT / "outputs" / "comparison" / "all_models_summary.csv")
    stats = pd.read_csv(ROOT / "outputs" / "comparison" / "statistical_tests.csv")
    temp = pd.read_csv(ROOT / "outputs" / "mlp" / "temperature_summary.csv")
    fn = pd.read_csv(ROOT / "outputs" / "comparison" / "fn_comparison_summary.csv")
    mb = pd.read_csv(ROOT / "outputs" / "bayesian_network" / "markov_blanket_stability.csv")
    return {
        "overview": overview,
        "summary": summary,
        "stats": stats,
        "temp": temp,
        "fn": fn,
        "mb": mb,
    }


def _row(summary: pd.DataFrame, model: str, mode: str) -> pd.Series:
    return summary[(summary["model"] == model) & (summary["threshold_mode"] == mode)].iloc[0]


def build_presentation() -> Path:
    data = _load_metrics()
    ov = data["overview"]
    summ = data["summary"]
    temp_df = data["temp"]
    fn_df = data["fn"]

    # Extract key ratios/values dynamically
    cat_ece = float(_row(summ, "CategoricalNB", "default_0.50")["ece_mean"])
    bn_ece = float(_row(summ, "BayesianNetwork", "default_0.50")["ece_mean"])
    bn_ece_ratio = cat_ece / bn_ece
    mlp_ts_ece = float(_row(summ, "MLP + Temp. Scaling", "default_0.50")["ece_mean"])
    bn_pr_std = float(_row(summ, "BayesianNetwork", "default_0.50")["pr_auc_std"])
    bn_infer = float(_row(summ, "BayesianNetwork", "default_0.50")["infer_time_sec_mean"])

    t_unw = temp_df[temp_df["model_raw"] == "MLP (PyTorch)"]["temperature_T"]
    t_pw = temp_df[temp_df["model_raw"] == "MLP (pos_weight)"]["temperature_T"]

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    # =========================================================================
    # SLIDE 1 — HERO COVER
    # =========================================================================
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(s1, NAVY)
    _add_rect(s1, 0, 0, 0.22, 7.5, fill_color=TEAL, border_color=None)

    badge = _add_rect(s1, 0.72, 0.75, 4.95, 0.42, fill_color=TEAL, border_color=None, rounded=False)
    _add_textbox(
        s1, 0.72, 0.77, 4.95, 0.38,
        "MK TIF1347 KECERDASAN BUATAN  •  LAPORAN PROGRESS EKSPERIMEN",
        size=9.5, color=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    _add_textbox(
        s1, 0.72, 1.48, 11.7, 1.35,
        "Perbandingan Bayesian Network dan Multi-Layer Perceptron (PyTorch)\n"
        "untuk Prediksi Risiko Diabetes pada Data Kesehatan Tidak Seimbang",
        size=28, color=WHITE, bold=True, line_spacing=1.18,
    )
    _add_textbox(
        s1, 0.72, 2.86, 11.0, 0.45,
        "Analisis Akurasi, Kalibrasi Probabilitas, dan Interpretabilitas",
        size=16, color=MINT, italic=True,
    )

    pills = [
        (0.72, 3.82, 3.55, "Lintas Rumpun C × E (Probabilistik × DL)", TEAL),
        (4.45, 3.82, 3.55, "Dataset: CDC BRFSS 2015 (253.680 sampel)", TEAL),
        (8.18, 3.82, 4.35, "Status: Eksperimen Selesai (~75% • 23 Des 2026)", AMBER_BRIGHT),
    ]
    for px, py, pw, txt, bcol in pills:
        _add_rect(s1, px, py, pw, 0.46, fill_color=DARK_CARD, border_color=bcol, border_pt=1.2)
        tcol = GOLD if bcol == AMBER_BRIGHT else WHITE
        _add_textbox(s1, px + 0.08, py + 0.02, pw - 0.16, 0.42, txt, size=9.6, color=tcol,
                     bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    _add_rect(s1, 0.72, 4.72, 11.81, 1.72, fill_color=DARK_CARD, border_color=TEAL, border_pt=1.0, rounded=True, radius=0.05)
    _add_textbox(s1, 0.98, 4.94, 4.0, 0.28, "IDENTITAS KELOMPOK", size=9.5, color=MINT, bold=True)
    _add_bullets(
        s1, 0.98, 5.26, 11.2, 1.05,
        [
            ("Kelompok / Kelas  :  ", "[Nomor Kelompok]   |   [Kelas / Program Studi / Institusi]"),
            ("Anggota Kelompok  :  ", "[Nama Anggota 1 / NIM], [Nama Anggota 2 / NIM], [Nama Anggota 3 / NIM]"),
            ("Tanggal Laporan   :  ", "23 Desember 2026   •   11/11 Unit Test Lulus   •   GPU NVIDIA RTX 3050 6GB (CUDA)"),
        ],
        size=10.8, lead_color=WHITE, body_color=RGBColor(0xE2, 0xE8, 0xF0), space_after=5.0,
    )

    # =========================================================================
    # SLIDE 2 — MOTIVATION & RESEARCH QUESTIONS
    # =========================================================================
    s2 = _setup_content_slide(prs, "01 • MOTIVASI & FOKUS RISET", "Latar Belakang & Rumusan Masalah", 2)

    _add_rect(s2, 0.55, 1.24, 4.75, 5.38, fill_color=WHITE, border_color=BORDER, rounded=True, radius=0.03)
    _add_textbox(s2, 0.80, 1.48, 4.25, 0.30, "MENGAPA TOPIK INI PENTING?", size=10, color=TEAL, bold=True)
    _add_bullets(
        s2, 0.80, 1.88, 4.25, 4.40,
        [
            ("1. Skrining Non-Invasif Berbiaya Rendah\n",
             "Survei perilaku & demografi memungkinkan deteksi dini risiko diabetes tanpa uji lab glukosa/HbA1c [3], "
             "namun kelas berisiko tidak seimbang (15,76%).\n"),
            ("2. Dilema Akurasi vs Kalibrasi & Transparansi\n",
             "Deep learning (MLP) kuat menangkap pola non-linear tetapi bersifat black-box dan rawan overconfident [2]. "
             "Sebaliknya, Bayesian Network (BN) memodelkan ketergantungan antar fitur secara eksplisit lewat DAG [1].\n"),
            ("3. Fokus Kontribusi Lintas Rumpun C × E\n",
             "Bukan sekadar mengejar akurasi tertinggi, riset ini menguji trade-off diskriminasi, reliabilitas probabilitas "
             "(Brier & ECE), interpretabilitas struktural, dan profil kegagalan pada protokol bebas bocor 5 seed."),
        ],
        size=10.3, lead_color=NAVY, body_color=TXT_BODY, space_after=6.5, line_spacing=1.22,
    )

    rqs = [
        ("RQ 01", NAVY, "Performa Klasifikasi pada Data Tidak Seimbang",
         "Bagaimana perbandingan Macro-F1, PR-AUC, ROC-AUC, dan Recall kelas positif antara Bayesian Network "
         "dan MLP PyTorch dibanding baseline Naive Bayes dan Logistic Regression?"),
        ("RQ 02", TEAL, "Kalibrasi Probabilitas & Temperature Scaling",
         "Bagaimana kualitas kalibrasi probabilitas (Brier Score & Expected Calibration Error / ECE) kedua model, "
         "serta sejauh mana 1-skalar Temperature Scaling memperbaiki kalibrasi MLP (termasuk saat memakai pos_weight)?"),
        ("RQ 03", NAVY, "Interpretabilitas Struktural & Analisis Kesalahan",
         "Bagaimana trade-off interpretabilitas DAG dan Markov Blanket pada BN dibanding sifat black-box MLP, "
         "serta pada profil pasien seperti apa semua model paling sering mengalami false negative?"),
    ]
    for i, (tag, tcol, rtitle, rdesc) in enumerate(rqs):
        ry = 1.24 + i * 1.85
        _add_rect(s2, 5.58, ry, 7.20, 1.66, fill_color=WHITE, border_color=BORDER, rounded=True, radius=0.04)
        _add_rect(s2, 5.82, ry + 0.28, 1.05, 0.42, fill_color=tcol, border_color=None, rounded=True, radius=0.12)
        _add_textbox(s2, 5.82, ry + 0.29, 1.05, 0.40, tag, size=10.5, color=WHITE, bold=True,
                     align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        _add_textbox(s2, 7.05, ry + 0.28, 5.45, 0.34, rtitle, size=12, color=NAVY, bold=True)
        _add_textbox(s2, 7.05, ry + 0.66, 5.45, 0.86, rdesc, size=10, color=TXT_BODY, line_spacing=1.2)

    # =========================================================================
    # SLIDE 3 — PEAS AGENT FORMULATION
    # =========================================================================
    s3 = _setup_content_slide(prs, "02 • KESESUAIAN MATERI KULIAH", "Formulasi Agen Cerdas (PEAS & Sifat Lingkungan)", 3)

    peas = [
        (0.55, 1.26, "P", NAVY, "Performance Measure (Ukuran Kinerja)",
         [("• ", "Diskriminasi kelas minoritas: Macro-F1, PR-AUC, ROC-AUC, dan Recall kelas berisiko."),
          ("• ", "Kalibrasi probabilitas: Brier Score & Expected Calibration Error (ECE 15 bin)."),
          ("• ", "Efisiensi komputasi: waktu latih & waktu inferensi.")]),
        (6.80, 1.26, "E", TEAL, "Environment (Lingkungan Tugas)",
         [("• ", "Survei kesehatan populasi CDC BRFSS 2015 (253.680 responden anonim, 15,76% vs 84,24%)."),
          ("• ", "Tanpa hasil pemeriksaan laboratorium langsung (glukosa darah puasa / HbA1c).")]),
        (0.55, 3.55, "A", TEAL, "Actuators (Aksi / Keluaran Agen)",
         [("• ", "Estimasi probabilitas risiko terkalibrasi P(Diabetes_binary = 1 | x)."),
          ("• ", "Keputusan klasifikasi biner (Berisiko / Tidak Berisiko) untuk dukungan skrining awal.")]),
        (6.80, 3.55, "S", NAVY, "Sensors (Persepsi / Masukan Fitur)",
         [("• ", "Vektor 21 indikator klinis, perilaku, dan demografi pasien (HighBP, HighChol, BMI, GenHlth, Age, dll.)."),
          ("• ", "14 fitur biner, 4 ordinal, dan 3 numerik/cacah terstruktur.")]),
    ]
    for px, py, letter, lcol, ptitle, bullets in peas:
        _add_rect(s3, px, py, 5.98, 2.08, fill_color=WHITE, border_color=BORDER, rounded=True, radius=0.04)
        _add_rect(s3, px + 0.24, py + 0.26, 0.56, 0.56, fill_color=lcol, border_color=None, rounded=True, radius=0.14)
        _add_textbox(s3, px + 0.24, py + 0.26, 0.56, 0.56, letter, size=18, color=WHITE, bold=True,
                     align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        _add_textbox(s3, px + 0.96, py + 0.30, 4.80, 0.36, ptitle, size=12, color=NAVY, bold=True)
        _add_bullets(s3, px + 0.96, py + 0.72, 4.80, 1.20, bullets, size=9.8, space_after=4.0)

    _add_rect(s3, 0.55, 5.86, 12.23, 0.92, fill_color=TEAL_SOFT, border_color=TEAL, border_pt=0.9, rounded=True, radius=0.06)
    _add_textbox(s3, 0.78, 5.94, 5.0, 0.24, "KARAKTERISTIK LINGKUNGAN AGEN:", size=9.2, color=TEAL, bold=True)
    envs = [
        ("Partially Observable", "Tanpa tes lab HbA1c"),
        ("Stochastic", "Gejala sama, label bisa beda"),
        ("Episodic", "Tiap pasien independen"),
        ("Static", "Data tetap saat inferensi"),
        ("Discrete", "Output biner & fitur diskret"),
    ]
    for i, (et, ed) in enumerate(envs):
        ex = 0.78 + i * 2.40
        _add_rect(s3, ex, 6.22, 2.24, 0.46, fill_color=WHITE, border_color=BORDER, rounded=True, radius=0.08)
        _add_textbox(s3, ex + 0.06, 6.24, 2.12, 0.22, et, size=9.2, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
        _add_textbox(s3, ex + 0.06, 6.45, 2.12, 0.20, ed, size=7.8, color=TXT_MUTED, align=PP_ALIGN.CENTER)

    # =========================================================================
    # SLIDE 4 — DATASET & EDA LENGKAP (WITH REAL 300-DPI FIGURES)
    # =========================================================================
    s4 = _setup_content_slide(prs, "03 • DATASET & EKSPLORASI DATA (EDA)", "Dataset CDC BRFSS 2015 & Temuan EDA Lengkap", 4)

    kpis = [
        (_fmt_int_id(ov["n_rows"]), "Total Sampel Survei", "CDC BRFSS 2015 (CC0 Public Domain)", NAVY),
        (f"{ov['n_features']} Fitur", "Indikator Klinis & Perilaku", "14 biner, 4 ordinal, 3 numerik/cacah", TEAL),
        (f"{ov['missing_values']} Missing", "Nilai Hilang / Kosong", f"{_fmt_int_id(ov['exact_duplicates'])} profil identik dipertahankan", GREEN),
        ("15,76%", f"Kelas Berisiko ({_fmt_int_id(ov['binary_target_full']['1']['count'])})", "Prediabetes (1,83%) + Diabetes (13,93%)", AMBER),
    ]
    for i, (big, sub, foot, bar_c) in enumerate(kpis):
        kx = 0.55 + i * 3.12
        _add_rect(s4, kx, 1.18, 2.90, 1.24, fill_color=WHITE, border_color=BORDER, rounded=True, radius=0.05)
        _add_rect(s4, kx, 1.18, 2.90, 0.07, fill_color=bar_c, border_color=None)
        _add_textbox(s4, kx + 0.16, 1.32, 2.58, 0.44, big, size=22, color=bar_c, bold=True)
        _add_textbox(s4, kx + 0.16, 1.78, 2.58, 0.24, sub, size=9.8, color=NAVY, bold=True)
        _add_textbox(s4, kx + 0.16, 2.04, 2.58, 0.26, foot, size=8.0, color=TXT_MUTED)

    # Left card: class distribution figure
    _add_rect(s4, 0.55, 2.60, 5.95, 3.85, fill_color=WHITE, border_color=BORDER, rounded=True, radius=0.03)
    _add_textbox(s4, 0.75, 2.72, 5.55, 0.25, "FORMULASI TARGET BINER (Diabetes_binary = Diabetes_012 > 0)",
                 size=9.2, color=TEAL, bold=True)
    _add_picture_fit(s4, FIGURES / "eda_class_distribution.png", 0.68, 3.02, 5.69, 3.30)

    # Right card: feature risk rates figure
    _add_rect(s4, 6.72, 2.60, 6.06, 3.85, fill_color=WHITE, border_color=BORDER, rounded=True, radius=0.03)
    _add_textbox(s4, 6.92, 2.72, 5.65, 0.25, "PREVALENSI RISIKO DIABETES BERDASARKAN FAKTOR UTAMA",
                 size=9.2, color=TEAL, bold=True)
    _add_picture_fit(s4, FIGURES / "eda_feature_risk_rates.png", 6.84, 3.02, 5.82, 3.30)

    _add_rect(s4, 0.55, 6.53, 12.23, 0.36, fill_color=BLUE_SOFT, border_color=BLUE_BORDER, rounded=True, radius=0.10)
    _add_textbox(
        s4, 0.72, 6.55, 11.9, 0.32,
        "Korelasi Spearman tertinggi terhadap target: GenHlth (+0,30)  •  HighBP (+0,27)  •  BMI (+0,24)  •  "
        "DiffWalk (+0,22)  •  HighChol (+0,21)  |  Seluruh 253.680 sampel dipertahankan agar prior populasi P(Y) = 15,76% akurat.",
        size=8.6, color=NAVY, bold=True, valign=MSO_ANCHOR.MIDDLE,
    )

    # =========================================================================
    # SLIDE 5 — METHODOLOGY & ANTI-LEAKAGE PROTOCOL
    # =========================================================================
    s5 = _setup_content_slide(prs, "04 • ARSITEKTUR & PROTOKOL ANTI-LEAKAGE", "Metode Utama (Lintas Rumpun C × E) & Protokol Validasi", 5)

    _add_textbox(s5, 0.55, 1.14, 12.2, 0.24,
                 "ALUR VALIDASI ANTI-LEAKAGE (IDENTIK UNTUK SEMUA 9 KONFIGURASI MODEL • 5 RANDOM SEED: 42, 123, 456, 789, 2026)",
                 size=9, color=TEAL, bold=True)
    steps = [
        ("1. Stratified Split", NAVY, "70% Train / 15% Val / 15% Test",
         "Train 177.576 • Val 38.052 • Test 38.052. Proporsi kelas berisiko 15,76% dijaga identik."),
        ("2. Fit di Train Saja", TEAL, "Zero Data Leakage",
         "ClinicalDiscretizer (BMI WHO & bin klinis) serta StandardScaler hanya di-fit pada Train."),
        ("3. Tuning di Validation", TEAL, "Threshold τ*, Early Stop & T",
         "Hyperparameter, early stopping, ambang Macro-F1 (τ*), dan skalar T Temperature Scaling di Val."),
        ("4. Uji Final Terkunci", GREEN, "Evaluasi Sekali di Test Set",
         "Test set terkunci penuh selama training; metrik dilaporkan mean ± SD & paired t-test 5 seed."),
    ]
    for i, (st, scol, sh, sd) in enumerate(steps):
        sx = 0.55 + i * 3.12
        _add_rect(s5, sx, 1.44, 2.86, 1.38, fill_color=WHITE, border_color=scol, border_pt=1.0, rounded=True, radius=0.05)
        _add_rect(s5, sx, 1.44, 2.86, 0.38, fill_color=scol, border_color=None)
        _add_textbox(s5, sx + 0.12, 1.46, 2.62, 0.34, st, size=9.8, color=WHITE, bold=True, valign=MSO_ANCHOR.MIDDLE)
        _add_textbox(s5, sx + 0.12, 1.88, 2.62, 0.24, sh, size=9.4, color=NAVY, bold=True)
        _add_textbox(s5, sx + 0.12, 2.13, 2.62, 0.62, sd, size=8.4, color=TXT_BODY, line_spacing=1.15)
        if i < 3:
            _add_textbox(s5, sx + 2.86, 1.96, 0.26, 0.34, "→", size=16, color=TEAL, bold=True,
                         align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # Bottom table: 4 core paradigm rows
    tbl_shape = s5.shapes.add_table(5, 4, Inches(0.55), Inches(3.04), Inches(12.23), Inches(3.72))
    tbl = tbl_shape.table
    widths = [2.25, 2.45, 4.18, 3.35]
    for idx, w in enumerate(widths):
        tbl.columns[idx].width = Inches(w)

    headers = ["Peran Model", "Metode & Pustaka", "Konfigurasi Inti (Terverifikasi)", "Peran Ilmiah dalam Studi"]
    for c, h in enumerate(headers):
        _set_cell(tbl.cell(0, c), h, size=9.6, color=WHITE, bold=True, fill=NAVY)

    rows_s5 = [
        ("Baseline 1 (Rumpun C)\n2 Varian", "CategoricalNB &\nGaussianNB\n(scikit-learn)",
         "CategoricalNB (alpha=1.0, bin klinis WHO identik dgn BN) + GaussianNB (fitur terstandardisasi).",
         "Mengukur gain pemodelan relasi antar fitur oleh BN & keunggulan diskretisasi klinis.", WHITE),
        ("Baseline 2 (Linear)\n2 Varian", "Logistic Regression\n& Balanced\n(scikit-learn)",
         "C=1.0, lbfgs, max_iter=1000. Diuji tanpa bobot & class_weight='balanced' pada fitur terstandardisasi.",
         "Pembanding linear terkalibrasi terhadap MLP & pengukur dampak prior shift.", BLUE_SOFT),
        ("Metode Utama 1\nRumpun C — Probabilistik", "Bayesian Network\n(pgmpy 1.1.2)",
         "HillClimbSearch + skor BIC (max_indegree=3) penuh 177.576 baris Train; BDeu (ess=10); inferensi eksak Markov Blanket.",
         "Menghasilkan DAG & Markov Blanket target untuk interpretabilitas & kalibrasi.", TEAL_SOFT),
        ("Metode Utama 2\nRumpun E — Deep Learning", "MLP + Temp. Scaling\n(PyTorch CUDA\nRTX 3050 6GB)",
         "21→128→64→1 (BN+ReLU+Dropout 0,2), AdamW, early stop. Unweighted & ablation pos_weight=5,35 + TS 1-skalar.",
         "Menguji daya diskriminasi non-linear & batas Temperature Scaling pada prior shift.", WHITE),
    ]
    for r_idx, (c0, c1, c2, c3, bg) in enumerate(rows_s5, start=1):
        _set_cell(tbl.cell(r_idx, 0), c0, size=9.0, color=NAVY, bold=True, fill=bg)
        _set_cell(tbl.cell(r_idx, 1), c1, size=8.8, color=TEAL if r_idx >= 3 else TXT_DARK, bold=(r_idx >= 3), fill=bg,
                  font_name=FONT_MAIN)
        _set_cell(tbl.cell(r_idx, 2), c2, size=8.8, color=TXT_BODY, fill=bg)
        _set_cell(tbl.cell(r_idx, 3), c3, size=8.8, color=TXT_BODY, fill=bg)

    # =========================================================================
    # SLIDE 6 — MAIN RESULTS RQ1: DISCRIMINATION & STATISTICAL TESTS
    # =========================================================================
    s6 = _setup_content_slide(prs, "05 • HASIL EKSPERIMEN UTAMA (RQ1)", "Perbandingan Diskriminasi 5 Seed & Uji Statistik Berpasangan", 6)

    # Left: Compact 6-model summary table (from CSV!)
    core_models = [
        ("CategoricalNB", "CategoricalNB"),
        ("LogisticRegression", "LogisticRegression"),
        ("BayesianNetwork", "BayesianNetwork (HC+BIC)"),
        ("MLP (PyTorch)", "MLP (PyTorch)"),
        ("MLP + Temp. Scaling", "MLP + Temp. Scaling"),
        ("MLP (pos_weight) + Temp. Scaling", "MLP (pos_weight) + TS"),
    ]
    t6_shape = s6.shapes.add_table(7, 6, Inches(0.55), Inches(1.22), Inches(6.62), Inches(3.86))
    t6 = t6_shape.table
    w6 = [1.86, 0.98, 0.98, 1.00, 0.90, 0.90]
    for idx, w in enumerate(w6):
        t6.columns[idx].width = Inches(w)

    h6 = ["Model", "PR-AUC ↑", "ROC-AUC ↑", "Macro-F1\n(τ* Val) ↑", "Brier ↓", "ECE ↓"]
    for c, h in enumerate(h6):
        _set_cell(t6.cell(0, c), h, size=8.1, color=WHITE, bold=True, align=PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT, fill=NAVY)

    for r_i, (mkey, label) in enumerate(core_models, start=1):
        rd = _row(summ, mkey, "default_0.50")
        rt = _row(summ, mkey, "val_tuned_f1")
        bg = TEAL_SOFT if mkey == "BayesianNetwork" else (AMBER_SOFT if mkey == "MLP + Temp. Scaling" else (WHITE if r_i % 2 == 1 else CANVAS))
        _set_cell(t6.cell(r_i, 0), label, size=8.0, color=NAVY, bold=mkey in ("BayesianNetwork", "MLP + Temp. Scaling"), fill=bg)
        _set_cell(t6.cell(r_i, 1), f"{_fmt_id(rd['pr_auc_mean'])}\n± {_fmt_id(rd['pr_auc_std'])}", size=7.6,
                  color=TXT_DARK, bold=mkey.startswith("MLP (PyTorch") or mkey == "MLP + Temp. Scaling", align=PP_ALIGN.CENTER, fill=bg)
        _set_cell(t6.cell(r_i, 2), f"{_fmt_id(rd['roc_auc_mean'])}\n± {_fmt_id(rd['roc_auc_std'])}", size=7.6,
                  color=TXT_DARK, bold=mkey.startswith("MLP (PyTorch") or mkey == "MLP + Temp. Scaling", align=PP_ALIGN.CENTER, fill=bg)
        _set_cell(t6.cell(r_i, 3), f"{_fmt_id(rt['macro_f1_mean'])}\n± {_fmt_id(rt['macro_f1_std'])}", size=7.6,
                  color=TXT_DARK, bold=mkey == "MLP (PyTorch)", align=PP_ALIGN.CENTER, fill=bg)
        _set_cell(t6.cell(r_i, 4), f"{_fmt_id(rd['brier_score_mean'])}\n± {_fmt_id(rd['brier_score_std'])}", size=7.6,
                  color=TXT_DARK, bold=mkey in ("MLP (PyTorch)", "MLP + Temp. Scaling"), align=PP_ALIGN.CENTER, fill=bg)
        _set_cell(t6.cell(r_i, 5), f"{_fmt_id(rd['ece_mean'])}\n± {_fmt_id(rd['ece_std'])}", size=7.6,
                  color=RED if rd["ece_mean"] > 0.1 else (GREEN if rd["ece_mean"] < 0.008 else TXT_DARK),
                  bold=mkey in ("BayesianNetwork", "MLP + Temp. Scaling", "MLP (pos_weight) + Temp. Scaling"),
                  align=PP_ALIGN.CENTER, fill=bg)

    # Bottom-left: Paired statistical test summary box
    _add_rect(s6, 0.55, 5.24, 6.62, 1.56, fill_color=WHITE, border_color=TEAL, border_pt=0.9, rounded=True, radius=0.04)
    _add_textbox(s6, 0.76, 5.34, 6.2, 0.24, "RINGKASAN UJI STATISTIK BERPASANGAN (PAIRED t-TEST, n = 5 SEED)",
                 size=8.6, color=TEAL, bold=True)
    _add_bullets(
        s6, 0.76, 5.62, 6.2, 1.10,
        [
            ("MLP + TS vs LogReg: ", "Unggul signifikan pada PR-AUC (+0,0266, p = 6,58×10⁻⁵), ROC-AUC (+0,0076, p = 1,21×10⁻⁴), Macro-F1 (+0,0077, p = 0,0016), & ECE (−0,0094, p = 1,59×10⁻⁵)."),
            ("MLP + TS vs BayesianNetwork: ", "MLP unggul diskriminasi (PR-AUC +0,0254, p = 0,0048), namun ECE keduanya TIDAK berbeda signifikan (0,0049 vs 0,0059, p = 0,2956)."),
            ("BayesianNetwork vs CategoricalNB: ", "PR-AUC (+0,0187, p = 0,0216), Macro-F1 (+0,0092, p = 0,0388), Brier (−0,0415), & ECE (−0,1149, p = 3,35×10⁻⁸)."),
        ],
        size=8.1, lead_color=NAVY, space_after=3.5, line_spacing=1.12,
    )

    # Right: PR & ROC curves figure + legend note
    _add_rect(s6, 7.36, 1.22, 5.42, 3.04, fill_color=WHITE, border_color=BORDER, rounded=True, radius=0.03)
    _add_textbox(s6, 7.54, 1.30, 5.05, 0.22, "KURVA PRECISION–RECALL & ROC (SEED 42)", size=8.6, color=TEAL, bold=True)
    _add_picture_fit(s6, FIGURES / "main_pr_roc_curves.png", 7.46, 1.54, 5.22, 2.64)

    _add_rect(s6, 7.36, 4.40, 5.42, 2.40, fill_color=WHITE, border_color=BORDER, rounded=True, radius=0.03)
    _add_textbox(s6, 7.54, 4.48, 5.05, 0.22, "TRADE-OFF DISKRIMINASI VS KALIBRASI (SEMUA 8 VARIAN)", size=8.6, color=TEAL, bold=True)
    _add_picture_fit(s6, FIGURES / "main_metrics_tradeoff.png", 7.46, 4.72, 5.22, 2.00)

    # =========================================================================
    # SLIDE 7 — CALIBRATION & TEMPERATURE SCALING (RQ2)
    # =========================================================================
    s7 = _setup_content_slide(prs, "06 • ANALISIS KALIBRASI & ABLATION (RQ2)", "Kalibrasi Probabilitas, Temperature Scaling & Efek Prior Shift", 7)

    _add_rect(s7, 0.55, 1.22, 8.05, 5.56, fill_color=WHITE, border_color=BORDER, rounded=True, radius=0.03)
    _add_textbox(s7, 0.76, 1.32, 7.6, 0.24, "RELIABILITY DIAGRAM LINTAS PARADIGMA (15 BIN SERAGAM • HISTOGRAM SAMPEL UJI TANPA KLIPING)",
                 size=8.8, color=TEAL, bold=True)
    _add_picture_fit(s7, FIGURES / "main_reliability_calibration.png", 0.68, 1.60, 7.79, 5.08)

    insights_s7 = [
        (GREEN_SOFT, GREEN, "1. BN Pangkas ECE 20,4× vs CatNB",
         f"Dengan memodelkan ketergantungan antar fitur (DAG), BayesianNetwork menurunkan ECE dari "
         f"{_fmt_id(cat_ece)} menjadi {_fmt_id(bn_ece)} (20,4× lebih baik, p = 3,35×10⁻⁸), setara "
         f"secara statistik dengan MLP+TS ({_fmt_id(mlp_ts_ece)}, p = 0,296)."),
        (TEAL_SOFT, TEAL, "2. MLP Dangkal Sudah Terkalibrasi",
         f"Berbeda dari deep ResNet [2], MLP tabular 21→128→64→1 dengan Dropout, AdamW & early stopping "
         f"menghasilkan suhu optimal T = {_fmt_id(float(t_unw.mean()))} ± {_fmt_id(float(t_unw.std(ddof=1)))}. "
         f"TS menurunkan ECE tipis 0,0053 → 0,0049 (p = 0,236)."),
        (RED_SOFT, RED, "3. Skalar T Gagal Koreksi Prior Shift",
         f"pos_weight = 5,35 memicu pergeseran logit ≈ +1,68 (ECE = 0,2331, 44× lebih buruk). "
         f"TS 1-skalar (T = {_fmt_id(float(t_pw.mean()))} ± {_fmt_id(float(t_pw.std(ddof=1)))}) tidak dapat "
         f"mengoreksi intersep prior — ECE justru menjadi 0,2381 (p = 5,37×10⁻⁶)."),
    ]
    for i, (bg, bcol, ititle, idesc) in enumerate(insights_s7):
        iy = 1.22 + i * 1.90
        _add_rect(s7, 8.82, iy, 3.96, 1.74, fill_color=bg, border_color=bcol, border_pt=1.0, rounded=True, radius=0.04)
        _add_rect(s7, 8.82, iy, 0.10, 1.74, fill_color=bcol, border_color=None)
        _add_textbox(s7, 9.04, iy + 0.16, 3.58, 0.30, ititle, size=10.5, color=bcol, bold=True)
        _add_textbox(s7, 9.04, iy + 0.50, 3.58, 1.12, idesc, size=9.2, color=TXT_DARK, line_spacing=1.18)

    # =========================================================================
    # SLIDE 8 — BN STRUCTURAL INTERPRETABILITY (RQ3)
    # =========================================================================
    s8 = _setup_content_slide(prs, "07 • INTERPRETABILITAS STRUKTURAL (RQ3)", "DAG Konsensus & Stabilitas Markov Blanket Bayesian Network", 8)

    _add_rect(s8, 0.55, 1.20, 12.23, 4.38, fill_color=WHITE, border_color=BORDER, rounded=True, radius=0.03)
    _add_picture_fit(s8, FIGURES / "bn_dag_markov_blanket.png", 0.68, 1.28, 11.97, 4.22)

    bn_cards = [
        (0.55, TEAL, "8 Fitur Stabil di Markov Blanket (5/5 Seed)",
         "Parent dominan: GenHlth (5/5), HighBP (3/5), Age (3/5). Child: BMI, HighChol, HvyAlcoholConsump (5/5). "
         "Spouse: Smoker (5/5), Income (4/5). PhysHlth hanya 1/5 seed."),
        (4.72, GREEN, f"Inferensi Tercepat ({_fmt_id(bn_infer)} detik)",
         "Menggunakan faktorisasi log-space eksak Markov Blanket (terverifikasi identik dgn VariableElimination, "
         "atol=1e-10). 36 edge konsisten 5/5 seed; struktur dipelajari ~5,2 detik/seed."),
        (8.89, AMBER, "Batasan Non-Kausal & Variansi Struktur",
         f"Arah edge (mis. Diabetes → BMI) bersifat Markov equivalence pada survei potong-lintang, bukan kausalitas medis. "
         f"Variasi orientasi antar seed memicu SD PR-AUC ±{_fmt_id(bn_pr_std)}."),
    ]
    for cx, ccol, ctitle, cdesc in bn_cards:
        _add_rect(s8, cx, 5.74, 3.89, 1.12, fill_color=WHITE, border_color=ccol, border_pt=0.9, rounded=True, radius=0.05)
        _add_rect(s8, cx, 5.74, 3.89, 0.06, fill_color=ccol, border_color=None)
        _add_textbox(s8, cx + 0.14, 5.86, 3.61, 0.24, ctitle, size=9.2, color=ccol, bold=True)
        _add_textbox(s8, cx + 0.14, 6.13, 3.61, 0.68, cdesc, size=8.3, color=TXT_BODY, line_spacing=1.14)

    # =========================================================================
    # SLIDE 9 — FALSE NEGATIVE ERROR ANALYSIS (RQ3)
    # =========================================================================
    s9 = _setup_content_slide(prs, "08 • ANALISIS KESALAHAN (RQ3)", "Profil Pasien False Negative Lintas Paradigma (Test Set, 5 Seed)", 9)

    _add_rect(s9, 0.55, 1.22, 12.23, 3.68, fill_color=WHITE, border_color=BORDER, rounded=True, radius=0.03)
    _add_picture_fit(s9, FIGURES / "main_fn_error_profiles.png", 0.72, 1.32, 11.89, 3.48)

    # Extract exact FN rates for card 1
    fn_tuned = fn_df[fn_df["threshold_mode"] == "val_tuned_f1"].set_index("model")
    fn_bn_pct = float(fn_tuned.loc["BayesianNetwork", "fn_rate_pct_mean"])
    fn_mlp_pct = float(fn_tuned.loc["MLP + Temp. Scaling", "fn_rate_pct_mean"])
    fn_lr_pct = float(fn_tuned.loc["LogisticRegression", "fn_rate_pct_mean"])
    fn_nb_pct = float(fn_tuned.loc["CategoricalNB", "fn_rate_pct_mean"])

    _add_rect(s9, 0.55, 5.10, 5.95, 1.68, fill_color=RED_SOFT, border_color=RED_BORDER, border_pt=1.0, rounded=True, radius=0.04)
    _add_rect(s9, 0.55, 5.10, 0.10, 1.68, fill_color=RED, border_color=None)
    _add_textbox(s9, 0.78, 5.24, 5.55, 0.28, "~46% Kasus Positif Terlewat di Seluruh Paradigma", size=11, color=RED, bold=True)
    _add_textbox(
        s9, 0.78, 5.56, 5.55, 1.12,
        f"Pada ambang optimal τ* dari Validation (dari rata-rata 5.997 kasus positif per test set):\n"
        f"• BayesianNetwork: {_fmt_id(fn_bn_pct, 2)}% FN   • MLP + Temp. Scaling: {_fmt_id(fn_mlp_pct, 2)}% FN\n"
        f"• LogisticRegression: {_fmt_id(fn_lr_pct, 2)}% FN   • CategoricalNB: {_fmt_id(fn_nb_pct, 2)}% FN\n"
        f"Penggantian arsitektur saja tidak memangkas FN secara drastis tanpa fitur klinis baru.",
        size=9.2, color=TXT_DARK, line_spacing=1.22,
    )

    _add_rect(s9, 6.72, 5.10, 6.06, 1.68, fill_color=AMBER_SOFT, border_color=GOLD_BORDER, border_pt=1.0, rounded=True, radius=0.04)
    _add_rect(s9, 6.72, 5.10, 0.10, 1.68, fill_color=AMBER_BRIGHT, border_color=None)
    _add_textbox(s9, 6.95, 5.24, 5.65, 0.28, "Batas Lingkungan Partially Observable (Tanpa Uji Lab)", size=11, color=AMBER, bold=True)
    _add_textbox(
        s9, 6.95, 5.56, 5.65, 1.12,
        "Pasien False Negative tampak “lebih sehat” secara survei dibanding True Positive:\n"
        "• BMI: 28,8–29,9 vs 33,4–34,4 kg/m²\n"
        "• HighBP = 1: 52,4–57,0% vs 88,8–92,6%\n"
        "• GenHlth: 2,6–2,7 vs 3,7–3,8  |  PhysHlth: 2,2–4,5 vs 10,6–12,6 hari/bln.",
        size=9.2, color=TXT_DARK, line_spacing=1.22,
    )

    # =========================================================================
    # SLIDE 10 — LITERATURE & REPRODUCIBILITY
    # =========================================================================
    s10 = _setup_content_slide(prs, "09 • LITERATUR & REPRODUKTIBILITAS", "Kajian Literatur Inti & Verifikasi Reproduktibilitas Kode", 10)

    refs = [
        ("[1] Rumpun C — Teori BN Classifier", NAVY, "Bayesian Network Classifiers",
         "N. Friedman, D. Geiger, & M. Goldszmidt • Machine Learning, vol. 29, 1997 • DOI: 10.1023/A:1007465528199",
         "Landasan generalisasi Naive Bayes ke Bayesian Network terstruktur untuk memodelkan ketergantungan bersyarat antar fitur.",
         "references/Bayesian_Network_Classifiers.pdf"),
        ("[2] Rumpun E — Kalibrasi Neural Net", TEAL, "On Calibration of Modern Neural Networks",
         "C. Guo, G. Pleiss, Y. Sun, & K. Q. Weinberger • ICML 2017 (PMLR vol. 70)",
         "Mempopulerkan ECE, Reliability Diagram, serta post-hoc Temperature Scaling untuk mengatasi overconfidence jaringan saraf.",
         "references/guo17a.pdf (+ supp)"),
        ("[3] Domain — NN pada BRFSS", NAVY, "Preventive Healthcare: A Neural Network Analysis",
         "V. Raghupathi & W. Raghupathi • Healthcare, vol. 5, art. 8, 2017 • DOI: 10.3390/healthcare5010008",
         "Studi empiris survei CDC BRFSS memetakan faktor risiko perilaku terhadap penyakit kronis termasuk diabetes.",
         "references/healthcare-05-00008.pdf"),
    ]
    for i, (hdr, hcol, rtitle, rmeta, rdesc, rfile) in enumerate(refs):
        rx = 0.55 + i * 4.16
        _add_rect(s10, rx, 1.24, 3.91, 2.75, fill_color=WHITE, border_color=BORDER, rounded=True, radius=0.04)
        _add_rect(s10, rx, 1.24, 3.91, 0.38, fill_color=hcol, border_color=None)
        _add_textbox(s10, rx + 0.14, 1.26, 3.63, 0.34, hdr, size=8.6, color=WHITE, bold=True, valign=MSO_ANCHOR.MIDDLE)
        _add_textbox(s10, rx + 0.16, 1.72, 3.59, 0.44, rtitle, size=10.5, color=NAVY, bold=True, line_spacing=1.1)
        _add_textbox(s10, rx + 0.16, 2.16, 3.59, 0.46, rmeta, size=7.8, color=TEAL, italic=True, line_spacing=1.12)
        _add_textbox(s10, rx + 0.16, 2.66, 3.59, 0.78, rdesc, size=8.5, color=TXT_BODY, line_spacing=1.15)
        _add_textbox(s10, rx + 0.16, 3.56, 3.59, 0.30, rfile, size=7.3, color=TXT_FOOTER, font_name=FONT_MONO)

    # Target reference bar
    _add_rect(s10, 0.55, 4.16, 12.23, 0.86, fill_color=AMBER_SOFT, border_color=GOLD_BORDER, border_pt=1.0, rounded=True, radius=0.06)
    _add_textbox(s10, 0.78, 4.26, 7.6, 0.24, "TARGET REFERENSI PAPER IEEE:  3 / 10+ REFERENSI TERKUMPUL",
                 size=9.5, color=AMBER, bold=True)
    _add_textbox(s10, 0.78, 4.53, 7.6, 0.38,
                 "Wajib minimal 10 referensi (≥ 6 jurnal/prosiding). Masih perlu +7 artikel terverifikasi terkait "
                 "imbalanced medical ML, pgmpy/BIC, Platt scaling, dan studi diabetes BRFSS terbaru.",
                 size=8.4, color=TXT_DARK, line_spacing=1.15)
    _add_rect(s10, 8.72, 4.35, 3.76, 0.24, fill_color=BORDER_LIGHT, border_color=None)
    _add_rect(s10, 8.72, 4.35, 3.76 * 0.30, 0.24, fill_color=AMBER_BRIGHT, border_color=None)
    _add_textbox(s10, 8.72, 4.62, 3.76, 0.22, "30% dari kuota minimum (3 dari 10)", size=8.2, color=AMBER, bold=True, align=PP_ALIGN.RIGHT)

    # Reproducibility verification strip
    _add_rect(s10, 0.55, 5.20, 12.23, 1.58, fill_color=GREEN_SOFT, border_color=GREEN_BORDER, border_pt=1.0, rounded=True, radius=0.04)
    _add_textbox(s10, 0.78, 5.32, 11.7, 0.26, "VERIFIKASI REPRODUKTIBILITAS & KUALITAS KODE (REPRODUCE.md)",
                 size=9.5, color=GREEN, bold=True)
    rep_items = [
        ("Toolchain Terkunci", "Python 3.12.11 • uv.lock\ntorch 2.16.0+cu132 (RTX 3050)\npgmpy 1.1.2 • scikit-learn 1.10.0"),
        ("Pengujian Otomatis", "11 / 11 unit test pytest LULUS\nTermasuk exact BN vs VE\n(atol = 1e-10) & determinisme"),
        ("Pipeline 1 Perintah", "scripts/run_all_experiments.py\nEDA → Baseline → BN → MLP\n→ Uji statistik & 12 grafik PNG"),
        ("Abstrak IEEE Siap", "paper/abstract.md (237 kata)\nBahasa Inggris, terisi angka\n5 seed & 5 Index Terms"),
    ]
    for i, (rt, rb) in enumerate(rep_items):
        bx = 0.78 + i * 2.98
        _add_rect(s10, bx, 5.66, 2.80, 0.94, fill_color=WHITE, border_color=GREEN_BORDER, rounded=True, radius=0.06)
        _add_textbox(s10, bx + 0.12, 5.74, 2.56, 0.22, rt, size=8.8, color=GREEN, bold=True)
        _add_textbox(s10, bx + 0.12, 5.98, 2.56, 0.56, rb, size=7.8, color=TXT_BODY, font_name=FONT_MONO, line_spacing=1.18)

    # =========================================================================
    # SLIDE 11 — PROGRESS DASHBOARD (~75%)
    # =========================================================================
    s11 = _setup_content_slide(prs, "10 • STATUS PEKERJAAN NYATA DI REPOSITORI", "Dashboard Progress Riset Saat Ini (23 Desember 2026)", 11)

    _add_rect(s11, 0.55, 1.22, 12.23, 0.92, fill_color=WHITE, border_color=BORDER, rounded=True, radius=0.05)
    _add_textbox(s11, 0.80, 1.34, 7.6, 0.28, "PROGRESS KESELURUHAN: ~75% (SELURUH EKSPERIMEN 5 SEED & ANALISIS SELESAI)",
                 size=10.5, color=NAVY, bold=True)
    _add_textbox(s11, 0.80, 1.66, 7.6, 0.36,
                 "Proposal, EDA, 4 baseline, Bayesian Network, PyTorch MLP CUDA + TS + ablation pos_weight, uji statistik, "
                 "12 grafik 300 DPI, 11/11 unit test, dan abstrak IEEE telah tuntas.",
                 size=8.7, color=TXT_BODY)
    _add_rect(s11, 8.68, 1.40, 3.84, 0.30, fill_color=BORDER_LIGHT, border_color=None)
    _add_rect(s11, 8.68, 1.40, 3.84 * 0.75, 0.30, fill_color=TEAL, border_color=None)
    _add_textbox(s11, 8.68, 1.74, 3.84, 0.24, "75% selesai  •  Fokus: Referensi & Penulisan Paper IEEE",
                 size=8.4, color=TEAL, bold=True, align=PP_ALIGN.RIGHT)

    # Left card: Done
    _add_rect(s11, 0.55, 2.34, 6.02, 4.44, fill_color=GREEN_SOFT, border_color=GREEN_BORDER, border_pt=1.0, rounded=True, radius=0.04)
    _add_rect(s11, 0.55, 2.34, 6.02, 0.42, fill_color=GREEN, border_color=None)
    _add_textbox(s11, 0.78, 2.36, 5.5, 0.38, "SUDAH SELESAI (TERVERIFIKASI DI REPO)", size=10, color=WHITE, bold=True, valign=MSO_ANCHOR.MIDDLE)
    _add_bullets(
        s11, 0.78, 2.90, 5.58, 3.70,
        [
            ("✓  Proposal Milestone 1 & PEAS\n", "proposal.docx, proposal.md, proposal.tex, dan .gitignore."),
            ("✓  EDA Lengkap & 4 Baseline (Milestone 2)\n", "253.680 sampel, 4 grafik EDA, 3 grafik baseline, laporan milestone2."),
            ("✓  Bayesian Network (pgmpy 1.1.2, 5 Seed)\n", "Hill-Climb + BIC (max_indegree=3), BDeu, DAG & Markov Blanket stabil."),
            ("✓  PyTorch MLP CUDA + Temp. Scaling (5 Seed)\n", "RTX 3050 GPU, ablation pos_weight=5,35, & batas TS 1-skalar."),
            ("✓  Uji Statistik, FN Analysis & 12 Grafik 300 DPI\n", "Paired t-test, Wilcoxon, laporan eksperimen_utama.md & visual audit."),
            ("✓  Reproduktibilitas & Abstrak IEEE\n", "11/11 pytest lulus, REPRODUCE.md, & paper/abstract.md (237 kata)."),
        ],
        size=9.2, lead_color=GREEN, body_color=TXT_BODY, space_after=6.5, line_spacing=1.14,
    )

    # Right card: Remaining
    _add_rect(s11, 6.76, 2.34, 6.02, 4.44, fill_color=AMBER_SOFT, border_color=GOLD_BORDER, border_pt=1.0, rounded=True, radius=0.04)
    _add_rect(s11, 6.76, 2.34, 6.02, 0.42, fill_color=AMBER, border_color=None)
    _add_textbox(s11, 6.99, 2.36, 5.5, 0.38, "TAHAP BERIKUTNYA (SISA ~25% MENUJU FINAL)", size=10, color=WHITE, bold=True, valign=MSO_ANCHOR.MIDDLE)
    _add_bullets(
        s11, 6.99, 2.90, 5.58, 3.70,
        [
            ("◷  Penambahan ≥ 7 Referensi Terverifikasi\n", "Saat ini 3/10 PDF inti; lengkapi artikel jurnal/prosiding (≥ 6 wajib)."),
            ("◷  Penulisan Paper IEEE (4–6 Halaman)\n", "Template 2 kolom Overleaf (Bab I–VI, PEAS, tabel & grafik 300 DPI)."),
            ("◷  CRediT Statement & Acknowledgment AI\n", "Cantumkan kontribusi anggota & pengungkapan alat AI generatif."),
            ("◷  Audit Turnitin & Tanggapan Peer Review\n", "Cek similarity ≤ 20% (non-pustaka) & tanggapan review maks. 1 hal."),
            ("◷  Identitas Final & Publikasi Repositori\n", "Isi NIM/nama kelompok, tautan GitHub publik, & penamaan PDF final."),
        ],
        size=9.4, lead_color=AMBER, body_color=TXT_BODY, space_after=9.0, line_spacing=1.16,
    )

    # =========================================================================
    # SLIDE 12 — CONCLUSION & CLOSING (DARK NAVY HERO)
    # =========================================================================
    s12 = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(s12, NAVY)
    _add_rect(s12, 0, 0, 0.22, 7.5, fill_color=TEAL, border_color=None)

    _add_textbox(s12, 0.72, 0.72, 6.0, 0.28, "KESIMPULAN EMPIRIS & PENUTUP", size=10, color=MINT, bold=True)
    _add_textbox(s12, 0.72, 1.04, 11.5, 0.60, "Ringkasan Temuan Utama & Langkah Berikutnya", size=27, color=WHITE, bold=True)

    cards_s12 = [
        (TEAL, "1. RQ1 — MLP Unggul Signifikan di Diskriminasi",
         "MLP + Temp. Scaling mencatat PR-AUC 0,4588 ± 0,0037, ROC-AUC 0,8263 ± 0,0019, Macro-F1 0,6884 ± 0,0021, "
         "dan Brier Score 0,1058 ± 0,0004 — signifikan di atas LogisticRegression dan BayesianNetwork (p < 0,01)."),
        (AMBER_BRIGHT, "2. RQ2 — Kalibrasi BN Setara MLP & Batas Temperature Scaling",
         "BayesianNetwork memangkas ECE 20,4× vs CategoricalNB (0,1208 → 0,0059) dan setara statistik dengan MLP+TS "
         "(0,0049, p = 0,296). Sebaliknya, 1-skalar TS gagal mengoreksi prior shift pos_weight (ECE 0,2331 → 0,2381)."),
        (TEAL, "3. RQ3 — 8 Fitur Markov Blanket & Batas Survei Partially Observable",
         "BN hanya membutuhkan 8 fitur stabil (5/5 seed) dengan inferensi tercepat (0,0021 s). Seluruh model tetap "
         "melewatkan ~46% kasus positif bergejala ringan karena ketiadaan pemeriksaan laboratorium (glukosa/HbA1c)."),
    ]
    for i, (bcol, ctitle, cdesc) in enumerate(cards_s12):
        cy = 1.98 + i * 1.28
        _add_rect(s12, 0.72, cy, 11.81, 1.08, fill_color=DARK_CARD, border_color=bcol, border_pt=1.1, rounded=True, radius=0.05)
        _add_textbox(s12, 0.98, cy + 0.16, 11.2, 0.30, ctitle, size=12, color=GOLD if bcol == AMBER_BRIGHT else MINT, bold=True)
        _add_textbox(s12, 0.98, cy + 0.49, 11.2, 0.48, cdesc, size=10, color=RGBColor(0xE2, 0xE8, 0xF0), line_spacing=1.16)

    _add_textbox(
        s12, 0.72, 6.02, 11.81, 0.42,
        "Terima Kasih — Mohon Masukan & Saran untuk Finalisasi Paper IEEE",
        size=16, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
    )
    _add_textbox(
        s12, 0.72, 6.46, 11.81, 0.30,
        "[Nomor Kelompok]   •   [Nama Anggota 1 / NIM], [Nama Anggota 2 / NIM], [Nama Anggota 3 / NIM]",
        size=10, color=TXT_LIGHT, align=PP_ALIGN.CENTER,
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved {TOTAL_SLIDES}-slide presentation to {OUT_PPTX}")
    return OUT_PPTX


if __name__ == "__main__":
    build_presentation()
