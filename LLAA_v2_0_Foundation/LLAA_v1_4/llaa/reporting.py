from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from datetime import datetime


MEASUREMENTS = [
    ("HKA", "HKA_included_angle_deg", "Mechanical hip–knee–ankle included angle (°)", "Near 180°"),
    ("HKA dev.", "Mechanical_TFA_deviation_deg", "Deviation from straight mechanical alignment (°)", "Near 0°; + varus / − valgus"),
    ("aTFA", "aTFA_lateral_deg", "Anatomical tibiofemoral angle, lateral (°)", "173–175°"),
    ("aMFA", "aMFA_deg", "Anatomical–mechanical femoral angle (°)", "6 ± 1°"),
    ("mLDFA", "mLDFA_deg", "Mechanical lateral distal femoral angle (°)", "87 ± 3°"),
    ("mMPTA", "mMPTA_deg", "Mechanical medial proximal tibial angle (°)", "87 ± 3°"),
    ("aLDFA", "aLDFA_deg", "Anatomical lateral distal femoral angle (°)", "81 ± 2°"),
    ("aMPTA", "aMPTA_deg", "Anatomical medial proximal tibial angle (°)", "87 ± 3°"),
    ("JLCA", "JLCA_signed_deg", "Joint line convergence angle (°)", "0–1° medial convergence; + medial / − lateral"),
    ("MAD", "MAD_signed_mm", "Mechanical axis deviation from tibial joint-line center (mm)", "+ medial / − lateral; perpendicular offset"),
    ("FL", "Femoral_length_mm", "Femoral segment length (mm)", "—"),
    ("TL", "Tibial_length_mm", "Tibial segment length (mm)", "—"),
]

ABBREVIATIONS = [
    ("HKA", "Hip–knee–ankle angle"),
    ("HKA dev.", "Mechanical tibiofemoral deviation from a straight 180° alignment"),
    ("aTFA", "Anatomical tibiofemoral angle"),
    ("aMFA", "Anatomical–mechanical femoral angle"),
    ("mLDFA", "Mechanical lateral distal femoral angle"),
    ("mMPTA", "Mechanical medial proximal tibial angle"),
    ("aLDFA", "Anatomical lateral distal femoral angle"),
    ("aMPTA", "Anatomical medial proximal tibial angle"),
    ("JLCA", "Joint line convergence angle"),
    ("MAD", "Mechanical axis deviation"),
    ("FL", "Femoral length"),
    ("TL", "Tibial length"),
]


def _set_cell_font(cell, size=9, bold=False):
    for paragraph in cell.paragraphs:
        for run in paragraph.runs:
            run.font.size = Pt(size)
            run.bold = bold


def export_docx(path, results, image_path=None):
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(.55)
    section.bottom_margin = Inches(.55)
    section.left_margin = Inches(.6)
    section.right_margin = Inches(.6)

    heading = doc.add_heading("LOWER LIMB ALIGNMENT ANALYSIS", 0)
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = doc.add_paragraph("Bilateral standing long-leg AP radiograph")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Generated: " + datetime.now().strftime("%Y-%m-%d %H:%M"))

    for side in ("Right", "Left"):
        doc.add_heading(side + " lower limb", level=1)
        data = results.get(side, {})
        table = doc.add_table(rows=1, cols=3)
        table.style = "Light Shading Accent 1"
        headers = ("Parameter", "Result", "Reference")
        for cell, value in zip(table.rows[0].cells, headers):
            cell.text = value
            _set_cell_font(cell, 9, True)
        for abbr, key, _full, reference in MEASUREMENTS:
            value = data.get(key)
            cells = table.add_row().cells
            cells[0].text = abbr
            if isinstance(value, (int, float)):
                cells[1].text = (f"{value:+.1f}" if key in
                                 ("MAD_signed_mm", "Mechanical_TFA_deviation_deg", "JLCA_signed_deg")
                                 else f"{value:.1f}")
            else:
                cells[1].text = "Not available"
            cells[2].text = reference
            _set_cell_font(cells[0], 9, True)
            _set_cell_font(cells[1], 9)
            _set_cell_font(cells[2], 8)
        if data.get("missing_landmarks"):
            doc.add_paragraph("Missing landmarks: " + ", ".join(data["missing_landmarks"]))
        if data.get("MAD_note"):
            p = doc.add_paragraph(data["MAD_note"])
            for run in p.runs:
                run.italic = True
                run.font.size = Pt(8)

    doc.add_heading("Abbreviation key", level=1)
    key_table = doc.add_table(rows=1, cols=2)
    key_table.style = "Light Shading Accent 1"
    key_table.rows[0].cells[0].text = "Abbreviation"
    key_table.rows[0].cells[1].text = "Full meaning"
    for cell in key_table.rows[0].cells:
        _set_cell_font(cell, 9, True)
    for abbr, meaning in ABBREVIATIONS:
        cells = key_table.add_row().cells
        cells[0].text = abbr
        cells[1].text = meaning
        _set_cell_font(cells[0], 9, True)
        _set_cell_font(cells[1], 9)

    doc.add_heading("Radiologist review / impression", level=1)
    doc.add_paragraph("[Enter findings and interpretation]")
    doc.add_heading("Technical notes", level=1)
    doc.add_paragraph(
        "MAD is reported only in millimetres when physical calibration is available. "
        "Positive MAD indicates the hip-to-ankle mechanical axis lies medial to the centre " 
        "of the proximal tibial joint line; "
        "negative MAD indicates it is lateral. MAD is the perpendicular offset to that " 
        "joint-line centre, not the interspinous-groove landmark. Mechanical TFA deviation is positive for "
        "varus and negative for valgus. JLCA is positive for medial convergence and negative "
        "for lateral convergence. Medial/lateral orientation is derived from the ordered "
        "medial-to-lateral joint-line endpoints. DICOM row and column PixelSpacing are "
        "applied separately. MAD is withheld without physical calibration."
    )
    doc.add_paragraph(
        "Research prototype only. Verify all landmarks, laterality, limb positioning, "
        "calibration, angle conventions and reference ranges. This software is not a "
        "validated medical device and must not be used as the sole basis for diagnosis "
        "or surgical planning."
    )
    if image_path:
        doc.add_heading("Annotated radiograph", level=1)
        doc.add_picture(image_path, width=Inches(6.2))
    doc.save(path)
