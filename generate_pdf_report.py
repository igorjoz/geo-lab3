"""Generowanie PDF-a ze sprawozdaniem do laboratorium 3."""

from __future__ import annotations

import csv
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


BASE_DIR = Path("wyniki_lab3")
FIG_DIR = BASE_DIR / "rysunki"
OUT_PDF = BASE_DIR / "raport_lab3.pdf"
STUDENT_NAME = "Igor Józefowicz"
STUDENT_ID = "193257"


def register_fonts() -> tuple[str, str]:
    regular_candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibri.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
    ]
    bold_candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/calibrib.ttf"),
        Path("C:/Windows/Fonts/segoeuib.ttf"),
    ]

    regular = next((path for path in regular_candidates if path.exists()), None)
    bold = next((path for path in bold_candidates if path.exists()), regular)
    if regular is None:
        return "Helvetica", "Helvetica-Bold"

    pdfmetrics.registerFont(TTFont("ReportFont", str(regular)))
    pdfmetrics.registerFont(TTFont("ReportFont-Bold", str(bold)))
    pdfmetrics.registerFontFamily("ReportFont", normal="ReportFont", bold="ReportFont-Bold")
    return "ReportFont", "ReportFont-Bold"


FONT_NAME, FONT_BOLD = register_fonts()


def add_page_number(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont(FONT_NAME, 9)
    canvas.setFillColor(colors.grey)
    canvas.drawRightString(A4[0] - 1.5 * cm, 1.0 * cm, f"Strona {doc.page}")
    canvas.restoreState()


def image(path: str, width_cm: float = 17.0) -> Image:
    img = Image(str(FIG_DIR / path))
    img._restrictSize(width_cm * cm, 22.0 * cm)
    return img


def caption(text: str, styles) -> Paragraph:
    return Paragraph(text, styles["Caption"])


def row_value(row: dict[str, str], *keys: str) -> str:
    for key in keys:
        if key in row:
            return row[key]
    raise KeyError(keys[0])


def load_metrics_table() -> list[list[str]]:
    rows = [["Wariant", "Klasa", "Czułość", "Precyzja", "Dokładność całkowita"]]
    with (BASE_DIR / "metryki.csv").open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            recall = float(row_value(row, "czułość", "czulosc"))
            precision = float(row["precyzja"])
            accuracy = float(row_value(row, "dokładność_całkowita", "dokladnosc_calkowita"))
            rows.append(
                [
                    row["wariant"],
                    row["klasa"],
                    f"{100 * recall:.2f}%",
                    f"{100 * precision:.2f}%",
                    f"{100 * accuracy:.2f}%",
                ]
            )
    return rows


def build_pdf() -> None:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="TitleCenter",
            parent=styles["Title"],
            alignment=TA_CENTER,
            fontName=FONT_BOLD,
            fontSize=18,
            leading=23,
            spaceAfter=18,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Section",
            parent=styles["Heading2"],
            fontName=FONT_BOLD,
            fontSize=13,
            leading=16,
            spaceBefore=10,
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyJustify",
            parent=styles["BodyText"],
            alignment=TA_JUSTIFY,
            fontName=FONT_NAME,
            fontSize=10,
            leading=14,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Caption",
            parent=styles["BodyText"],
            alignment=TA_CENTER,
            fontName=FONT_NAME,
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#333333"),
            spaceBefore=5,
            spaceAfter=10,
        )
    )
    styles["BodyText"].fontName = FONT_NAME

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title="Laboratorium 3",
        author=STUDENT_NAME,
    )

    story = []
    story.append(Paragraph("Laboratorium 3: Klasyfikacja pikselowa z informacją z pikseli sąsiednich", styles["TitleCenter"]))
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph(f"<b>Imię i nazwisko:</b> {STUDENT_NAME}", styles["BodyText"]))
    story.append(Paragraph(f"<b>Numer indeksu:</b> {STUDENT_ID}", styles["BodyText"]))
    story.append(Paragraph("<b>Data:</b> 31.05.2026", styles["BodyText"]))
    story.append(Spacer(1, 0.8 * cm))

    story.append(Paragraph("1. Przetwarzanie kanału zielonego", styles["Section"]))
    story.append(
        Paragraph(
            "Na początku z ortofotomapy wybrałem kanał zielony. Następnie wykonałem "
            "wyrównanie histogramu i podzieliłem obraz na 10 poziomów tonalnych. Taki "
            "podział upraszcza dane wejściowe do GLCM, ale dalej zostawia widoczne różnice "
            "tekstury między koronami drzew, drogami i wodą.",
            styles["BodyJustify"],
        )
    )
    story.append(image("01_kanal_zielony_przetwarzanie.png"))
    story.append(caption("Rysunek 1. Kanał zielony surowy, po wyrównaniu histogramu i po progowaniu.", styles))

    story.append(Paragraph("2. Tekstury GLCM", styles["Section"]))
    story.append(
        Paragraph(
            "Tekstury policzyłem w oknie 33 x 33 piksele, dla odległości 1 piksela oraz "
            "kątów 0° i 90°. Wykorzystane cechy to contrast, dissimilarity, homogeneity, "
            "ASM oraz correlation. Na rysunku poniżej porównałem dwie z nich, żeby pokazać "
            "wpływ kierunku obliczeń.",
            styles["BodyJustify"],
        )
    )
    story.append(image("02_porownanie_tekstur.png", 16.0))
    story.append(caption("Rysunek 2. Porównanie tekstur contrast i homogeneity dla kątów 0° i 90°.", styles))

    story.append(PageBreak())
    story.append(Paragraph("3. Klasyfikacja i weryfikacja", styles["Section"]))
    story.append(
        Paragraph(
            "Klasyfikację wykonałem metodą Random Forest dla trzech wariantów predyktorów. "
            "W każdym wariancie wykorzystałem te same 400 pikseli uczących, czyli po 100 "
            "pikseli z każdej klasy. Wyniki sprawdziłem na całym rastrze etykiet.",
            styles["BodyJustify"],
        )
    )

    table = Table(load_metrics_table(), repeatRows=1, colWidths=[4.8 * cm, 2.5 * cm, 2.4 * cm, 2.4 * cm, 3.3 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d9eaf7")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
                ("FONTNAME", (0, 1), (-1, -1), FONT_NAME),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ALIGN", (2, 1), (-1, -1), "RIGHT"),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#808080")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5f5")]),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 0.3 * cm))

    confusion_images = [
        ("03_macierz_green_liczby.png", "Rysunek 3. Macierz błędów dla wariantu: tylko kanał zielony."),
        ("03_macierz_textures_liczby.png", "Rysunek 4. Macierz błędów dla wariantu: tylko tekstury GLCM."),
        ("03_macierz_all_liczby.png", "Rysunek 5. Macierz błędów dla wariantu: kanał zielony i tekstury GLCM."),
    ]
    for file_name, text in confusion_images:
        story.append(image(file_name, 12.2))
        story.append(caption(text, styles))

    story.append(PageBreak())
    story.append(Paragraph("4. Wyniki przestrzenne klasyfikacji", styles["Section"]))
    story.append(
        Paragraph(
            "Na mapach wynikowych widać klasyfikację z nałożonymi granicami obiektów powierzchniowych "
            "z pliku etykiety.shp oraz legendą klas.",
            styles["BodyJustify"],
        )
    )

    maps = [
        ("04_klasyfikacja_green.png", "Rysunek 6. Wynik klasyfikacji dla wariantu: tylko kanał zielony."),
        ("04_klasyfikacja_textures.png", "Rysunek 7. Wynik klasyfikacji dla wariantu: tylko tekstury GLCM."),
        ("04_klasyfikacja_all.png", "Rysunek 8. Wynik klasyfikacji dla wariantu: kanał zielony i tekstury GLCM."),
    ]
    for file_name, text in maps:
        story.append(image(file_name, 16.0))
        story.append(caption(text, styles))

    story.append(Paragraph("5. Podsumowanie", styles["Section"]))
    story.append(
        Paragraph(
            "Najwyższą dokładność całkowitą uzyskał wariant kanał zielony i tekstury "
            "GLCM. Widać, że tekstury bardzo pomagają tam, gdzie sama jasność piksela "
            "nie wystarcza, szczególnie przy rozróżnianiu klas leśnych. Kanał zielony "
            "nadal wnosi informację spektralną, która jest przydatna dla obiektów o "
            "wyraźnie innym poziomie jasności, na przykład wody i części dróg. Najlepszy "
            "wynik daje połączenie obu źródeł informacji: tonalnej i przestrzennej.",
            styles["BodyJustify"],
        )
    )
    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)


if __name__ == "__main__":
    build_pdf()
    print(OUT_PDF.resolve())
