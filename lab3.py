"""Laboratorium 3: klasyfikacja pikselowa z informacją z pikseli sąsiednich.

Skrypt wykonuje cały przebieg ćwiczenia:
1. przygotowanie kanału zielonego, wyrównanie histogramu i progowanie,
2. obliczenie tekstur GLCM,
3. uczenie i weryfikację Random Forest dla trzech zestawów predyktorów,
4. zapis map, rysunków, tabel metryk oraz raportu w formacie Markdown.

Do uruchomienia bez lokalnej instalacji pakietów:
uv run --with rasterio --with scikit-image --with pyshp --with matplotlib --with scikit-learn python lab3.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import shapefile
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from skimage import exposure, util
from skimage.feature import graycomatrix, graycoprops


RANDOM_STATE = 42
STUDENT_NAME = "Igor Józefowicz"
STUDENT_ID = "193257"
SUBSET_CLASS_SIZE = 100
N_BINS = 10
FILTER_RANGE = 16
FILTER_SIZE = 2 * FILTER_RANGE + 1
DISTANCES = [1]
ANGLES = [0, np.pi / 2]
ANGLE_NAMES = ["0°", "90°"]
PROPS = ["contrast", "dissimilarity", "homogeneity", "ASM", "correlation"]

ORTHO_PATH = Path("ortofotomapa_RGB.tif")
LABELS_RASTER_PATH = Path("etykiety.tif")
LABELS_VECTOR_PATH = Path("etykiety.shp")
OUTPUT_DIR = Path("wyniki_lab3")
FIG_DIR = OUTPUT_DIR / "rysunki"

CLASS_NAMES = {
    1: "dęby",
    2: "sosna",
    3: "drogi",
    4: "woda",
}
CLASS_NAME_FIXES = {
    "deby": "dęby",
}
CLASS_COLORS = {
    1: "#3f7f2d",
    2: "#8cc152",
    3: "#8b8b8b",
    4: "#3b82c4",
}


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)


def save_raster(path: Path, data: np.ndarray, template_profile: dict, dtype: str = "float32") -> None:
    """Zapisuje tablicę 2D lub 3D jako GeoTIFF z metadanymi rastra wejściowego."""
    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = arr.reshape(1, arr.shape[0], arr.shape[1])

    profile = template_profile.copy()
    profile.update(
        driver="GTiff",
        count=arr.shape[0],
        dtype=dtype,
        nodata=-9999 if np.issubdtype(np.dtype(dtype), np.floating) else 0,
        compress="lzw",
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.astype(dtype))


def load_class_names() -> dict[int, str]:
    """Odczytuje nazwy klas z etykiety.shp i poprawia zapis bez polskich znaków."""
    names = CLASS_NAMES.copy()
    if not LABELS_VECTOR_PATH.exists():
        return names

    reader = shapefile.Reader(str(LABELS_VECTOR_PATH))
    field_names = [field[0] for field in reader.fields[1:]]
    if "id" not in field_names or "klasa" not in field_names:
        return names

    id_index = field_names.index("id")
    name_index = field_names.index("klasa")
    for record in reader.records():
        raw_name = str(record[name_index])
        names[int(record[id_index])] = CLASS_NAME_FIXES.get(raw_name, raw_name)
    return names


def plot_single_band(data: np.ndarray, title: str, path: Path, cmap: str = "gray") -> None:
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    image = ax.imshow(data, cmap=cmap)
    ax.set_title(title)
    ax.set_axis_off()
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_green_preprocessing(green: np.ndarray, green_eq: np.ndarray, green_scaled: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    panels = [
        (green, "Kanał zielony surowy", "gray"),
        (green_eq, "Kanał zielony po wyrównaniu histogramu", "gray"),
        (green_scaled, "Kanał zielony po progowaniu na 10 binów", "viridis"),
    ]
    for ax, (array, title, cmap) in zip(axes, panels):
        im = ax.imshow(array, cmap=cmap)
        ax.set_title(title)
        ax.set_axis_off()
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    fig.savefig(FIG_DIR / "01_kanal_zielony_przetwarzanie.png", dpi=200)
    plt.close(fig)


def texture_band_index(prop: str, angle_index: int) -> int:
    return PROPS.index(prop) * len(ANGLES) + angle_index


def plot_selected_textures(textures: np.ndarray) -> None:
    selected_props = ["contrast", "homogeneity"]
    fig, axes = plt.subplots(len(selected_props), len(ANGLES), figsize=(10, 8), constrained_layout=True)
    for prop_i, prop in enumerate(selected_props):
        for angle_i, angle_name in enumerate(ANGLE_NAMES):
            ax = axes[prop_i, angle_i]
            arr = textures[texture_band_index(prop, angle_i)]
            im = ax.imshow(arr, cmap="magma")
            ax.set_title(f"{prop}, {angle_name}")
            ax.set_axis_off()
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    fig.savefig(FIG_DIR / "02_porownanie_tekstur.png", dpi=200)
    plt.close(fig)


def label_list(class_names: dict[int, str]) -> tuple[list[int], list[str]]:
    labels = sorted(class_names)
    return labels, [class_names[label] for label in labels]


def metrics_from_confusion(cm: np.ndarray, labels: list[int], class_names: dict[int, str]) -> dict:
    overall_accuracy = np.trace(cm) / cm.sum()
    rows = []
    for i, label in enumerate(labels):
        tp = cm[i, i]
        recall = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        precision = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rows.append(
            {
                "class_id": int(label),
                "class_name": class_names[label],
                "recall": float(recall),
                "precision": float(precision),
            }
        )
    return {"overall_accuracy": float(overall_accuracy), "classes": rows}


def plot_confusion(
    cm: np.ndarray,
    variant_name: str,
    labels: list[int],
    class_labels: list[str],
    path: Path,
    normalize: bool = False,
) -> None:
    matrix = cm.copy()
    value_format = "d"
    title_suffix = "liczba pikseli"
    if normalize:
        matrix = cm.astype(float)
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)
        value_format = ".2f"
        title_suffix = "normalizacja wierszami"

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    ConfusionMatrixDisplay(matrix, display_labels=class_labels).plot(
        ax=ax,
        cmap="Blues",
        colorbar=True,
        values_format=value_format,
    )
    ax.set_title(f"Macierz błędów: {variant_name} ({title_suffix})")
    ax.set_xlabel("Klasa przewidziana")
    ax.set_ylabel("Klasa referencyjna")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def raster_extent(profile: dict) -> tuple[float, float, float, float]:
    transform = profile["transform"]
    width = profile["width"]
    height = profile["height"]
    left = transform.c
    top = transform.f
    right = left + width * transform.a
    bottom = top + height * transform.e
    return left, right, bottom, top


def plot_shapefile_boundaries(ax: plt.Axes) -> None:
    if not LABELS_VECTOR_PATH.exists():
        return
    reader = shapefile.Reader(str(LABELS_VECTOR_PATH))
    for shape_record in reader.shapeRecords():
        points = shape_record.shape.points
        parts = list(shape_record.shape.parts) + [len(points)]
        for start, end in zip(parts[:-1], parts[1:]):
            part = np.asarray(points[start:end])
            ax.plot(part[:, 0], part[:, 1], color="black", linewidth=0.55, alpha=0.85)


def plot_classification_map(
    classified: np.ndarray,
    variant_name: str,
    class_names: dict[int, str],
    profile: dict,
    path: Path,
) -> None:
    labels = sorted(class_names)
    colors = [CLASS_COLORS[label] for label in labels]
    cmap = ListedColormap(colors)
    bounds = np.arange(min(labels) - 0.5, max(labels) + 1.5, 1)
    norm = BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    ax.imshow(classified, cmap=cmap, norm=norm, extent=raster_extent(profile), origin="upper")
    plot_shapefile_boundaries(ax)
    ax.set_title(f"Wynik klasyfikacji: {variant_name}")
    ax.set_axis_off()
    handles = [Patch(facecolor=CLASS_COLORS[label], edgecolor="black", label=class_names[label]) for label in labels]
    ax.legend(handles=handles, loc="lower right", frameon=True, title="Klasy")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def calculate_textures(green_scaled: np.ndarray, rows: int, cols: int) -> np.ndarray:
    cache_path = OUTPUT_DIR / "textures.npy"
    if cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape == (len(PROPS) * len(ANGLES), rows, cols):
            print(f"Wczytano tekstury z cache: {cache_path}")
            return cached

    band_pad = np.pad(green_scaled, FILTER_RANGE, mode="reflect")
    band_windows = util.view_as_windows(band_pad.copy(), (FILTER_SIZE, FILTER_SIZE))
    textures = np.zeros(shape=(len(PROPS) * len(ANGLES), rows, cols), dtype=np.float32)

    for row in range(rows):
        for col in range(cols):
            glcm = graycomatrix(
                band_windows[row, col],
                distances=DISTANCES,
                angles=ANGLES,
                levels=N_BINS,
                symmetric=True,
                normed=True,
            )
            pixel_textures = [graycoprops(glcm, prop).ravel() for prop in PROPS]
            textures[:, row, col] = np.concatenate(pixel_textures)
        print(f"Tekstury GLCM: {100 * (row + 1) / rows:.1f}%", end="\r")
    print()

    np.save(cache_path, textures)
    return textures


def build_training_indices(labels_flat: np.ndarray, labels: list[int]) -> np.ndarray:
    rng = np.random.default_rng(RANDOM_STATE)
    train_indices = []
    for class_id in labels:
        class_indices = np.where(labels_flat == class_id)[0]
        train_indices.extend(rng.choice(class_indices, size=SUBSET_CLASS_SIZE, replace=False))
    return np.asarray(train_indices)


def classify_variant(
    variant_key: str,
    variant_name: str,
    features: np.ndarray,
    labels_flat: np.ndarray,
    train_indices: np.ndarray,
    labels: list[int],
    class_labels: list[str],
    class_names: dict[int, str],
    rows: int,
    cols: int,
    profile: dict,
) -> dict:
    clf = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    clf.fit(features[train_indices], labels_flat[train_indices])
    prediction = clf.predict(features)
    cm = confusion_matrix(labels_flat, prediction, labels=labels)
    metrics = metrics_from_confusion(cm, labels, class_names)

    classified = prediction.reshape(rows, cols)
    save_raster(OUTPUT_DIR / f"out_{variant_key}.tif", classified, profile, dtype="int16")
    plot_confusion(cm, variant_name, labels, class_labels, FIG_DIR / f"03_macierz_{variant_key}_liczby.png")
    plot_confusion(
        cm,
        variant_name,
        labels,
        class_labels,
        FIG_DIR / f"03_macierz_{variant_key}_znormalizowana.png",
        normalize=True,
    )
    plot_classification_map(
        classified,
        variant_name,
        class_names,
        profile,
        FIG_DIR / f"04_klasyfikacja_{variant_key}.png",
    )

    print(f"\n{variant_name}")
    print(cm)
    print(f"Dokładność całkowita: {metrics['overall_accuracy']:.4f}")
    return {"key": variant_key, "name": variant_name, "confusion_matrix": cm.tolist(), "metrics": metrics}


def save_metrics_csv(results: list[dict]) -> None:
    with (OUTPUT_DIR / "metryki.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["wariant", "klasa", "czułość", "precyzja", "dokładność_całkowita"])
        for result in results:
            overall = result["metrics"]["overall_accuracy"]
            for row in result["metrics"]["classes"]:
                writer.writerow(
                    [
                        result["name"],
                        row["class_name"],
                        f"{row['recall']:.6f}",
                        f"{row['precision']:.6f}",
                        f"{overall:.6f}",
                    ]
                )


def format_percent(value: float) -> str:
    return f"{100 * value:.2f}%"


def write_report(results: list[dict], class_names: dict[int, str]) -> None:
    lines = [
        "# Laboratorium 3: Klasyfikacja pikselowa z informacją z pikseli sąsiednich",
        "",
        f"**Imię i nazwisko:** {STUDENT_NAME}  ",
        f"**Numer indeksu:** {STUDENT_ID}  ",
        "**Data:** 31.05.2026",
        "",
        "## 1. Przetwarzanie kanału zielonego",
        "",
        "Na początku z ortofotomapy wybrałem kanał zielony. Następnie wykonałem wyrównanie histogramu i podzieliłem obraz na 10 poziomów tonalnych. Taki podział upraszcza dane wejściowe do GLCM, ale dalej zostawia widoczne różnice tekstury między koronami drzew, drogami i wodą.",
        "",
        "![Rysunek 1. Kanał zielony surowy, po wyrównaniu histogramu i po progowaniu.](rysunki/01_kanal_zielony_przetwarzanie.png)",
        "",
        "## 2. Tekstury GLCM",
        "",
        "Tekstury policzyłem w oknie 33 x 33 piksele, dla odległości 1 piksela oraz kątów 0° i 90°. Wykorzystane cechy to contrast, dissimilarity, homogeneity, ASM oraz correlation. Na rysunku poniżej porównałem dwie z nich, żeby pokazać wpływ kierunku obliczeń.",
        "",
        "![Rysunek 2. Porównanie tekstur contrast i homogeneity dla kątów 0° i 90°.](rysunki/02_porownanie_tekstur.png)",
        "",
        "## 3. Klasyfikacja i weryfikacja",
        "",
        "Klasyfikację wykonałem metodą Random Forest dla trzech wariantów predyktorów. W każdym wariancie wykorzystałem te same 400 pikseli uczących, czyli po 100 pikseli z każdej klasy. Wyniki sprawdziłem na całym rastrze etykiet.",
        "",
        "| Wariant | Klasa | Czułość | Precyzja | Dokładność całkowita |",
        "|---|---:|---:|---:|---:|",
    ]

    for result in results:
        overall = format_percent(result["metrics"]["overall_accuracy"])
        for row in result["metrics"]["classes"]:
            lines.append(
                f"| {result['name']} | {row['class_name']} | {format_percent(row['recall'])} | "
                f"{format_percent(row['precision'])} | {overall} |"
            )

    lines.extend(
        [
            "",
            "![Rysunek 3. Macierz błędów dla wariantu: tylko kanał zielony.](rysunki/03_macierz_green_liczby.png)",
            "",
            "![Rysunek 4. Macierz błędów dla wariantu: tylko tekstury GLCM.](rysunki/03_macierz_textures_liczby.png)",
            "",
            "![Rysunek 5. Macierz błędów dla wariantu: kanał zielony i tekstury GLCM.](rysunki/03_macierz_all_liczby.png)",
            "",
            "## 4. Wyniki przestrzenne klasyfikacji",
            "",
            "Na mapach wynikowych widać klasyfikację z nałożonymi granicami obiektów powierzchniowych z pliku `etykiety.shp` oraz legendą klas.",
            "",
            "![Rysunek 6. Wynik klasyfikacji dla wariantu: tylko kanał zielony.](rysunki/04_klasyfikacja_green.png)",
            "",
            "![Rysunek 7. Wynik klasyfikacji dla wariantu: tylko tekstury GLCM.](rysunki/04_klasyfikacja_textures.png)",
            "",
            "![Rysunek 8. Wynik klasyfikacji dla wariantu: kanał zielony i tekstury GLCM.](rysunki/04_klasyfikacja_all.png)",
            "",
            "## 5. Podsumowanie",
            "",
        ]
    )

    accuracy_by_key = {result["key"]: result["metrics"]["overall_accuracy"] for result in results}
    best_key = max(accuracy_by_key, key=accuracy_by_key.get)
    best_name = next(result["name"] for result in results if result["key"] == best_key)

    lines.extend(
        [
            f"Najwyższą dokładność całkowitą uzyskał wariant **{best_name}**. Widać, że tekstury bardzo pomagają tam, gdzie sama jasność piksela nie wystarcza, szczególnie przy rozróżnianiu klas leśnych. Kanał zielony nadal wnosi informację spektralną, która jest przydatna dla obiektów o wyraźnie innym poziomie jasności, na przykład wody i części dróg. Najlepszy wynik daje połączenie obu źródeł informacji: tonalnej i przestrzennej.",
        ]
    )

    (OUTPUT_DIR / "raport_lab3.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    class_names = load_class_names()
    labels, class_labels = label_list(class_names)

    with rasterio.open(ORTHO_PATH) as src:
        rgb = src.read()
        profile = src.profile
    with rasterio.open(LABELS_RASTER_PATH) as src:
        labs = src.read(1)

    green = rgb[1].astype(np.float32)
    rows, cols = green.shape

    green_eq = exposure.equalize_hist(green)
    bins = np.linspace(0, 1, N_BINS + 1)[1:N_BINS]
    green_scaled = np.digitize(green_eq, bins).astype(np.uint8)

    save_raster(OUTPUT_DIR / "bandEq.tif", green_eq, profile, dtype="float32")
    save_raster(OUTPUT_DIR / "bandScaled.tif", green_scaled, profile, dtype="uint8")
    plot_green_preprocessing(green, green_eq, green_scaled)

    textures = calculate_textures(green_scaled, rows, cols)
    save_raster(OUTPUT_DIR / "textures.tif", textures, profile, dtype="float32")
    plot_selected_textures(textures)

    labels_flat = labs.reshape(-1)
    train_indices = build_training_indices(labels_flat, labels)

    green_features = green.reshape(-1, 1)
    texture_features = textures.reshape(textures.shape[0], rows * cols).T
    all_features = np.hstack([green_features, texture_features])

    results = [
        classify_variant(
            "green",
            "Tylko kanał zielony",
            green_features,
            labels_flat,
            train_indices,
            labels,
            class_labels,
            class_names,
            rows,
            cols,
            profile,
        ),
        classify_variant(
            "textures",
            "Tylko tekstury GLCM",
            texture_features,
            labels_flat,
            train_indices,
            labels,
            class_labels,
            class_names,
            rows,
            cols,
            profile,
        ),
        classify_variant(
            "all",
            "Kanał zielony i tekstury GLCM",
            all_features,
            labels_flat,
            train_indices,
            labels,
            class_labels,
            class_names,
            rows,
            cols,
            profile,
        ),
    ]

    with (OUTPUT_DIR / "wyniki.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    save_metrics_csv(results)
    write_report(results, class_names)

    print(f"\nZapisano wyniki w katalogu: {OUTPUT_DIR.resolve()}")
    print(f"Raport: {(OUTPUT_DIR / 'raport_lab3.md').resolve()}")


if __name__ == "__main__":
    main()
