from __future__ import annotations

import hashlib
import heapq
import html
import itertools
from math import asin, cos, isfinite, radians, sin, sqrt
from io import BytesIO
from pathlib import Path
import re
from typing import Any

import joblib
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


MODEL_PATH = Path(__file__).with_name("model_kmeans_beras_konsel.joblib")
ROUTE_GRAPH_PATH = Path(__file__).with_name("graf_ucs_konsel.joblib")
FEATURES_DEFAULT = [
    "Produksi GKG (Ton)",
    "Stok Awal Gudang (Ton)",
    "Surplus/Defisit Beras (Ton)",
]
DEFAULT_COLORS = {0: "#257de0", 1: "#f47230", 2: "#00b894"}
EARTH_RADIUS_KM = 6371.0088
INPUT_KEYS = {
    "P2": "parameter_p2",
    "P3": "parameter_p3",
    "P4": "parameter_p4",
}

st.set_page_config(
    page_title="Neraca Beras Konawe Selatan",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_model(path: str) -> dict[str, Any]:
    loaded = joblib.load(path)
    if not isinstance(loaded, dict):
        raise ValueError("Artefak model harus berupa dictionary.")
    required = {
        "k",
        "fitur",
        "kolom_excel",
        "parameter_konversi",
        "imputer",
        "scaler",
        "kmeans",
        "pca",
        "centroid_asli",
        "centroid_std",
        "label_klaster",
        "narasi_klaster",
        "silhouette_global",
        "silhouette_per_klaster",
        "warna_klaster",
        "data_latih_ref",
        "data_uji_default",
    }
    missing = required.difference(loaded)
    if missing:
        raise ValueError(f"Artefak model tidak memiliki key: {', '.join(sorted(missing))}")

    imputer = loaded["imputer"]
    if not hasattr(imputer, "_fill_dtype"):
        imputer._fill_dtype = getattr(
            imputer,
            "_fit_dtype",
            imputer.statistics_.dtype,
        )
    if not hasattr(imputer, "_fit_dtype"):
        imputer._fit_dtype = imputer._fill_dtype
    return loaded


def parse_indonesian_number(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)

    text = str(value).strip().replace("\u00a0", "").replace(" ", "")
    if not text or text.lower() in {"nan", "none", "-"}:
        return np.nan
    if "," in text and "." in text:
        text = text.replace(".", "").replace(",", ".")
    elif "," in text:
        text = text.replace(",", ".")
    elif re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", text):
        text = text.replace(".", "")
    try:
        return float(text)
    except ValueError:
        return np.nan


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result.columns = [" ".join(str(column).split()) for column in result.columns]
    return result


def cluster_identifier(value: Any, position: int, n_clusters: int) -> int:
    try:
        identifier = int(value)
    except (TypeError, ValueError):
        identifier = position
    if identifier not in range(n_clusters):
        identifier = position
    return identifier


def centroid_lookup(model: dict[str, Any]) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    source = model["centroid_asli"]
    for position, (index, row) in enumerate(source.iterrows()):
        cluster = cluster_identifier(index, position, int(model["k"]))
        result[cluster] = {
            feature: parse_indonesian_number(row.get(feature, np.nan))
            for feature in model["fitur"]
        }
        result[cluster]["Interpretasi"] = str(row.get("Interpretasi", ""))
    return result


def compute_features(
    frame: pd.DataFrame,
    columns: dict[str, str],
    parameters: dict[str, float],
) -> pd.DataFrame:
    result = normalize_columns(frame)
    required = {
        "produksi GKG": columns["gkg"],
        "stok awal": columns["stok"],
        "jumlah penduduk": columns["penduduk"],
    }
    missing = [label for label, column in required.items() if column not in result.columns]
    if missing:
        raise ValueError(
            "Kolom sumber wajib tidak ditemukan: "
            + ", ".join(f"{label} ({required[label]})" for label in missing)
        )

    produksi = result[columns["gkg"]].map(parse_indonesian_number)
    stok = result[columns["stok"]].map(parse_indonesian_number)
    penduduk = result[columns["penduduk"]].map(parse_indonesian_number)
    bruto = produksi * parameters["P2"]
    susut = bruto * parameters["P3"]
    result[FEATURES_DEFAULT[0]] = produksi
    result[FEATURES_DEFAULT[1]] = stok
    result[FEATURES_DEFAULT[2]] = bruto - susut + stok - (penduduk * parameters["P4"] / 1000)
    return result


def predict_frame(frame: pd.DataFrame, model: dict[str, Any]) -> pd.DataFrame:
    features = list(model["fitur"])
    missing = [feature for feature in features if feature not in frame.columns]
    if missing:
        raise ValueError(f"Fitur model tidak ditemukan: {', '.join(missing)}")

    x_imputed = model["imputer"].transform(frame[features])
    x_scaled = model["scaler"].transform(x_imputed)
    clusters = model["kmeans"].predict(x_scaled)
    pca_2d = model["pca"].transform(x_scaled)

    result = frame.copy()
    result["Klaster"] = clusters.astype(int)
    result["Label Klaster"] = result["Klaster"].map(model["label_klaster"])
    result["PCA 1"] = pca_2d[:, 0]
    result["PCA 2"] = pca_2d[:, 1]
    return result


def get_parameters(model: dict[str, Any]) -> dict[str, float]:
    raw = model["parameter_konversi"]
    return {
        key: parse_indonesian_number(raw[key])
        for key in ("P2", "P3", "P4")
    }


def read_excel_parameters(contents: bytes) -> dict[str, float]:
    workbook = pd.ExcelFile(BytesIO(contents))
    if "Parameter_Konversi" not in workbook.sheet_names:
        return {}
    table = pd.read_excel(workbook, sheet_name="Parameter_Konversi", header=4)
    table = normalize_columns(table)
    updates: dict[str, float] = {}
    for key in ("P2", "P3", "P4"):
        matching_column = next(
            (column for column in table.columns if str(column).strip().upper() == key),
            None,
        )
        if matching_column is not None:
            values = table[matching_column].dropna()
            if not values.empty:
                parsed = parse_indonesian_number(values.iloc[0])
                if pd.notna(parsed):
                    updates[key] = parsed
    for row in table.itertuples(index=False, name=None):
        values = list(row)
        normalized = [str(value).strip().upper() if not pd.isna(value) else "" for value in values]
        for key in ("P2", "P3", "P4"):
            if key in updates:
                continue
            for index, value in enumerate(normalized):
                if value == key:
                    for candidate in values[index + 1 :]:
                        parsed = parse_indonesian_number(candidate)
                        if pd.notna(parsed):
                            updates[key] = parsed
                            break
                    if key in updates:
                        break
    return updates


def read_uploaded_data(contents: bytes, columns: dict[str, str]) -> pd.DataFrame:
    workbook = pd.ExcelFile(BytesIO(contents))
    if "Kompilasi_Neraca_Beras" not in workbook.sheet_names:
        raise ValueError("Sheet 'Kompilasi_Neraca_Beras' tidak ditemukan.")
    frame = pd.read_excel(workbook, sheet_name="Kompilasi_Neraca_Beras", header=4)
    frame = normalize_columns(frame)
    code_column = columns["kode"]
    if code_column not in frame.columns:
        raise ValueError(f"Kolom kode kecamatan '{code_column}' tidak ditemukan.")
    frame = frame.loc[frame[code_column].notna()].copy()
    frame[code_column] = frame[code_column].astype(str).str.strip()
    frame = frame.loc[frame[code_column].ne("")].copy()
    if frame.empty:
        raise ValueError("Sheet tidak berisi baris kecamatan setelah baris TOTAL dihapus.")
    return frame.reset_index(drop=True)


def make_training_frame(model: dict[str, Any]) -> pd.DataFrame:
    training = normalize_columns(model["data_latih_ref"])
    features = list(model["fitur"])
    missing = [feature for feature in features if feature not in training.columns]
    if missing:
        raise ValueError(
            "Fitur pada data_latih_ref tidak lengkap: " + ", ".join(missing)
        )
    training = training.copy()
    for feature in features:
        training[feature] = training[feature].map(parse_indonesian_number)

    x_imputed = model["imputer"].transform(training[features])
    x_scaled = model["scaler"].transform(x_imputed)
    training["Klaster"] = model["kmeans"].predict(x_scaled)
    training["PCA 1"], training["PCA 2"] = model["pca"].transform(x_scaled).T
    return training


def format_id(value: Any, decimals: int = 2) -> str:
    if pd.isna(value):
        return "Tidak tersedia"
    formatted = f"{float(value):,.{decimals}f}"
    return formatted.replace(",", "_").replace(".", ",").replace("_", ".")


def add_distribution_role(
    frame: pd.DataFrame, model: dict[str, Any]
) -> pd.DataFrame:
    centers = centroid_lookup(model)
    surplus_feature = model["fitur"][2]
    stock_feature = model["fitur"][1]
    cluster_ids = sorted(centers)
    surplus_values = {cluster: centers[cluster][surplus_feature] for cluster in cluster_ids}
    positive = [
        cluster
        for cluster in cluster_ids
        if pd.notna(surplus_values[cluster]) and surplus_values[cluster] > 0
    ]
    primary = None
    if positive:
        stocks = [centers[cluster][stock_feature] for cluster in cluster_ids]
        median_stock = float(np.nanmedian(stocks)) if not np.isnan(stocks).all() else -np.inf
        high_stock_surplus = [
            cluster
            for cluster in positive
            if pd.notna(centers[cluster][stock_feature])
            and centers[cluster][stock_feature] >= median_stock
        ]
        candidates = high_stock_surplus or positive
        primary = max(candidates, key=lambda cluster: surplus_values[cluster])

    def role(cluster: int) -> str:
        surplus = surplus_values.get(cluster, np.nan)
        if pd.isna(surplus) or surplus <= 0:
            return "Tujuan Distribusi (Defisit)"
        if cluster == primary:
            return "Pemasok Utama (Surplus Tinggi)"
        return "Pemasok Pendukung (Surplus)"

    result = frame.copy()
    result["Peran Distribusi"] = result["Klaster"].map(role)
    return result


def build_excel_report(
    results: pd.DataFrame, model: dict[str, Any]
) -> bytes:
    features = list(model["fitur"])
    label_lookup = model["label_klaster"]
    color_lookup = model.get("warna_klaster", DEFAULT_COLORS)
    export_columns = [
        column
        for column in [
            model["kolom_excel"].get("kode"),
            model["kolom_excel"].get("nama"),
            model["kolom_excel"].get("luas"),
            model["kolom_excel"].get("gkg"),
            model["kolom_excel"].get("stok"),
            model["kolom_excel"].get("penduduk"),
            *features,
            "Klaster",
            "Label Klaster",
            "Peran Distribusi",
        ]
        if column and column in results.columns
    ]
    detail = results[export_columns].copy()
    detail = detail.rename(
        columns={
            model["kolom_excel"].get("kode", ""): "Kode Kecamatan",
            model["kolom_excel"].get("nama", ""): "Nama Kecamatan",
        }
    )

    rekap_rows = []
    for cluster in range(int(model["k"])):
        subset = results.loc[results["Klaster"] == cluster]
        rekap_rows.append(
            {
                "Klaster": cluster,
                "Label Klaster": label_lookup.get(cluster, f"Klaster {cluster}"),
                "Jumlah Kecamatan": len(subset),
                "Persentase (%)": len(subset) / len(results) * 100 if len(results) else 0,
                "Total Surplus/Defisit (Ton)": subset[features[2]].sum(min_count=1),
                "Rata-rata Surplus/Defisit (Ton)": subset[features[2]].mean(),
                "Peran Distribusi": (
                    subset["Peran Distribusi"].mode().iloc[0]
                    if not subset["Peran Distribusi"].mode().empty
                    else "Tidak tersedia"
                ),
            }
        )
    summary = pd.DataFrame(rekap_rows)

    standardized = model["centroid_std"].copy().reset_index(drop=True)
    centroid_rows = []
    centers = centroid_lookup(model)
    for cluster in range(int(model["k"])):
        row: dict[str, Any] = {
            "Klaster": cluster,
            "Label Klaster": label_lookup.get(cluster, f"Klaster {cluster}"),
        }
        for feature in features:
            row[f"{feature} (Ton)"] = centers.get(cluster, {}).get(feature, np.nan)
        row["Interpretasi"] = centers.get(cluster, {}).get("Interpretasi", "")
        std_row = standardized.iloc[cluster] if cluster < len(standardized) else pd.Series(dtype=object)
        for feature in features:
            row[f"{feature} (Z-Score)"] = parse_indonesian_number(
                std_row.get(feature, np.nan)
            )
        centroid_rows.append(row)
    centroids = pd.DataFrame(centroid_rows)

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        detail.to_excel(writer, sheet_name="Klaster_Konsel", index=False)
        summary.to_excel(writer, sheet_name="Rekap_Per_Klaster", index=False)
        centroids.to_excel(writer, sheet_name="Centroid_Model", index=False)

        workbook = writer.book
        header_fill = PatternFill("solid", fgColor="17365D")
        header_font = Font(color="FFFFFF", bold=True)
        for sheet_name in workbook.sheetnames:
            sheet = workbook[sheet_name]
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            for column_cells in sheet.columns:
                width = max(
                    (len(str(cell.value)) if cell.value is not None else 0)
                    for cell in column_cells
                )
                sheet.column_dimensions[get_column_letter(column_cells[0].column)].width = min(
                    max(width + 2, 12), 42
                )
            if sheet_name == "Klaster_Konsel":
                cluster_column = next(
                    (
                        cell.column
                        for cell in sheet[1]
                        if cell.value == "Klaster"
                    ),
                    None,
                )
                if cluster_column is not None:
                    for row_index in range(2, sheet.max_row + 1):
                        cluster_value = sheet.cell(row_index, cluster_column).value
                        color = color_lookup.get(int(cluster_value), "#FFFFFF")
                        color = color.lstrip("#")
                        color = "".join(
                            f"{(int(color[index : index + 2], 16) + 255) // 2:02X}"
                            for index in (0, 2, 4)
                        )
                        fill = PatternFill(
                            "solid",
                            fgColor=color or "FFFFFF",
                        )
                        for cell in sheet[row_index]:
                            cell.fill = fill
    return output.getvalue()


@st.cache_resource
def load_route_artifact(path: str) -> dict[str, Any]:
    artifact = joblib.load(path)
    if not isinstance(artifact, dict):
        raise ValueError("Artefak graf harus berupa dictionary.")
    required = {
        "graf",
        "k_tetangga",
        "matriks_jarak",
        "koordinat",
        "faktor_heuristik",
        "data_kecamatan",
    }
    missing = required.difference(artifact)
    if missing:
        raise ValueError(
            "Artefak graf tidak memiliki key: " + ", ".join(sorted(missing))
        )
    graph = artifact["graf"]
    if not isinstance(graph, nx.Graph):
        raise TypeError("Key 'graf' harus berisi objek networkx.Graph.")

    coordinates = artifact["koordinat"]
    factor = float(artifact["faktor_heuristik"])
    if not isfinite(factor) or factor < 0:
        raise ValueError("Faktor heuristik A* harus berupa angka non-negatif.")
    missing_coordinates = [node for node in graph if node not in coordinates]
    if missing_coordinates:
        raise ValueError(
            "Koordinat tidak tersedia untuk: " + ", ".join(map(str, missing_coordinates))
        )
    data = artifact["data_kecamatan"]
    required_columns = {"Nama Kecamatan", "Surplus / Defisit (Ton)"}
    if not isinstance(data, pd.DataFrame) or not required_columns.issubset(data.columns):
        raise ValueError(
            "data_kecamatan harus memiliki kolom Nama Kecamatan dan "
            "Surplus / Defisit (Ton)."
        )

    graph = graph.copy()
    graph.graph["koordinat"] = coordinates
    graph.graph["faktor_heuristik"] = factor
    for start, goal, edge_data in graph.edges(data=True):
        _edge_weight(edge_data, start, goal)
    return {**artifact, "graf": graph}


def _edge_weight(edge_data: dict[str, Any], start: Any, goal: Any) -> float:
    if "weight" not in edge_data:
        raise ValueError(f"Sisi {start} | {goal} tidak memiliki atribut weight.")
    try:
        weight = float(edge_data["weight"])
    except (TypeError, ValueError) as error:
        raise ValueError(f"Bobot sisi {start} | {goal} bukan angka.") from error
    if not isfinite(weight) or weight < 0:
        raise ValueError(f"Bobot sisi {start} | {goal} harus non-negatif dan finite.")
    return weight


def haversine_km(
    first: tuple[float, float], second: tuple[float, float]
) -> float:
    latitude_1, longitude_1 = map(radians, first)
    latitude_2, longitude_2 = map(radians, second)
    latitude_delta = latitude_2 - latitude_1
    longitude_delta = longitude_2 - longitude_1
    value = (
        sin(latitude_delta / 2) ** 2
        + cos(latitude_1) * cos(latitude_2) * sin(longitude_delta / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * asin(sqrt(min(1.0, value)))


def _reconstruct_path(predecessors: dict[Any, Any], goal: Any) -> list[Any]:
    path = [goal]
    while path[-1] in predecessors:
        path.append(predecessors[path[-1]])
    path.reverse()
    return path


def ucs(
    graf: nx.Graph, start: Any, goal: Any
) -> tuple[list[Any], float, set[Any]]:
    if start not in graf or goal not in graf:
        raise ValueError("Titik awal dan tujuan harus tersedia di graf.")
    if start == goal:
        return [start], 0.0, {start}

    sequence = itertools.count()
    frontier = [(0.0, next(sequence), start)]
    best_cost = {start: 0.0}
    predecessors: dict[Any, Any] = {}
    checked: set[Any] = set()

    while frontier:
        cost, _, node = heapq.heappop(frontier)
        if cost > best_cost.get(node, float("inf")) or node in checked:
            continue
        checked.add(node)
        if node == goal:
            return _reconstruct_path(predecessors, goal), cost, checked

        for neighbor, edge_data in graf[node].items():
            candidate_cost = cost + _edge_weight(edge_data, node, neighbor)
            if candidate_cost < best_cost.get(neighbor, float("inf")):
                best_cost[neighbor] = candidate_cost
                predecessors[neighbor] = node
                heapq.heappush(
                    frontier, (candidate_cost, next(sequence), neighbor)
                )
    return [], float("inf"), checked


def astar(
    graf: nx.Graph, start: Any, goal: Any
) -> tuple[list[Any], float, set[Any]]:
    if start not in graf or goal not in graf:
        raise ValueError("Titik awal dan tujuan harus tersedia di graf.")
    if start == goal:
        return [start], 0.0, {start}

    coordinates = graf.graph.get("koordinat")
    factor = graf.graph.get("faktor_heuristik")
    if coordinates is None or factor is None:
        raise ValueError(
            "Graf A* harus memuat metadata koordinat dan faktor_heuristik "
            "dari artefak rute."
        )

    def heuristic(node: Any) -> float:
        return float(factor) * haversine_km(coordinates[node], coordinates[goal])

    sequence = itertools.count()
    frontier = [(heuristic(start), next(sequence), 0.0, start)]
    best_cost = {start: 0.0}
    predecessors: dict[Any, Any] = {}
    checked: set[Any] = set()

    while frontier:
        _, _, cost, node = heapq.heappop(frontier)
        if cost > best_cost.get(node, float("inf")):
            continue
        checked.add(node)
        if node == goal:
            return _reconstruct_path(predecessors, goal), cost, checked

        for neighbor, edge_data in graf[node].items():
            candidate_cost = cost + _edge_weight(edge_data, node, neighbor)
            if candidate_cost < best_cost.get(neighbor, float("inf")):
                best_cost[neighbor] = candidate_cost
                predecessors[neighbor] = node
                heapq.heappush(
                    frontier,
                    (
                        candidate_cost + heuristic(neighbor),
                        next(sequence),
                        candidate_cost,
                        neighbor,
                    ),
                )
    return [], float("inf"), checked


def build_route_excel(
    route_rows: pd.DataFrame,
    comparison_rows: pd.DataFrame,
) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        route_rows.to_excel(writer, sheet_name="Rute_Optimal_UCS", index=False)
        comparison_rows.to_excel(
            writer, sheet_name="Perbandingan_UCS_Astar", index=False
        )
        header_fill = PatternFill("solid", fgColor="17365D")
        header_font = Font(color="FFFFFF", bold=True)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(
                    horizontal="center", vertical="center", wrap_text=True
                )
            for column_cells in sheet.columns:
                width = max(
                    len(str(cell.value)) if cell.value is not None else 0
                    for cell in column_cells
                )
                sheet.column_dimensions[
                    get_column_letter(column_cells[0].column)
                ].width = min(max(width + 2, 12), 42)
    return output.getvalue()


def normalize_district_name(value: Any) -> str:
    return " ".join(str(value).split()).casefold()


def render_route_tab(
    artifact: dict[str, Any],
    results: pd.DataFrame,
    model: dict[str, Any],
    name_column: str,
    balance_column: str,
) -> None:
    graph = artifact["graf"]
    names = {normalize_district_name(node): node for node in graph.nodes}
    reference_balances = {
        names[normalize_district_name(row["Nama Kecamatan"])]: parse_indonesian_number(
            row["Surplus / Defisit (Ton)"]
        )
        for _, row in artifact["data_kecamatan"].iterrows()
        if normalize_district_name(row["Nama Kecamatan"]) in names
    }
    current_by_node: dict[Any, dict[str, Any]] = {}
    for _, row in results.iterrows():
        normalized_name = normalize_district_name(row[name_column])
        node = names.get(normalized_name)
        if node is None:
            continue
        current_by_node[node] = {
            "Klaster": int(row["Klaster"]),
            "Label Klaster": str(row.get("Label Klaster", "")),
            "Neraca (Ton)": parse_indonesian_number(row[balance_column]),
        }

    network_rows = []
    for node in graph.nodes:
        current = current_by_node.get(node)
        balance = current["Neraca (Ton)"] if current else np.nan
        if current and pd.notna(balance):
            network_rows.append(
                {
                    "Nama Kecamatan": node,
                    "Klaster": current["Klaster"],
                    "Label Klaster": current["Label Klaster"],
                    "Neraca (Ton)": balance,
                    "Neraca Referensi Graf (Ton)": reference_balances.get(node, np.nan),
                }
            )
    status_frame = pd.DataFrame(network_rows)
    st.caption(
        f"{len(status_frame)} dari {graph.number_of_nodes()} simpul graf "
        "cocok dengan data dan klaster saat ini. Status memakai neraca hasil aktif; "
        "nilai artefak graf tersedia sebagai pembanding saat hover."
    )
    if status_frame.empty:
        st.warning(
            "Tidak ada nama kecamatan pada hasil klaster yang cocok dengan simpul graf."
        )
        return

    by_name = status_frame.set_index("Nama Kecamatan").to_dict("index")
    suppliers = [
        row["Nama Kecamatan"]
        for row in network_rows
        if pd.notna(row["Neraca (Ton)"]) and row["Neraca (Ton)"] > 0
    ]
    deficits = [
        row["Nama Kecamatan"]
        for row in network_rows
        if pd.notna(row["Neraca (Ton)"]) and row["Neraca (Ton)"] < 0
    ]
    if not suppliers or not deficits:
        st.info(
            "Rute memerlukan setidaknya satu kecamatan surplus dan satu kecamatan defisit."
        )
        return

    recommended_start = max(suppliers, key=lambda node: by_name[node]["Neraca (Ton)"])
    recommended_goal = min(deficits, key=lambda node: by_name[node]["Neraca (Ton)"])
    mode = st.radio(
        "Mode pemilihan rute",
        [
            "Rekomendasi Otomatis (Surplus Tertinggi ke Defisit Terbesar)",
            "Pilih Manual",
        ],
        horizontal=True,
        key="route_mode",
    )

    def route_option(node: Any) -> str:
        item = by_name[node]
        return (
            f"{node} | Klaster {item['Klaster']} | "
            f"{format_id(item['Neraca (Ton)'])} Ton"
        )

    if mode.startswith("Rekomendasi"):
        start, goal = recommended_start, recommended_goal
        st.success(
            f"Rekomendasi: **{route_option(start)}** → **{route_option(goal)}**"
        )
    else:
        start_column, goal_column = st.columns(2)
        start = start_column.selectbox(
            "Kecamatan Asal (Start)",
            suppliers,
            format_func=route_option,
            key="route_start",
        )
        goal = goal_column.selectbox(
            "Kecamatan Tujuan (Goal)",
            deficits,
            format_func=route_option,
            key="route_goal",
        )
    if start == goal:
        st.error("Kecamatan asal dan tujuan harus berbeda.")
        return

    path, distance, checked_ucs = ucs(graph, start, goal)
    astar_path, astar_distance, checked_astar = astar(graph, start, goal)
    if not path:
        st.error(f"Tidak ditemukan jalur yang menghubungkan {start} dengan {goal}.")
        return
    if not np.isclose(distance, astar_distance, rtol=0, atol=1e-8):
        st.error(
            "Hasil UCS dan A* berbeda. Periksa kalibrasi faktor heuristik pada artefak."
        )
        return

    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Rute Terpilih",
        start,
        delta=f"→ {goal}",
        delta_color="off",
    )
    metric_columns[1].metric("Total Jarak Optimal UCS", f"{format_id(distance)} km")
    metric_columns[2].metric("Jumlah Transit/Persinggahan", max(0, len(path) - 2))
    metric_columns[3].metric(
        "Simpul Diperiksa (UCS vs A*)",
        f"{len(checked_ucs)} vs {len(checked_astar)}",
    )

    route_rows: list[dict[str, Any]] = []
    for index, node in enumerate(path):
        item = by_name.get(node, {})
        next_distance = (
            _edge_weight(graph[node][path[index + 1]], node, path[index + 1])
            if index < len(path) - 1
            else np.nan
        )
        balance = item.get("Neraca (Ton)", np.nan)
        status = (
            f"{'Surplus' if balance > 0 else 'Defisit' if balance < 0 else 'Seimbang'}: "
            f"{format_id(balance)} Ton"
            if pd.notna(balance)
            else "Tidak tersedia"
        )
        route_rows.append(
            {
                "Urutan": index + 1,
                "Nama Kecamatan": node,
                "Klaster": (
                    f"{item['Klaster']}: {item['Label Klaster']}"
                    if item
                    else "Tidak tersedia"
                ),
                "Status Neraca": status,
                "Jarak ke Simpul Berikutnya (Km)": (
                    format_id(next_distance) if pd.notna(next_distance) else "Tidak tersedia"
                ),
            }
        )
    route_table = pd.DataFrame(route_rows)
    st.markdown("#### Rincian jalur optimal UCS")
    st.dataframe(route_table, use_container_width=True, hide_index=True)

    comparison_rows = pd.DataFrame(
        [
            {
                "Algoritma": "UCS",
                "Jalur": " → ".join(map(str, path)),
                "Total Jarak (Km)": distance,
                "Simpul Diperiksa": len(checked_ucs),
                "Optimal": True,
            },
            {
                "Algoritma": "A*",
                "Jalur": " → ".join(map(str, astar_path)),
                "Total Jarak (Km)": astar_distance,
                "Simpul Diperiksa": len(checked_astar),
                "Optimal": True,
            },
        ]
    )
    st.markdown("#### Peta jaringan kecamatan")
    map_loading = st.empty()
    render_skeleton_loader(map_loading, "Menyusun grafik jaringan", 4)
    coordinates = artifact["koordinat"]
    route_set = set(path)
    edge_x: list[Any] = []
    edge_y: list[Any] = []
    edge_hover: list[Any] = []
    for node_a, node_b, edge_data in graph.edges(data=True):
        lat_a, lon_a = coordinates[node_a]
        lat_b, lon_b = coordinates[node_b]
        weight = _edge_weight(edge_data, node_a, node_b)
        edge_x.extend([lon_a, lon_b, None])
        edge_y.extend([lat_a, lat_b, None])
        edge_hover.extend([f"{weight:.2f}", f"{weight:.2f}", None])

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            name="Jaringan jalan",
            line={"color": "rgba(151,177,188,.34)", "width": 1.4},
            customdata=edge_hover,
            hovertemplate="Jarak sisi: %{customdata} km<extra></extra>",
            connectgaps=False,
        )
    )
    path_coordinates = [coordinates[node] for node in path]
    figure.add_trace(
        go.Scatter(
            x=[coordinate[1] for coordinate in path_coordinates],
            y=[coordinate[0] for coordinate in path_coordinates],
            mode="lines",
            name="Rute optimal UCS",
            line={"color": "#f47230", "width": 5},
            hovertemplate="Rute UCS<extra></extra>",
        )
    )
    for legend_name, legend_color in (
        ("Pemasok / surplus", "#00b894"),
        ("Defisit / tujuan", "#ef5350"),
        ("Titik transit", "#4ea5ff"),
        ("Neraca tidak tersedia", "#91a4ad"),
    ):
        figure.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name=legend_name,
                marker={"size": 9, "color": legend_color},
                hoverinfo="skip",
            )
        )

    node_colors = []
    node_customdata = []
    for node in graph.nodes:
        item = by_name.get(node)
        balance = item["Neraca (Ton)"] if item else np.nan
        if node == start:
            color, status = "#00b894", "Titik awal: pemasok"
        elif node == goal:
            color, status = "#ef5350", "Titik tujuan: defisit"
        elif node in route_set:
            color, status = "#4ea5ff", "Titik transit"
        elif pd.notna(balance) and balance > 0:
            color, status = "#00b894", "Pemasok: surplus"
        elif pd.notna(balance) and balance < 0:
            color, status = "#ef5350", "Tujuan potensial: defisit"
        else:
            color, status = "#91a4ad", "Neraca tidak tersedia"
        node_colors.append(color)
        node_customdata.append(
            [
                f"Klaster {item['Klaster']}: {item['Label Klaster']}"
                if item
                else "Klaster tidak tersedia",
                format_id(balance) if pd.notna(balance) else "Tidak tersedia",
                status,
                (
                    format_id(item["Neraca Referensi Graf (Ton)"])
                    if item and pd.notna(item["Neraca Referensi Graf (Ton)"])
                    else "Tidak tersedia"
                ),
            ]
        )
    node_coordinates = [coordinates[node] for node in graph.nodes]
    figure.add_trace(
        go.Scatter(
            x=[coordinate[1] for coordinate in node_coordinates],
            y=[coordinate[0] for coordinate in node_coordinates],
            mode="markers+text",
            name="Kecamatan",
            showlegend=False,
            text=list(graph.nodes),
            textposition="top center",
            textfont={"size": 9, "color": "#dce9ec"},
            customdata=node_customdata,
            marker={
                "size": 11,
                "color": node_colors,
                "line": {"color": "rgba(240,248,250,.8)", "width": 1},
            },
            hovertemplate=(
                "<b>%{text}</b><br>%{customdata[2]}<br>"
                "%{customdata[0]}<br>Neraca aktif: %{customdata[1]} Ton"
                "<br>Neraca referensi graf: %{customdata[3]} Ton<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        height=590,
        template="plotly_dark",
        font_family="DM Sans, sans-serif",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        hovermode="closest",
        legend_title="Jaringan rute",
    )
    figure.update_yaxes(scaleanchor="x", scaleratio=1)
    map_loading.empty()
    st.plotly_chart(
        figure,
        use_container_width=True,
        config={"displayModeBar": False},
    )

    st.download_button(
        "Unduh hasil rute dan perbandingan (.xlsx)",
        data=build_route_excel(route_table, comparison_rows),
        file_name=f"rute_ucs_{start}_{goal}.xlsx".replace(" ", "_"),
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )


def reset_parameters(defaults: dict[str, float]) -> None:
    parameter_values = st.session_state.setdefault("parameter_values", {})
    for key, state_key in INPUT_KEYS.items():
        st.session_state[state_key] = float(defaults[key])
        parameter_values[key] = float(defaults[key])


def save_parameter(parameter: str, state_key: str) -> None:
    parameter_values = st.session_state.setdefault("parameter_values", {})
    parameter_values[parameter] = float(st.session_state[state_key])


def name_column(model: dict[str, Any]) -> str:
    return model["kolom_excel"]["nama"]


def render_metric_delta(value: float) -> str:
    sign = "+" if value > 0 else ""
    return f"{sign}{format_id(value)} Ton"


def style_numeric_table(frame: pd.DataFrame) -> Any:
    numeric_columns = frame.select_dtypes(include="number").columns
    return frame.style.format(
        {column: lambda value: format_id(value) for column in numeric_columns},
        na_rep="Tidak tersedia",
    )


def open_dashboard() -> None:
    st.session_state["page_nav"] = "Dashboard"


def render_glass_metric(
    container: Any,
    label: str,
    value: str,
    icon: str,
    detail: str = "",
    delta_class: str = "neutral",
    divider: bool = True,
) -> None:
    detail_markup = (
        f'<div class="metric-delta {delta_class}">{html.escape(detail)}</div>'
        if detail
        else ""
    )
    container.markdown(
        f"""
        <article class="glass-kpi {'has-divider' if divider else ''}">
          <div class="kpi-top">
            <span class="kpi-label">{html.escape(label)}</span>
            <span class="kpi-icon" aria-hidden="true">{icon}</span>
          </div>
          <div class="kpi-value">{html.escape(value)}</div>
          {detail_markup}
        </article>
        """,
        unsafe_allow_html=True,
    )


def render_skeleton_loader(
    container: Any,
    label: str = "Memproses data",
    rows: int = 3,
) -> None:
    skeleton_rows = "".join(
        '<span class="skeleton-line"></span>'
        for _ in range(max(1, min(rows, 6)))
    )
    container.markdown(
        f'<div class="skeleton-loader" role="status" aria-live="polite">'
        f'<span class="skeleton-label">{html.escape(label)}</span>'
        f'{skeleton_rows}</div>',
        unsafe_allow_html=True,
    )


def compare_metric(
    current: float,
    baseline: float,
    unit: str,
    lower_is_better: bool = False,
    decimals: int = 2,
) -> tuple[str, str]:
    if pd.isna(current) or pd.isna(baseline):
        return "Pembanding tidak tersedia", "neutral"
    difference = float(current) - float(baseline)
    if np.isclose(difference, 0.0, atol=1e-9):
        return "Tidak berubah dari kondisi awal", "neutral"
    signed_difference = f"{'+' if difference > 0 else ''}{format_id(difference, decimals)}"
    is_better = difference < 0 if lower_is_better else difference > 0
    change_class = "positive" if is_better else "negative"
    return f"{signed_difference} {unit} dibanding kondisi awal", change_class


def build_pca_overview(
    training: pd.DataFrame,
    results: pd.DataFrame,
    model: dict[str, Any],
    colors: dict[int, str],
) -> go.Figure:
    figure = go.Figure()
    name = name_column(model)
    surplus_feature = model["fitur"][2]
    clusters = list(range(int(model["k"])))
    for cluster in clusters:
        train_part = training.loc[training["Klaster"] == cluster]
        test_part = results.loc[results["Klaster"] == cluster]
        figure.add_trace(
            go.Scatter(
                x=train_part["PCA 1"],
                y=train_part["PCA 2"],
                mode="markers",
                name=f"Latih: Klaster {cluster}",
                marker={"size": 6, "color": colors[cluster], "opacity": 0.25},
                hovertemplate="Data latih<extra></extra>",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=test_part["PCA 1"],
                y=test_part["PCA 2"],
                mode="markers",
                name=f"Uji: Klaster {cluster}",
                marker={
                    "size": 10,
                    "color": colors[cluster],
                    "line": {"color": "#e7f1f2", "width": 1},
                },
                customdata=np.column_stack(
                    [
                        test_part[name].astype(str),
                        test_part[surplus_feature],
                    ]
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "PC1: %{x:.2f}<br>PC2: %{y:.2f}<br>"
                    "Surplus/Defisit: %{customdata[1]:,.2f} Ton<extra></extra>"
                ),
            )
        )

    standardized_centers = model["centroid_std"].iloc[clusters][
        model["fitur"]
    ].to_numpy(dtype=float)
    projected_centers = model["pca"].transform(standardized_centers)
    figure.add_trace(
        go.Scatter(
            x=projected_centers[:, 0],
            y=projected_centers[:, 1],
            mode="markers+text",
            text=[f"C{cluster}" for cluster in clusters],
            textposition="top center",
            name="Centroid",
            marker={
                "symbol": "x",
                "size": 15,
                "color": [colors[cluster] for cluster in clusters],
                "line": {"width": 3},
            },
            hovertemplate="%{text}<br>PC1: %{x:.2f}<br>PC2: %{y:.2f}<extra></extra>",
        )
    )
    figure.update_layout(
        height=280,
        template="plotly_dark",
        font_family="DM Sans, sans-serif",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 8, "r": 8, "t": 12, "b": 8},
        xaxis_title="Komponen Utama 1",
        yaxis_title="Komponen Utama 2",
        legend={"orientation": "h", "y": -0.22, "font": {"size": 10}},
        hovermode="closest",
    )
    return figure


def render_centroid_overview(
    model: dict[str, Any],
    labels: dict[int, str],
) -> None:
    features = list(model["fitur"])
    centers = centroid_lookup(model)
    standardized = model["centroid_std"].reset_index(drop=True)
    z_values = [
        parse_indonesian_number(standardized.iloc[cluster].get(features[2], np.nan))
        for cluster in range(min(int(model["k"]), len(standardized)))
    ]
    max_abs_z = max((abs(value) for value in z_values if pd.notna(value)), default=0.0)
    rows = []
    for cluster in range(int(model["k"])):
        center = centers.get(cluster, {})
        z_score = (
            parse_indonesian_number(standardized.iloc[cluster].get(features[2], np.nan))
            if cluster < len(standardized)
            else np.nan
        )
        bar_width = (
            min(abs(z_score) / max_abs_z * 100, 100)
            if pd.notna(z_score) and max_abs_z
            else 0
        )
        z_class = "negative" if pd.notna(z_score) and z_score < 0 else "positive"
        rows.append(
            f'<div class="centroid-row" role="row">'
            f'<span role="cell"><span class="cluster-chip cluster-{cluster}">Klaster {cluster}</span></span>'
            f'<span role="cell" class="centroid-description">{html.escape(str(labels.get(cluster, "")))}</span>'
            f'<span role="cell" class="centroid-number">{format_id(center.get(features[0], np.nan))}</span>'
            f'<span role="cell" class="centroid-number">{format_id(center.get(features[1], np.nan))}</span>'
            f'<span role="cell"><span class="zscore-value {z_class}">{format_id(z_score)}</span>'
            f'<span class="zscore-track"><i class="{z_class}" style="width:{bar_width:.1f}%"></i></span></span>'
            "</div>"
        )
    st.markdown(
        '<div class="centroid-overview" role="table" aria-label="Centroid klaster">'
        '<div class="centroid-row centroid-header" role="row">'
        '<span role="columnheader">Klaster</span><span role="columnheader">Label Klaster</span>'
        '<span role="columnheader">GKG (Ton)</span><span role="columnheader">Stok Gudang</span>'
        '<span role="columnheader">Z-Score</span></div>'
        + "".join(rows)
        + "</div>",
        unsafe_allow_html=True,
    )


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&family=Outfit:wght@500;600;700;800&display=swap');
        @import url('https://unpkg.com/@phosphor-icons/web@2.1.2/src/regular/style.css');
        :root {
            --ink: #e7f1f2;
            --muted: #afc1c7;
            --brand: #63d8a4;
            --line: rgba(210, 233, 239, .2);
            --glass: rgba(32, 57, 70, .76);
        }
        html, body, [class*="css"] {font-family: "DM Sans", sans-serif;}
        h1, h2, h3, h4, .home-hero {font-family: "Outfit", sans-serif !important;}
        .block-container {max-width: 1560px; padding: .8rem 1.5rem 1.5rem;}
        .stApp, [data-testid="stAppViewContainer"] {
            background:
              radial-gradient(ellipse at 88% 15%, rgba(22, 126, 91, .25), transparent 34%),
              radial-gradient(ellipse at 14% 82%, rgba(30, 94, 103, .22), transparent 38%),
              linear-gradient(rgba(6, 18, 24, .76), rgba(6, 18, 24, .86)),
              url("app/static/rice-fields-bali.jpg") center center / cover no-repeat;
            background-attachment: fixed, fixed, fixed, fixed;
        }
        [data-testid="stHeader"] {background: rgba(13, 30, 40, .72);}
        [data-testid="stSidebar"] {
            width: 15rem !important;
            min-width: 15rem !important;
            background: rgba(19, 39, 52, .70);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border-right: 1px solid rgba(208, 231, 236, .16);
        }
        [data-testid="stSidebar"] > div:first-child {padding-top: 1.2rem;}
        .sidebar-brand {
            display:flex;align-items:center;gap:.7rem;
            color:var(--ink);font-family:"Outfit",sans-serif;
            font-size:1.12rem;font-weight:750;margin:0 0 .45rem;
        }
        .brand-mark {
            display:inline-flex;align-items:center;
            color:#75e3b1;font-size:1.2rem;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label {
            border:1px solid transparent;border-radius:6px;padding:.35rem .55rem;
            transition:background .18s ease,border-color .18s ease;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            border-color:rgba(99,216,164,.24);
            background:rgba(62,115,105,.34);
        }
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {color: var(--ink);}
        [data-testid="stVerticalBlockBorderWrapper"],
        [data-testid="stMetric"],
        [data-testid="stDataFrame"] {
            background: var(--glass) !important;
            border: 1px solid rgba(210, 233, 239, .18) !important;
            border-radius: 8px !important;
            box-shadow: none !important;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
        }
        [data-testid="stMetricLabel"] p {color: var(--muted); font-weight: 600;}
        [data-testid="stMetricValue"] {color: var(--ink);}
        [data-testid="stVerticalBlockBorderWrapper"] {
            transition: border-color .2s ease, background-color .2s ease, transform .2s ease;
        }
        [data-testid="stVerticalBlockBorderWrapper"]:hover,
        [data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            box-shadow: none !important;
            background: rgba(255,255,255,.06) !important;
            border-color: rgba(52,211,153,.4) !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            width: fit-content; max-width: 100%; gap: .4rem;
            padding: .38rem; border: 1px solid rgba(208,231,236,.2);
            border-radius: 6px; background: rgba(255,255,255,.025);
            box-shadow: none;
            backdrop-filter: blur(14px);
        }
        .stTabs [role="tablist"] {
            border-bottom: 0 !important;
        }
        .stTabs [role="tab"] {
            height: 2.55rem; border-radius: 6px !important; border: 1px solid transparent !important;
            padding: 0 1rem; transition: all .2s ease;
            background: transparent !important;
            color: var(--muted);
            font-weight: 600;
        }
        .stTabs [role="tab"][aria-selected="true"] {
            color: #eafbf3 !important; background: rgba(78,111,125,.78) !important;
            border-color: rgba(213,239,239,.18) !important;
            box-shadow: none;
        }
        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"] {display: none !important;}
        .stTabs .react-aria-SelectionIndicator {display: none !important;}
        [data-testid="stDataFrame"] {overflow: hidden;}
        div[data-testid="stDataFrame"] [role="columnheader"] {
            background: rgba(80, 111, 124, .52) !important;
        }
        [data-baseweb="input"] > div,
        [data-baseweb="select"] > div,
        [data-baseweb="textarea"] > div {
            background: rgba(17, 38, 49, .78) !important;
            border-color: rgba(204, 229, 235, .2) !important;
            color: var(--ink) !important;
        }
        [data-baseweb="input"] input,
        [data-baseweb="textarea"] textarea {color: var(--ink) !important;}
        [data-testid="stFileUploader"] section {
            background: rgba(23, 45, 57, .68);
            border: 1px dashed rgba(190, 223, 225, .3);
        }
        .stButton > button, .stDownloadButton > button {
            color: var(--ink);
            border: 1px solid rgba(208,231,236,.2);
            background: rgba(47, 74, 86, .72);
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            color: #f2fff8;
            border-color: rgba(99,216,164,.58);
            background: rgba(57, 95, 98, .86);
        }
        .glass-kpi, .feature-card, .cluster-card, .table-glass {
            background: rgba(255, 255, 255, .03);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border-radius: 8px;
            border: 1px solid rgba(255, 255, 255, .09);
            box-shadow: none;
            transition: border-color .2s ease, background-color .2s ease, transform .2s ease;
        }
        .glass-kpi:hover, .feature-card:hover, .cluster-card:hover {
            transform: translateY(-2px);
            background: rgba(255, 255, 255, .06);
            border-color: rgba(52,211,153,.4);
            box-shadow: none;
        }
        .glass-kpi {min-height: 92px; padding: .7rem .85rem;}
        .kpi-top {display:flex; align-items:center; justify-content:space-between; gap:.7rem;}
        .kpi-label {color:var(--muted); font-size:.88rem; font-weight:600;}
        .kpi-icon {
            display:inline-flex; color:#76e3b1;font-size:1.05rem;
        }
        .kpi-value {color:var(--ink); font-family:"JetBrains Mono",monospace;
            font-size:clamp(1.45rem,2.1vw,2rem); font-weight:750; letter-spacing:-.04em;
            margin:.3rem 0 .1rem; line-height:1.12;}
        .metric-delta {font-size:.77rem; color:var(--muted); padding-top:.35rem;}
        .metric-delta.positive {color:#71dfa9;}
        .metric-delta.negative {color:#ffb36b;}
        .metric-delta.neutral {color:#a7bac0;}
        .pulse-dot {width:7px;height:7px;border-radius:50%;background:#63e0a4;
            animation:pulse 1.8s infinite;}
        .live-status.simulation .pulse-dot {background:#f4b65d;}
        @keyframes pulse {
            0% {opacity:.55;}
            50% {opacity:1;}
            100% {opacity:.55;}
        }
        .cluster-card {position:relative;overflow:hidden;padding:.85rem;min-height:150px;
            border:1px solid rgba(255,255,255,.09);
            border-top:2px solid var(--cluster-accent);border-radius:8px;
            background:rgba(255,255,255,.03);box-shadow:none;
            transition:border-color .2s ease,background-color .2s ease,transform .2s ease;}
        .cluster-card.cluster-0 {--cluster-accent:#62dfa2;}
        .cluster-card.cluster-1 {--cluster-accent:#ff8e78;}
        .cluster-card.cluster-2 {--cluster-accent:#54d5c5;}
        .cluster-card h3 {font-size:1rem;color:var(--ink);margin:0 0 .35rem;}
        .cluster-card .cluster-label {color:var(--muted);font-size:.88rem;font-weight:600;}
        .cluster-card .cluster-score {color:var(--brand);font-size:.78rem;margin:.75rem 0;}
        .cluster-card p {color:#d5e4e6;font-size:.8rem;line-height:1.4;margin:.4rem 0 0;}
        .table-glass {padding:.45rem;overflow:hidden;}
        .cluster-card .cluster-label, .cluster-card p {overflow-wrap:anywhere;}
        .centroid-overview {
            overflow-x:auto;border:1px solid rgba(210,233,239,.16);
            border-radius:6px;background:rgba(255,255,255,.025);
        }
        .centroid-row {
            display:grid;grid-template-columns:minmax(4rem,.65fr) minmax(7rem,1.2fr)
                minmax(4rem,.7fr) minmax(4rem,.7fr) minmax(3rem,.5fr);
            align-items:center;gap:.45rem;padding:.68rem .55rem;
            color:var(--ink);font-size:.72rem;
            border-bottom:1px solid rgba(210,233,239,.12);
        }
        .centroid-row > span {min-width:0;}
        .centroid-row:last-child {border-bottom:0;}
        .centroid-header {
            color:#c4d5d9;background:rgba(80,111,124,.38);
            font-weight:650;font-size:.66rem;
        }
        .centroid-description {color:#cad9dc;font-size:.68rem;line-height:1.35;overflow-wrap:anywhere;}
        .centroid-number {white-space:nowrap;font-variant-numeric:tabular-nums;}
        .cluster-chip {
            display:inline-block;padding:.22rem .42rem;border-radius:8px;
            font-size:.68rem;font-weight:700;white-space:nowrap;
        }
        .cluster-chip.cluster-0 {color:#81e7b5;background:rgba(44,150,106,.2);}
        .cluster-chip.cluster-1 {color:#ffa392;background:rgba(179,87,81,.22);}
        .cluster-chip.cluster-2 {color:#78e1d3;background:rgba(39,146,144,.2);}
        .zscore-value {display:block;font-weight:700;font-variant-numeric:tabular-nums;}
        .zscore-value.positive {color:#72dfa9;}
        .zscore-track i.positive {background:#72dfa9;}
        .zscore-value.negative {color:#ff927e;}
        .zscore-track i.negative {background:#ff927e;}
        .zscore-track {
            display:block;width:100%;height:6px;margin-top:.32rem;
            border-radius:4px;background:rgba(189,216,221,.16);overflow:hidden;
        }
        .zscore-track i {display:block;height:100%;border-radius:4px;}
        .home-hero {
            position: relative; isolation:isolate; overflow: hidden;
            padding: clamp(2rem, 5vw, 4rem);
            border-radius: 8px;
            color: white;
            background:
              radial-gradient(circle at 90% 15%, rgba(100, 220, 170, .22), transparent 27%),
              linear-gradient(105deg, rgba(10, 32, 38, .82), rgba(13, 69, 53, .58)),
              url("app/static/rice-fields-bali.jpg") center 48% / cover no-repeat;
            box-shadow: none;
        }
        .home-hero::before, .home-hero::after {
            position:absolute;content:"";z-index:-1;pointer-events:none;
        }
        .home-hero::before {
            width:440px;height:440px;right:-110px;top:-210px;border-radius:50%;
            border:1px solid rgba(255,255,255,.2);
            box-shadow:none;
        }
        .home-hero::after {
            inset:0;opacity:.15;
            background-image:radial-gradient(rgba(255,255,255,.72) .65px,transparent .65px);
            background-size:18px 18px;
        }
        .home-hero h1 {
            max-width: 780px; color: white; font-size: clamp(2rem, 4vw, 3.35rem);
            line-height: 1.12; margin: 1.15rem 0 .8rem; letter-spacing: -.035em;
        }
        .home-hero p {max-width: 690px; color: rgba(255,255,255,.84); font-size: 1.08rem;}
        .home-section-title {color: var(--ink); margin: 2rem 0 .3rem;}
        .home-section-subtitle {color: var(--muted); margin: 0 0 1rem;}
        .feature-card {
            min-height:150px;padding:1rem .8rem 0;border:0;
            border-top:2px solid rgba(52,211,153,.48);
            border-radius:0;background:transparent;box-shadow:none;
        }
        .feature-icon {
            display:inline-block;width:auto;height:auto;
            color:#75e3b1;background:transparent;font-size:1.45rem;
        }
        .feature-card h3 {color: var(--ink); font-size: 1.08rem; margin: .55rem 0 .35rem;}
        .feature-card p {color: var(--muted); margin: 0; font-size: .94rem;}
        .home-footnote {color: var(--muted); font-size: .86rem; padding-top: 1.3rem;}
        .stButton > button[kind="primary"] {
            border:1px solid rgba(255,255,255,.78);
            box-shadow:none;
            transition:transform .2s ease,border-color .2s ease;
        }
        .stButton > button[kind="primary"]:hover {
            transform:translateY(-1px);
            box-shadow:none;
        }
        @media (max-width: 800px) {
            .block-container {padding: 1rem 1rem 2rem;}
            .home-hero {border-radius: 8px; padding: 1.7rem;}
            .stTabs [data-baseweb="tab-list"] {width:100%;overflow-x:auto;}
            .glass-kpi {min-height:96px;}
        }
        html, body, [class*="css"] {font-family:"DM Sans",sans-serif;}
        h1, h2, h3, h4, .home-hero {font-family:"Outfit",sans-serif !important;}
        .stApp, [data-testid="stAppViewContainer"] {
            background:
              radial-gradient(ellipse at 88% 15%, rgba(22,126,91,.25), transparent 34%),
              radial-gradient(ellipse at 14% 82%, rgba(30,94,103,.22), transparent 38%),
              linear-gradient(rgba(6,18,24,.76), rgba(6,18,24,.86)),
              url("app/static/rice-fields-bali.jpg") center center / cover no-repeat;
            background-attachment:fixed,fixed,fixed,fixed;
        }
        [data-testid="stVerticalBlockBorderWrapper"],
        [data-testid="stMetric"],
        [data-testid="stDataFrame"] {
            background:rgba(255,255,255,.025) !important;
            border:1px solid rgba(255,255,255,.09) !important;
            border-radius:8px !important;
            box-shadow:none !important;
            backdrop-filter:blur(10px);
        }
        [data-testid="stVerticalBlockBorderWrapper"] {padding:.2rem;}
        [data-testid="stMetric"] {
            background:transparent !important;
            border:0 !important;
            border-right:1px solid rgba(255,255,255,.1) !important;
            border-radius:0 !important;
            padding:.25rem .75rem;
        }
        [data-testid="stMetric"]:last-child {border-right:0 !important;}
        [data-testid="stVerticalBlockBorderWrapper"]:hover,
        [data-testid="stMetric"]:hover {
            transform:none;
            background:transparent !important;
            box-shadow:none !important;
        }
        [data-testid="stMetricValue"],
        .kpi-value,
        .centroid-number,
        .zscore-value,
        .stDataFrame [role="gridcell"] {
            font-family:"JetBrains Mono",monospace !important;
            font-variant-numeric:tabular-nums;
        }
        .stTabs [data-baseweb="tab-list"] {
            padding:.2rem;
            border-radius:6px;
            background:rgba(255,255,255,.025);
            border:1px solid rgba(255,255,255,.09);
            box-shadow:none;
        }
        .stTabs [role="tab"] {
            height:2.55rem;
            border-radius:6px !important;
        }
        .stTabs [role="tab"][aria-selected="true"] {
            background:rgba(52,211,153,.12) !important;
            border-color:rgba(52,211,153,.28) !important;
            box-shadow:none;
        }
        .stTabs [role="tabpanel"],
        [data-testid="stMainBlockContainer"] {
            animation:fadeInUp .35s ease-out both;
        }
        @keyframes fadeInUp {
            from {opacity:0;transform:translateY(6px);}
            to {opacity:1;transform:translateY(0);}
        }
        .glass-kpi {
            min-height:94px;
            padding:.55rem .85rem;
            border:0;
            border-right:0;
            border-radius:0;
            background:transparent;
            box-shadow:none;
            backdrop-filter:none;
            -webkit-backdrop-filter:none;
            transition:none;
        }
        .glass-kpi.has-divider {border-right:1px solid rgba(255,255,255,.1);}
        .glass-kpi:hover {
            transform:none;
            background:transparent;
            box-shadow:none;
        }
        .kpi-top {min-height:1.55rem;}
        .kpi-icon {
            display:inline-flex;
            width:auto;height:auto;
            color:#75e3b1;
            background:transparent;
            border-radius:0;
            font-size:1.05rem;
        }
        .kpi-value {
            font-size:clamp(1.25rem,1.9vw,1.75rem);
            font-weight:600;
            letter-spacing:-.03em;
        }
        .live-status {
            display:flex;
            justify-content:flex-end;
            align-items:center;
            gap:.45rem;
            padding-top:.35rem;
            color:#9af0c6;
            font-size:.84rem;
            font-weight:600;
            white-space:nowrap;
        }
        .live-status.simulation {color:#ffd08c;}
        .pulse-dot {width:7px;height:7px;}
        [data-testid="stSidebar"] [role="radiogroup"] label,
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            border-radius:6px;
            box-shadow:none;
        }
        .stButton > button,
        .stDownloadButton > button,
        [data-baseweb="input"] > div,
        [data-baseweb="select"] > div,
        [data-baseweb="textarea"] > div {
            border-radius:4px !important;
            box-shadow:none !important;
        }
        .stButton > button[kind="primary"] {
            box-shadow:none;
            border-radius:4px;
        }
        .stButton > button[kind="primary"]:hover {
            transform:translateY(-1px);
            box-shadow:none;
        }
        .cluster-card {
            min-height:150px;
            border:1px solid rgba(255,255,255,.09);
            border-top:2px solid var(--cluster-accent);
            border-left:1px solid rgba(255,255,255,.09);
            border-radius:8px;
            background:rgba(255,255,255,.03);
            box-shadow:none;
            transition:border-color .2s ease,background-color .2s ease,transform .2s ease;
        }
        .cluster-card.cluster-0,
        .cluster-card.cluster-1,
        .cluster-card.cluster-2 {background:rgba(255,255,255,.03);}
        .cluster-card:hover {
            transform:translateY(-2px);
            border-color:rgba(52,211,153,.4);
            background:rgba(255,255,255,.06);
            box-shadow:none;
        }
        .cluster-chip {
            border-radius:4px;
            padding:.18rem .35rem;
        }
        .centroid-overview {
            border-radius:6px;
            border-color:rgba(255,255,255,.09);
            background:rgba(255,255,255,.025);
        }
        .feature-card {
            min-height:150px;
            padding:1rem .8rem 0;
            border:0;
            border-top:2px solid rgba(52,211,153,.48);
            border-radius:0;
            background:transparent;
            box-shadow:none;
            backdrop-filter:none;
            transition:border-color .2s ease,background-color .2s ease,transform .2s ease;
        }
        .feature-card:hover {
            transform:translateY(-2px);
            border-color:rgba(52,211,153,.7);
            background:rgba(255,255,255,.025);
            box-shadow:none;
        }
        .feature-icon {
            display:inline-block;
            width:auto;height:auto;
            color:#75e3b1;
            background:transparent;
            border-radius:0;
            font-size:1.45rem;
        }
        .home-hero {
            border-radius:8px;
            box-shadow:none;
        }
        .hero-kicker {
            margin-bottom:1rem;
            color:rgba(255,255,255,.72);
            font-family:"DM Sans",sans-serif;
            font-size:.76rem;
            font-weight:700;
            letter-spacing:.14em;
        }
        .home-hero::before {box-shadow:none;}
        .skeleton-loader {
            display:grid;
            gap:.55rem;
            padding:.85rem 0;
            color:var(--muted);
            font-size:.8rem;
        }
        .skeleton-label {margin-bottom:.1rem;}
        .skeleton-line {
            display:block;
            height:1rem;
            border-radius:4px;
            background:linear-gradient(90deg,rgba(255,255,255,.03) 25%,rgba(255,255,255,.08) 50%,rgba(255,255,255,.03) 75%);
            background-size:200% 100%;
            animation:shimmer 1.35s linear infinite;
        }
        .skeleton-line:nth-of-type(3n) {width:72%;}
        @keyframes shimmer {
            from {background-position:100% 0;}
            to {background-position:-100% 0;}
        }
        @media (prefers-reduced-motion:reduce) {
            *,*::before,*::after {animation-duration:.01ms !important;transition-duration:.01ms !important;}
        }
        .stMainBlockContainer [data-testid="stHorizontalBlock"]:has(.glass-kpi) {
            padding:.45rem;
            border:1px solid rgba(207,231,236,.16);
            border-radius:8px;
            background:rgba(7,22,30,.84);
            backdrop-filter:blur(14px);
            -webkit-backdrop-filter:blur(14px);
        }
        [data-testid="stPlotlyChart"] {
            padding:.3rem;
            border:1px solid rgba(207,231,236,.16);
            border-radius:8px;
            background:rgba(7,22,30,.84) !important;
            backdrop-filter:blur(14px);
            -webkit-backdrop-filter:blur(14px);
        }
        [data-testid="stVerticalBlockBorderWrapper"],
        [data-testid="stDataFrame"] {
            background:rgba(7,22,30,.84) !important;
            border-color:rgba(207,231,236,.16) !important;
            border-radius:8px !important;
        }
        .centroid-overview {
            border-color:rgba(207,231,236,.18);
            background:rgba(7,22,30,.9);
        }
        .centroid-header {
            background:rgba(80,111,124,.58);
        }
        .cluster-card,
        .cluster-card.cluster-0,
        .cluster-card.cluster-1,
        .cluster-card.cluster-2 {
            background:rgba(7,22,30,.82);
            border-color:rgba(207,231,236,.2);
            border-top-color:var(--cluster-accent);
        }
        .cluster-card:hover {
            background:rgba(14,39,45,.92);
            border-color:rgba(52,211,153,.55);
            border-top-color:rgba(52,211,153,.55);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_landing(model: dict[str, Any]) -> None:
    district_count = len(model["data_uji_default"])
    st.markdown(
        f"""
        <section class="home-hero">
          <div class="hero-kicker">DATA PANGAN | KONAWE SELATAN</div>
          <h1>Memetakan ketersediaan beras, menyusun distribusi yang lebih tepat.</h1>
          <p>
            Dashboard keputusan untuk membaca neraca beras tiap kecamatan,
            mengenali wilayah surplus dan defisit, serta menguji skenario sebelum
            menentukan arah distribusi.
          </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<h2 class="home-section-title">Sekilas sistem</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="home-section-subtitle">Mulai dari gambaran wilayah, lalu telusuri pola klaster dan detail kecamatan.</p>',
        unsafe_allow_html=True,
    )
    metric_cols = st.columns(3)
    render_glass_metric(
        metric_cols[0],
        "Kecamatan data bawaan",
        str(district_count),
        '<i class="ph ph-map-pin"></i>',
    )
    render_glass_metric(
        metric_cols[1],
        "Klaster model",
        str(int(model["k"])),
        '<i class="ph ph-chart-pie"></i>',
    )
    render_glass_metric(
        metric_cols[2],
        "Silhouette data latih",
        format_id(model["silhouette_global"], 3),
        '<i class="ph ph-chart-line-up"></i>',
        "Kualitas pemisahan klaster",
        divider=False,
    )

    st.markdown('<h2 class="home-section-title">Yang bisa Anda lakukan</h2>', unsafe_allow_html=True)
    card_cols = st.columns(3)
    feature_cards = [
        (
            '<i class="feature-icon ph ph-chart-line" aria-hidden="true"></i>',
            "Pahami pola",
            "Bandingkan profil produksi, stok, dan surplus/defisit antar klaster.",
        ),
        (
            '<i class="feature-icon ph ph-compass" aria-hidden="true"></i>',
            "Tentukan prioritas",
            "Kenali kandidat pemasok utama, pemasok pendukung, dan tujuan distribusi.",
        ),
        (
            '<i class="feature-icon ph ph-flask" aria-hidden="true"></i>',
            "Uji skenario",
            "Ubah parameter konversi, unggah Excel, atau simulasikan kecamatan baru.",
        ),
    ]
    for container, (icon, title, description) in zip(card_cols, feature_cards):
        with container:
            st.markdown(
                f"""
                <article class="feature-card">
                  {icon}
                  <h3>{title}</h3>
                  <p>{description}</p>
                </article>
                """,
                unsafe_allow_html=True,
            )

    action_col, guide_col = st.columns([1, 2])
    with action_col:
        st.button(
            "Buka dashboard analisis",
            type="primary",
            on_click=open_dashboard,
            use_container_width=True,
        )
    with guide_col:
        with st.expander("Panduan singkat penggunaan", expanded=False):
            st.markdown(
                """
                1. **Pilih sumber data** di panel samping: data bawaan atau file `.xlsx`.
                2. **Tinjau ringkasan dan klaster** untuk melihat metrik, centroid, serta narasi.
                3. **Eksplorasi visualisasi** dengan memilih sumbu dan mengarahkan kursor ke titik.
                4. **Cari kecamatan atau ekspor laporan** dari tab daftar kecamatan.
                5. **Coba simulasi** di panel samping untuk menguji kecamatan baru.
                """
            )
    st.markdown(
        '<p class="home-footnote">Hasil klaster mendukung analisis perencanaan dan perlu dibaca bersama konteks lapangan serta data terbaru.</p>',
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_styles()

    if not MODEL_PATH.is_file():
        st.error(f"Artefak model tidak ditemukan: {MODEL_PATH}")
        st.stop()
    try:
        model = load_model(str(MODEL_PATH))
    except (OSError, EOFError, ModuleNotFoundError, ValueError) as error:
        st.error(f"Model gagal dimuat: {error}")
        st.stop()

    defaults = get_parameters(model)
    if st.session_state.get("parameter_state_version") != 1:
        st.session_state["parameter_values"] = defaults.copy()
        for parameter, state_key in INPUT_KEYS.items():
            st.session_state[state_key] = float(defaults[parameter])
        st.session_state["parameter_state_version"] = 1
    elif "parameter_values" not in st.session_state:
        st.session_state["parameter_values"] = defaults.copy()

    st.sidebar.markdown(
        '<div class="sidebar-brand"><i class="brand-mark ph ph-plant" aria-hidden="true"></i>'
        '<span>Neraca Beras</span></div>',
        unsafe_allow_html=True,
    )
    st.sidebar.caption("Pusat analisis ketahanan pangan kecamatan")
    page = st.sidebar.radio(
        "Navigasi utama",
        ["Beranda", "Dashboard"],
        format_func=lambda value: {
            "Beranda": "Beranda",
            "Dashboard": "Dashboard",
        }[value],
        key="page_nav",
        label_visibility="collapsed",
    )
    if page == "Beranda":
        render_landing(model)
        st.stop()

    parameter_values = st.session_state["parameter_values"]
    for parameter, state_key in INPUT_KEYS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = float(parameter_values[parameter])

    st.sidebar.title("Kontrol & Simulasi")
    source = st.sidebar.radio(
        "Sumber data",
        [
            "Data Bawaan (25 Kecamatan Konawe Selatan)",
            "Unggah File Excel Baru (.xlsx)",
        ],
    )
    uploaded_file = None
    uploaded_bytes = None
    uploaded_parameters: dict[str, float] = {}
    upload_parameter_loading = st.sidebar.empty()
    if source.startswith("Unggah"):
        uploaded_file = st.sidebar.file_uploader(
            "Pilih file Excel (.xlsx)", type=["xlsx"]
        )
        if uploaded_file is not None:
            uploaded_bytes = uploaded_file.getvalue()
            signature = hashlib.sha256(uploaded_bytes).hexdigest()
            if st.session_state.get("uploaded_parameter_signature") != signature:
                render_skeleton_loader(
                    upload_parameter_loading,
                    "Membaca parameter Excel",
                    2,
                )
                try:
                    uploaded_parameters = read_excel_parameters(uploaded_bytes)
                except (OSError, ValueError, ImportError) as error:
                    st.sidebar.error(f"Parameter Excel gagal dibaca: {error}")
                else:
                    for parameter, value in uploaded_parameters.items():
                        st.session_state[INPUT_KEYS[parameter]] = float(value)
                        st.session_state["parameter_values"][parameter] = float(value)
                    st.session_state["uploaded_parameter_signature"] = signature
                finally:
                    upload_parameter_loading.empty()
            else:
                uploaded_parameters = {}

    with st.sidebar.expander("Pengaturan parameter konversi", expanded=True):
        st.button(
            "Reset ke nilai artefak model",
            on_click=reset_parameters,
            args=(defaults,),
            use_container_width=True,
        )
        parameter_info = {
            "P2": ("Rendemen GKG ke beras", "0.0001"),
            "P3": ("Persentase susut", "0.0001"),
            "P4": ("Konsumsi beras per kapita (kg/tahun)", "0.01"),
        }
        parameters = {}
        for parameter, state_key in INPUT_KEYS.items():
            label, step = parameter_info[parameter]
            parameters[parameter] = st.number_input(
                f"{parameter}: {label}",
                step=float(step),
                format="%.4f" if parameter != "P4" else "%.2f",
                key=state_key,
                on_change=save_parameter,
                args=(parameter, state_key),
            )
    if uploaded_parameters:
        st.sidebar.caption("P2/P3/P4 diambil dari sheet Parameter_Konversi.")

    columns = model["kolom_excel"]
    if source.startswith("Unggah") and uploaded_bytes is None:
        st.info("Unggah file .xlsx untuk mulai menganalisis data.")
        st.stop()

    parameters_changed = any(
        not np.isclose(parameters[key], defaults[key], rtol=0, atol=1e-12)
        for key in ("P2", "P3", "P4")
    )
    calculation_loading = st.empty()
    if source.startswith("Unggah") or parameters_changed:
        render_skeleton_loader(
            calculation_loading,
            "Memproses file Excel" if source.startswith("Unggah") else "Menghitung ulang parameter",
            4,
        )
    try:
        if source.startswith("Unggah"):
            raw_frame = read_uploaded_data(uploaded_bytes, columns)
        else:
            raw_frame = normalize_columns(model["data_uji_default"])
        computed = compute_features(raw_frame, columns, parameters)
        results = predict_frame(computed, model)
    except (OSError, ValueError, ImportError, KeyError) as error:
        st.error(f"Data tidak dapat diproses: {error}")
        st.stop()
    finally:
        calculation_loading.empty()

    baseline_computed = compute_features(raw_frame, columns, defaults)
    baseline_results = predict_frame(baseline_computed, model)
    baseline_balance = baseline_results[model["fitur"][2]].sum(min_count=1)
    baseline_deficit_count = int((baseline_results[model["fitur"][2]] < 0).sum())
    results = add_distribution_role(results, model)
    training = make_training_frame(model)
    features = list(model["fitur"])
    labels = model["label_klaster"]
    colors = model.get("warna_klaster", DEFAULT_COLORS)
    for cluster in range(int(model["k"])):
        colors.setdefault(cluster, DEFAULT_COLORS.get(cluster, "#65758b"))

    header_title, header_status, header_search = st.columns(
        [5.2, 1.4, 1.6],
        vertical_alignment="center",
    )
    with header_title:
        st.markdown("## Dashboard analisis")
        st.caption(
            "Neraca beras kecamatan: pantau pola klaster, keseimbangan wilayah, dan peran distribusi."
        )
    with header_status:
        status_text = (
            "Simulasi Parameter Aktif"
            if parameters_changed
            else f"Live: {'Data bawaan' if source.startswith('Data') else 'Excel unggahan'}"
        )
        status_class = "simulation" if parameters_changed else ""
        st.markdown(
            f'<div class="live-status {status_class}">'
            f'<span class="pulse-dot"></span>{html.escape(status_text)}</div>',
            unsafe_allow_html=True,
        )
    with header_search:
        global_search = st.text_input(
            "Cari kecamatan",
            placeholder="Cari kecamatan...",
            label_visibility="collapsed",
            key="global_district_search",
        )

    tab_summary, tab_visual, tab_list, tab_route = st.tabs(
        [
            "Ringkasan & Profil Centroid",
            "Visualisasi Klaster Interaktif",
            "Daftar Kecamatan & Ekspor Excel",
            "Optimasi Rute Distribusi (UCS)",
        ]
    )

    total_balance = results[features[2]].sum(min_count=1)
    deficit_count = int((results[features[2]] < 0).sum())
    with tab_summary:
        st.markdown("### Ringkasan utama")
        metric_columns = st.columns(4)
        balance_detail, balance_class = compare_metric(
            total_balance, baseline_balance, "Ton"
        )
        deficit_detail, deficit_class = compare_metric(
            deficit_count,
            baseline_deficit_count,
            "kecamatan defisit",
            lower_is_better=True,
            decimals=0,
        )
        render_glass_metric(
            metric_columns[0],
            "Total Kecamatan Uji",
            f"{len(results):,}".replace(",", "."),
            '<i class="ph ph-map-pin"></i>',
            "Cakupan data saat ini",
        )
        render_glass_metric(
            metric_columns[1],
            "Silhouette Score Latih",
            format_id(model["silhouette_global"], 3),
            '<i class="ph ph-chart-line-up"></i>',
            "Skor model: tetap",
        )
        render_glass_metric(
            metric_columns[2],
            "Total Surplus/Defisit Wilayah",
            render_metric_delta(total_balance),
            '<i class="ph ph-trend-up"></i>',
            balance_detail,
            balance_class,
        )
        render_glass_metric(
            metric_columns[3],
            "Kecamatan Defisit",
            str(deficit_count),
            '<i class="ph ph-warning-circle"></i>',
            deficit_detail,
            deficit_class,
            divider=False,
        )

        overview_chart_column, centroid_column = st.columns([1.2, 1])
        with overview_chart_column:
            st.markdown("#### Visualisasi Klaster: Proyeksi PCA")
            st.caption("Sebaran multidimensi data uji dan latih; bukan peta batas kecamatan.")
            pca_loading = st.empty()
            render_skeleton_loader(pca_loading, "Menyiapkan visualisasi PCA", 3)
            pca_overview = build_pca_overview(training, results, model, colors)
            pca_loading.empty()
            st.plotly_chart(
                pca_overview,
                use_container_width=True,
                config={"displayModeBar": False},
            )
        with centroid_column:
            st.markdown("#### Profil Centroid")
            render_centroid_overview(model, labels)

        centroid_values = centroid_lookup(model)
        with st.expander("Lihat tabel centroid lengkap: skala asli dan Z-Score"):
            actual_centroids = model["centroid_asli"].copy().reset_index(drop=True)
            actual_centroids.insert(
                0,
                "Label Klaster",
                [
                    labels.get(cluster, f"Klaster {cluster}")
                    for cluster in range(len(actual_centroids))
                ],
            )
            actual_centroids.insert(0, "Klaster", range(len(actual_centroids)))
            std_centroids = model["centroid_std"].copy().reset_index(drop=True)
            std_centroids.insert(
                0,
                "Label Klaster",
                [
                    labels.get(cluster, f"Klaster {cluster}")
                    for cluster in range(len(std_centroids))
                ],
            )
            std_centroids.insert(0, "Klaster", range(len(std_centroids)))
            std_centroids["Interpretasi"] = [
                centroid_values.get(cluster, {}).get("Interpretasi", "")
                for cluster in range(len(std_centroids))
            ]
            original_table, zscore_table = st.columns(2)
            with original_table:
                st.markdown("**Centroid Skala Asli (Ton)**")
                st.dataframe(
                    style_numeric_table(actual_centroids),
                    use_container_width=True,
                    hide_index=True,
                )
            with zscore_table:
                st.markdown("**Centroid Z-Score**")
                st.dataframe(
                    style_numeric_table(std_centroids),
                    use_container_width=True,
                    hide_index=True,
                )

        st.markdown("### Profil klaster")
        st.caption("Karakteristik centroid dan narasi membantu membaca peran relatif tiap kelompok.")
        narrative_columns = st.columns(int(model["k"]))
        for cluster, container in zip(range(int(model["k"])), narrative_columns):
            with container:
                label = html.escape(str(labels.get(cluster, f"Klaster {cluster}")))
                score = model["silhouette_per_klaster"].get(cluster)
                score_markup = (
                    f'<div class="cluster-score"><i class="ph ph-chart-line"></i> Silhouette: {format_id(score, 3)}</div>'
                    if score is not None
                    else ""
                )
                narrative_text = str(
                    model["narasi_klaster"].get(cluster, "Narasi belum tersedia.")
                ).replace(f"Klaster {cluster}: ", "", 1)
                narrative = html.escape(narrative_text)
                st.markdown(
                    f"""
                    <article class="cluster-card cluster-{cluster}">
                      <h3>Klaster {cluster}</h3>
                      <div class="cluster-label">{label}</div>
                      {score_markup}
                      <p>{narrative}</p>
                    </article>
                    """,
                    unsafe_allow_html=True,
                )

    with tab_visual:
        st.markdown("### Eksplorasi klaster")
        st.caption("Pilih fitur untuk sumbu, lalu arahkan kursor ke titik uji untuk detail kecamatan.")
        axis_left, axis_right, cluster_filter = st.columns([1, 1, 2])
        x_feature = axis_left.selectbox("Sumbu X", features, index=0, key="axis_x")
        y_feature = axis_right.selectbox(
            "Sumbu Y", features, index=min(2, len(features) - 1), key="axis_y"
        )
        if not st.session_state.get("visible_clusters"):
            st.session_state["visible_clusters"] = list(range(int(model["k"])))
        visible_clusters = cluster_filter.multiselect(
            "Klaster yang ditampilkan",
            options=list(range(int(model["k"]))),
            default=list(range(int(model["k"]))),
            format_func=lambda cluster: f"Klaster {cluster}",
            key="visible_clusters",
        )
        cluster_filter.caption(
            " | ".join(
                f"{cluster}: {labels.get(cluster, f'Klaster {cluster}')}"
                for cluster in visible_clusters
            )
        )
        option_col_a, option_col_b = st.columns(2)
        show_training = option_col_a.toggle("Tampilkan sebaran data latih", value=True)
        show_centroids = option_col_b.toggle("Tampilkan centroid", value=True)
        scatter = go.Figure()
        for cluster in visible_clusters:
            train_part = training.loc[training["Klaster"] == cluster]
            if show_training:
                scatter.add_trace(
                    go.Scatter(
                        x=train_part[x_feature],
                        y=train_part[y_feature],
                        mode="markers",
                        name=f"Latih: Klaster {cluster}",
                        legendgroup=f"cluster-{cluster}",
                        marker={"size": 6, "color": colors[cluster], "opacity": 0.28},
                        hovertemplate=(
                            f"Data latih<br>{x_feature}: %{{x:,.2f}}"
                            f"<br>{y_feature}: %{{y:,.2f}}<extra></extra>"
                        ),
                    )
                )
            test_part = results.loc[results["Klaster"] == cluster]
            scatter.add_trace(
                go.Scatter(
                    x=test_part[x_feature],
                    y=test_part[y_feature],
                    mode="markers",
                    name=f"Uji: Klaster {cluster}",
                    legendgroup=f"cluster-{cluster}",
                    marker={
                        "size": 12,
                        "color": colors[cluster],
                        "line": {"color": "white", "width": 1},
                    },
                    customdata=np.column_stack(
                        [
                            test_part[columns["nama"]].astype(str),
                            test_part[features[2]],
                            test_part["Peran Distribusi"].astype(str),
                        ]
                    ),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        f"{x_feature}: %{{x:,.2f}}<br>{y_feature}: %{{y:,.2f}}"
                        "<br>Surplus/Defisit: %{customdata[1]:,.2f} Ton"
                        "<br>%{customdata[2]}<extra></extra>"
                    ),
                )
            )
            if show_centroids:
                center = centroid_lookup(model).get(cluster, {})
                scatter.add_trace(
                    go.Scatter(
                        x=[center.get(x_feature, np.nan)],
                        y=[center.get(y_feature, np.nan)],
                        mode="markers",
                        name=f"Centroid: Klaster {cluster}",
                        marker={
                            "symbol": "x",
                            "size": 17,
                            "color": colors[cluster],
                            "line": {"width": 3},
                        },
                        hovertemplate=f"Centroid Klaster {cluster}<extra></extra>",
                    )
                )
        scatter.update_layout(
            height=500,
            template="plotly_dark",
            font_family="DM Sans, sans-serif",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title=x_feature,
            yaxis_title=y_feature,
            legend_title="Kelompok data",
            hovermode="closest",
        )
        st.plotly_chart(scatter, use_container_width=True)

        st.markdown("### Proyeksi PCA 2D")
        pca_chart = go.Figure()
        for cluster in visible_clusters:
            train_part = training.loc[training["Klaster"] == cluster]
            test_part = results.loc[results["Klaster"] == cluster]
            if show_training:
                pca_chart.add_trace(
                    go.Scatter(
                        x=train_part["PCA 1"],
                        y=train_part["PCA 2"],
                        mode="markers",
                        name=f"Latih: Klaster {cluster}",
                        marker={"size": 6, "color": colors[cluster], "opacity": 0.28},
                        hovertemplate="Data latih<extra></extra>",
                    )
                )
            pca_chart.add_trace(
                go.Scatter(
                    x=test_part["PCA 1"],
                    y=test_part["PCA 2"],
                    mode="markers",
                    name=f"Uji: Klaster {cluster}",
                    marker={"size": 12, "color": colors[cluster]},
                    customdata=test_part[columns["nama"]].astype(str),
                    hovertemplate="<b>%{customdata}</b><br>PC1: %{x:.3f}<br>PC2: %{y:.3f}<extra></extra>",
                )
            )
        if show_centroids and visible_clusters:
            standardized_centers = model["centroid_std"].iloc[visible_clusters][
                features
            ].to_numpy(dtype=float)
            center_pca = model["pca"].transform(standardized_centers)
            pca_chart.add_trace(
                go.Scatter(
                    x=center_pca[:, 0],
                    y=center_pca[:, 1],
                    mode="markers+text",
                    text=[f"Centroid {cluster}" for cluster in visible_clusters],
                    textposition="top center",
                    name="Centroid",
                    marker={
                        "symbol": "x",
                        "size": 16,
                        "color": [colors[cluster] for cluster in visible_clusters],
                        "line": {"width": 3},
                    },
                    hovertemplate="%{text}<br>PC1: %{x:.3f}<br>PC2: %{y:.3f}<extra></extra>",
                )
            )
        pca_chart.update_layout(
            height=500,
            template="plotly_dark",
            font_family="DM Sans, sans-serif",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Komponen Utama 1",
            yaxis_title="Komponen Utama 2",
        )
        st.plotly_chart(pca_chart, use_container_width=True)

        distribution = (
            results.groupby("Klaster", as_index=False)
            .size()
            .rename(columns={"size": "Jumlah Kecamatan"})
        )
        distribution["Label"] = distribution["Klaster"].map(
            lambda cluster: f"{cluster}: {labels.get(cluster, '')}"
        )
        distribution["Persentase"] = (
            distribution["Jumlah Kecamatan"] / len(results) * 100
        )
        st.subheader("Distribusi Kecamatan per Klaster")
        bars = go.Figure()
        bars.add_trace(
            go.Bar(
                x=distribution["Label"],
                y=distribution["Jumlah Kecamatan"],
                marker_color=[colors[int(cluster)] for cluster in distribution["Klaster"]],
                text=[
                    f"{count} ({format_id(percent, 1)}%)"
                    for count, percent in zip(
                        distribution["Jumlah Kecamatan"], distribution["Persentase"]
                    )
                ],
                textposition="outside",
                hovertemplate="%{x}<br>%{y} kecamatan<extra></extra>",
            )
        )
        bars.update_layout(
            height=390,
            template="plotly_dark",
            font_family="DM Sans, sans-serif",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Klaster",
            yaxis_title="Jumlah Kecamatan",
            showlegend=False,
        )
        st.plotly_chart(bars, use_container_width=True)

    with tab_list:
        st.subheader("Daftar Kecamatan")
        filter_col, search_summary = st.columns([1, 2])
        cluster_options = ["Semua Klaster"] + list(range(int(model["k"])))
        selected_cluster = filter_col.selectbox("Filter klaster", cluster_options)
        if global_search.strip():
            search_summary.caption(f'Pencarian aktif: "{global_search.strip()}"')
        else:
            search_summary.caption("Gunakan kotak pencarian pada header untuk mencari kecamatan.")
        filtered = results.copy()
        if selected_cluster != "Semua Klaster":
            filtered = filtered.loc[filtered["Klaster"] == selected_cluster]
        if global_search.strip():
            filtered = filtered.loc[
                filtered[columns["nama"]]
                .astype(str)
                .str.contains(global_search.strip(), case=False, na=False)
            ]

        display_columns = [
            column
            for column in [
                columns.get("kode"),
                columns.get("nama"),
                columns.get("luas"),
                *features,
                "Klaster",
                "Label Klaster",
                "Peran Distribusi",
            ]
            if column and column in filtered.columns
        ]
        st.caption(f"Menampilkan {len(filtered)} dari {len(results)} kecamatan.")
        st.dataframe(
            style_numeric_table(filtered[display_columns]),
            use_container_width=True,
            hide_index=True,
        )
        report = build_excel_report(results, model)
        st.download_button(
            "Unduh laporan klaster (.xlsx)",
            data=report,
            file_name="laporan_klaster_beras_konawe_selatan.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    with tab_route:
        st.markdown("### Optimasi Rute Distribusi Beras")
        st.caption(
            "Rute dihitung pada graf jarak kecamatan, sedangkan status surplus/defisit "
            "dan klaster mengikuti hasil analisis serta parameter aktif."
        )
        if not ROUTE_GRAPH_PATH.is_file():
            st.error(f"Artefak graf tidak ditemukan: {ROUTE_GRAPH_PATH}")
        else:
            route_loading = st.empty()
            render_skeleton_loader(route_loading, "Memuat jaringan kecamatan", 3)
            try:
                route_artifact = load_route_artifact(str(ROUTE_GRAPH_PATH))
            except (
                OSError,
                EOFError,
                ModuleNotFoundError,
                TypeError,
                ValueError,
                KeyError,
            ) as error:
                st.error(f"Artefak graf gagal dimuat: {error}")
            else:
                route_loading.empty()
                render_route_tab(
                    route_artifact,
                    results,
                    model,
                    columns["nama"],
                    features[2],
                )
            finally:
                route_loading.empty()

    st.sidebar.divider()
    with st.sidebar.expander("Simulasi kecamatan baru", expanded=False):
        st.caption("Isi data untuk melihat estimasi neraca dan peran distribusi.")
        with st.form("what_if_form", clear_on_submit=False):
            new_name = st.text_input("Nama Kecamatan")
            new_area = st.number_input("Luas Panen (Ha)", min_value=0.0, value=0.0, step=1.0)
            new_production = st.number_input(
                "Produksi GKG (Ton)", min_value=0.0, value=0.0, step=100.0
            )
            new_stock = st.number_input(
                "Stok Awal Gudang (Ton)", min_value=0.0, value=0.0, step=10.0
            )
            new_population = st.number_input(
                "Jumlah Penduduk (Jiwa)", min_value=0.0, value=0.0, step=100.0
            )
            submitted = st.form_submit_button("Hitung simulasi", use_container_width=True)
        if submitted:
            if not new_name.strip():
                st.error("Nama kecamatan harus diisi.")
            else:
                simulation = {
                    columns["nama"]: new_name.strip(),
                    columns["luas"]: new_area,
                    columns["gkg"]: new_production,
                    columns["stok"]: new_stock,
                    columns["penduduk"]: new_population,
                }
                st.session_state["what_if_row"] = simulation

        simulation_row = st.session_state.get("what_if_row")
        if simulation_row:
            simulation_loading = st.empty()
            if submitted:
                render_skeleton_loader(
                    simulation_loading,
                    "Menghitung simulasi kecamatan",
                    3,
                )
            try:
                simulated = predict_frame(
                    compute_features(pd.DataFrame([simulation_row]), columns, parameters),
                    model,
                )
                simulated = add_distribution_role(simulated, model).iloc[0]
            except (ValueError, KeyError) as error:
                st.error(f"Simulasi gagal dihitung: {error}")
            else:
                cluster = int(simulated["Klaster"])
                st.success(
                    f"Surplus/Defisit: {format_id(simulated[features[2]])} Ton"
                )
                st.write(
                    f"Klaster {cluster}: {labels.get(cluster, 'Tanpa label')}"
                )
                st.info(simulated["Peran Distribusi"])
            finally:
                simulation_loading.empty()


if __name__ == "__main__":
    main()
