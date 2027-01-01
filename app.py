from __future__ import annotations

import base64
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestCentroid
from sklearn.preprocessing import StandardScaler


# -----------------------------------------------------------------------------
# Page configuration and visual system
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="PhoneScope | Cluster Intelligence",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATASET_B64 = (
    "bW9kZWwsYnJhbmQscHJpY2VfcnMscmFtX2diLGJhdHRlcnlfbWFoLGNhbWVyYV9tcCx3ZWlnaHRfZyxzY3JlZW5faW5jaApMdW1v"
    "IFBvY2tldCAxOSxMdW1vLCLigrkzOCw1OTkiLDgsMzMwMCw1MCwxNDcsNi4wCkF1cml4IEFybW9yIDMsQXVyaXgsMTQ0OTksNkdC"
    "LDcyMDAsNDgsMjc5LDYuNgpaZW50cmEgVWx0cmEgMjgsWmVudHJhLDg5Nzk5LDE2LDQ2MDAgbUFoLDEwOCwyMDUsNi42CkF1cml4"
    "IFNwYXJrIDI2LGF1cml4LCLigrk3LDY5OSIsNkdCLDUxMDAsOCwxOTcsNi42ClZleGEgTm92YSA4LFZleGEsMjE2OTksOCw0OTAw"
    "LDUwLDE5MCw2LjgKWmVudHJhIFNwYXJrIDMyLFplbnRyYSw4MTk5LDRHQiw0OTAwLDEzLDE5Myw2LjYKQXVyaXggUm9jayAxNyxB"
    "dXJpeCwi4oK5MTcsNzk5Iiw2LDc2MDAgbUFoLCwyODIsNi4yCkx1bW8gQXJtb3IgMjQsTHVtbywxOTk5OSw2R0IsODQwMCw0OCwy"
    "ODIsNi40ClZleGEgTWluaSAxNixWRVhBLDQ3Nzk5LDgsMzMwMCw1MCwxNDAsNi4wCktvdm8gVWx0cmEgMTEsS292bywi4oK5OTQs"
    "NDk5IiwxMkdCLDUxMDAsMTA4LDIwOCw2LjkKS292byBFbGl0ZSAyMyxLb3ZvLDc5Nzk5LDE2LDQ2MDAgbUFoLDEwOCwyMDMsNi43"
    "ClplbnRyYSBSb2NrIDIzLFplbnRyYSwxOTM5OSw2R0IsODIwMCwxMywyNzIsNi40ClplbnRyYSBQdWxzZSAyMSxaZW50cmEsIuKC"
    "uTM0LDY5OSIsOCw0ODAwLDUwLDE4Miw2NS4wClZleGEgRWRnZSAxOCxWZXhhLDIyMTk5LDhHQiw0OTAwLDY0LDE2Nyw2LjcKVmV4"
    "YSBFbGl0ZSAyMyx2ZXhhICw3MTM5OSwxNiw0NjAwIG1BaCwxMDgsMjA3LDYuNwpBdXJpeCBNaW5pIDM0LEF1cml4LCLigrk0Niw5"
    "OTkiLDhHQiwzMTAwLDUwLDEzOCw1LjcKWmVudHJhIEVkZ2UgMTEsWmVudHJhLDI4NTk5LDgsNTUwMCw2NCwxNzgsNi42ClZleGEg"
    "U3BhcmsgMTUsVmV4YSw4Njk5LDNHQiw1MDAwLDEzLDIwMyw2LjQKVmV4YSBFbGl0ZSAzLFZleGEsIuKCuTgzLDU5OSIsMTIsNDgw"
    "MCBtQWgsMTA4LDIwNyw2LjgKTHVtbyBQdWxzZSAzNyxMdW1vLDI2OTk5LDhHQiw0OTAwLDUwLDE3Miw2LjcKVmV4YSBVbHRyYSAx"
    "NyxWZXhhLDg2NDk5LDEyLDQ2MDAsMTA4LDIwMSw2LjgKS292byBTcGFyayAzNCxLb3ZvICwi4oK5OCw2OTkiLDNHQiw0ODAwLDgs"
    "MjAwLDYuNQpWZXhhIE5lbyAxNyxWZXhhLDQzMzk5LDgsMzYwMCBtQWgsNjQsMTQ5LDUuOQpBdXJpeCBTcGFyayAzMCxBdXJpeCwx"
    "MTI5OSw2R0IsNTAwMCwxMywyMDMsNi41ClplbnRyYSBFbGl0ZSA1LFplbnRyYSwi4oK5ODIsMjk5IiwxMiw0NzAwLDEwOCwyMDcs"
    "Ni45CkF1cml4IE1pbmkgMTAsQXVyaXgsNDY2OTksOEdCLDM1MDAsLDE1Miw2LjAKWmVudHJhIFRpdGFuIDM3LFplbnRyYSwxNDE5"
    "OSw2LDczMDAgbUFoLDUwLDI4NSw2LjQKVmV4YSBQdWxzZSA2LFZleGEsIuKCuTIwLDU5OSIsOEdCLDQ2MDAsNjQsMTczLDYuOApW"
    "ZXhhIE5lbyAxNSxWZXhhLDQzODk5LDgsMzYwMCw2NCwxNTUsNi4wCkF1cml4IEdvIDIyLEF1cml4LDg2OTksNEdCLDUyMDAsOCwy"
    "MDgsNi43ClZleGEgR28gMzgsVmV4YSwi4oK5OCw2OTkiLDYsNDgwMCBtQWgsMTMsMjAxLDU4LjAKQXVyaXggTGl0ZSAyOSxBdXJp"
    "eCw3Njk5LDRHQiw0NjAwLDE2LDE5OSw2LjYKWmVudHJhIFNwYXJrIDEzLFplbnRyYSw2MDk5LDYsNDgwMCwxMywxOTQsNi40CkF1"
    "cml4IFB1bHNlIDI4LEF1cml4LCLigrkyOSwzOTkiLDhHQiw1MzAwLDUwLDE3Nyw2LjYKTHVtbyBVbHRyYSAxMyxMdW1vLDczNDk5"
    "LDEyLDQ3MDAgbUFoLDEwOCwyMDksNi42ClplbnRyYSBQb2NrZXQgMzYsWmVudHJhLDQ5Njk5LDhHQiwzOTAwLDUwLDE0NSw2LjAK"
    "VmV4YSBOb3ZhIDE1LFZleGEsIuKCuTIzLDU5OSIsOCw0OTAwLDY0LDE4MCw2LjcKWmVudHJhIFJvY2sgNixaZW50cmEsMjAxOTks"
    "NkdCLDc0MDAsMTMsMjgxLDYuNApWZXhhIEVsaXRlIDQsVmV4YSw4NTA5OSwxMiw0NTAwIG1BaCwxMDgsMjA3LDcuMApBdXJpeCBO"
    "ZW8gNSxBdXJpeCwi4oK5NTAsMDk5Iiw4R0IsMzgwMCw2NCwxNTgsNS45ClplbnRyYSBHbyA1LFplbnRyYSw5ODk5LDYsNTEwMCwx"
    "MywyMDUsNi4zClplbnRyYSBSb2NrIDE2LFplbnRyYSwyMTA5OSw2R0IsNzUwMCw1MCwyODEsNi43Cktvdm8gRWRnZSAzNyxLb3Zv"
    "LCLigrkyOCwzOTkiLDgsNTAwMCBtQWgsNjQsMTg4LDYuNQpaZW50cmEgTm92YSAyNixaZW50cmEsMjc1OTksOEdCLDUzMDAsNjQs"
    "MTc4LDYuOApBdXJpeCBSb2NrIDM2LEF1cml4LDE2Mzk5LDYsNzMwMCwxMywyODIsNi40Ckx1bW8gUHJvIE1heCAxMSxMdW1vLCLi"
    "grk3OSw5OTkiLDEyR0IsNDkwMCwxMDgsMTk5LDYuNwpaZW50cmEgU3BhcmsgMzcsWmVudHJhLDk0OTksNCw0OTAwIG1BaCw4LDIw"
    "NCw2LjQKS292byBUaXRhbiAyOSxLb3ZvLDE3Njk5LDZHQiw3MTAwLDEzLDI3Nyw2LjQKTHVtbyBFZGdlIDgsTHVtbywi4oK5MjYs"
    "Mjk5Iiw4LDQ3MDAsNjQsMTg3LDYuNwpMdW1vIE5lbyAyMSxMdW1vLDM5OTk5LDhHQiwzNzAwLDY0LDE0MCw2LjAKVmV4YSBOb3Zh"
    "IDgsVmV4YSwyMTY5OSw4LDQ5MDAsNTAsMTkwLDYuOApMdW1vIFB1bHNlIDM3LEx1bW8sMjY5OTksOEdCLDQ5MDAsNTAsMTcyLDYu"
    "Nwo="
)
FEATURES = ["price_rs", "ram_gb", "battery_mah", "camera_mp", "weight_g", "screen_inch"]
CLUSTER_NAMES = {
    0: "Budget",
    1: "Flagship",
    2: "Rugged",
    3: "Compact",
    4: "Mid-range",
}
CLUSTER_DESCRIPTIONS = {
    "Budget": "Value-focused phones with entry-level specifications and lower prices.",
    "Flagship": "Premium phones with higher prices, RAM and camera specifications.",
    "Rugged": "Heavy-duty devices with notably larger batteries and higher weight.",
    "Compact": "Lighter devices with relatively smaller screens and lower weight.",
    "Mid-range": "Balanced devices that sit between entry-level and premium profiles.",
}

st.markdown(
    """
    <style>
      :root { color-scheme: light; }
      html, body, [data-testid="stAppViewContainer"],
      [data-testid="stMain"], [data-testid="stHeader"],
      .stApp, .stAppViewContainer {
        background: #ffffff !important;
        color: #000000 !important;
      }

      /* Make every Streamlit text element black. */
      .stApp, .stApp *,
      [data-testid="stSidebar"], [data-testid="stSidebar"] *,
      [data-testid="stMarkdownContainer"],
      [data-testid="stMarkdownContainer"] *,
      [data-testid="stCaptionContainer"],
      [data-testid="stCaptionContainer"] *,
      [data-testid="stMetric"] *,
      [data-testid="stDataFrame"] *,
      [data-testid="stTable"] *,
      [data-testid="stTabs"] *,
      [data-testid="stRadio"] *,
      [data-testid="stSelectbox"] *,
      [data-testid="stMultiSelect"] *,
      [role="listbox"] *, [role="option"] {
        color: #000000 !important;
      }

      [data-testid="stSidebar"],
      [data-testid="stSidebar"] > div {
        background: #ffffff !important;
        border-right: 1px solid #dddddd !important;
      }

      h1, h2, h3, h4, h5, h6, p, label, span, small, li,
      .stMarkdown, .stCaption, .stText, .stRadio, .stSelectbox {
        color: #000000 !important;
      }

      .block-container {
        padding-top: 1.6rem;
        padding-bottom: 3rem;
        max-width: 1500px;
      }

      [data-testid="stMetric"] {
        background: #ffffff !important;
        border: 1px solid #dddddd !important;
        border-radius: 16px !important;
        padding: 17px 18px !important;
        box-shadow: none !important;
      }

      [data-testid="stMetricLabel"],
      [data-testid="stMetricValue"],
      [data-testid="stMetricDelta"] {
        color: #000000 !important;
      }

      [data-testid="stDataFrame"],
      [data-testid="stTable"] {
        background: #ffffff !important;
        border: 1px solid #dddddd !important;
        border-radius: 12px !important;
        overflow: hidden;
      }

      .hero, .soft-card, .metric-card {
        background: #ffffff !important;
        color: #000000 !important;
        border: 1px solid #dddddd !important;
        border-radius: 16px !important;
        box-shadow: none !important;
      }

      .hero-title, .hero-copy, .eyebrow, .section-kicker,
      .soft-card h3, .soft-card p, .pill, .sidebar-logo,
      .sidebar-logo span, .sidebar-sub, .small-note {
        color: #000000 !important;
      }

      .pill {
        display: inline-block;
        background: #f5f5f5 !important;
        border: 1px solid #cccccc !important;
        color: #000000 !important;
        padding: 5px 10px;
        border-radius: 99px;
        font-size: .75rem;
        font-weight: 700;
      }

      div[data-baseweb="select"] > div,
      div[data-baseweb="select"] *,
      .stNumberInput input, .stTextInput input,
      .stTextArea textarea, [data-baseweb="input"] input {
        background: #ffffff !important;
        color: #000000 !important;
        border-color: #bdbdbd !important;
      }

      [data-baseweb="popover"], [data-baseweb="menu"],
      [role="listbox"], [role="option"] {
        background: #ffffff !important;
        color: #000000 !important;
      }

      .stButton button, .stFormSubmitButton button,
      .stDownloadButton button {
        background: #f2f2f2 !important;
        color: #000000 !important;
        border: 1px solid #999999 !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
      }

      .stButton button:hover, .stFormSubmitButton button:hover,
      .stDownloadButton button:hover {
        background: #e8e8e8 !important;
        color: #000000 !important;
        border-color: #555555 !important;
      }

      [data-testid="stHeader"] {
        background: #ffffff !important;
      }

      [data-testid="stToolbar"] {
        background: #ffffff !important;
      }

      hr { border-color: #dddddd !important; }

      /* Streamlit dataframe grid theme variables. */
      [data-testid="stDataFrame"] {
        --gdg-bg-cell: #ffffff;
        --gdg-bg-cell-medium: #f7f7f7;
        --gdg-text-dark: #000000;
        --gdg-text-medium: #000000;
        --gdg-border-color: #dddddd;
      }

      /* Remove every decorative text highlight, badge fill, and alert fill. */
      .stApp mark,
      .stApp .pill,
      .stApp [data-testid="stMetricDelta"],
      .stApp [data-testid="stAlert"],
      .stApp [data-testid="stAlert"] *,
      .stApp [data-testid="stNotification"],
      .stApp [data-testid="stNotification"] *,
      .stApp [data-baseweb="tag"],
      .stApp [data-baseweb="tag"] *,
      .stApp [data-testid="stStatusWidget"],
      .stApp [data-testid="stStatusWidget"] * {
        background: transparent !important;
        background-color: transparent !important;
        color: #000000 !important;
        border: none !important;
        box-shadow: none !important;
        text-shadow: none !important;
      }

      .stApp mark,
      .stApp .pill,
      .stApp [data-testid="stMetricDelta"],
      .stApp [data-baseweb="tag"] {
        padding: 0 !important;
        border-radius: 0 !important;
      }

      /* Plain black text only: remove all decorative text highlights and badge fills. */
      .stApp mark,
      .stApp .pill,
      .stApp [data-testid="stMetricDelta"],
      .stApp [data-baseweb="tag"],
      .stApp [data-testid="stAlert"],
      .stApp [data-testid="stAlert"] *,
      .stApp [data-testid="stNotification"],
      .stApp [data-testid="stNotification"] *,
      .stApp [data-testid="stToast"],
      .stApp [data-testid="stToast"] *,
      .stApp [data-testid="stStatusWidget"],
      .stApp [data-testid="stStatusWidget"] * {
        background: transparent !important;
        background-color: transparent !important;
        color: #000000 !important;
        border-color: transparent !important;
        box-shadow: none !important;
        text-shadow: none !important;
      }

      .stApp mark,
      .stApp .pill,
      .stApp [data-testid="stMetricDelta"],
      .stApp [data-baseweb="tag"] {
        padding: 0 !important;
        border-radius: 0 !important;
      }

      @media (prefers-reduced-motion: reduce) {
        *, *:before, *:after {
          animation: none !important;
          transition: none !important;
        }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Fixed, bundled dataset. No CSV upload control is provided in this app.
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_and_clean_data() -> tuple[pd.DataFrame, dict[str, int]]:
    # The fixed project dataset is embedded in this file; no upload or CSV path is needed.
    raw = pd.read_csv(io.BytesIO(base64.b64decode(DATASET_B64)))
    required = {"model", "brand", "price_rs", "ram_gb", "battery_mah", "camera_mp", "weight_g", "screen_inch"}
    missing_columns = required.difference(raw.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}")

    original_rows = len(raw)
    duplicate_rows = int(raw.duplicated().sum())
    df = raw.drop_duplicates().copy()

    df["model"] = df["model"].astype(str).str.strip()
    df["brand"] = df["brand"].astype(str).str.strip().str.title()
    df["price_rs"] = pd.to_numeric(
        df["price_rs"].astype(str).str.replace("₹", "", regex=False).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )
    df["ram_gb"] = pd.to_numeric(
        df["ram_gb"].astype(str).str.replace("GB", "", regex=False).str.strip(), errors="coerce"
    )
    df["battery_mah"] = pd.to_numeric(
        df["battery_mah"].astype(str).str.replace("mAh", "", regex=False).str.strip(), errors="coerce"
    )
    df["camera_mp"] = pd.to_numeric(df["camera_mp"], errors="coerce")
    df["weight_g"] = pd.to_numeric(df["weight_g"], errors="coerce")
    df["screen_inch"] = pd.to_numeric(df["screen_inch"], errors="coerce")

    # Match the notebook's cleaning rule for misplaced decimal values (e.g. 65 -> 6.5).
    screen_corrections = int((df["screen_inch"] > 10).sum())
    df.loc[df["screen_inch"] > 10, "screen_inch"] = df.loc[df["screen_inch"] > 10, "screen_inch"] / 10

    camera_missing = int(df["camera_mp"].isna().sum())
    if camera_missing:
        df["camera_mp"] = df["camera_mp"].fillna(df["camera_mp"].median())

    # Required numeric values must exist for scaling/clustering.
    df = df.dropna(subset=FEATURES + ["model", "brand"]).reset_index(drop=True)
    cleaning = {
        "original_rows": original_rows,
        "duplicates_removed": duplicate_rows,
        "camera_values_filled": camera_missing,
        "screen_values_corrected": screen_corrections,
        "clean_rows": len(df),
    }
    return df, cleaning


@st.cache_data(show_spinner=False)
def run_clustering(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, float]], np.ndarray]:
    result = df.copy()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(result[FEATURES])

    tree = linkage(scaled, method="ward")
    scores: list[dict[str, float]] = []
    for k in range(2, min(8, len(result))):
        trial_labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(scaled)
        scores.append({"clusters": int(k), "silhouette": float(silhouette_score(scaled, trial_labels))})

    # Keep the five-cluster configuration used in the supplied notebook.
    cluster_model = AgglomerativeClustering(n_clusters=5, linkage="ward")
    result["cluster"] = cluster_model.fit_predict(scaled)
    result["segment"] = result["cluster"].map(CLUSTER_NAMES)
    profile = result.groupby(["cluster", "segment"], as_index=False)[FEATURES].mean().round(1)
    counts = result.groupby(["cluster", "segment"]).size().reset_index(name="phones")
    profile = profile.merge(counts, on=["cluster", "segment"], how="left")
    return result, profile, pd.DataFrame(scores), tree, scaled


def money(value: float) -> str:
    return f"₹{value:,.0f}"


def page_header(kicker: str, title: str, copy: str) -> None:
    st.markdown(f'<div class="section-kicker">{kicker}</div><h1 style="margin-top:0">{title}</h1><p style="max-width:850px">{copy}</p>', unsafe_allow_html=True)


def format_phone_table(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame[["model", "brand", "price_rs", "ram_gb", "battery_mah", "camera_mp", "weight_g", "screen_inch", "segment"]].copy()
    display = display.rename(columns={
        "model": "Model", "brand": "Brand", "price_rs": "Price (₹)", "ram_gb": "RAM (GB)",
        "battery_mah": "Battery (mAh)", "camera_mp": "Camera (MP)", "weight_g": "Weight (g)",
        "screen_inch": "Screen (inch)", "segment": "Cluster",
    })
    display["Price (₹)"] = display["Price (₹)"].map(lambda x: f"₹{x:,.0f}")
    display["Screen (inch)"] = display["Screen (inch)"].map(lambda x: f"{x:.1f}")
    return display


try:
    phones_raw, cleaning = load_and_clean_data()
    phones, profile, silhouette_df, tree, scaled = run_clustering(phones_raw)
except Exception as exc:  # Keep a helpful app error instead of a blank screen.
    st.error(f"The bundled dataset could not be loaded: {exc}")
    st.stop()


# -----------------------------------------------------------------------------
# Sidebar navigation
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand"><div class="sidebar-logo">Phone<span>Scope</span></div>'
        '<div class="sidebar-sub">CLUSTER INTELLIGENCE · ML PROJECT</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<span class="pill">● DATASET CONNECTED</span>', unsafe_allow_html=True)
    st.write("")
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Dataset Explorer", "Cluster Lab", "Phone Finder"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("**MODEL SETTINGS**")
    st.caption("Agglomerative Clustering · Ward linkage")
    st.caption("StandardScaler · 5 clusters")
    st.divider()
    st.markdown('<div class="small-note">Fixed project dataset<br>CSV upload is disabled.<br>Built for portfolio demonstration.</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Overview
# -----------------------------------------------------------------------------
if page == "Overview":
    st.markdown(
        '<div class="hero"><div class="eyebrow">Machine learning · Unsupervised learning</div>'
        '<div class="hero-title">Discover the shape<br>of the smartphone market.</div>'
        '<div class="hero-copy">Explore phone profiles with Hierarchical Clustering. Compare specifications, '
        'inspect the dendrogram, and understand five distinct device segments from one fixed dataset.</div></div>',
        unsafe_allow_html=True,
    )
    st.write("")
    avg_price = phones["price_rs"].mean()
    avg_ram = phones["ram_gb"].mean()
    avg_battery = phones["battery_mah"].mean()
    score_5 = float(silhouette_df.loc[silhouette_df["clusters"] == 5, "silhouette"].iloc[0])

    a, b, c, d = st.columns(4)
    a.metric("Phones analysed", f"{len(phones)}", f"{cleaning['duplicates_removed']} duplicates removed")
    b.metric("Device brands", f"{phones['brand'].nunique()}", "Across the dataset")
    c.metric("Average price", money(avg_price), "Indian rupees")
    d.metric("Silhouette score", f"{score_5:.3f}", "5-cluster model")

    st.write("")
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown("### Segment distribution")
        counts = phones["segment"].value_counts().rename_axis("Segment").reset_index(name="Phones")
        counts["Segment"] = pd.Categorical(counts["Segment"], categories=list(CLUSTER_NAMES.values()), ordered=True)
        counts = counts.sort_values("Segment")
        fig = px.bar(counts, x="Segment", y="Phones", color="Segment", text="Phones")
        fig.update_traces(textposition="outside", marker_line_width=0)
        fig.update_layout(template="plotly_white", height=330, margin=dict(l=10, r=10, t=20, b=10),
                          paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(color="#000000"), showlegend=False,
                          xaxis_title="", yaxis_title="Number of phones")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with right:
        st.markdown("### What the clusters describe")
        for segment in CLUSTER_NAMES.values():
            st.markdown(
                f'<div class="soft-card" style="min-height:0;margin-bottom:10px;padding:13px 16px">'
                f'<h3>{segment}</h3><p>{CLUSTER_DESCRIPTIONS[segment]}</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown("### Dataset health")
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Rows in source", cleaning["original_rows"])
    h2.metric("Duplicates removed", cleaning["duplicates_removed"])
    h3.metric("Camera values filled", cleaning["camera_values_filled"])
    h4.metric("Screen values corrected", cleaning["screen_values_corrected"])
    st.caption("Cleaning follows the uploaded notebook: remove duplicate rows, clean numeric units, correct screen values above 10, and fill missing camera values with the median.")


# -----------------------------------------------------------------------------
# Dataset Explorer
# -----------------------------------------------------------------------------
elif page == "Dataset Explorer":
    page_header("YOUR DATA · READ-ONLY", "Dataset Explorer", "Browse the preloaded phone specifications. The app has no CSV upload control; all analysis uses the bundled phone_specs.csv file.")

    f1, f2, f3 = st.columns([1, 1, 1.2])
    brands = sorted(phones["brand"].unique().tolist())
    with f1:
        selected_brands = st.multiselect("Brand", brands, default=brands)
    with f2:
        selected_segments = st.multiselect("Cluster", list(CLUSTER_NAMES.values()), default=list(CLUSTER_NAMES.values()))
    with f3:
        search = st.text_input("Search phone model", placeholder="Type a model name...")

    filtered = phones[phones["brand"].isin(selected_brands) & phones["segment"].isin(selected_segments)]
    if search.strip():
        filtered = filtered[filtered["model"].str.contains(search.strip(), case=False, na=False)]

    m1, m2, m3 = st.columns(3)
    m1.metric("Matching phones", len(filtered))
    m2.metric("Brands shown", filtered["brand"].nunique())
    m3.metric("Average listed price", money(filtered["price_rs"].mean()) if len(filtered) else "—")
    st.dataframe(format_phone_table(filtered), use_container_width=True, hide_index=True, height=470)

    st.markdown("### Data preparation notes")
    note1, note2, note3 = st.columns(3)
    with note1:
        st.markdown('<div class="soft-card"><h3>Duplicate rows</h3><p>Exact duplicate records are removed before clustering.</p></div>', unsafe_allow_html=True)
    with note2:
        st.markdown('<div class="soft-card"><h3>Numeric cleanup</h3><p>₹, commas, GB and mAh text are removed before numeric conversion.</p></div>', unsafe_allow_html=True)
    with note3:
        st.markdown('<div class="soft-card"><h3>Missing values</h3><p>Missing camera values are replaced with the camera median.</p></div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Cluster Lab
# -----------------------------------------------------------------------------
elif page == "Cluster Lab":
    page_header("MODEL INSIGHTS", "Cluster Lab", "Inspect how the hierarchy is formed, compare cluster counts, and review the average specification profile of each phone segment.")

    score5 = float(silhouette_df.loc[silhouette_df["clusters"] == 5, "silhouette"].iloc[0])
    score6 = float(silhouette_df.loc[silhouette_df["clusters"] == 6, "silhouette"].iloc[0])
    s1, s2, s3 = st.columns(3)
    s1.metric("Linkage method", "Ward")
    s2.metric("Selected clusters", "5", "Same as your notebook")
    s3.metric("Silhouette score", f"{score5:.3f}", f"6 clusters: {score6:.3f}")

    tab1, tab2, tab3 = st.tabs(["Dendrogram", "Cluster profiles", "Silhouette comparison"])
    with tab1:
        st.markdown("#### Hierarchical tree")
        st.caption("Each merge joins two observations or groups. The vertical distance represents the merge distance.")
        fig, ax = plt.subplots(figsize=(15, 6.5))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        dendrogram(tree, labels=phones["model"].tolist(), leaf_rotation=90, leaf_font_size=7, ax=ax,
                   color_threshold=None, above_threshold_color="#333333")
        ax.set_ylabel("Merge distance", color="#000000")
        ax.set_xlabel("Phone models", color="#000000")
        ax.set_title("Ward linkage dendrogram", color="#000000", pad=14, fontsize=15, fontweight="bold")
        ax.tick_params(colors="#000000", labelsize=7)
        for spine in ax.spines.values():
            spine.set_color("#999999")
        ax.grid(axis="y", alpha=.12, color="#999999")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with tab2:
        st.markdown("#### Average profile by cluster")
        profile_display = profile.rename(columns={
            "cluster": "Cluster ID", "segment": "Segment", "price_rs": "Avg price (₹)",
            "ram_gb": "Avg RAM (GB)", "battery_mah": "Avg battery (mAh)", "camera_mp": "Avg camera (MP)",
            "weight_g": "Avg weight (g)", "screen_inch": "Avg screen (inch)", "phones": "Phones",
        })
        st.dataframe(profile_display, use_container_width=True, hide_index=True)
        metric_feature = st.selectbox("Compare feature", FEATURES, format_func=lambda v: {
            "price_rs": "Price (₹)", "ram_gb": "RAM (GB)", "battery_mah": "Battery (mAh)",
            "camera_mp": "Camera (MP)", "weight_g": "Weight (g)", "screen_inch": "Screen (inch)"}[v])
        chart_profile = profile[["segment", metric_feature]].sort_values(metric_feature)
        fig2 = px.bar(chart_profile, x="segment", y=metric_feature, color="segment", text_auto=".1f")
        fig2.update_layout(template="plotly_white", height=330, margin=dict(l=10, r=10, t=15, b=10),
                           paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(color="#000000"), showlegend=False,
                           xaxis_title="", yaxis_title=metric_feature.replace("_", " ").title())
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})
    with tab3:
        st.markdown("#### Choosing the number of clusters")
        score_fig = px.line(silhouette_df, x="clusters", y="silhouette", markers=True, text="silhouette")
        score_fig.update_traces(line_width=3, marker_size=10, textposition="top center")
        score_fig.update_layout(template="plotly_white", height=360, margin=dict(l=10, r=10, t=25, b=10),
                                paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(color="#000000"),
                                xaxis_title="Number of clusters (k)", yaxis_title="Silhouette score")
        st.plotly_chart(score_fig, use_container_width=True, config={"displayModeBar": False})
        st.info("The notebook uses 5 clusters. In this dataset, k=5 scores 0.656 and k=6 scores 0.654. The scores are nearly equal, so retaining 5 keeps the segments simpler without a meaningful silhouette-score loss.")


# -----------------------------------------------------------------------------
# Phone Finder: inference only, does not append to or modify the bundled dataset.
# -----------------------------------------------------------------------------
elif page == "Phone Finder":
    page_header("INTERACTIVE DEMO", "Find a phone segment", "Enter a phone's specifications to find the closest learned cluster profile. This is a nearest-centroid assignment, not a price recommendation or a guarantee of product quality.")

    scaler = StandardScaler().fit(phones[FEATURES])
    scaled_data = scaler.transform(phones[FEATURES])
    centroids = NearestCentroid()
    centroids.fit(scaled_data, phones["cluster"])

    st.markdown("#### Phone specifications")
    with st.form("phone_profile_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            price = st.number_input("Price (₹)", min_value=1000, max_value=500000, value=18000, step=1000)
            ram = st.number_input("RAM (GB)", min_value=1, max_value=64, value=6, step=1)
        with c2:
            battery = st.number_input("Battery (mAh)", min_value=1000, max_value=20000, value=5000, step=100)
            camera = st.number_input("Camera (MP)", min_value=1, max_value=300, value=50, step=1)
        with c3:
            weight = st.number_input("Weight (g)", min_value=80, max_value=500, value=195, step=1)
            screen = st.number_input("Screen size (inch)", min_value=4.0, max_value=10.0, value=6.5, step=0.1, format="%.1f")
        submitted = st.form_submit_button("Analyse phone profile", use_container_width=True)

    if submitted:
        new_phone = pd.DataFrame([{
            "price_rs": price, "ram_gb": ram, "battery_mah": battery,
            "camera_mp": camera, "weight_g": weight, "screen_inch": screen,
        }], columns=FEATURES)
        new_scaled = scaler.transform(new_phone)
        predicted_cluster = int(centroids.predict(new_scaled)[0])
        segment = CLUSTER_NAMES[predicted_cluster]
        centroid_distances = np.linalg.norm(centroids.centroids_ - new_scaled, axis=1)
        matched_distance = float(centroid_distances[predicted_cluster])
        st.success(f"Closest segment: {segment}")
        st.markdown(
            f'<div class="soft-card" style="border-color:rgba(99,226,208,.32)">'
            f'<div class="eyebrow">MATCHED PROFILE</div><h2 style="margin:8px 0 6px">{segment}</h2>'
            f'<p>{CLUSTER_DESCRIPTIONS[segment]}</p>'
            f'<p class="small-note">Cluster ID: {predicted_cluster} · Standardized centroid distance: {matched_distance:.2f}</p></div>',
            unsafe_allow_html=True,
        )
        matched_profile = profile.loc[profile["cluster"] == predicted_cluster].iloc[0]
        st.markdown("#### Your input vs. segment average")
        comp = pd.DataFrame({
            "Feature": ["Price (₹)", "RAM (GB)", "Battery (mAh)", "Camera (MP)", "Weight (g)", "Screen (inch)"],
            "Your phone": [price, ram, battery, camera, weight, screen],
            "Segment average": [matched_profile[f] for f in FEATURES],
        })
        st.dataframe(comp, use_container_width=True, hide_index=True)
        st.caption("The entered phone is analysed for this result only. It is not saved to the dataset and does not retrain the clustering model.")
    else:
        st.markdown('<div class="soft-card"><h3>How it works</h3><p>The app standardizes your six input features and assigns the phone to the nearest cluster centroid learned from the fixed dataset. Your input is not added to the source CSV.</p></div>', unsafe_allow_html=True)


st.divider()
st.markdown(
    '<div class="small-note">PhoneScope · Hierarchical Clustering Portfolio Project · '
    'Dataset: bundled phone_specs.csv · Model: Agglomerative Clustering (Ward) · '
    'Interactive assignment: Nearest Centroid</div>',
    unsafe_allow_html=True,
)
