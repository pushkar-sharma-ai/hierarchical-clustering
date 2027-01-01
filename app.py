from __future__ import annotations

from pathlib import Path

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

PROJECT_DIR = Path(__file__).resolve().parent
# Accept either layout: CSV inside a `data` folder OR beside app.py.
DATA_CANDIDATES = [PROJECT_DIR / "data" / "phone_specs.csv", PROJECT_DIR / "phone_specs.csv"]
DATA_PATH = next((candidate for candidate in DATA_CANDIDATES if candidate.is_file()), DATA_CANDIDATES[0])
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
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
      :root {
        --bg: #08111f; --panel: #101d30; --panel2: #14243a;
        --text: #edf4ff; --muted: #9aacc4; --line: rgba(166,190,220,.15);
        --cyan: #63e2d0; --blue: #78aaff; --violet: #b79aff;
      }
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp { background:
        radial-gradient(circle at 80% 0%, rgba(66,128,205,.16), transparent 28%),
        radial-gradient(circle at 5% 25%, rgba(77,221,201,.08), transparent 24%),
        var(--bg); color: var(--text); }
      [data-testid="stHeader"] { background: rgba(8,17,31,.72); }
      [data-testid="stSidebar"] { background: linear-gradient(180deg,#0d1a2b,#0a1423); border-right:1px solid var(--line); }
      [data-testid="stSidebar"] * { color: var(--text); }
      h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.035em; }
      h1 { color:var(--text); }
      p, label, .stCaption { color:var(--muted); }
      .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px; }
      [data-testid="stMetric"] { background:linear-gradient(145deg,rgba(20,36,58,.96),rgba(13,27,45,.96));
        border:1px solid var(--line); padding:17px 18px; border-radius:18px;
        animation: riseIn .65s ease both; box-shadow:0 12px 35px rgba(0,0,0,.12); }
      [data-testid="stMetricLabel"] { color:#9aacc4 !important; }
      [data-testid="stMetricValue"] { color:#f2f7ff !important; font-family:'Space Grotesk',sans-serif; }
      [data-testid="stMetricDelta"] { color:var(--cyan) !important; }
      div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:16px; overflow:hidden; }
      .hero { padding:30px 32px; border-radius:24px; border:1px solid rgba(142,181,227,.20);
        background:linear-gradient(115deg,rgba(22,47,75,.96),rgba(15,29,49,.88) 58%,rgba(33,48,79,.8));
        box-shadow:0 20px 55px rgba(0,0,0,.2); position:relative; overflow:hidden;
        animation: fadeUp .7s ease both; }
      .hero:after { content:''; position:absolute; width:280px;height:280px;right:-90px;top:-140px;
        border-radius:50%;background:rgba(99,226,208,.12);filter:blur(2px); }
      .eyebrow { color:var(--cyan); text-transform:uppercase; letter-spacing:.18em; font-size:.72rem; font-weight:700; }
      .hero-title { font-family:'Space Grotesk',sans-serif; font-size:clamp(2rem,4vw,3.2rem); line-height:1.08;
        font-weight:700; margin:12px 0 10px; color:#f4f8ff; }
      .hero-copy { font-size:1rem; color:#b5c5da; max-width:760px; line-height:1.7; }
      .section-kicker { color:var(--cyan); font-size:.72rem; letter-spacing:.16em; text-transform:uppercase; font-weight:700; margin-bottom:5px; }
      .soft-card { background:linear-gradient(145deg,rgba(18,34,55,.94),rgba(14,27,45,.94));
        border:1px solid var(--line); border-radius:18px; padding:18px 20px; min-height:120px; }
      .soft-card h3 { margin:0 0 8px 0; color:#eff6ff; font-size:1.02rem; }
      .soft-card p { margin:0; font-size:.9rem; line-height:1.55; }
      .pill { display:inline-block; border:1px solid rgba(99,226,208,.30); color:var(--cyan);
        background:rgba(99,226,208,.08); padding:5px 10px; border-radius:99px; font-size:.75rem; font-weight:700; }
      .sidebar-brand { padding:8px 4px 24px; }
      .sidebar-logo { font-family:'Space Grotesk',sans-serif; font-size:1.55rem; font-weight:700; color:#f3f8ff; }
      .sidebar-logo span { color:var(--cyan); }
      .sidebar-sub { color:#8ea2bc; font-size:.78rem; margin-top:3px; }
      .small-note { color:#8296b1; font-size:.78rem; line-height:1.5; }
      .stButton button, .stFormSubmitButton button { border-radius:12px; border:1px solid rgba(99,226,208,.35);
        background:linear-gradient(100deg,#54cdbd,#6ca7ff); color:#071624; font-weight:700; }
      .stButton button:hover, .stFormSubmitButton button:hover { border-color:#b8fff4; color:#061421; transform:translateY(-1px); }
      div[data-baseweb="select"] > div, .stNumberInput input, .stTextInput input {
        background:#101f33 !important; border-color:var(--line) !important; color:#eef5ff !important; border-radius:10px !important; }
      hr { border-color:var(--line); }
      @keyframes fadeUp { from {opacity:0; transform:translateY(14px)} to {opacity:1; transform:translateY(0)} }
      @keyframes riseIn { from {opacity:0; transform:translateY(12px)} to {opacity:1; transform:translateY(0)} }
      @media (prefers-reduced-motion: reduce) { *, *:before, *:after { animation:none !important; transition:none !important; } }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Fixed, bundled dataset. Intentionally no file_uploader is provided in this app.
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_and_clean_data() -> tuple[pd.DataFrame, dict[str, int]]:
    if not DATA_PATH.is_file():
        expected = "\n".join(f"- {path}" for path in DATA_CANDIDATES)
        raise FileNotFoundError(
            "phone_specs.csv was not found. Put the CSV either in a 'data' subfolder "
            "or in the same folder as app.py. Checked these locations:\n" + expected
        )

    raw = pd.read_csv(DATA_PATH)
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
        fig.update_layout(template="plotly_dark", height=330, margin=dict(l=10, r=10, t=20, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False,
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
        fig.patch.set_facecolor("#101d30")
        ax.set_facecolor("#101d30")
        dendrogram(tree, labels=phones["model"].tolist(), leaf_rotation=90, leaf_font_size=7, ax=ax,
                   color_threshold=None, above_threshold_color="#83aaff")
        ax.set_ylabel("Merge distance", color="#c4d3e6")
        ax.set_xlabel("Phone models", color="#c4d3e6")
        ax.set_title("Ward linkage dendrogram", color="#f0f6ff", pad=14, fontsize=15, fontweight="bold")
        ax.tick_params(colors="#a8bad0", labelsize=7)
        for spine in ax.spines.values():
            spine.set_color("#34465e")
        ax.grid(axis="y", alpha=.12, color="#9fb4cc")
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
        fig2.update_layout(template="plotly_dark", height=330, margin=dict(l=10, r=10, t=15, b=10),
                           paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False,
                           xaxis_title="", yaxis_title=metric_feature.replace("_", " ").title())
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})
    with tab3:
        st.markdown("#### Choosing the number of clusters")
        score_fig = px.line(silhouette_df, x="clusters", y="silhouette", markers=True, text="silhouette")
        score_fig.update_traces(line_width=3, marker_size=10, textposition="top center")
        score_fig.update_layout(template="plotly_dark", height=360, margin=dict(l=10, r=10, t=25, b=10),
                                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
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
