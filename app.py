import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="PhoneScope | Hierarchical Clustering",
    page_icon="📱",
    layout="wide"
)

# ---------------- WHITE THEME / BLACK TEXT ----------------
st.markdown("""
<style>
.stApp {
    background-color: #ffffff !important;
    color: #000000 !important;
}

.stApp, .stApp * {
    color: #000000 !important;
}

[data-testid="stSidebar"] {
    background-color: #ffffff !important;
}

[data-testid="stSidebar"] * {
    color: #000000 !important;
}

[data-testid="stHeader"] {
    background-color: #ffffff !important;
}

.stButton button {
    background-color: #ffffff !important;
    color: #000000 !important;
    border: 1px solid #000000 !important;
}

.stDownloadButton button {
    background-color: #ffffff !important;
    color: #000000 !important;
    border: 1px solid #000000 !important;
}

[data-testid="stMetric"] {
    background-color: #f5f5f5 !important;
    border: 1px solid #dddddd !important;
    padding: 12px;
    border-radius: 10px;
}

input, textarea {
    color: #000000 !important;
    background-color: #ffffff !important;
}

</style>
""", unsafe_allow_html=True)

# ---------------- CONSTANTS ----------------
NUMERIC_COLUMNS = [
    "battery_power",
    "blue",
    "clock_speed",
    "dual_sim",
    "fc",
    "four_g",
    "int_memory",
    "m_dep",
    "mobile_wt",
    "n_cores",
    "pc",
    "px_height",
    "px_width",
    "ram",
    "sc_h",
    "sc_w",
    "talk_time",
    "three_g",
    "touch_screen",
    "wifi"
]

# ---------------- DATA CLEANING ----------------
def clean_data(df):
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower()

    available_columns = [
        col for col in NUMERIC_COLUMNS if col in df.columns
    ]

    df = df[available_columns]
    df = df.dropna()

    return df


# ---------------- CLUSTERING ----------------
def run_clustering(data, n_clusters=5, method="ward"):
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)

    linked = linkage(
        scaled_data,
        method=method
    )

    clusters = fcluster(
        linked,
        n_clusters,
        criterion="maxclust"
    )

    result = data.copy()
    result["Cluster"] = clusters

    return result, linked, scaled_data


# ---------------- UTILITY FUNCTIONS ----------------
def get_cluster_summary(data):
    summary = data.groupby("Cluster").mean(numeric_only=True)
    summary["Count"] = data.groupby("Cluster").size()
    return summary


def get_cluster_names(cluster):
    names = {
        1: "Budget Phones",
        2: "Balanced Phones",
        3: "Performance Phones",
        4: "Premium Phones",
        5: "Feature Phones"
    }

    return names.get(cluster, f"Cluster {cluster}")


# ---------------- SIDEBAR ----------------
st.sidebar.title("📱 PhoneScope")
st.sidebar.write("Hierarchical Clustering Dashboard")

uploaded_file = st.sidebar.file_uploader(
    "Upload Dataset",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    st.sidebar.info("Please upload your CSV dataset.")
    st.stop()

df = clean_data(df)

if df.empty:
    st.error("Dataset is empty or does not contain the required columns.")
    st.stop()

st.sidebar.success("Dataset uploaded successfully!")

n_clusters = st.sidebar.slider(
    "Number of Clusters",
    min_value=2,
    max_value=10,
    value=5
)

method = st.sidebar.selectbox(
    "Linkage Method",
    ["ward", "complete", "average", "single"]
)

# ---------------- RUN CLUSTERING ----------------
clustered_data, linked, scaled_data = run_clustering(
    df,
    n_clusters,
    method
)

# ---------------- MAIN TITLE ----------------
st.title("📱 PhoneScope")
st.subheader("Mobile Phone Segmentation Using Hierarchical Clustering")

st.write(
    "Explore mobile phone groups using hierarchical clustering "
    "and understand their features."
)

# ---------------- METRICS ----------------
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Phones", len(clustered_data))

with col2:
    st.metric(
        "Total Features",
        len(df.columns)
    )

with col3:
    st.metric(
        "Total Clusters",
        clustered_data["Cluster"].nunique()
    )

# ---------------- NAVIGATION ----------------
page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Dataset Explorer",
        "Cluster Lab",
        "Phone Finder"
    ]
)

# =====================================================
# OVERVIEW PAGE
# =====================================================
if page == "Overview":

    st.header("📊 Clustering Overview")

    st.write(
        "This dashboard groups mobile phones based on their "
        "technical specifications."
    )

    st.subheader("Cluster Distribution")

    cluster_counts = clustered_data["Cluster"].value_counts().sort_index()

    fig = px.bar(
        x=cluster_counts.index.astype(str),
        y=cluster_counts.values,
        labels={
            "x": "Cluster",
            "y": "Number of Phones"
        },
        title="Number of Phones in Each Cluster"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster Summary")

    summary = get_cluster_summary(clustered_data)

    st.dataframe(
        summary,
        use_container_width=True
    )

    st.subheader("Cluster Profiles")

    for cluster in sorted(clustered_data["Cluster"].unique()):

        cluster_data = clustered_data[
            clustered_data["Cluster"] == cluster
        ]

        with st.expander(
            f"Cluster {cluster} - {get_cluster_names(cluster)}"
        ):

            st.write(f"Total Phones: {len(cluster_data)}")

            st.dataframe(
                cluster_data.describe(),
                use_container_width=True
            )


# =====================================================
# DATASET EXPLORER PAGE
# =====================================================
elif page == "Dataset Explorer":

    st.header("📂 Dataset Explorer")

    st.write("Explore and understand your uploaded dataset.")

    st.subheader("Dataset Preview")

    st.dataframe(
        clustered_data.head(20),
        use_container_width=True
    )

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Dataset Shape")
        st.write(df.shape)

    with col2:
        st.write("Missing Values")
        st.write(df.isnull().sum())

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.subheader("Feature Selection")

    selected_feature = st.selectbox(
        "Select Feature",
        df.columns
    )

    fig = px.histogram(
        df,
        x=selected_feature,
        title=f"Distribution of {selected_feature}"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =====================================================
# CLUSTER LAB PAGE
# =====================================================
elif page == "Cluster Lab":

    st.header("🧪 Cluster Lab")

    st.write(
        "Explore how hierarchical clustering groups mobile phones."
    )

    st.subheader("Dendrogram")

    fig, ax = plt.subplots(figsize=(14, 6))

    dendrogram(
        linked,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=90,
        leaf_font_size=8,
        ax=ax
    )

    ax.set_title(
        "Hierarchical Clustering Dendrogram",
        color="black"
    )

    ax.set_xlabel("Data Points", color="black")
    ax.set_ylabel("Distance", color="black")

    ax.tick_params(
        axis="both",
        colors="black"
    )

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    st.pyplot(fig)

    st.subheader("Cluster Visualization")

    feature_x = st.selectbox(
        "Select X-axis Feature",
        df.columns,
        index=0
    )

    feature_y = st.selectbox(
        "Select Y-axis Feature",
        df.columns,
        index=1
    )

    fig = px.scatter(
        clustered_data,
        x=feature_x,
        y=feature_y,
        color=clustered_data["Cluster"].astype(str),
        title="Mobile Phone Clusters",
        hover_data=["Cluster"]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Silhouette Score")

    if clustered_data["Cluster"].nunique() > 1:

        score = silhouette_score(
            scaled_data,
            clustered_data["Cluster"]
        )

        st.metric(
            "Silhouette Score",
            round(score, 4)
        )

        st.write(
            "A higher silhouette score generally indicates "
            "better-separated clusters."
        )


# =====================================================
# PHONE FINDER PAGE
# =====================================================
elif page == "Phone Finder":

    st.header("🔍 Phone Finder")

    st.write(
        "Find mobile phones based on their specifications."
    )

    selected_cluster = st.selectbox(
        "Select Phone Cluster",
        sorted(clustered_data["Cluster"].unique())
    )

    filtered_data = clustered_data[
        clustered_data["Cluster"] == selected_cluster
    ]

    st.subheader(
        f"Phones in Cluster {selected_cluster}"
    )

    st.write(
        f"Total phones found: {len(filtered_data)}"
    )

    st.dataframe(
        filtered_data,
        use_container_width=True
    )

    st.subheader("Search by RAM")

    min_ram = int(df["ram"].min()) if "ram" in df.columns else 0
    max_ram = int(df["ram"].max()) if "ram" in df.columns else 10000

    if "ram" in df.columns:

        ram_value = st.slider(
            "Minimum RAM",
            min_value=min_ram,
            max_value=max_ram,
            value=min_ram
        )

        ram_filtered = filtered_data[
            filtered_data["ram"] >= ram_value
        ]

        st.write(
            f"Phones found: {len(ram_filtered)}"
        )

        st.dataframe(
            ram_filtered,
            use_container_width=True
        )

# ---------------- DOWNLOAD DATA ----------------
st.sidebar.markdown("---")

csv = clustered_data.to_csv(index=False).encode("utf-8")

st.sidebar.download_button(
    label="⬇️ Download Clustered Dataset",
    data=csv,
    file_name="phonescope_clustered_data.csv",
    mime="text/csv"
)

# ---------------- FOOTER ----------------
st.markdown("---")

st.markdown(
    "<center>📱 PhoneScope | Hierarchical Clustering Dashboard</center>",
    unsafe_allow_html=True
)
