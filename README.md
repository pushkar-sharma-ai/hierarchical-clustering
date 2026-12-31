<a id="top"></a>

<div align="center">

# 📱 PhoneScope

### **Explore smartphone segments. Discover the patterns behind the specs.**

An interactive **Hierarchical Clustering** project built with Python and Streamlit — turning smartphone specifications into an explorable machine-learning experience.

<br />

<a href="https://hierarchical-clustering-qgfxz98bs5tqun3smx9vps.streamlit.app/">
  <img src="https://img.shields.io/badge/OPEN_LIVE_APP-Launch_PhoneScope-19B89A?style=for-the-badge&logo=streamlit&logoColor=white" alt="Launch PhoneScope live app" />
</a>

<br /><br />

<img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
<img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
<img src="https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="Scikit-learn" />
<img src="https://img.shields.io/badge/SciPy-Hierarchical_Clustering-8CAAE6?style=flat-square&logo=scipy&logoColor=white" alt="SciPy" />
<img src="https://img.shields.io/badge/Plotly-Interactive_Charts-3F4F75?style=flat-square&logo=plotly&logoColor=white" alt="Plotly" />
<img src="https://img.shields.io/badge/Project-Portfolio-8B5CF6?style=flat-square" alt="Portfolio project" />

<br />

**Unsupervised Learning** &nbsp;•&nbsp; **Agglomerative Clustering** &nbsp;•&nbsp; **Interactive Analytics**

</div>

---

## ✨ At a glance

PhoneScope analyses a preloaded smartphone dataset and groups devices by the similarity of their specifications. Explore the records, inspect the hierarchical tree, compare cluster profiles, and try assigning a sample phone to the closest existing segment.

| 📊 Phones analysed | 🏷️ Brands | 🧩 Selected clusters | 🎯 Silhouette score |
|:---:|:---:|:---:|:---:|
| **50** | **5** | **5** | **0.6563** |

<div align="center">

### 🌐 [Launch the live PhoneScope dashboard →](https://hierarchical-clustering-qgfxz98bs5tqun3smx9vps.streamlit.app/)

*The application uses the project's bundled dataset. Visitors cannot upload or replace the CSV through the interface.*

</div>

---

## 🧭 Navigate this project

- [🌟 What PhoneScope does](#what-phonescope-does)
- [🖥️ Explore the application](#explore-the-application)
- [📦 Dataset overview](#dataset-overview)
- [🧹 Data preparation](#data-preparation)
- [🧠 Machine-learning workflow](#machine-learning-workflow)
- [📈 Model evaluation](#model-evaluation)
- [🧩 Understanding the five segments](#understanding-the-five-segments)
- [🔎 How Phone Finder works](#how-phone-finder-works)
- [🛠️ Technology stack](#technology-stack)
- [📁 Project structure](#project-structure)
- [⚙️ Run locally](#run-locally)
- [☁️ Deploy with Streamlit Community Cloud](#deploy-with-streamlit-community-cloud)
- [⚠️ Notes and limitations](#notes-and-limitations)

---

<a id="what-phonescope-does"></a>
## 🌟 What PhoneScope does

Phone specifications can be viewed one phone at a time, but clustering helps reveal broader patterns across a dataset. PhoneScope uses **unsupervised machine learning** to group devices using six numeric specifications — without requiring pre-existing category labels.

### 💎 Key highlights

| Feature | What you can do |
|---|---|
| 📊 **Overview dashboard** | See headline dataset metrics, segment distribution, and data-cleaning statistics. |
| 🔍 **Dataset Explorer** | Search phone models and filter the bundled records by brand or segment. |
| 🌳 **Hierarchical Dendrogram** | Explore the merge structure produced by Ward linkage. |
| 🧩 **Cluster Profiles** | Compare average phone specifications across the five groups. |
| 📈 **Silhouette Analysis** | Compare clustering scores for *k* values from 2 through 7. |
| 📱 **Phone Finder** | Enter a phone's specifications and find the nearest existing cluster centroid. |
| 🎨 **Polished interface** | Dark visual theme, responsive layout, animated cards, and interactive Plotly charts. |

---

<a id="explore-the-application"></a>
## 🖥️ Explore the application

PhoneScope is organised into four pages, accessible from the app's sidebar.

<details open>
<summary><strong>1. 📊 Overview</strong></summary>

The main dashboard gives a quick snapshot of the analysis:

- Total number of cleaned phones and brands.
- Average listed price.
- Silhouette score for the selected five-cluster solution.
- Distribution of phones across the five segments.
- Dataset health metrics, including duplicates removed and values corrected or filled.

</details>

<details>
<summary><strong>2. 🔍 Dataset Explorer</strong></summary>

Explore the preloaded records in a read-only table. You can:

- Filter by one or more brands.
- Filter by one or more cluster segments.
- Search for a phone model by name.
- Review the cleaned specifications and assigned segment.

There is **no CSV upload control** in the application.

</details>

<details>
<summary><strong>3. 🌳 Cluster Lab</strong></summary>

The analysis workspace contains three views:

- **Dendrogram:** displays how observations and groups are progressively merged using Ward linkage.
- **Cluster profiles:** compares the average six-feature profile of each segment.
- **Silhouette comparison:** plots the silhouette score for cluster counts from 2 to 7.

</details>

<details>
<summary><strong>4. 📱 Phone Finder</strong></summary>

Enter six specifications — price, RAM, battery, camera, weight, and screen size — and submit the form. The app standardises those values and compares them with the existing cluster centroids.

The result shows the closest segment and a side-by-side comparison with that segment's average profile. Your entry is used for the on-screen calculation only; it is **not added to the source CSV**.

</details>

---

<a id="dataset-overview"></a>
## 📦 Dataset overview

The application uses the supplied `phone_specs.csv` file. The source file contains **52 rows** and **8 columns**. After the cleaning process, **50 phone records** remain across **5 normalised brand names**.

### 🗂️ Column guide

| Column | Meaning | Role in the project |
|---|---|---|
| `model` | Smartphone model name | Display, search, and identification |
| `brand` | Manufacturer / brand | Filtering and exploration |
| `price_rs` | Listed price in Indian rupees | ✅ Clustering feature |
| `ram_gb` | RAM capacity in GB | ✅ Clustering feature |
| `battery_mah` | Battery capacity in mAh | ✅ Clustering feature |
| `camera_mp` | Camera specification in megapixels | ✅ Clustering feature |
| `weight_g` | Device weight in grams | ✅ Clustering feature |
| `screen_inch` | Screen size in inches | ✅ Clustering feature |

**The model uses six numeric features.** `model` and `brand` are retained for display and filtering; they are not passed to the clustering algorithm.

### 📌 Dataset snapshot

| Item | Value |
|---|---:|
| Original records | 52 |
| Exact duplicate rows removed | 2 |
| Missing camera values filled | 2 |
| Screen-size values corrected | 2 |
| Final records used for clustering | **50** |
| Normalised brands | **5** |

---

<a id="data-preparation"></a>
## 🧹 Data preparation

Before clustering, the app validates and cleans the bundled dataset. The steps mirror the cleaning logic in the project notebook.

1. **Validate the schema** — confirm that all eight expected columns are present.
2. **Remove exact duplicates** — two repeated rows are removed from the supplied CSV.
3. **Clean text fields** — trim whitespace from model names and standardise brand capitalisation.
4. **Convert numeric fields** — remove `₹` and commas from prices, `GB` from RAM values, and `mAh` from battery values before numeric conversion.
5. **Correct screen-size entries** — values above 10 are divided by 10 (for example, `65` becomes `6.5`). Two values are corrected in this dataset.
6. **Fill missing camera values** — replace missing `camera_mp` entries with the median camera value. Two values are filled.
7. **Check required features** — rows still missing a required clustering value after conversion and imputation are dropped.

The app reports the cleaning counts on the Overview page so the user can see how the original dataset becomes the final analysis dataset.

---

<a id="machine-learning-workflow"></a>
## 🧠 Machine-learning workflow

PhoneScope uses **Unsupervised Learning**. There are no ground-truth phone-category labels in the supplied dataset; the algorithm discovers groups from feature similarity.

### 🔄 End-to-end pipeline

```mermaid
flowchart TD
    A[📄 Bundled phone_specs.csv] --> B[🔎 Validate columns]
    B --> C[🧹 Clean and prepare data]
    C --> D[🎚️ Select six numeric features]
    D --> E[📏 StandardScaler]
    E --> F[🌳 Ward hierarchical linkage]
    F --> G[🧩 Agglomerative Clustering]
    G --> H[📈 Evaluate with Silhouette Score]
    H --> I[📊 Explore clusters in Streamlit]
    I --> J[📱 Phone Finder: nearest centroid]
```

### 1. 🎯 Feature selection

The clustering model uses these six columns:

```python
FEATURES = [
    "price_rs",
    "ram_gb",
    "battery_mah",
    "camera_mp",
    "weight_g",
    "screen_inch",
]
```

### 2. 📏 Feature scaling — `StandardScaler`

The six features have different units and numeric ranges. `StandardScaler` standardises them before distance-based clustering so that a large raw number — such as price in rupees — does not dominate the distance calculation simply because of its scale.

### 3. 🌳 Hierarchical tree — Ward linkage

SciPy's `scipy.cluster.hierarchy.linkage` function is used with `method="ward"`. Its linkage matrix powers the dendrogram.

Ward linkage merges groups with the objective of minimising the increase in within-cluster variance at each merge. It is used here with the standardised numeric feature matrix.

### 4. 🧩 Agglomerative Clustering

The app uses scikit-learn's `AgglomerativeClustering` with five clusters and Ward linkage:

```python
AgglomerativeClustering(
    n_clusters=5,
    linkage="ward",
)
```

Agglomerative clustering is a **bottom-up** hierarchical method: each observation begins as its own group, and groups are repeatedly merged until the requested number of clusters remains.

### 5. 📐 Cluster evaluation — Silhouette Score

The app calculates silhouette scores for `k = 2, 3, 4, 5, 6, 7`. The silhouette score compares how close a sample is to its own cluster against other clusters. A higher score generally indicates better separation and cohesion for that clustering result.

---

<a id="model-evaluation"></a>
## 📈 Model evaluation

### 🏆 Silhouette comparison

| Number of clusters (*k*) | Silhouette score | Cluster sizes |
|---:|---:|---|
| 2 | 0.4523 | 40, 10 |
| 3 | 0.5105 | 31, 10, 9 |
| 4 | 0.6050 | 22, 10, 9, 9 |
| **5** | **0.6563** | **11, 10, 9, 9, 11** |
| 6 | 0.6544 | 10, 10, 9, 9, 11, 1 |
| 7 | 0.6344 | 9, 10, 7, 9, 11, 1, 3 |

The app retains **five clusters**, matching the supplied notebook. Among the tested values, five clusters produce the highest silhouette score. The six-cluster score is very close, but that option creates a one-record cluster in this dataset; the five-cluster solution is simpler to interpret without a meaningful loss in silhouette score.

> 💡 **How to read this:** silhouette is an internal evaluation metric, not proof that the groups are commercially correct or universally meaningful. It helps compare clustering structures on this dataset.

---

<a id="understanding-the-five-segments"></a>
## 🧩 Understanding the five segments

The app assigns human-readable display names to the algorithm's numeric cluster IDs. These labels are **interpretations of the resulting profiles**, not categories supplied by the dataset or names learned by the algorithm.

| Cluster ID | Display name | Phones | Average price | Average RAM | Average battery |
|---:|---|---:|---:|---:|---:|
| 0 | 💸 Budget | 11 | ₹8,654 | 4.7 GB | 4,927 mAh |
| 1 | 👑 Flagship | 10 | ₹82,649 | 13.2 GB | 4,710 mAh |
| 2 | 🔋 Rugged | 9 | ₹17,921 | 6.0 GB | 7,556 mAh |
| 3 | 🪶 Compact | 9 | ₹45,243 | 8.0 GB | 3,533 mAh |
| 4 | ⚖️ Mid-range | 11 | ₹26,372 | 8.0 GB | 4,982 mAh |

### 🔎 What the labels mean

- **💸 Budget:** lower listed prices and entry-level RAM / camera profiles.
- **👑 Flagship:** premium listed prices with comparatively high RAM and camera specifications.
- **🔋 Rugged:** larger batteries and higher device weight.
- **🪶 Compact:** lighter devices with relatively smaller screens.
- **⚖️ Mid-range:** a more balanced specification profile between entry-level and premium devices.

Cluster IDs are generated by the algorithm. They can change if the dataset, feature selection, preprocessing, or clustering configuration changes. Review the cluster averages before attaching business meaning to a group.

---

<a id="how-phone-finder-works"></a>
## 🔎 How Phone Finder works

Agglomerative clustering does not provide a standard `predict()` method for assigning a brand-new row to an existing hierarchy. PhoneScope therefore uses a separate **Nearest Centroid** step for the interactive Phone Finder.

1. Fit `StandardScaler` on the six features in the cleaned dataset.
2. Transform the cleaned data and the visitor's entered phone specifications with that scaler.
3. Fit scikit-learn's `NearestCentroid` using the five existing cluster labels.
4. Assign the entered profile to the closest centroid.
5. Display the matching segment, the standardised centroid distance, and a comparison with that segment's average feature profile.

**Important:** this is a nearest-centroid demonstration built on top of the clustering result. It is not a supervised classifier, a phone-quality score, a price predictor, or a product recommendation engine. The entered profile is not appended to the CSV and does not retrain the clustering model.

---

<a id="technology-stack"></a>
## 🛠️ Technology stack

| Tool / library | How it is used |
|---|---|
| 🐍 **Python** | Core programming language |
| 🎈 **Streamlit** | Web app framework, page layout, sidebar navigation, forms, and metrics |
| 🐼 **Pandas** | CSV loading, cleaning, filtering, grouping, and tabular display |
| 🔢 **NumPy** | Numerical operations and centroid-distance calculation |
| 🤖 **scikit-learn** | `StandardScaler`, `AgglomerativeClustering`, `silhouette_score`, and `NearestCentroid` |
| 🌳 **SciPy** | Ward hierarchical linkage and dendrogram calculation |
| 🎨 **Matplotlib** | Dendrogram rendering |
| 📊 **Plotly Express / Graph Objects** | Interactive charts and cluster visualisations |
| ✨ **Custom CSS** | Dark theme, typography, card styling, responsive details, and subtle animations |

Dependency version ranges are listed in [`requirements.txt`](requirements.txt). The interface imports DM Sans and Space Grotesk from Google Fonts when network access is available; system sans-serif fallbacks are included.

---

<a id="project-structure"></a>
## 📁 Project structure

```text
PhoneScope/
│
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
├── start_app.bat             # Optional Windows launcher
│
└── data/
    └── phone_specs.csv       # Fixed dataset used by the app
```

The current `app.py` supports both dataset locations:

- Recommended: `PhoneScope/data/phone_specs.csv`
- Alternative: `PhoneScope/phone_specs.csv` (beside `app.py`)

If both copies exist, the app uses the file in the `data` folder first.

---

<a id="run-locally"></a>
## ⚙️ Run locally

Follow these steps to run PhoneScope on your computer.

### 1️⃣ Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd PhoneScope
```

Replace `<YOUR_GITHUB_REPOSITORY_URL>` with your repository's actual GitHub URL. You can also download the repository as a ZIP and open the extracted folder.

### 2️⃣ Create and activate a virtual environment *(recommended)*

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3️⃣ Install the dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4️⃣ Check the dataset location

Make sure the CSV is available in one of these locations:

```text
data/phone_specs.csv
```

or directly beside `app.py`:

```text
phone_specs.csv
```

### 5️⃣ Launch the app 🚀

```bash
python -m streamlit run app.py
```

Streamlit will print a local URL in the terminal — usually `http://localhost:8501`. Open it in your browser.

**Windows shortcut:** after installing the dependencies, you can double-click `start_app.bat` to install the listed requirements and launch Streamlit.

---

<a id="deploy-with-streamlit-community-cloud"></a>
## ☁️ Deploy with Streamlit Community Cloud

To publish your own deployment:

1. Push the complete project to a GitHub repository.
2. Check that `app.py`, `requirements.txt`, `README.md`, and `data/phone_specs.csv` are committed.
3. Open [Streamlit Community Cloud](https://share.streamlit.io/).
4. Create a new app and select your GitHub repository, branch, and `app.py` as the entry point.
5. Deploy the app and wait for the build to finish.
6. Open the deployed dashboard and test all four pages.

### 🔗 Project links

| Resource | Link |
|---|---|
| 🚀 Live application | [Open PhoneScope](https://hierarchical-clustering-qgfxz98bs5tqun3smx9vps.streamlit.app/) |
| ☁️ Streamlit Community Cloud | [share.streamlit.io](https://share.streamlit.io/) |
| 📚 Streamlit documentation | [docs.streamlit.io](https://docs.streamlit.io/) |
| 🧠 scikit-learn documentation | [scikit-learn.org](https://scikit-learn.org/stable/) |
| 🌳 SciPy hierarchy documentation | [SciPy clustering](https://docs.scipy.org/doc/scipy/reference/cluster.hierarchy.html) |

---

<a id="notes-and-limitations"></a>
## ⚠️ Notes and limitations

- **Dataset scope:** results describe only the 50 cleaned records in the bundled CSV. This is not a complete or current survey of the smartphone market.
- **Unsupervised learning:** the dataset contains no ground-truth segment labels, so classification accuracy is not calculated.
- **Interpretive cluster names:** Budget, Flagship, Rugged, Compact, and Mid-range are display labels added by the app. They are not official manufacturer categories.
- **Silhouette score:** this is an internal clustering metric; it does not prove commercial usefulness or guarantee meaningful segments in every context.
- **Nearest-centroid assignment:** Phone Finder approximates assignment to an existing cluster using its centroid. It does not insert the new phone into the hierarchical tree.
- **Fixed dataset, not private data:** the app has no visitor CSV upload control, but that does not make the bundled CSV confidential. If the GitHub repository is public, assume the dataset can be downloaded. Do not commit private or sensitive information.
- **License:** no software or dataset license was specified in the supplied project files. Add a license only after confirming that you have the right to distribute both the code and dataset.

---

<div align="center">

### 💙 Built to make machine learning easier to explore.

**PhoneScope** &nbsp;·&nbsp; Hierarchical Clustering Portfolio Project

*Python · Streamlit · scikit-learn · SciPy · Pandas · Plotly*

[⬆ Back to top](#top)

</div>
