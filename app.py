"""
Wholesale Customer Segmentation: K-Means on the UCI Wholesale Customers dataset,
with an AI analyst powered by Groq.

Run:  streamlit run app.py
Groq key (any one of): paste it in the AI tab, set env var GROQ_API_KEY,
or add GROQ_API_KEY to .streamlit/secrets.toml
"""
import html
import inspect
import io
import os
import zipfile

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Wholesale Customer Segmentation",
    page_icon="🧺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
FEATURES = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
PALETTE = ["#f2b84b", "#4fc3c7", "#ef7b6b", "#9bd16b", "#a98bf0",
           "#f08fc0", "#6aa7ff", "#ffd9a0", "#7fe0b5", "#c9b6ff"]
TEXT, MUTED, CARD, GRID = "#f1f5f7", "#b7c6d0", "#162632", "#2b4150"
MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-20b"]
UCI_SOURCES = [
    ("zip", "https://archive.ics.uci.edu/static/public/292/wholesale+customers.zip"),
    ("csv", "https://archive.ics.uci.edu/ml/machine-learning-databases/00292/Wholesale%20customers%20data.csv"),
]

# ----------------------------------------------------------------------------
# Styling: every text/background pair is set explicitly so it stays readable
# on phones and laptops, in both light and dark system themes.
# ----------------------------------------------------------------------------
CSS = """
html,body,.stApp{background:#0f1b24 !important;}
.stApp{background:#0f1b24 !important;font-family:"Segoe UI",system-ui,-apple-system,Roboto,Helvetica,Arial,sans-serif;}
[data-testid="stHeader"]{background:transparent !important;}
[data-testid="stToolbar"],#MainMenu,footer{visibility:hidden;}
.block-container{padding-top:1.6rem !important;max-width:1240px;}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5,.stApp h6,.stApp p,.stApp li,.stApp label,
.stApp strong,.stApp em,[data-testid="stMarkdownContainer"] *,[data-testid="stWidgetLabel"] *,
[data-testid="stExpander"] summary *,.stRadio *,.stCheckbox *,[data-testid="stSpinner"] *,
[data-testid="stThumbValue"],[data-testid="stTickBarMin"],[data-testid="stTickBarMax"],
[data-testid="stFileUploader"] *{color:#f1f5f7 !important;}
[data-testid="stCaptionContainer"] *{color:#b7c6d0 !important;}
[data-testid="stMarkdownContainer"] code{background:#223645 !important;color:#ffd98a !important;padding:.1rem .35rem;border-radius:6px;}
.stApp .hero{border-left:6px solid #f2b84b;padding:.2rem 0 .2rem 1rem;margin:0 0 1.2rem 0;}
.stApp .hero h1{font-family:"Iowan Old Style",Georgia,"Times New Roman",serif;font-size:clamp(1.7rem,4.2vw,2.7rem);line-height:1.1;margin:0 0 .4rem 0;padding:0;color:#ffffff !important;}
.stApp .hero p{margin:0;font-size:clamp(.95rem,2.2vw,1.1rem);color:#cfdbe3 !important;max-width:70ch;}
.stApp .sec{font-family:"Iowan Old Style",Georgia,serif;font-size:1.35rem;margin:1.6rem 0 .2rem 0;color:#ffffff !important;}
.stApp .sub{margin:0 0 .7rem 0;color:#b7c6d0 !important;font-size:.95rem;}
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:.7rem;margin:.6rem 0 1rem 0;}
.stApp .kpi{background:#162632;border:1px solid #2b4150;border-radius:12px;padding:.8rem 1rem;}
.stApp .kpi .l{font-size:.85rem;color:#b7c6d0 !important;}
.stApp .kpi .v{font-size:1.5rem;font-weight:700;color:#ffffff !important;word-break:break-word;}
.stApp .callout{border-radius:12px;padding:.8rem 1rem;margin:.6rem 0;border:1px solid #2b4150;background:#162632;color:#f1f5f7 !important;line-height:1.5;}
.stApp .callout.info{border-left:5px solid #4fc3c7;}
.stApp .callout.warn{border-left:5px solid #f2b84b;}
.stApp .callout.bad{border-left:5px solid #ef7b6b;}
.stApp .callout b{color:#ffffff !important;}
.stApp .chip{display:inline-block;padding:.25rem .7rem;margin:.15rem .25rem .15rem 0;border-radius:999px;background:#223645;border:1px solid #3b5568;color:#f1f5f7 !important;font-size:.9rem;}
.tbl-wrap{overflow:auto;border:1px solid #2b4150;border-radius:12px;background:#122029;-webkit-overflow-scrolling:touch;margin:.3rem 0 1rem 0;}
.stApp .tbl{width:100%;border-collapse:collapse;font-size:.88rem;min-width:max-content;border:0;}
.stApp .tbl th{position:sticky;top:0;background:#223645;color:#ffffff !important;text-align:right;padding:.55rem .85rem;white-space:nowrap;border-bottom:1px solid #2b4150;font-weight:600;}
.stApp .tbl td{padding:.5rem .85rem;color:#f1f5f7 !important;text-align:right;border-bottom:1px solid #1d3140;white-space:nowrap;background:transparent;}
.stApp .tbl tbody th{text-align:left;background:#1a2d3a;left:0;z-index:1;}
.stApp .tbl tbody tr:hover td{background:#1b3040;}
button[data-baseweb="tab"]{background:transparent !important;}
button[data-baseweb="tab"] p{color:#cfdbe3 !important;font-weight:600;}
button[data-baseweb="tab"][aria-selected="true"] p{color:#f2b84b !important;}
[data-baseweb="tab-list"]{overflow-x:auto;gap:.2rem;}
[data-baseweb="tab-highlight"]{background:#f2b84b !important;}
[data-testid="stExpander"] details{background:#162632 !important;border:1px solid #2b4150 !important;border-radius:12px !important;}
[data-testid="stExpander"] summary svg{fill:#f1f5f7 !important;color:#f1f5f7 !important;}
.stTextInput input,.stTextArea textarea,.stNumberInput input{background:#0c161d !important;color:#ffffff !important;-webkit-text-fill-color:#ffffff !important;border:0 !important;}
div[data-baseweb="input"],div[data-baseweb="textarea"],div[data-baseweb="base-input"]{background:#0c161d !important;border:1px solid #3b5568 !important;border-radius:10px !important;}
.stTextInput button,.stNumberInput button{background:#223645 !important;color:#ffffff !important;}
.stTextInput button svg{fill:#ffffff !important;}
input::placeholder,textarea::placeholder{color:#8ea3b0 !important;-webkit-text-fill-color:#8ea3b0 !important;}
div[data-baseweb="select"] > div{background:#0c161d !important;border:1px solid #3b5568 !important;border-radius:10px !important;}
div[data-baseweb="select"] *{color:#ffffff !important;-webkit-text-fill-color:#ffffff !important;}
div[data-baseweb="select"] svg{fill:#ffffff !important;}
div[data-baseweb="popover"] *{background-color:#162632 !important;color:#ffffff !important;}
div[data-baseweb="popover"] li:hover,div[data-baseweb="popover"] [aria-selected="true"]{background-color:#2b4150 !important;}
[data-testid="stFileUploaderDropzone"]{background:#0c161d !important;border:1px dashed #3b5568 !important;border-radius:12px;}
[data-testid="stFileUploaderDropzone"] button{background:#223645 !important;color:#ffffff !important;}
.stButton button,.stDownloadButton button,.stFormSubmitButton button{background:#f2b84b !important;border:0 !important;border-radius:10px !important;font-weight:700 !important;}
.stButton button *,.stDownloadButton button *,.stFormSubmitButton button *{color:#1a1204 !important;}
[data-testid="stForm"]{border:1px solid #2b4150 !important;border-radius:12px;}
[data-testid="stCode"],[data-testid="stCode"] pre{background:#0a1319 !important;}
[data-testid="stCode"] code,[data-testid="stCode"] span{color:#dbe9f1 !important;}
:focus-visible{outline:2px solid #f2b84b !important;outline-offset:2px;}
@media (max-width:640px){
 .block-container{padding:1rem .75rem !important;}
 .stApp .kpi .v{font-size:1.2rem;}
 .stApp .hero{padding-left:.7rem;}
}
"""
st.markdown("<style>" + "\n".join(l for l in CSS.splitlines() if l.strip()) + "</style>",
            unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------
def esc(x):
    return html.escape(str(x))


def callout(kind, text):
    st.markdown(f'<div class="callout {kind}">{text}</div>', unsafe_allow_html=True)


def section(title, sub=""):
    st.markdown(f'<div class="sec">{esc(title)}</div>' + (f'<div class="sub">{esc(sub)}</div>' if sub else ""),
                unsafe_allow_html=True)


def kpis(items):
    cells = "".join(f'<div class="kpi"><div class="l">{esc(l)}</div><div class="v">{esc(v)}</div></div>'
                    for l, v in items)
    st.markdown(f'<div class="kpi-grid">{cells}</div>', unsafe_allow_html=True)


def chips(items):
    st.markdown("".join(f'<span class="chip">{esc(i)}</span>' for i in items), unsafe_allow_html=True)


def _fmt(v, d):
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        return "–" if pd.isna(v) else f"{v:,.{d}f}"
    return str(v)


def html_table(df, decimals=2, max_height=380):
    """Render a DataFrame as an HTML table with fixed, high-contrast colours."""
    shown = df.astype(object).apply(lambda c: c.map(lambda v: _fmt(v, decimals)))
    body = shown.to_html(border=0, classes="tbl", escape=True)
    body = " ".join(line.strip() for line in body.splitlines())
    st.markdown(f'<div class="tbl-wrap" style="max-height:{max_height}px">{body}</div>',
                unsafe_allow_html=True)


def style_fig(fig, height=430, legend=True):
    fig.update_layout(
        height=height, paper_bgcolor=CARD, plot_bgcolor=CARD,
        font=dict(color=TEXT, size=13),
        title=dict(font=dict(color=TEXT, size=16), x=0.02),
        margin=dict(l=10, r=10, t=55, b=90 if legend else 20),
        legend=dict(orientation="h", yanchor="top", y=-0.22, x=0, font=dict(color=TEXT),
                    bgcolor="rgba(0,0,0,0)", title_text=""),
        showlegend=legend,
        hoverlabel=dict(bgcolor="#223645", font=dict(color="#ffffff")),
    )
    for ax in (fig.update_xaxes, fig.update_yaxes):
        ax(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID,
           tickfont=dict(color=TEXT), title_font=dict(color=TEXT))
    return fig


_PLOTLY_HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters


def show_fig(fig):
    kw = {"width": "stretch"} if _PLOTLY_HAS_WIDTH else {"use_container_width": True}
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, **kw)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
ALIASES = {"delicatessen": "Delicassen", "detergents paper": "Detergents_Paper",
           "detergents_paper": "Detergents_Paper", "channel": "Channel", "region": "Region"}


def clean_df(df):
    df = df.copy()
    ren = {}
    for c in df.columns:
        key = str(c).strip().lower()
        ren[c] = ALIASES.get(key, next((f for f in FEATURES if f.lower() == key), str(c).strip()))
    df = df.rename(columns=ren)
    df = df.loc[:, ~df.columns.duplicated()]
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def fetch_uci():
    """Download the dataset from UCI. Raises if every source fails (failures are not cached)."""
    headers = {"User-Agent": "Mozilla/5.0 (WholesaleSegmentation/1.0)"}
    errors = []
    for kind, url in UCI_SOURCES:
        try:
            r = requests.get(url, headers=headers, timeout=(5, 15))
            r.raise_for_status()
            if kind == "zip":
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
                    df = pd.read_csv(z.open(name))
            else:
                df = pd.read_csv(io.BytesIO(r.content))
            return clean_df(df)
        except Exception as e:  # try next source
            errors.append(f"{url}: {type(e).__name__}")
    raise RuntimeError("; ".join(errors))


@st.cache_data(show_spinner=False)
def make_demo(n=440, seed=42):
    """Synthetic stand-in with the same columns, used only if the download fails."""
    rng = np.random.default_rng(seed)
    means = [[9.4, 7.6, 8.0, 7.5, 6.0, 6.8], [8.6, 9.0, 9.3, 6.9, 8.4, 7.2], [9.8, 8.9, 8.9, 9.0, 7.5, 8.7]]
    seg = rng.choice(3, size=n, p=[0.66, 0.22, 0.12])
    X = np.exp(rng.normal(np.array(means)[seg], 0.7)).round().astype(int) + 1
    df = pd.DataFrame(X, columns=FEATURES)
    df.insert(0, "Region", rng.choice([1, 2, 3], size=n, p=[0.18, 0.1, 0.72]))
    df.insert(0, "Channel", np.where(seg == 1, 2, 1))
    return df


@st.cache_data(show_spinner=False)
def fit_kmeans(Xs, k, seed):
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(Xs)
    return labels, km.cluster_centers_, float(km.inertia_)


@st.cache_data(show_spinner=False)
def elbow_inertias(Xs, seed, kmax):
    ks = list(range(1, kmax + 1))
    return ks, [float(KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Xs).inertia_) for k in ks]


def find_elbow(ks, inertias):
    """Point farthest from the straight line joining the first and last inertia values."""
    x = (np.array(ks, float) - ks[0]) / (ks[-1] - ks[0])
    y = (np.array(inertias) - min(inertias)) / (max(inertias) - min(inertias))
    p1, p2 = np.array([x[0], y[0]]), np.array([x[-1], y[-1]])
    d = np.abs((p2[0] - p1[0]) * (p1[1] - y) - (p1[0] - x) * (p2[1] - p1[1])) / np.hypot(*(p2 - p1))
    return int(ks[int(np.argmax(d))])


def name_cluster(z):
    pretty = lambda f: f.replace("_", " ")
    hi = list(z[z > 0.5].sort_values(ascending=False).index[:2])
    if hi:
        return "High " + " & ".join(pretty(f) for f in hi)
    return "Typical buyers" if z.max() < 0.3 else pretty(z.idxmax()) + "-leaning"


# ----------------------------------------------------------------------------
# Groq
# ----------------------------------------------------------------------------
def secret_key():
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""
    return key or os.environ.get("GROQ_API_KEY", "")


def ask_groq(key, messages, preferred):
    try:
        from groq import Groq
    except Exception:
        return None, "The `groq` package is not installed. Run: pip install -r requirements.txt"
    client = Groq(api_key=key, timeout=45.0)
    last = ""
    for model in [preferred] + [m for m in MODELS if m != preferred]:
        try:
            r = client.chat.completions.create(model=model, messages=messages,
                                               temperature=0.3, max_tokens=900)
            return r.choices[0].message.content, None
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            if any(s in last.lower() for s in ("401", "api key", "authentication", "permission")):
                break
    return None, last


# ----------------------------------------------------------------------------
# Header + settings
# ----------------------------------------------------------------------------
st.markdown(
    '<div class="hero"><h1>Wholesale Customer Segmentation</h1>'
    "<p>Group 440 wholesale clients by how they spend, using K-Means clustering on the "
    "UCI Wholesale Customers data, then read the groups with an AI analyst.</p></div>",
    unsafe_allow_html=True)

with st.expander("Settings: data source and model", expanded=True):
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        source = st.radio("Data source", ["Download from UCI", "Upload CSV", "Demo data"], horizontal=True)
    with c2:
        K = st.slider("Number of clusters (K)", 2, 10, 3)
    with c3:
        seed = int(st.number_input("Random seed", 0, 10000, 42, step=1))
    uploaded = st.file_uploader("CSV or ZIP upload (used when 'Upload CSV' is selected, or if the UCI download fails)",
                                type=["csv", "zip"])

def read_upload(file):
    """Accept a .csv or a .zip that contains a .csv."""
    if str(getattr(file, "name", "")).lower().endswith(".zip"):
        with zipfile.ZipFile(file) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            return clean_df(pd.read_csv(z.open(name)))
    return clean_df(pd.read_csv(file, sep=None, engine="python"))


raw, data_label = None, ""
if source == "Download from UCI":
    try:
        with st.spinner("Downloading the dataset from UCI…"):
            raw = fetch_uci()
        data_label = "UCI repository"
    except Exception:
        if uploaded is not None:
            try:
                raw, data_label = read_upload(uploaded), "Uploaded file"
                callout("warn", "<b>The UCI server could not be reached,</b> so your uploaded CSV is being used.")
            except Exception as e:
                callout("bad", f"<b>That file could not be read.</b> {esc(e)}")
        if raw is None:
            callout("warn", "<b>The UCI server could not be reached.</b> Upload the CSV in Settings to use real data. "
                            "Until then the app runs on built-in demo data with the same columns.")
            raw, data_label = make_demo(), "Demo (fallback)"
elif source == "Upload CSV":
    if uploaded is None:
        callout("info", "<b>Upload the Wholesale customers CSV</b> in Settings to continue. It needs these columns: "
                        + esc(", ".join(FEATURES)) + ".")
        st.stop()
    try:
        raw, data_label = read_upload(uploaded), "Uploaded file"
    except Exception as e:
        callout("bad", f"<b>That file could not be read.</b> {esc(e)}")
        st.stop()
else:
    raw, data_label = make_demo(), "Demo data"

work = raw.dropna(subset=FEATURES).copy().reset_index(drop=True)
if len(work) < 15:
    callout("bad", "<b>Not enough rows.</b> At least 15 complete rows are needed to run the analysis.")
    st.stop()

# ----------------------------------------------------------------------------
# Modelling pipeline
# ----------------------------------------------------------------------------
X = work[FEATURES].to_numpy(float)
scaler = StandardScaler()
Xs = scaler.fit_transform(X)
labels, centers, inertia = fit_kmeans(Xs, K, seed)
work["Cluster"] = labels

counts = work["Cluster"].value_counts().reindex(range(K), fill_value=0)
means = work.groupby("Cluster")[FEATURES].mean().reindex(range(K))
overall = work[FEATURES].mean()
index_vs_avg = means / overall * 100
centers_z = pd.DataFrame(centers, columns=FEATURES)
desc = {c: name_cluster(centers_z.loc[c]) for c in range(K)}
lab = {c: f"Cluster {c}: {desc[c]}" for c in range(K)}
cmap = {lab[c]: PALETTE[c % len(PALETTE)] for c in range(K)}
plot_df = work.assign(Segment=work["Cluster"].map(lab))
centers_orig = scaler.inverse_transform(centers)

kmax = min(10, len(work) - 1)
ks, inertias = elbow_inertias(Xs, seed, kmax)
suggested_k = find_elbow(ks, inertias)

tab_data, tab_model, tab_vis, tab_ins, tab_ai, tab_qa = st.tabs(
    ["Data", "Clustering", "Charts", "Insights", "AI analyst", "Theory Q&A"])

# ---------------------------------------------------------------- Data tab
with tab_data:
    section("Dataset overview", "First look at the file you loaded.")
    kpis([("Rows", f"{raw.shape[0]:,}"), ("Columns", raw.shape[1]),
          ("Missing values", int(raw.isna().sum().sum())), ("Source", data_label)])
    section("First five rows")
    html_table(raw.head(), decimals=0)
    section("Dimensions and column names")
    st.markdown(f"Shape: **{raw.shape}** (rows, columns)")
    chips(raw.columns)
    section("Summary statistics")
    html_table(raw.describe().T, decimals=2, max_height=420)
    section("Missing values and data types")
    html_table(pd.DataFrame({"Missing values": raw.isna().sum(), "Data type": raw.dtypes.astype(str)}), decimals=0)
    if raw[FEATURES].isna().any().any():
        callout("warn", f"{len(raw) - len(work)} rows with missing spending values were left out of the clustering.")
    else:
        callout("info", "<b>No missing values</b> in the six spending columns, so every row is used.")

# ---------------------------------------------------------- Clustering tab
with tab_model:
    section("Features used", "The six annual spending columns, in monetary units.")
    chips(FEATURES)
    section("Standardized features", "StandardScaler gives every feature mean 0 and standard deviation 1.")
    html_table(pd.DataFrame({"Mean before": work[FEATURES].mean(), "Std before": work[FEATURES].std(),
                             "Mean after": Xs.mean(axis=0), "Std after": Xs.std(axis=0)}), decimals=2)
    section(f"K-Means with K = {K}")
    kpis([("Clusters (K)", K), ("Inertia", f"{inertia:,.1f}"), ("Customers", f"{len(work):,}"),
          ("Elbow suggests", f"K = {suggested_k}")])
    section("Customers in each cluster")
    cnt_df = pd.DataFrame({"Customers": counts, "Share (%)": (counts / counts.sum() * 100).round(1)})
    cnt_df.index = [f"Cluster {c}" for c in cnt_df.index]
    html_table(cnt_df, decimals=1)
    fig = px.bar(x=[f"Cluster {c}" for c in counts.index], y=counts.values, text=counts.values,
                 color=[lab[c] for c in counts.index], color_discrete_map=cmap,
                 labels={"x": "Cluster", "y": "Customers"}, title="Customers per cluster")
    fig.update_traces(textposition="outside", textfont=dict(color=TEXT), cliponaxis=False)
    show_fig(style_fig(fig, legend=False, height=360))
    section("DataFrame with predicted cluster IDs")
    html_table(work.head(), decimals=0)
    st.download_button("Download clustered CSV", work.to_csv(index=False).encode("utf-8"),
                       file_name="wholesale_customers_clustered.csv", mime="text/csv")
    with st.expander("Equivalent code for Google Colab"):
        st.code(
            "import pandas as pd\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.cluster import KMeans\n\n"
            "features = ['Fresh','Milk','Grocery','Frozen','Detergents_Paper','Delicassen']\n"
            "X_scaled = StandardScaler().fit_transform(df[features])\n"
            "kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)\n"
            "df['Cluster'] = kmeans.fit_predict(X_scaled)\n"
            "print(df['Cluster'].value_counts().sort_index())\n"
            "print(df.groupby('Cluster')[features].mean().round(0))", language="python")

# -------------------------------------------------------------- Charts tab
with tab_vis:
    section("Scatter plot of two spending features", "Stars mark the cluster centroids.")
    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        fx = st.selectbox("X axis", FEATURES, index=0)
    with c2:
        fy = st.selectbox("Y axis", FEATURES, index=2)
    with c3:
        use_log = st.checkbox("Log scale (easier to read skewed data)", value=False)
    fig = px.scatter(plot_df, x=fx, y=fy, color="Segment", color_discrete_map=cmap, opacity=0.8,
                     title=f"{fx.replace('_', ' ')} vs {fy.replace('_', ' ')}")
    fig.add_trace(go.Scatter(x=centers_orig[:, FEATURES.index(fx)], y=centers_orig[:, FEATURES.index(fy)],
                             mode="markers", name="Centroid",
                             marker=dict(symbol="star", size=18, color="#ffffff", line=dict(color="#000000", width=1.5))))
    if use_log:
        fig.update_xaxes(type="log")
        fig.update_yaxes(type="log")
    show_fig(style_fig(fig, height=480))

    section("Elbow Method", "Inertia for K from 1 to " + str(kmax) + ".")
    fig = go.Figure(go.Scatter(x=ks, y=inertias, mode="lines+markers", name="Inertia",
                               line=dict(color=PALETTE[1], width=3), marker=dict(size=9, color=PALETTE[1])))
    fig.add_trace(go.Scatter(x=[suggested_k], y=[inertias[suggested_k - 1]], mode="markers",
                             name=f"Suggested elbow (K = {suggested_k})",
                             marker=dict(size=18, color=PALETTE[0], line=dict(color="#fff", width=2))))
    fig.update_layout(title="Elbow curve", xaxis_title="Number of clusters (K)", yaxis_title="Inertia")
    fig.update_xaxes(dtick=1)
    show_fig(style_fig(fig, height=400))
    callout("info", f"<b>How to read it:</b> inertia always falls as K grows. The elbow is where the drop slows "
                    f"sharply. Here that happens around <b>K = {suggested_k}</b>; adding more clusters gives smaller "
                    f"gains and harder-to-explain groups.")

# ------------------------------------------------------------ Insights tab
with tab_ins:
    section("Average spending in each cluster", "Original monetary units, one row per cluster.")
    avg = means.copy()
    avg["Total"] = avg.sum(axis=1)
    avg.index = [f"Cluster {c}" for c in avg.index]
    avg.loc["All customers"] = list(overall) + [overall.sum()]
    html_table(avg, decimals=0)

    mlong = means.reset_index().melt(id_vars="Cluster", var_name="Category", value_name="Average spend")
    mlong["Group"] = mlong["Cluster"].map(lab)
    fig = px.bar(mlong, x="Category", y="Average spend", color="Group", barmode="group",
                 color_discrete_map=cmap, title="Average spend by category")
    show_fig(style_fig(fig, height=440))

    section("Compared with the overall average", "100 means the same as the average customer.")
    heat = index_vs_avg.copy()
    heat.index = [lab[c] for c in heat.index]
    fig = px.imshow(heat.round(0), text_auto=".0f", aspect="auto", color_continuous_scale="Viridis",
                    title="Spending index by cluster")
    fig.update_layout(coloraxis_colorbar=dict(tickfont=dict(color=TEXT), title=dict(text="Index", font=dict(color=TEXT))))
    fig.update_xaxes(side="top")
    show_fig(style_fig(fig, height=130 + 70 * K, legend=False))

    section("What each cluster is")
    small = [c for c in range(K) if counts[c] / len(work) < 0.03]
    if small:
        callout("warn", "<b>Heads-up:</b> " + ", ".join(f"Cluster {c} has only {int(counts[c])} customers" for c in small)
                + ". Spending data is heavily skewed, so K-Means isolates a few very large buyers as their own group. "
                  "This is a real feature of the data, not an error. Try K = 2 or 4, and use the log scale on the scatter plot.")
    pattern_lines = []
    for c in range(K):
        row, n = means.loc[c], int(counts[c])
        top2 = list(row.sort_values(ascending=False).index[:2])
        best = index_vs_avg.loc[c].idxmax()
        pattern_lines.append(
            f"**{lab[c]}** has {n} customers ({n / len(work) * 100:.0f}%). They spend most on "
            f"{top2[0].replace('_', ' ')} (about {row[top2[0]]:,.0f}) and {top2[1].replace('_', ' ')} "
            f"(about {row[top2[1]]:,.0f}). Their strongest relative category is {best.replace('_', ' ')}, "
            f"at {index_vs_avg.loc[c, best]:.0f}% of the average customer. Total spend is about {row.sum():,.0f} per customer.")
        st.markdown(pattern_lines[-1])
    patterns_md = "\n\n".join(pattern_lines)

    if "Channel" in work.columns:
        section("Sales channel mix", "Channel 1 is Horeca (hotels, restaurants, cafés); channel 2 is Retail.")
        ch = pd.crosstab(work["Cluster"], work["Channel"].map({1: "Horeca", 2: "Retail"}).fillna("Other"),
                         normalize="index") * 100
        ch.index = [f"Cluster {c}" for c in ch.index]
        html_table(ch.add_suffix(" (%)"), decimals=1)

    section("Conclusion")
    total = means.sum(axis=1)
    hi_c, lo_c, big_c = int(total.idxmax()), int(total.idxmin()), int(counts.idxmax())
    conclusion = (
        f"K-Means with K = {K} split the {len(work)} customers into {K} groups by spending pattern. "
        f"**{lab[hi_c]}** is the biggest spender, at about {total[hi_c]:,.0f} per customer, and **{lab[lo_c]}** spends "
        f"the least, at about {total[lo_c]:,.0f}. The largest group is **{lab[big_c]}** with {int(counts[big_c])} customers "
        f"({counts[big_c] / len(work) * 100:.0f}%). The heatmap shows which categories set each group apart, which helps "
        f"with targeted offers, stock planning and delivery routes.")
    st.markdown(conclusion)

# ------------------------------------------------------------- AI analyst
with tab_ai:
    section("AI analyst powered by Groq", "Sends only the cluster summary tables, never your raw rows.")
    ctx = (f"Dataset: UCI Wholesale Customers, {len(work)} customers. Features are annual spend (monetary units) on "
           f"{', '.join(FEATURES)}. K-Means with K={K} on StandardScaler-scaled features.\n\n"
           f"Cluster sizes:\n{counts.to_string()}\n\nAverage spend per cluster:\n{means.round(0).astype(int).to_string()}\n\n"
           f"Spend index vs overall average (100 = average):\n{index_vs_avg.round(0).astype(int).to_string()}")
    c1, c2 = st.columns([2, 1])
    with c1:
        typed = st.text_input("Groq API key", type="password", placeholder="gsk_…",
                              help="Or set GROQ_API_KEY as an environment variable or Streamlit secret.")
    with c2:
        model = st.selectbox("Model", MODELS)
    api_key = typed.strip() or secret_key()
    system = ("You are a senior analyst for a wholesale distributor. Be concrete and brief. Use only the numbers "
              "provided and never invent data. Format with short markdown headings and bullets.")
    sig = f"{K}-{seed}-{len(work)}-{data_label}"

    if not api_key:
        callout("info", "<b>Add your Groq API key</b> to unlock AI insights. Get a free key at console.groq.com. "
                        "Everything else in the app works without it.")
    if st.button("Generate AI insights"):
        if not api_key:
            callout("warn", "Please enter a Groq API key first.")
        else:
            with st.spinner("Asking Groq…"):
                text, err = ask_groq(api_key, [
                    {"role": "system", "content": system},
                    {"role": "user", "content": ctx + "\n\nTask: 1) Give each cluster a short business persona name. "
                     "2) Describe its purchasing pattern. 3) Suggest one action per cluster. 4) Add one caveat. Max 350 words."},
                ], model)
            st.session_state["ai_report"] = {"sig": sig, "text": text, "err": err}
    rep = st.session_state.get("ai_report")
    if rep and rep["sig"] == sig:
        if rep["err"]:
            callout("bad", f"<b>Groq request failed.</b> {esc(rep['err'])}<br>Check the API key and your connection, then try again.")
        else:
            st.markdown(rep["text"].replace("$", "\\$"))

    section("Ask a question about these clusters")
    with st.form("ask_form"):
        q = st.text_area("Your question", placeholder="Which cluster should get a discount on Milk and Grocery bundles?",
                         height=90)
        ask = st.form_submit_button("Ask the analyst")
    if ask:
        if not api_key:
            callout("warn", "Please enter a Groq API key first.")
        elif not q.strip():
            callout("warn", "Type a question first.")
        else:
            with st.spinner("Thinking…"):
                text, err = ask_groq(api_key, [
                    {"role": "system", "content": system},
                    {"role": "user", "content": ctx + "\n\nQuestion: " + q.strip()},
                ], model)
            st.session_state["ai_answer"] = {"sig": sig, "q": q.strip(), "text": text, "err": err}
    ans = st.session_state.get("ai_answer")
    if ans and ans["sig"] == sig:
        if ans["err"]:
            callout("bad", f"<b>Groq request failed.</b> {esc(ans['err'])}")
        else:
            st.markdown(f"**You asked:** {ans['q']}")
            st.markdown(ans["text"].replace("$", "\\$"))

# -------------------------------------------------------------- Theory Q&A
with tab_qa:
    section("Questions and answers", "Answers use your live results where it helps.")
    d0 = float(np.linalg.norm(Xs[0] - centers[labels[0]]))
    with st.expander("What is unsupervised learning?"):
        st.markdown("Unsupervised learning finds structure in data that has **no labels or target column**. "
                    "The model is never told the right answer; it looks for patterns such as groups (clustering), "
                    "simpler representations (dimensionality reduction) or unusual points (anomaly detection). "
                    "Here, nobody told the model which customers belong together.")
    with st.expander("What is the difference between supervised and unsupervised learning?"):
        st.markdown("- **Supervised:** learns from labelled examples (inputs with known answers) to predict a target, "
                    "for example predicting house prices or spam. It is judged against the known answers.\n"
                    "- **Unsupervised:** learns from unlabelled inputs to discover structure, for example customer "
                    "segments. There is no single correct answer, so results are judged by usefulness and measures like inertia.")
    with st.expander("What does K represent in K-Means?"):
        st.markdown(f"K is the **number of clusters** you ask the algorithm to find. You choose it before training. "
                    f"You are currently using K = {K}, and the Elbow Method suggests K = {suggested_k}.")
    with st.expander("What is a centroid?"):
        st.markdown("A centroid is the **centre of a cluster**: the average of all points assigned to it. "
                    "K-Means repeats two steps: assign each point to its nearest centroid, then move each centroid to the "
                    "mean of its points, until nothing changes. Cluster 0's centroid in original units is: "
                    + ", ".join(f"{f.replace('_', ' ')} {centers_orig[0, i]:,.0f}" for i, f in enumerate(FEATURES)) + ".")
    with st.expander("How is Euclidean distance calculated?"):
        st.markdown("It is the straight-line distance between two points: "
                    "`d(p, q) = √[(p₁−q₁)² + (p₂−q₂)² + … + (pₙ−qₙ)²]`. "
                    f"In your data, the first customer is **{d0:.3f}** away from the centroid of its cluster, measured in "
                    "standardized units across all six features.")
    with st.expander("Why is feature scaling useful?"):
        stds = work[FEATURES].std()
        st.markdown("K-Means uses distances, so a feature with large numbers would dominate the result. "
                    f"Here {stds.idxmax().replace('_', ' ')} has a standard deviation of {stds.max():,.0f} while "
                    f"{stds.idxmin().replace('_', ' ')} has {stds.min():,.0f}. Without scaling, the first would drive the "
                    "clusters almost alone. StandardScaler gives each feature mean 0 and standard deviation 1 so all six count equally.")
    with st.expander("What does fit_predict() return?"):
        st.markdown("It trains the model on the data and returns a **NumPy array of integer cluster labels**, one per row, "
                    f"from 0 to K−1. Your first ten labels are: `{labels[:10].tolist()}`.")
    with st.expander("What is inertia?"):
        st.markdown("Inertia (also called WCSS) is the **sum of squared distances from every point to its assigned centroid**. "
                    "Lower means tighter clusters. It always decreases as K grows, so it cannot pick K alone. "
                    f"Your model's inertia is **{inertia:,.1f}**.")
    with st.expander("What is the purpose of the Elbow Method?"):
        st.markdown("It helps choose K. Plot inertia for K = 1, 2, 3 … and look for the bend where adding another "
                    f"cluster stops reducing inertia much. For this data the bend is near K = {suggested_k}.")
    with st.expander("What purchasing patterns did you discover in the dataset?"):
        st.markdown(patterns_md)
        st.markdown(conclusion)

st.markdown('<div class="sub" style="text-align:center;margin-top:2rem">Data: UCI Machine Learning Repository, '
            "Wholesale Customers. Built with Streamlit, scikit-learn, Plotly and Groq.</div>",
            unsafe_allow_html=True)
