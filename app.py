
import re
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

try:
    import folium
    from streamlit_folium import st_folium
except Exception:
    folium = None
    st_folium = None

st.set_page_config(
    page_title="Water Revenue Dashboard",
    layout="wide",
    page_icon="💧"
)

st.markdown("""
<style>
    :root {
        --card-bg: rgba(255,255,255,0.08);
        --card-border: rgba(255,255,255,0.18);
        --text-main: #f8fafc;
        --text-soft: #cbd5e1;
        --accent: #38bdf8;
        --good: #22c55e;
        --warn: #f59e0b;
        --bad: #ef4444;
    }

    .main-title {
        font-size: 2rem;
        font-weight: 800;
        color: var(--text-main);
        margin-bottom: 0.2rem;
    }

    .main-subtitle {
        color: var(--text-soft);
        font-size: 1rem;
        margin-bottom: 1rem;
    }

    .soft-card {
        background: var(--card-bg);
        border: 1px solid var(--card-border);
        border-radius: 18px;
        padding: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 8px 24px rgba(0,0,0,0.18);
    }

    .mini-label {
        color: var(--text-soft);
        font-size: 0.88rem;
    }

    .big-number {
        color: var(--text-main);
        font-size: 1.8rem;
        font-weight: 800;
    }

    .safe-box {
        background: rgba(34,197,94,0.12);
        border: 1px solid rgba(34,197,94,0.35);
        color: #bbf7d0;
        padding: .7rem .9rem;
        border-radius: 14px;
    }

    .warn-box {
        background: rgba(245,158,11,0.12);
        border: 1px solid rgba(245,158,11,0.35);
        color: #fde68a;
        padding: .7rem .9rem;
        border-radius: 14px;
    }

    .danger-box {
        background: rgba(239,68,68,0.12);
        border: 1px solid rgba(239,68,68,0.35);
        color: #fecaca;
        padding: .7rem .9rem;
        border-radius: 14px;
    }

    div.stButton > button {
        border-radius: 14px !important;
        border: 1px solid rgba(56,189,248,0.55) !important;
        background: rgba(14,165,233,0.20) !important;
        color: #f8fafc !important;
        font-weight: 700 !important;
        padding: .65rem .9rem !important;
    }

    div.stButton > button:hover {
        background: rgba(14,165,233,0.35) !important;
        color: #ffffff !important;
        border-color: rgba(125,211,252,0.95) !important;
    }

    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.13);
        border-radius: 16px;
        padding: 1rem;
    }

    div[data-testid="stMetricValue"] {
        color: #f8fafc;
    }

    div[data-testid="stMetricLabel"] {
        color: #cbd5e1;
    }
</style>
""", unsafe_allow_html=True)

PAGES = ["Dashboard", "Upload Data", "Review Data", "Check Accounts", "Results", "Report"]

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"
if "df" not in st.session_state:
    st.session_state.df = None
if "features" not in st.session_state:
    st.session_state.features = None
if "results" not in st.session_state:
    st.session_state.results = None

with st.sidebar:
    st.title("💧 Water Revenue")
    st.caption("Office Dashboard")
    st.divider()
    choice = st.radio("Menu", PAGES, index=PAGES.index(st.session_state.page))
    st.session_state.page = choice
    st.divider()
    if st.session_state.df is None:
        st.warning("No data uploaded")
    elif st.session_state.results is None:
        st.info("Data uploaded")
    else:
        st.success("Report ready")

st.markdown('<div class="main-title">Municipal Water Revenue Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="main-subtitle">Upload meter readings, identify unusual accounts, review problem areas, and export an audit list.</div>', unsafe_allow_html=True)

def go(page):
    st.session_state.page = page
    st.rerun()

def detect_format(df):
    cols = list(df.columns)
    simple_months = [c for c in cols if str(c).lower().startswith("month_")]
    dated_months = [c for c in cols if re.match(r"^[A-Z][a-z]{2}-\d{2}$", str(c).strip())]
    if len(simple_months) >= 3:
        return "Standard monthly file", simple_months
    if "Property reference" in cols and "Postal District" in cols and len(dated_months) >= 12:
        return "Meter reading file", dated_months
    return "Unsupported file", []

def suburb_from_postal(postal):
    postal = str(postal).upper().strip()
    if postal.startswith(("BD", "LS", "HX")):
        return "Mkoba"
    if postal.startswith(("HD", "WF")):
        return "Senga"
    if postal.startswith(("YO", "HG", "DL")):
        return "CBD"
    return "Unassigned"

def property_from_postal(postal):
    postal = str(postal).upper().strip()
    if postal.startswith(("BD", "LS", "HD", "HX")):
        return "High Density"
    if postal.startswith(("DL", "YO", "HG")):
        return "Low Density"
    return "Medium Density"

def prepare_data(df):
    fmt, month_cols = detect_format(df)
    temp = df.copy()

    if fmt == "Standard monthly file":
        for c in month_cols:
            temp[c] = pd.to_numeric(temp[c], errors="coerce")
        if "account_id" not in temp.columns:
            temp["account_id"] = [f"ACC{i+1:05d}" for i in range(len(temp))]
        if "suburb" not in temp.columns:
            temp["suburb"] = "Unassigned"
        if "property_type" not in temp.columns:
            temp["property_type"] = "Unspecified"

    elif fmt == "Meter reading file":
        converted = pd.DataFrame()
        converted["account_id"] = temp["Property reference"].apply(lambda x: f"PROP{x}")
        converted["postal_district"] = temp["Postal District"]
        converted["suburb"] = temp["Postal District"].apply(suburb_from_postal)
        converted["property_type"] = temp["Postal District"].apply(property_from_postal)
        for i, c in enumerate(month_cols, start=1):
            converted[f"month_{i}"] = pd.to_numeric(temp[c], errors="coerce")
        temp = converted
        month_cols = [f"month_{i}" for i in range(1, len(month_cols) + 1)]

    else:
        raise ValueError("The file format is not supported.")

    temp[month_cols] = temp[month_cols].fillna(temp[month_cols].median(numeric_only=True))

    recent_window = month_cols[-6:] if len(month_cols) >= 6 else month_cols[-3:]
    features = pd.DataFrame()
    features["Account"] = temp["account_id"]
    features["Area"] = temp["suburb"]
    features["Property Type"] = temp["property_type"]
    if "postal_district" in temp.columns:
        features["District"] = temp["postal_district"]

    features["Average Use"] = temp[month_cols].mean(axis=1)
    features["Usage Variation"] = temp[month_cols].std(axis=1)
    features["Recent Use"] = temp[recent_window].mean(axis=1)
    features["Zero / Very Low Months"] = (temp[month_cols] < 100).sum(axis=1)
    features["Highest Reading"] = temp[month_cols].max(axis=1)
    features["Lowest Reading"] = temp[month_cols].min(axis=1)
    features["Recent Change"] = features["Recent Use"] / (features["Average Use"] + 1)
    features["Readings Available"] = temp[month_cols].notna().sum(axis=1)
    return features, fmt

def simple_reason(row):
    if row["Zero / Very Low Months"] >= 2 or row["Recent Use"] < row["Average Use"] * 0.35:
        return "Very low recent use"
    if row["Recent Use"] > row["Average Use"] * 1.75:
        return "Sudden high recent use"
    if row["Usage Variation"] > row["Average Use"] * 0.70:
        return "Unstable readings"
    if row["Highest Reading"] > row["Average Use"] * 4:
        return "Extreme reading"
    return "Unusual pattern"

def simple_action(row):
    reason = row["Reason"]
    if reason == "Very low recent use":
        return "Check meter / possible tampering"
    if reason == "Sudden high recent use":
        return "Check for leak"
    if reason == "Extreme reading":
        return "Verify reading entry"
    if reason == "Unstable readings":
        return "Review account history"
    return "Manual review"

def run_check(features, sensitivity):
    cols = [
        "Average Use",
        "Usage Variation",
        "Recent Use",
        "Zero / Very Low Months",
        "Highest Reading",
        "Lowest Reading",
        "Recent Change",
        "Readings Available"
    ]
    X = features[cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    Xs = StandardScaler().fit_transform(X)

    model = IsolationForest(
        contamination=sensitivity,
        random_state=42,
        n_estimators=200
    )
    pred = model.fit_predict(Xs)
    score = -model.decision_function(Xs)

    results = features.copy()
    results["Risk Score"] = score
    results["Flagged"] = np.where(pred == -1, "Yes", "No")
    results["Reason"] = results.apply(lambda r: simple_reason(r) if r["Flagged"] == "Yes" else "Normal", axis=1)
    results["Recommended Action"] = results.apply(lambda r: simple_action(r) if r["Flagged"] == "Yes" else "No action required", axis=1)

    flagged_scores = results.loc[results["Flagged"] == "Yes", "Risk Score"]
    if len(flagged_scores) > 0:
        high_cut = flagged_scores.quantile(0.67)
        med_cut = flagged_scores.quantile(0.33)
        def risk_label(row):
            if row["Flagged"] == "No":
                return "Normal"
            if row["Risk Score"] >= high_cut:
                return "High"
            if row["Risk Score"] >= med_cut:
                return "Medium"
            return "Low"
        results["Priority"] = results.apply(risk_label, axis=1)
    else:
        results["Priority"] = "Normal"

    return results

def top_buttons():
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("1. Upload Data", use_container_width=True):
            go("Upload Data")
    with c2:
        if st.button("2. Review Data", use_container_width=True):
            go("Review Data")
    with c3:
        if st.button("3. Check Accounts", use_container_width=True):
            go("Check Accounts")
    with c4:
        if st.button("4. View Report", use_container_width=True):
            go("Report")

def summary_metrics():
    df = st.session_state.df
    features = st.session_state.features
    results = st.session_state.results
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records Uploaded", 0 if df is None else len(df))
    c2.metric("Accounts Checked", 0 if features is None else len(features))
    c3.metric("Flagged Accounts", 0 if results is None else int((results["Flagged"] == "Yes").sum()))
    if results is None or len(results) == 0:
        rate = "0%"
    else:
        rate = f"{(results['Flagged'] == 'Yes').mean() * 100:.1f}%"
    c4.metric("Flag Rate", rate)

page = st.session_state.page

if page == "Dashboard":
    top_buttons()
    summary_metrics()

    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.subheader("Daily Workflow")
    st.write("Upload the latest meter-reading file, run the account check, review flagged accounts, then download the audit list.")
    st.markdown('</div>', unsafe_allow_html=True)

    if st.session_state.results is not None:
        results = st.session_state.results
        flagged = results[results["Flagged"] == "Yes"]
        high = int((flagged["Priority"] == "High").sum())
        medium = int((flagged["Priority"] == "Medium").sum())
        low = int((flagged["Priority"] == "Low").sum())

        a, b, c = st.columns(3)
        with a:
            st.markdown(f'<div class="danger-box"><b>High Priority</b><br>{high} accounts need urgent review.</div>', unsafe_allow_html=True)
        with b:
            st.markdown(f'<div class="warn-box"><b>Medium Priority</b><br>{medium} accounts need review.</div>', unsafe_allow_html=True)
        with c:
            st.markdown(f'<div class="safe-box"><b>Low Priority</b><br>{low} accounts can be checked later.</div>', unsafe_allow_html=True)

        st.subheader("Flagged Accounts by Reason")
        reason_counts = flagged["Reason"].value_counts()
        if len(reason_counts) > 0:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar(reason_counts.index, reason_counts.values)
            ax.set_ylabel("Accounts")
            ax.set_xlabel("Reason")
            ax.tick_params(axis="x", rotation=20)
            st.pyplot(fig)

elif page == "Upload Data":
    top_buttons()
    st.header("Upload Meter Reading File")
    uploaded = st.file_uploader("Choose CSV file", type=["csv"])

    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            fmt, month_cols = detect_format(df)
            if fmt == "Unsupported file":
                st.error("This file type is not supported.")
            else:
                st.session_state.df = df
                st.session_state.features = None
                st.session_state.results = None
                st.success("File uploaded successfully.")
                st.write(f"Detected file type: **{fmt}**")
                st.write(f"Monthly readings found: **{len(month_cols)}**")
                st.dataframe(df.head(8), use_container_width=True)
        except Exception as e:
            st.error(f"Upload failed: {e}")

    st.info("Accepted CSV files: monthly account records or meter-reading files with dated month columns.")

elif page == "Review Data":
    top_buttons()
    st.header("Review Data")
    df = st.session_state.df

    if df is None:
        st.warning("Upload a file first.")
    else:
        fmt, month_cols = detect_format(df)
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", len(df))
        c2.metric("Columns", len(df.columns))
        c3.metric("Missing Cells", int(df.isna().sum().sum()))

        st.subheader("Data Preview")
        st.dataframe(df.head(20), use_container_width=True)

        st.subheader("Simple Data Quality Check")
        if int(df.isna().sum().sum()) == 0:
            st.markdown('<div class="safe-box">No missing cells were found in the uploaded file.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="warn-box">Some missing readings were found. The system will fill them using typical values during preparation.</div>', unsafe_allow_html=True)

elif page == "Check Accounts":
    top_buttons()
    st.header("Check Accounts")

    if st.session_state.df is None:
        st.warning("Upload a file first.")
    else:
        try:
            features, fmt = prepare_data(st.session_state.df)
            st.session_state.features = features

            st.subheader("Preparation Summary")
            c1, c2, c3 = st.columns(3)
            c1.metric("File Type", fmt)
            c2.metric("Accounts Ready", len(features))
            c3.metric("Fields Used", "8")

            st.write("The system has prepared the meter readings for checking.")

            sensitivity_text = st.select_slider(
                "How strict should the account check be?",
                options=["Low", "Normal", "High"],
                value="Normal"
            )
            sensitivity_map = {"Low": 0.05, "Normal": 0.10, "High": 0.15}
            sensitivity = sensitivity_map[sensitivity_text]

            if st.button("Run Account Check", type="primary", use_container_width=True):
                st.session_state.results = run_check(features, sensitivity)
                st.success("Account check completed.")

            if st.session_state.results is not None:
                results = st.session_state.results
                c1, c2, c3 = st.columns(3)
                c1.metric("Accounts Checked", len(results))
                c2.metric("Flagged Accounts", int((results["Flagged"] == "Yes").sum()))
                c3.metric("Normal Accounts", int((results["Flagged"] == "No").sum()))

        except Exception as e:
            st.error(str(e))

elif page == "Results":
    top_buttons()
    st.header("Results")
    results = st.session_state.results

    if results is None:
        st.warning("Run the account check first.")
    else:
        flagged = results[results["Flagged"] == "Yes"].sort_values("Risk Score", ascending=False)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Flagged", len(flagged))
        c2.metric("High Priority", int((flagged["Priority"] == "High").sum()))
        c3.metric("Medium Priority", int((flagged["Priority"] == "Medium").sum()))
        c4.metric("Low Priority", int((flagged["Priority"] == "Low").sum()))

        st.subheader("Priority Summary")
        priority_counts = flagged["Priority"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(priority_counts.index, priority_counts.values)
        ax.set_ylabel("Accounts")
        ax.set_xlabel("Priority")
        st.pyplot(fig)

        left, right = st.columns(2)
        with left:
            st.subheader("Reasons for Flagging")
            reason_counts = flagged["Reason"].value_counts()
            fig2, ax2 = plt.subplots(figsize=(7, 4))
            ax2.bar(reason_counts.index, reason_counts.values)
            ax2.set_ylabel("Accounts")
            ax2.tick_params(axis="x", rotation=20)
            st.pyplot(fig2)

        with right:
            st.subheader("Flagged Accounts by Area")
            area_counts = flagged["Area"].value_counts()
            fig3, ax3 = plt.subplots(figsize=(7, 4))
            ax3.bar(area_counts.index, area_counts.values)
            ax3.set_ylabel("Accounts")
            ax3.tick_params(axis="x", rotation=20)
            st.pyplot(fig3)

        st.subheader("Accounts Requiring Review")
        show_cols = ["Account", "Area", "Property Type", "Priority", "Reason", "Recommended Action", "Risk Score"]
        if "District" in flagged.columns:
            show_cols.insert(1, "District")
        st.dataframe(flagged[show_cols].head(100), use_container_width=True)

elif page == "Report":
    top_buttons()
    st.header("Audit Report")
    results = st.session_state.results

    if results is None:
        st.warning("Run the account check first.")
    else:
        flagged = results[results["Flagged"] == "Yes"].sort_values("Risk Score", ascending=False)
        show_cols = ["Account", "Area", "Property Type", "Priority", "Reason", "Recommended Action", "Risk Score"]
        if "District" in flagged.columns:
            show_cols.insert(1, "District")
        report = flagged[show_cols]

        st.subheader("Downloadable Review List")
        st.dataframe(report, use_container_width=True)

        st.download_button(
            "Download Audit List",
            report.to_csv(index=False).encode("utf-8"),
            "water_revenue_audit_list.csv",
            "text/csv",
            use_container_width=True
        )

        if folium is not None and st_folium is not None and len(flagged) > 0:
            st.subheader("Area Hotspot View")
            area = flagged.groupby("Area").size().reset_index(name="Flagged Accounts")
            coords = {
                "Mkoba": [-19.433, 29.817],
                "Senga": [-19.457, 29.833],
                "CBD": [-19.451, 29.817],
                "Ascot": [-19.435, 29.835],
                "Mambo": [-19.470, 29.810],
                "Unassigned": [-19.451, 29.817]
            }
            m = folium.Map(location=[-19.451, 29.817], zoom_start=12, tiles="CartoDB dark_matter")
            for _, row in area.iterrows():
                lat, lon = coords.get(row["Area"], coords["Unassigned"])
                folium.Circle(
                    location=[lat, lon],
                    radius=250 + int(row["Flagged Accounts"]) * 30,
                    fill=True,
                    popup=f"{row['Area']} | Flagged accounts: {row['Flagged Accounts']}",
                    tooltip=row["Area"]
                ).add_to(m)
            st_folium(m, width=950, height=500)
