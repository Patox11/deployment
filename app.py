import pandas as pd, streamlit as st
from predict import load, predict

st.set_page_config(page_title="Segmentation models", page_icon="📊", layout="wide")
st.title("Unsupervised learning models – ISHIMWE Patrick Isaac (26RP02208)")
st.caption("K-Means (k = 4) pipelines: median imputation → log1p on skewed features → standardisation → cluster assignment.")

tab1, tab2 = st.tabs(["Q1 · Isoko customer segments", "Q2 · Rwanda sector digital access"])


@st.cache_resource
def get(name):
    return load(name)


def show(res, bundle):
    st.success(f"Cluster {res['cluster']}: **{res['segment']}**")
    st.write("**Recommended action:**", res["action"])
    prof = bundle["profile"].copy()
    prof.insert(0, "Segment", [bundle["segments"][i][0] for i in prof.index])
    prof.insert(1, "Size", [bundle["sizes"][i] for i in prof.index])
    st.write("Cluster profile (means in original units)")
    st.dataframe(prof, width="stretch")


def batch(bundle, key):
    up = st.file_uploader("…or score a CSV (needs the feature columns)", type="csv", key=key)
    if up:
        df = pd.read_csv(up)
        miss = [c for c in bundle["features"] if c not in df.columns]
        if miss:
            st.error(f"Missing columns: {miss}")
            return
        out = [predict(bundle, r) for r in df[bundle["features"]].to_dict("records")]
        df["Cluster"] = [o["cluster"] for o in out]
        df["Segment"] = [o["segment"] for o in out]
        st.dataframe(df)
        st.download_button("Download results", df.to_csv(index=False), "scored.csv", "text/csv", key=key + "d")


with tab1:
    b = get("q1_isoko.joblib")
    st.subheader("Which customer segment is this shopper?")
    c = st.columns(4)
    row = {
        "Age": c[0].number_input("Age", 18, 100, 35),
        "MonthlyIncome_RWF": c[1].number_input("Monthly income (RWF)", 0, 5_000_000, 300_000, 10_000),
        "VisitsPerMonth": c[2].number_input("Visits per month", 1, 60, 8),
        "AvgBasket_RWF": c[3].number_input("Average basket (RWF)", 0, 500_000, 15_000, 500),
        "MoMoPayment_Percent": c[0].slider("MoMo payment %", 0, 100, 50),
        "Distance_km": c[1].number_input("Distance to store (km)", 0.0, 100.0, 3.0, 0.1),
        "Membership_Months": c[2].number_input("Membership (months)", 0, 240, 24),
    }
    if st.button("Predict segment", key="p1"):
        show(predict(b, row), b)
    batch(b, "u1")

with tab2:
    b = get("q2_rwanda.joblib")
    st.subheader("Which digital-access group does this sector belong to?")
    c = st.columns(4)
    row = {
        "Population_Density": c[0].number_input("Population density (/km²)", 1, 50_000, 900),
        "Electricity_Access_Pct": c[1].slider("Electricity access %", 0, 100, 60),
        "Mobile_Coverage_4G_Pct": c[2].slider("4G coverage %", 0, 100, 50),
        "Smartphone_Ownership_Pct": c[3].slider("Smartphone ownership %", 0, 100, 30),
        "MoMo_Agents_per_1000": c[0].number_input("MoMo agents per 1000", 0.0, 30.0, 3.0, 0.1),
        "Avg_Distance_to_Internet_Point_km": c[1].number_input("Distance to internet point (km)", 0.0, 50.0, 4.0, 0.1),
        "School_Computer_Ratio": c[2].number_input("Students per computer", 0.0, 200.0, 15.0, 0.5),
    }
    if st.button("Predict group", key="p2"):
        show(predict(b, row), b)
    st.caption("Training data are simulated; not official statistics.")
    batch(b, "u2")
