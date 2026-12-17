"""Re-trains the two clustering pipelines exactly as in the notebooks and saves them to models/.

    python train_models.py

Q1  Isoko customers      : dedupe -> median impute -> log1p(skewed) -> StandardScaler -> KMeans(k=4, seed 42)
Q2  Rwanda sector access : median impute -> log1p(skewed) -> StandardScaler -> KMeans(k=4, seed 7)
The script checks that the cluster labels equal the ones saved by the notebooks.
"""
import joblib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

HERE = Path(__file__).parent
DATA, OUT = HERE / "data", HERE / "models"
OUT.mkdir(exist_ok=True)


def fit_pipeline(X, seed, order_col, ascending):
    """X: cleaned feature frame. Returns dict with everything needed to score a new row."""
    medians = X.median()
    X = X.fillna(medians)
    skewed = [c for c in X.columns if abs(X[c].skew()) > 0.8]
    Xt = X.copy()
    for c in skewed:
        Xt[c] = np.log1p(Xt[c])
    scaler = StandardScaler().fit(Xt)
    Z = scaler.transform(Xt)
    km = KMeans(n_clusters=4, n_init=50, random_state=seed).fit(Z)
    # renumber for readability exactly as in the notebooks
    order = X.assign(c=km.labels_).groupby("c")[order_col].mean().sort_values(ascending=ascending).index
    remap = {int(o): i for i, o in enumerate(order)}
    labels = pd.Series(km.labels_).map(remap).values
    return dict(features=list(X.columns), medians=medians.to_dict(), skewed=skewed, scaler=scaler,
                kmeans=km, remap=remap, silhouette=float(silhouette_score(Z, labels)),
                profile=X.assign(Cluster=labels).groupby("Cluster").mean().round(1),
                sizes=pd.Series(labels).value_counts().sort_index().to_dict()), labels


# ---------------- Q1 ----------------
raw = pd.read_csv(DATA / "isoko_customers.csv").drop_duplicates().reset_index(drop=True)
f1 = ["Age", "MonthlyIncome_RWF", "VisitsPerMonth", "AvgBasket_RWF", "MoMoPayment_Percent", "Distance_km", "Membership_Months"]
for c in ["Age", "MonthlyIncome_RWF", "Distance_km"]:
    raw[c] = raw[c].fillna(raw[c].median())
raw["Age"] = raw["Age"].round().astype(int)
q1, lab1 = fit_pipeline(raw[f1].copy(), seed=42, order_col="MonthlyIncome_RWF", ascending=True)
q1["segments"] = {
    0: ("Young Digital Savers", "MoMo-based discounts, referral and bundle offers."),
    1: ("Loyal Cash Regulars", "Loyalty rewards and a gentle, incentivised move to MoMo."),
    2: ("Established Middle Shoppers", "Points multipliers and 'spend X get Y' coupons to raise basket size and visits."),
    3: ("Affluent Big-Basket Shoppers", "VIP programme, home delivery and click-and-collect."),
}
ref = pd.read_csv(DATA / "isoko_customers_segmented.csv").set_index("CustomerID")["Cluster"]
assert (ref.reindex(raw["CustomerID"]).values == lab1).all(), "Q1 labels differ from notebook"
joblib.dump(q1, OUT / "q1_isoko.joblib")
print("Q1 ok  sizes", q1["sizes"], " silhouette %.3f" % q1["silhouette"])

# ---------------- Q2 ----------------
sec = pd.read_csv(DATA / "rwanda_digital_access_sectors.csv")
f2 = ["Population_Density", "Electricity_Access_Pct", "Mobile_Coverage_4G_Pct", "Smartphone_Ownership_Pct",
      "MoMo_Agents_per_1000", "Avg_Distance_to_Internet_Point_km", "School_Computer_Ratio"]
q2, lab2 = fit_pipeline(sec[f2].copy(), seed=7, order_col="Mobile_Coverage_4G_Pct", ascending=False)
q2["segments"] = {
    0: ("Connected Urban Hubs", "Advance to higher-value digital services: e-government online-only services, fintech/e-commerce, fibre-to-the-home and innovation hubs."),
    1: ("Growing Trading Centres", "Close the affordability gap: cheaper smartphones and data bundles, digital-skills training, more MoMo agents."),
    2: ("Under-connected Rural Sectors", "Extend infrastructure: tower sharing, community Wi-Fi at schools and health centres, refurbished school computers."),
    3: ("Remote Hard-to-reach Sectors", "Start with the basics: off-grid solar + low-cost/satellite connectivity at community digital centres, USSD/SMS services, mobile training units."),
}
ref2 = pd.read_csv(DATA / "rwanda_digital_access_sectors_clustered.csv")["Cluster"].values
assert (ref2 == lab2).all(), "Q2 labels differ from notebook"
joblib.dump(q2, OUT / "q2_rwanda.joblib")
print("Q2 ok  sizes", q2["sizes"], " silhouette %.3f" % q2["silhouette"])
