import pandas as pd
from predict import load, predict

def test_q1_matches_notebook():
    b = load("q1_isoko.joblib")
    d = pd.read_csv("data/isoko_customers_segmented.csv")
    got = [predict(b, r)["cluster"] for r in d[b["features"]].to_dict("records")]
    assert (pd.Series(got) == d["Cluster"]).all()

def test_q2_matches_notebook():
    b = load("q2_rwanda.joblib")
    d = pd.read_csv("data/rwanda_digital_access_sectors_clustered.csv")
    got = [predict(b, r)["cluster"] for r in d[b["features"]].to_dict("records")]
    assert (pd.Series(got) == d["Cluster"]).all()

def test_missing_value_is_imputed():
    b = load("q1_isoko.joblib")
    r = {f: None for f in b["features"]}; r["MoMoPayment_Percent"] = 90
    assert predict(b, r)["cluster"] in range(4)
