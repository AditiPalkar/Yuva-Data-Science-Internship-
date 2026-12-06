"""
04_validate_and_plot.py
-----------------------
Quality gates + accuracy check of the cleaning pipeline against the known
ground truth, and the figures used in the report.
"""
import importlib.util

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("cp", "03_cleaning_pipeline.py")
cp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cp)

raw = pd.read_csv("logistics_raw.csv", dtype=str, keep_default_na=False, na_values=[])
clean = pd.read_csv("logistics_clean.csv", parse_dates=["order_date", "ship_date", "delivery_date"])
truth = pd.read_csv("ground_truth_clean.csv", parse_dates=["order_date", "ship_date", "delivery_date"])

# ---------------- A. Quality gates (what a clean dataset must satisfy) ------------
gates = {
    "No duplicate shipment_id": clean["shipment_id"].is_unique,
    "Only 5 canonical carriers (+Unknown)": set(clean["carrier"].unique()) <= {"Delhivery", "Blue Dart", "DTDC", "Ecom Express", "XpressBees", "Unknown"},
    "Only 10 canonical cities": set(clean["origin_city"].dropna()) <= set(cp.CANONICAL_CITIES),
    "Only 5 standard statuses": set(clean["status"].dropna()) <= set(cp.STATUS_ALIASES.values()),
    "weight_kg > 0 and <= 5000": clean["weight_kg"].between(0.05, 5000).all(),
    "freight_cost_inr within limits": clean["freight_cost_inr"].between(50, 500000).all(),
    "quantity >= 1": (clean["quantity"] >= 1).all(),
    "ship_date >= order_date": (clean["ship_date"].dropna() >= clean.loc[clean["ship_date"].notna(), "order_date"].fillna(pd.Timestamp("2025-01-01"))).all(),
    "delivery_date >= ship_date": ((clean["delivery_date"] - clean["ship_date"]).dropna().dt.days >= 0).all(),
    "No numeric column left as text": all(pd.api.types.is_numeric_dtype(clean[c]) for c in ["weight_kg", "distance_km", "freight_cost_inr", "quantity"]),
}
g = pd.DataFrame({"quality_gate": list(gates), "passed": list(gates.values())})
g.to_csv("quality_gates.csv", index=False)
print(g.to_string(index=False))

# ---------------- B. Accuracy against ground truth ---------------------------------
m = clean.merge(truth, on="shipment_id", suffixes=("", "_t"))
res = []


def acc(name, ok, n):
    res.append({"field": name, "records_compared": int(n), "correct": int(ok), "accuracy_pct": round(100 * ok / n, 2)})


for col in ["carrier", "origin_city", "destination_city", "status"]:
    known = m[col].astype(str) != "Unknown"
    known &= m[col].notna()
    acc(col, (m.loc[known, col].astype(str) == m.loc[known, col + "_t"].astype(str)).sum(), known.sum())
for col in ["order_date", "ship_date"]:
    k = m[col].notna()
    acc(col, (m.loc[k, col] == m.loc[k, col + "_t"]).sum(), k.sum())
k = m["delivery_date"].notna() & m["delivery_date_t"].notna()
acc("delivery_date", (m.loc[k, "delivery_date"] == m.loc[k, "delivery_date_t"]).sum(), k.sum())
o = ~m["weight_kg_imputed"]
acc("weight_kg (original values only)", (np.isclose(m.loc[o, "weight_kg"], m.loc[o, "weight_kg_t"], atol=0.02, rtol=0.01)).sum(), o.sum())
o = ~m["freight_cost_inr_imputed"]
acc("freight_cost_inr (original values only)", (np.isclose(m.loc[o, "freight_cost_inr"], m.loc[o, "freight_cost_inr_t"], atol=1, rtol=0.001)).sum(), o.sum())
acc("distance_km (all, incl. imputed)", (np.isclose(m["distance_km"], m["distance_km_t"], rtol=0.02)).sum(), len(m))
# how good was the imputation itself?
imp = m["weight_kg_imputed"]
mae_w = (m.loc[imp, "weight_kg"] - m.loc[imp, "weight_kg_t"]).abs().median()
r = pd.DataFrame(res)
r.to_csv("accuracy_vs_truth.csv", index=False)
print("\n", r.to_string(index=False))
print(f"\nMedian absolute error of imputed weight: {mae_w:.2f} kg  (imputed rows: {int(imp.sum())})")
print("Rows kept:", len(clean), "of 5000 true shipments")

# ---------------- C. Figures ---------------------------------------------------------
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
PH = cp.PLACEHOLDERS

# Fig 1: missing / placeholder share, raw vs clean
raw_n = raw.rename(columns={"Weight": "weight_kg", "Distance": "distance_km", "Freight Cost": "freight_cost_inr",
                            "Shipping Mode": "shipping_mode", "Origin City": "origin_city", "Destination City": "destination_city"})
cols = ["carrier", "customer_id", "destination_city", "dest_lat", "ship_date", "weight_kg", "distance_km", "freight_cost_inr", "quantity"]
rawm = [100 * raw_n[c].astype(str).str.strip().str.lower().isin(PH).mean() for c in cols]
clm = [100 * ((clean[c].isna()) | (clean[c].astype(str).isin(["Unknown", "UNKNOWN"]))).mean() for c in cols]
fig, ax = plt.subplots(figsize=(7.5, 3.8))
x = np.arange(len(cols)); w = 0.38
ax.bar(x - w / 2, rawm, w, label="Raw", color="#C0504D")
ax.bar(x + w / 2, clm, w, label="Cleaned", color="#2F6B9A")
ax.set_xticks(x); ax.set_xticklabels(cols, rotation=35, ha="right")
ax.set_ylabel("% of rows missing / placeholder"); ax.set_title("Missing values before and after cleaning")
ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("fig1_missing.png", dpi=200); plt.close()

# Fig 2: weight distribution raw (parsed naively) vs clean
naive = pd.to_numeric(raw_n["weight_kg"].astype(str).str.extract(r"(-?\d+\.?\d*)")[0], errors="coerce")
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.3))
axs[0].hist(naive.dropna().clip(-10, 1000), bins=60, color="#C0504D")
axs[0].set_title("Raw weight (units ignored, errors kept)"); axs[0].set_xlabel("value as typed")
axs[1].hist(clean["weight_kg"], bins=60, color="#2F6B9A")
axs[1].set_title("Cleaned weight (kg)"); axs[1].set_xlabel("kg")
for a in axs:
    a.spines[["top", "right"]].set_visible(False); a.set_ylabel("shipments")
plt.tight_layout(); plt.savefig("fig2_weight.png", dpi=200); plt.close()

# Fig 3: effect on a business KPI - average transit days by carrier (raw naive vs clean)
tc = clean.groupby("carrier", observed=True)["transit_days"].mean().drop("Unknown", errors="ignore")
tt = (truth["delivery_date"] - truth["ship_date"]).dt.days.groupby(truth["carrier"]).mean()
fig, ax = plt.subplots(figsize=(6.5, 3.3))
order = list(tc.index); x = np.arange(len(order))
ax.bar(x - w / 2, tt.reindex(order), w, label="Ground truth", color="#7F7F7F")
ax.bar(x + w / 2, tc.reindex(order), w, label="Cleaned data", color="#2F6B9A")
ax.set_xticks(x); ax.set_xticklabels(order); ax.set_ylabel("mean transit days")
ax.set_title("Carrier transit time: cleaned data vs ground truth")
ax.set_ylim(0, 5.2)
ax.legend(frameon=False, ncol=2, loc="upper center"); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("fig3_kpi.png", dpi=200); plt.close()

# Naive-pipeline KPI to show the damage cleaning prevents
naive_c = raw["carrier"].str.strip()
print("\nDistinct carrier labels a naive groupby would report:", naive_c.nunique())
print("Naive total freight cost parse success:", pd.to_numeric(raw["Freight Cost"], errors="coerce").notna().mean().round(3))
print("Naive dtype of Weight if read normally:", pd.read_csv("logistics_raw.csv")["Weight"].dtype)
print("Clean mean transit by carrier:\n", tc.round(2).to_string())
print("Truth mean transit by carrier:\n", tt.round(2).to_string())
