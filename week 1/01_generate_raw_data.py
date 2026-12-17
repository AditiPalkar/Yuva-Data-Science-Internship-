"""
01_generate_raw_data.py
-----------------------
Builds a *raw* shipment-tracking export that mimics what a real logistics
team receives when TMS / carrier / warehouse exports are merged together.

The column layout is modelled on public supply-chain datasets
(e.g. DataCo Smart Supply Chain, Olist Brazilian E-Commerce, Amazon Last
Mile Routing Challenge). Data-quality problems typical of such sources are
injected deliberately and at known rates, so the cleaning step can be
measured against a ground truth.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 5000

# ----------------------------------------------------------------------
# 1. Clean "ground truth" shipments
# ----------------------------------------------------------------------
CITIES = {
    "Mumbai": (19.076, 72.878), "Delhi": (28.614, 77.209),
    "Bengaluru": (12.972, 77.595), "Chennai": (13.083, 80.270),
    "Kolkata": (22.573, 88.364), "Hyderabad": (17.385, 78.487),
    "Pune": (18.520, 73.857), "Ahmedabad": (23.023, 72.572),
    "Jaipur": (26.912, 75.787), "Lucknow": (26.847, 80.947),
}
city_names = list(CITIES)
CARRIERS = ["Delhivery", "Blue Dart", "DTDC", "Ecom Express", "XpressBees"]
MODES = ["Road", "Air", "Rail", "Express"]


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


origin = rng.choice(city_names, N)
dest = rng.choice(city_names, N)
same = origin == dest
while same.any():                       # origin must differ from destination
    dest[same] = rng.choice(city_names, same.sum())
    same = origin == dest

o_lat = np.array([CITIES[c][0] for c in origin]); o_lon = np.array([CITIES[c][1] for c in origin])
d_lat = np.array([CITIES[c][0] for c in dest]);   d_lon = np.array([CITIES[c][1] for c in dest])
distance = haversine(o_lat, o_lon, d_lat, d_lon) * 1.25      # road factor

mode = rng.choice(MODES, N, p=[0.50, 0.15, 0.10, 0.25])
weight = np.round(np.clip(rng.lognormal(2.2, 0.9, N), 0.2, 400), 2)       # kg
rate = {"Road": 3.2, "Air": 11.0, "Rail": 2.1, "Express": 6.5}
cost = np.round((distance * np.vectorize(rate.get)(mode) * 0.12) + weight * 18 + rng.normal(0, 60, N), 2)
cost = np.clip(cost, 80, None)

order_date = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 330, N), unit="D")
ship_date = order_date + pd.to_timedelta(rng.integers(0, 4, N), unit="D")
speed = {"Road": 450, "Air": 1500, "Rail": 380, "Express": 700}        # km/day
transit = np.ceil(distance / np.vectorize(speed.get)(mode)).astype(int) + rng.integers(0, 3, N)
delivery_date = ship_date + pd.to_timedelta(transit, unit="D")

status = rng.choice(["Delivered", "In Transit", "Delayed", "Returned", "Cancelled"], N,
                    p=[0.74, 0.08, 0.10, 0.04, 0.04])
# A shipment that is not (yet) delivered legitimately has no delivery date
no_delivery = np.isin(status, ["In Transit", "Cancelled"])

df = pd.DataFrame({
    "shipment_id": [f"SHP{100000 + i}" for i in range(N)],
    "customer_id": [f"C{rng.integers(1000, 1800)}" for _ in range(N)],
    "carrier": rng.choice(CARRIERS, N, p=[0.30, 0.22, 0.20, 0.15, 0.13]),
    "shipping_mode": mode,
    "origin_city": origin, "destination_city": dest,
    "dest_lat": np.round(d_lat, 4), "dest_lon": np.round(d_lon, 4),
    "order_date": order_date, "ship_date": ship_date,
    "delivery_date": delivery_date,
    "weight_kg": weight, "distance_km": np.round(distance, 1),
    "freight_cost_inr": cost, "quantity": rng.integers(1, 25, N),
    "status": status,
})
df.loc[no_delivery, "delivery_date"] = pd.NaT
truth = df.copy()
truth.to_csv("ground_truth_clean.csv", index=False)   # used only for evaluation

# ----------------------------------------------------------------------
# 2. Inject realistic data-quality problems
# ----------------------------------------------------------------------
raw = df.copy()
for c in ["order_date", "ship_date", "delivery_date"]:
    raw[c] = raw[c].astype("object")


def pick(frac):
    return rng.random(N) < frac


# 2a. Mixed date formats (different source systems / regional settings)
fmts = ["%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y", "%b %d, %Y"]
for c in ["order_date", "ship_date", "delivery_date"]:
    out = []
    for v in df[c]:
        out.append(None if pd.isna(v) else v.strftime(fmts[rng.integers(0, 4)]))
    raw[c] = out

# 2b. Carrier name variants
carrier_variants = {
    "Delhivery": ["Delhivery", "delhivery", "DELHIVERY ", "Delhivery Ltd"],
    "Blue Dart": ["Blue Dart", "BlueDart", "blue dart", "BLUEDART", "Bluedart Express"],
    "DTDC": ["DTDC", "dtdc", "D.T.D.C", "DTDC Courier"],
    "Ecom Express": ["Ecom Express", "EcomExpress", "ecom express", "Ecom Exp."],
    "XpressBees": ["XpressBees", "Xpressbees", "Xpress Bees", "xpressbees "],
}
raw["carrier"] = [rng.choice(carrier_variants[c]) if rng.random() < 0.55 else c for c in raw["carrier"]]

# 2c. City aliases / typos / whitespace
city_variants = {
    "Mumbai": ["Bombay", "mumbai", "MUMBAI", "Mumbai ", "Mumabi"],
    "Delhi": ["New Delhi", "delhi", "DELHI", " Delhi", "Dehli"],
    "Bengaluru": ["Bangalore", "bengaluru", "BANGALORE", "Bengaluru ", "Bengalore"],
    "Chennai": ["Madras", "chennai", "CHENNAI", "Chennai ", "Chenai"],
    "Kolkata": ["Calcutta", "kolkata", "KOLKATA", "Kolkata ", "Kolkatta"],
    "Hyderabad": ["hyderabad", "HYDERABAD", "Hyderabad ", "Hyderbad", "Secunderabad"],
    "Pune": ["pune", "PUNE", "Pune ", "Poona"],
    "Ahmedabad": ["ahmedabad", "AHMEDABAD", "Ahmedabad ", "Ahmadabad"],
    "Jaipur": ["jaipur", "JAIPUR", "Jaipur ", "Jaipure"],
    "Lucknow": ["lucknow", "LUCKNOW", "Lucknow ", "Lakhnau"],
}
for col in ["origin_city", "destination_city"]:
    raw[col] = [rng.choice(city_variants[c]) if rng.random() < 0.40 else c for c in raw[col]]

# 2d. Status vocabulary
status_variants = {
    "Delivered": ["delivered", "DELIVERED", "Delivered ", "Dlvrd"],
    "In Transit": ["in transit", "In-Transit", "Intransit", "IN TRANSIT"],
    "Delayed": ["delayed", "DELAYED", "Delay"],
    "Returned": ["returned", "RTO", "Return to Origin"],
    "Cancelled": ["cancelled", "Canceled", "CANCELLED"],
}
raw["status"] = [rng.choice(status_variants[s]) if rng.random() < 0.45 else s for s in raw["status"]]

# 2e. Mixed units / text-wrapped numbers
w = []
for v in df["weight_kg"]:
    r = rng.random()
    if r < 0.25:   w.append(f"{v} kg")
    elif r < 0.40: w.append(f"{round(v * 2.20462, 2)} lb")
    elif r < 0.48: w.append(f"{int(v * 1000)} g")
    else:          w.append(v)
raw["weight_kg"] = w
raw = raw.rename(columns={"weight_kg": "Weight", "distance_km": "Distance",
                          "freight_cost_inr": "Freight Cost", "shipping_mode": "Shipping Mode",
                          "origin_city": "Origin City", "destination_city": "Destination City"})

d = []
for v in df["distance_km"]:
    r = rng.random()
    if r < 0.20:   d.append(f"{v:,.1f} km")
    elif r < 0.32: d.append(f"{round(v * 0.621371, 1)} mi")
    else:          d.append(v)
raw["Distance"] = d

fc = []
for v in df["freight_cost_inr"]:
    r = rng.random()
    if r < 0.25:   fc.append(f"₹{v:,.2f}")
    elif r < 0.40: fc.append(f"Rs. {v:,.0f}")
    elif r < 0.50: fc.append(f"INR {v:,.2f}")
    else:          fc.append(v)
raw["Freight Cost"] = fc

# 2f. Missing values (with placeholders mixed in) ---------------------
placeholders = ["N/A", "NA", "null", "?", "-", "", "unknown"]
miss_rates = {"carrier": 0.03, "Weight": 0.07, "Distance": 0.05, "Freight Cost": 0.04,
              "dest_lat": 0.04, "dest_lon": 0.04, "customer_id": 0.02,
              "ship_date": 0.02, "quantity": 0.03, "Destination City": 0.015}
for col, rate_ in miss_rates.items():
    m = pick(rate_)
    raw[col] = raw[col].astype("object")
    raw.loc[m, col] = [rng.choice(placeholders) if rng.random() < 0.6 else None for _ in range(m.sum())]
# a few delivery dates lost for shipments that WERE delivered (true missing data)
lost = pick(0.02) & ~no_delivery
raw.loc[lost, "delivery_date"] = None

# 2g. Impossible / extreme values ------------------------------------
idx = rng.choice(N, 40, replace=False)
raw.loc[idx[:15], "Weight"] = [-5, 0, -1.2, 0, -30] * 3                  # non-physical
raw.loc[idx[15:25], "Weight"] = [99999, 150000, 88888, 250000, 120000,
                                 99999, 175000, 99999, 300000, 99999]      # entry errors
raw.loc[idx[25:], "Freight Cost"] = [0, -250, 9999999, 0, 5000000, -99, 8888888,
                                     0, 7777777, -1, 6500000, 0, 9999999, -400, 0]
raw.loc[rng.choice(N, 12, replace=False), "quantity"] = [0, -3, 5000, 9999, -1, 0, 7500, 0, -8, 6000, 0, 8000]

# 2h. Logically inconsistent dates (delivery before shipping, etc.)
bad = rng.choice(N, 60, replace=False)
for i in bad[:40]:
    raw.at[i, "delivery_date"], raw.at[i, "ship_date"] = raw.at[i, "ship_date"], raw.at[i, "delivery_date"]
for i in bad[40:]:
    raw.at[i, "order_date"] = (pd.Timestamp("2025-01-01") - pd.Timedelta(days=int(rng.integers(30, 900)))).strftime("%d/%m/%Y")

# 2i. Duplicates: exact copies + re-keyed re-exports of the same shipment
exact = raw.sample(120, random_state=1)
rekeyed = raw.sample(80, random_state=2).copy()
rekeyed["carrier"] = rekeyed["carrier"].astype(str).str.upper()
rekeyed["Origin City"] = rekeyed["Origin City"].astype(str).str.lower()
rekeyed["status"] = rekeyed["status"].astype(str).str.title()
raw = pd.concat([raw, exact, rekeyed], ignore_index=True).sample(frac=1, random_state=7).reset_index(drop=True)

raw.to_csv("logistics_raw.csv", index=False)
print(f"Raw export written: {raw.shape[0]} rows x {raw.shape[1]} columns")
