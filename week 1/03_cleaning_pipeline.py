"""
03_cleaning_pipeline.py
-----------------------
Reusable cleaning module for logistics shipment data.
Every step records what it changed in a CleaningLog, so the final report can
state exactly how many values were touched and why.

Order of operations matters (and is explained in the report):
  1 standardise columns -> 2 placeholders -> 3 text/categories -> 4 dates
  -> 5 numbers & units -> 6 de-duplicate -> 7 logic validation
  -> 8 range checks -> 9 missing-value handling -> 10 final type enforcement
"""
import difflib
import re

import numpy as np
import pandas as pd

PLACEHOLDERS = {"", "n/a", "na", "null", "none", "?", "-", "unknown", "nan"}


class CleaningLog:
    def __init__(self):
        self.rows = []

    def add(self, step, issue, count, action):
        self.rows.append({"step": step, "issue": issue, "records_affected": int(count), "action": action})

    def frame(self):
        return pd.DataFrame(self.rows)


# ---------------------------------------------------------------- 1
def standardise_columns(df, log):
    new = {c: re.sub(r"[^a-z0-9]+", "_", c.strip().lower()).strip("_") for c in df.columns}
    renamed = sum(k != v for k, v in new.items())
    df = df.rename(columns=new).rename(columns={
        "weight": "weight_kg", "distance": "distance_km", "freight_cost": "freight_cost_inr"})
    log.add("1 columns", "Inconsistent column names (spaces, capitals)", renamed, "snake_case + unit suffixes")
    return df


# ---------------------------------------------------------------- 2
def replace_placeholders(df, log):
    n = 0
    for col in df.columns:
        s = df[col].astype("string").str.strip()
        mask = s.str.lower().isin(PLACEHOLDERS)
        n += int(mask.sum())
        df[col] = s.mask(mask, pd.NA)
    log.add("2 placeholders", "'N/A', '?', '-', 'unknown', blanks hiding as text", n, "converted to true missing (NA)")
    return df


# ---------------------------------------------------------------- 3
CARRIER_ALIASES = {
    "delhivery": "Delhivery", "delhiveryltd": "Delhivery",
    "bluedart": "Blue Dart", "bluedartexpress": "Blue Dart",
    "dtdc": "DTDC", "dtdccourier": "DTDC",
    "ecomexpress": "Ecom Express", "ecomexp": "Ecom Express",
    "xpressbees": "XpressBees",
}
CITY_ALIASES = {
    "bombay": "Mumbai", "new delhi": "Delhi", "bangalore": "Bengaluru", "madras": "Chennai",
    "calcutta": "Kolkata", "secunderabad": "Hyderabad", "poona": "Pune", "lakhnau": "Lucknow",
    "ahmadabad": "Ahmedabad",
}
CANONICAL_CITIES = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Kolkata",
                    "Hyderabad", "Pune", "Ahmedabad", "Jaipur", "Lucknow"]
STATUS_ALIASES = {
    "delivered": "Delivered", "dlvrd": "Delivered",
    "in transit": "In Transit", "in-transit": "In Transit", "intransit": "In Transit",
    "delayed": "Delayed", "delay": "Delayed",
    "returned": "Returned", "rto": "Returned", "return to origin": "Returned",
    "cancelled": "Cancelled", "canceled": "Cancelled",
}


def _key(x):
    return re.sub(r"[^a-z0-9]", "", str(x).lower())


def normalise_categories(df, log):
    # carrier: strip punctuation/case then alias table, then fuzzy fallback
    before = df["carrier"].nunique()
    keys = df["carrier"].map(lambda v: _key(v) if pd.notna(v) else pd.NA)
    canon_keys = list(CARRIER_ALIASES)

    def car(k):
        if pd.isna(k):
            return pd.NA
        if k in CARRIER_ALIASES:
            return CARRIER_ALIASES[k]
        m = difflib.get_close_matches(k, canon_keys, n=1, cutoff=0.8)
        return CARRIER_ALIASES[m[0]] if m else pd.NA
    df["carrier"] = keys.map(car)
    log.add("3 categories", f"Carrier spelled {before} different ways", before - df["carrier"].nunique(),
            "alias table + fuzzy matching -> 5 canonical carriers")

    # cities: alias table, exact canonical, then fuzzy (typos like 'Mumabi')
    total_fixed = 0
    for col in ["origin_city", "destination_city"]:
        raw = df[col].astype("string").str.strip().str.lower()

        def city(v):
            if pd.isna(v):
                return pd.NA
            if v in CITY_ALIASES:
                return CITY_ALIASES[v]
            for c in CANONICAL_CITIES:
                if v == c.lower():
                    return c
            m = difflib.get_close_matches(v, [c.lower() for c in CANONICAL_CITIES], n=1, cutoff=0.75)
            return m[0].title() if m else pd.NA
        new = raw.map(city)
        total_fixed += int((new.astype("string") != df[col].astype("string")).sum())
        df[col] = new
    log.add("3 categories", "City aliases, typos, case, trailing spaces", total_fixed,
            "alias table (Bombay->Mumbai) + fuzzy match (cutoff 0.75)")

    s = df["status"].astype("string").str.strip().str.lower()
    mapped = s.map(lambda v: STATUS_ALIASES.get(v, pd.NA) if pd.notna(v) else pd.NA)
    log.add("3 categories", "Status vocabulary inconsistent (RTO, Dlvrd, Canceled...)",
            int((mapped.astype("string") != df["status"].astype("string")).sum()), "mapped to 5 standard statuses")
    df["status"] = mapped
    df["shipping_mode"] = df["shipping_mode"].str.strip().str.title()
    return df


# ---------------------------------------------------------------- 4
DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y", "%b %d, %Y"]


def parse_dates(df, log):
    for col in ["order_date", "ship_date", "delivery_date"]:
        s = df[col]
        out = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
        for f in DATE_FORMATS:                      # explicit formats: no silent day/month swaps
            todo = out.isna() & s.notna()
            out[todo] = pd.to_datetime(s[todo], format=f, errors="coerce")
        failed = int((s.notna() & out.isna()).sum())
        df[col] = out
        log.add("4 dates", f"{col}: 4 mixed formats", int(s.notna().sum()),
                f"parsed to datetime (day-first for 'dd/mm/yyyy'); {failed} unparseable")
    return df


# ---------------------------------------------------------------- 5
def parse_numeric_units(df, log):
    def parse(v, factors, default_unit):
        if pd.isna(v):
            return np.nan, False
        t = re.sub(r"[₹,]|rs\.?|inr", "", str(v).lower()).strip()
        m = re.match(r"^(-?\d+(?:\.\d+)?)\s*([a-z]*)$", t)
        if not m:
            return np.nan, False
        val, unit = float(m.group(1)), m.group(2) or default_unit
        if unit not in factors:
            return np.nan, False
        return val * factors[unit], unit != default_unit

    w = df["weight_kg"].map(lambda v: parse(v, {"kg": 1, "lb": 0.45359237, "g": 0.001}, "kg"))
    df["weight_kg"] = w.map(lambda t: t[0]).round(2)
    log.add("5 units", "Weight in kg / lb / g mixed", int(w.map(lambda t: t[1]).sum()), "converted everything to kg")

    d = df["distance_km"].map(lambda v: parse(v, {"km": 1, "mi": 1.609344}, "km"))
    df["distance_km"] = d.map(lambda t: t[0]).round(1)
    log.add("5 units", "Distance in km / miles mixed", int(d.map(lambda t: t[1]).sum()), "converted to km")

    wrapped = df["freight_cost_inr"].notna() & ~df["freight_cost_inr"].astype("string").str.fullmatch(r"-?\d+(\.\d+)?").fillna(False)
    c = df["freight_cost_inr"].map(lambda v: parse(v, {"": 1}, ""))
    df["freight_cost_inr"] = c.map(lambda t: t[0])
    log.add("5 units", "Cost stored as text ('₹', 'Rs.', 'INR', commas)",
            int(wrapped.sum()), "stripped symbols -> float")

    for col in ["quantity", "dest_lat", "dest_lon"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ---------------------------------------------------------------- 6
def remove_duplicates(df, log):
    n0 = len(df)
    df = df.drop_duplicates()
    exact = n0 - len(df)
    log.add("6 duplicates", "Duplicate rows (120 visible in the raw file; 80 more became identical only after step 3)", exact, "dropped")
    # same shipment_id exported twice: keep the more complete record
    df = df.assign(_nulls=df.isna().sum(axis=1)).sort_values(["shipment_id", "_nulls"])
    n1 = len(df)
    df = df.drop_duplicates("shipment_id", keep="first").drop(columns="_nulls")
    log.add("6 duplicates", "Same shipment_id still repeated after exact-duplicate removal",
            n1 - len(df), "kept the record with fewest missing fields")
    return df.sort_index()


# ---------------------------------------------------------------- 7
def validate_logic(df, log):
    # delivery before shipping: values were swapped between the two columns -> swap back
    swapped = df["delivery_date"].notna() & df["ship_date"].notna() & (df["delivery_date"] < df["ship_date"])
    df.loc[swapped, ["ship_date", "delivery_date"]] = df.loc[swapped, ["delivery_date", "ship_date"]].values
    log.add("7 logic", "delivery_date earlier than ship_date", swapped.sum(),
            "swapped back (pattern shows the two columns were interchanged)")

    # a delivery date on a shipment that is In Transit / Cancelled contradicts its status.
    # If ship_date is empty it is the swapped-column pattern again; otherwise the date is untrustworthy.
    ghost = df["delivery_date"].notna() & df["status"].isin(["In Transit", "Cancelled"])
    move = ghost & df["ship_date"].isna()
    df.loc[move, "ship_date"] = df.loc[move, "delivery_date"]
    df.loc[ghost, "delivery_date"] = pd.NaT
    log.add("7 logic", "delivery_date present although status is In Transit / Cancelled", ghost.sum(),
            "moved to ship_date if that was empty (swap pattern), else cleared")

    # order date implausibly early (before the 2025 data window)
    early = df["order_date"] < pd.Timestamp("2025-01-01")
    df.loc[early, "order_date"] = pd.NaT
    log.add("7 logic", "order_date before data window (2025-01-01)", early.sum(), "set to missing (cannot be trusted)")

    after = df["ship_date"].notna() & df["order_date"].notna() & (df["ship_date"] < df["order_date"])
    log.add("7 logic", "ship_date earlier than order_date", after.sum(), "set ship_date to missing for review")
    df.loc[after, "ship_date"] = pd.NaT

    same = df["origin_city"].notna() & (df["origin_city"] == df["destination_city"])
    log.add("7 logic", "origin == destination", same.sum(), "flagged (none expected)")
    return df


# ---------------------------------------------------------------- 8
LIMITS = {"weight_kg": (0.05, 5000), "freight_cost_inr": (50, 500000), "quantity": (1, 1000),
          "distance_km": (1, 4500)}


def range_checks(df, log):
    for col, (lo, hi) in LIMITS.items():
        bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        log.add("8 ranges", f"{col} outside physical/business limits [{lo}, {hi}]", bad.sum(), "set to missing")
        df.loc[bad, col] = np.nan
    # IQR flag on what is left (kept, not removed: heavy freight is legitimate)
    q1, q3 = df["weight_kg"].quantile([.25, .75])
    hi = q3 + 3 * (q3 - q1)
    df["weight_outlier_flag"] = df["weight_kg"] > hi
    log.add("8 ranges", f"weight above Q3+3*IQR ({hi:.0f} kg)", df["weight_outlier_flag"].sum(),
            "kept but flagged for analysts")
    return df


# ---------------------------------------------------------------- 9
def handle_missing(df, log):
    # (a) destination city from coordinates; coordinates from city
    coords = {"Mumbai": (19.076, 72.878), "Delhi": (28.614, 77.209), "Bengaluru": (12.972, 77.595),
              "Chennai": (13.083, 80.27), "Kolkata": (22.573, 88.364), "Hyderabad": (17.385, 78.487),
              "Pune": (18.52, 73.857), "Ahmedabad": (23.023, 72.572), "Jaipur": (26.912, 75.787),
              "Lucknow": (26.847, 80.947)}
    by_coord = {(round(a, 3), round(b, 3)): c for c, (a, b) in coords.items()}
    m = df["destination_city"].isna() & df["dest_lat"].notna() & df["dest_lon"].notna()
    df.loc[m, "destination_city"] = [by_coord.get((round(a, 3), round(b, 3)), pd.NA)
                                     for a, b in zip(df.loc[m, "dest_lat"], df.loc[m, "dest_lon"])]
    log.add("9 missing", "destination_city missing but coordinates present", m.sum(), "looked up from coordinates")
    for ax, i in (("dest_lat", 0), ("dest_lon", 1)):
        m = df[ax].isna() & df["destination_city"].notna()
        df.loc[m, ax] = df.loc[m, "destination_city"].map(lambda c: coords[c][i])
        log.add("9 missing", f"{ax} missing but city known", m.sum(), "looked up from city")

    # (b) distance from the origin-destination pair median (deterministic route property)
    pair = df.groupby(["origin_city", "destination_city"])["distance_km"].transform("median")
    m = df["distance_km"].isna() & pair.notna()
    df.loc[m, "distance_km"] = pair[m]
    log.add("9 missing", "distance_km missing", m.sum(), "route median (same origin->destination)")

    # (c) weight / cost: median by shipping mode, plus an explicit imputation flag column
    for col in ["weight_kg", "freight_cost_inr"]:
        m = df[col].isna()
        df[col + "_imputed"] = m
        df.loc[m, col] = df.groupby("shipping_mode")[col].transform("median")[m]
        log.add("9 missing", f"{col} missing/invalid", m.sum(), "median by shipping_mode + *_imputed flag")

    # (d) quantity: median (integer)
    m = df["quantity"].isna()
    df.loc[m, "quantity"] = df["quantity"].median()
    log.add("9 missing", "quantity missing/invalid", m.sum(), "global median (integer)")

    # (e) categorical IDs: never guess
    m = df["carrier"].isna(); df["carrier"] = df["carrier"].fillna("Unknown")
    log.add("9 missing", "carrier missing", m.sum(), "labelled 'Unknown' (not guessed)")
    m = df["customer_id"].isna(); df["customer_id"] = df["customer_id"].fillna("UNKNOWN")
    log.add("9 missing", "customer_id missing", m.sum(), "labelled 'UNKNOWN' (not guessed)")

    # (f) dates: structurally missing vs truly missing
    struct = df["delivery_date"].isna() & df["status"].isin(["In Transit", "Cancelled"])
    log.add("9 missing", "delivery_date empty for In Transit / Cancelled", struct.sum(),
            "left empty - this is correct, not a defect")
    lost = df["delivery_date"].isna() & ~df["status"].isin(["In Transit", "Cancelled"])
    df["delivery_date_missing_flag"] = lost
    log.add("9 missing", "delivery_date missing although shipment was delivered/delayed/returned", lost.sum(),
            "left empty and flagged (inventing a date would corrupt lead-time KPIs)")
    m = df["ship_date"].isna() & df["order_date"].notna()
    df.loc[m, "ship_date"] = df.loc[m, "order_date"] + pd.Timedelta(days=1)
    log.add("9 missing", "ship_date missing", m.sum(), "order_date + 1 day (median handling time ~1.5d)")
    return df


# ---------------------------------------------------------------- 10
def finalise(df, log):
    df["quantity"] = df["quantity"].round().astype("Int64")
    for c in ["carrier", "shipping_mode", "origin_city", "destination_city", "status"]:
        df[c] = df[c].astype("category")
    df["transit_days"] = (df["delivery_date"] - df["ship_date"]).dt.days
    return df.reset_index(drop=True)


def clean(raw):
    log = CleaningLog()
    df = raw.copy()
    for step in (standardise_columns, replace_placeholders, normalise_categories, parse_dates,
                 parse_numeric_units, remove_duplicates, validate_logic, range_checks,
                 handle_missing, finalise):
        df = step(df, log)
    return df, log.frame()


if __name__ == "__main__":
    raw = pd.read_csv("logistics_raw.csv", dtype=str, keep_default_na=False, na_values=[])
    df, log = clean(raw)
    df.to_csv("logistics_clean.csv", index=False)
    log.to_csv("cleaning_log.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    print(log.to_string(index=False))
    print("\nRows:", len(raw), "->", len(df))
    print(df.dtypes)
