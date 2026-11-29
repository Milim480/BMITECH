"""CSV intake, declared semantics and auditable cleaning. No participant records leave this module."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect(csv_path, plan_path=None):
    plan = json.loads(Path(plan_path).read_text()) if plan_path else {}
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if not header or not all(header) or len(set(header)) != len(header):
        raise ValueError("CSV needs a unique, non-empty header")
    # Preserve leading zeros in identifiers and user-defined missing codes literally.
    raw = pd.read_csv(csv_path, dtype="string", keep_default_na=False, encoding="utf-8-sig")
    raw = raw.replace(r"^\s*$", pd.NA, regex=True)
    if raw.empty:
        raise ValueError("CSV has no observations")
    features, key = plan.get("features", []), plan.get("key", [])
    target, group = plan.get("target"), plan.get("group")
    rules = plan.get("columns", {})
    for name, fields in (("features", features), ("key", key)):
        if not isinstance(fields, list) or not all(isinstance(x, str) for x in fields) or len(set(fields)) != len(fields):
            raise ValueError(f"{name} must be a list of distinct column names")
    reserved = set(key) | {group, target}
    if set(features) & reserved or (target and (target in key or target == group)):
        raise ValueError("Identifiers, group and target must be separated from predictors")
    declared = set(features) | set(rules) | set(key) | {x for x in (target, group) if x}
    if declared - set(header):
        raise ValueError(f"Unknown columns: {sorted(declared - set(header))}")
    if target and plan.get("task") not in ("binary", "regression"):
        raise ValueError("Specify task=binary (0/1) or regression")
    clean = raw.copy()
    profiles, dictionary, issues = [], [], {}
    for col in header:
        series = raw[col]
        rule = rules.get(col, {})
        codes = rule.get("missing_codes", [])
        coded = series.isin([str(x) for x in codes])
        numeric_codes = [x for x in codes if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if numeric_codes:
            coded |= pd.to_numeric(series, errors="coerce").isin(numeric_codes)
        observed = series.mask(coded)
        numeric = pd.to_numeric(observed, errors="coerce").astype(float)
        is_numeric = col in features or col == target or "range" in rule or rule.get("type") == "numeric"
        inferred = observed.notna().any() and numeric.notna().sum() == observed.notna().sum()
        invalid = observed.notna() & ~np.isfinite(numeric) if is_numeric else pd.Series(False, index=raw.index)
        if "range" in rule:
            low, high = rule["range"]
            if low is not None and high is not None and low > high:
                raise ValueError(f"Reversed range for {col}")
            if low is not None:
                invalid |= numeric < low
            if high is not None:
                invalid |= numeric > high
        clean[col] = numeric.mask(invalid) if is_numeric else observed
        issues[col] = {"blank": int(series.isna().sum()), "coded_missing": int(coded.sum()),
                       "invalid": int(invalid.sum()), "usable": int(clean[col].count())}
        row = {"column": col, "kind": "numeric" if is_numeric or inferred else "text",
               "available": int(clean[col].count()), "distinct": int(clean[col].nunique())}
        if (is_numeric or inferred) and col not in reserved - {target}:
            finite = numeric.mask(invalid).where(np.isfinite(numeric)).dropna()
            if len(finite):
                row["quantiles"] = dict(zip(("min", "q25", "median", "q75", "max"),
                                             map(float, finite.quantile([0, .25, .5, .75, 1]))))
        profiles.append(row)
        dictionary.append({"column": col, "meaning": rule.get("meaning"), "unit": rule.get("unit"),
                           "range": rule.get("range"), "missing_codes": rule.get("missing_codes", [])})
    missing_key = int(clean[key].isna().any(axis=1).sum()) if key else None
    repeated = int(clean.duplicated(key, keep=False).sum()) if key else None
    quality = {"rows": len(raw), "duplicate_rows": int(raw.duplicated().sum()), "key": key,
               "missing_key_rows": missing_key, "repeated_key_rows": repeated, "columns": issues}
    profile = {"rows": len(raw), "columns": profiles}
    passport = {"source": plan.get("source"), "observation": plan.get("observation"), "key": key,
                "sha256": digest(csv_path), "columns": dictionary}
    return plan, clean, {"profile": profile, "passport": passport, "quality": quality}


def search_catalog(path, query):
    """Search public metadata supplied by the researcher; never download records."""
    catalog = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = ["name", "description", "url", "license", "observation"]
    missing = set(required) - set(catalog)
    if missing:
        raise ValueError(f"Missing catalog fields: {sorted(missing)}")
    terms = query.casefold().split()
    if not terms:
        raise ValueError("Supply a nonempty catalog query")
    matches = []
    for row in catalog[required].to_dict("records"):
        words = (row["name"]+" "+row["description"]).casefold()
        if all(term in words for term in terms):
            matches.append(row)
    return matches


def discover(query, limit):
    """Search dataset DOI metadata. Send only the researcher's search terms."""
    from urllib.parse import urlencode
    from urllib.request import Request, urlopen

    if not query.strip() or not 1 <= limit <= 25:
        raise ValueError("A query and a limit between 1 and 25 are required")
    params = urlencode({"query":query, "resource-type-id":"dataset", "page[size]":limit})
    endpoint = "https://api.datacite.org/dois?"+params
    request = Request(endpoint, headers={"Accept":"application/vnd.api+json","User-Agent":"BMITECH-practicum/1"})
    with urlopen(request, timeout=20) as response:
        records = json.load(response)["data"]
    candidates = []
    for record in records:
        attrs = record["attributes"]
        if attrs["types"].get("resourceTypeGeneral") != "Dataset":
            continue
        candidates.append({"doi":record["id"], "title":attrs["titles"][0]["title"],
                           "publisher":attrs.get("publisher"), "year":attrs.get("publicationYear"),
                           "url":"https://doi.org/"+record["id"],
                           "rights":[row.get("rightsUri") or row.get("rights") for row in attrs.get("rightsList", [])]})
    return {"catalog":endpoint,"matches":candidates}
