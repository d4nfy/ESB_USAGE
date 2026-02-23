"""shared loading, cleaning, feature definitions."""
import re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, RobustScaler

ROOT     = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / "data" / "ESB_v8.xlsx"
SHEET    = "1. District-level data"
OUTPUTS  = ROOT / "outputs"

MISSING = {"Missing value", "Blank cell", "TBD", "N/A", "NA", "", " "}

# feature groups
AXIS = ["3a_number_of", "3f_number_of", "3i_percent_of"]
ECO  = ["5d_percent_low", "5n_qualified_for", "5o_epa_2022", "5p_epa_2023"]
DIV  = ["5b_percent_non"]

BASE_VARS     = AXIS + ECO + DIV
SOCIOECO_VARS = BASE_VARS + ["4f_median_household", "4u_percent_hispanic"]
DEMO_VARS     = SOCIOECO_VARS + ["4g_percent_of", "4e_percentage_of",
                                  "4j_percent_one", "4n_percent_one"]

# display names
BASE_COLS = {
    "3a_number_of":     "committed",
    "3f_number_of":     "operating",
    "3i_percent_of":    "pct_electric",
    "5b_percent_non":   "pct_nonwhite",
    "5d_percent_low":   "pct_lowinc",
    "5n_qualified_for": "rescue_plan",
    "5o_epa_2022":      "epa_2022",
    "5p_epa_2023":      "epa_2023",
}
SOCIOECO_COLS = {**BASE_COLS,
                 "4f_median_household": "median_income",
                 "4u_percent_hispanic": "pct_hispanic"}
DEMO_COLS = {**SOCIOECO_COLS,
             "4g_percent_of":    "pct_poverty",
             "4e_percentage_of": "pct_free_lunch",
             "4j_percent_one":   "pct_black",
             "4n_percent_one":   "pct_asian"}


def slugify(col, n=2):
    col = col.strip()
    m      = re.match(r"(?P<code>\d+[a-z])\.\s*(?P<rest>.+)", col, flags=re.I)
    prefix = m["code"] + "_" if m else ""
    rest   = m["rest"]  if m else col
    return prefix + "_".join(re.sub(r"[^0-9a-zA-Z ]", " ", rest).split()[:n]).lower()


def load_data():
    df = pd.read_excel(RAW_FILE, sheet_name=SHEET).replace(list(MISSING), np.nan)

    # slugify + deduplicate col names
    cols = pd.Series(df.columns).apply(slugify)
    seen = {}
    for i, c in enumerate(cols):
        seen[c] = seen.get(c, 0) + 1
        cols[i] = f"{c}_{seen[c]}" if seen[c] > 1 else c
    df.columns = cols

    # yes/no to 0/1
    yn = [c for c in df.columns if df[c].dropna().isin({"yes","no","Yes","No"}).all()]
    df[yn] = df[yn].apply(lambda s: s.str.lower().map({"yes":1,"no":0}).astype("Int8"))

    # coerce numeric cols
    df = df.apply(lambda s: pd.to_numeric(s, errors="coerce")
                  if pd.to_numeric(s, errors="coerce").notna().mean() > .95 else s)
    return df


def build_pipeline(feat):
    num  = feat.select_dtypes("number").columns
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("yj",  PowerTransformer("yeo-johnson", standardize=False)),
            ("sc",  RobustScaler()),
        ]), num),
    ])
    return prep, num
