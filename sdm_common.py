"""
Shared settingsfor the 3D SDM notebooks.

file paths, predictor sets, model hyperparameters, season definitions, the leave-fish-out split,
figure style, colormaps and map setup. Figure-specific code is in each notebook.

The input tagging data and SDM output are not public
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker


# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.environ.get("SDM_DATA_DIR", "/raid/mmstoll/Data/ML_Fisheries_Data"))

# Inputs (not public; not distributed with this repository)
DOMAIN_CSV = DATA_DIR / "ML_Test_Dataframes" / "2004to2013_wholeNP_3D_SSTrange_Divingrange_DepthsInterp_0426.csv"
PRESENCES_CSV = DATA_DIR / "P_df_updated_CMEMS_0426.csv"
PSEUDO_ABSENCES_CSV = DATA_DIR / "PA_Dataframes" / "Time_Alignment" / "PA_df_3D_SSTrange_Divingrange_updated_CMEMS_0426.csv"

PERCENTILE_DIVES_CSV = DATA_DIR / "tags_time_percentile_depth.csv"
ARCHIVAL_TAGS_GRID_CSV = DATA_DIR / "archival_tags_grid.csv"

TRACK_HORIZONTAL_CSV = DATA_DIR / "P_df_horizontal_082624.csv"
TRACK_DIFF_CSV = DATA_DIR / "1090269_3D_pred_diff.csv"

EMD_CSV = DATA_DIR / "EMD_comparison_updated_CMEMS_0426.csv"

# Outputs
OUTPUT_DIR = ROOT / "outputs"   # model predictions + trained models (contain data -> git-ignored)
FIG_DIR = ROOT / "figures"      # publication figures (safe to share)
TABLE_DIR = ROOT / "tables"     # summary statistics only (safe to share)
for _d in (OUTPUT_DIR, FIG_DIR, TABLE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

PREDICTIONS_BASENAME = OUTPUT_DIR / "domain_predictions"   # .parquet (or .pkl fallback)
MODEL_DIR = OUTPUT_DIR / "models"
FIG_DPI = 300

# -----------------------------------------------------------------------------
# Model definition
# -----------------------------------------------------------------------------
LOCATION_VARS = ["lon", "lat", "month", "year", "depth", "P/A"]
TARGET = "P/A"

PREDICTOR_SETS = {
    "bgc": ["Chl_mg_m3", "POC_mg_m3", "oxy", "temp", "SST_C"],
    "temp": ["temp", "SST_C"]}

MODEL_LABELS = {
    "bgc": "BGC + temp SDM",
    "temp": "temp SDM"}

XGB_PARAMS = dict(
    learning_rate=0.1,
    n_estimators=280,
    max_depth=5,
    min_child_weight=6,
    gamma=0,
    subsample=1,
    colsample_bytree=0.8,
    objective="binary:logistic",
    nthread=4,
    scale_pos_weight=1,
    seed=27)

LFO_FOLDS = ["LFO_1", "LFO_2", "LFO_3", "LFO_4", "LFO_5"]
RANDOM_SPLIT_SEEDS = [0, 1, 2, 3, 4]
RANDOM_SPLIT_TEST_FRAC = 0.1          

MAX_YEAR = 2013                        

# -----------------------------------------------------------------------------
# Seasons
# -----------------------------------------------------------------------------
# Used for Figs 1, 2
SEASON_OF_MONTH = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Fall", 10: "Fall", 11: "Fall",
}
SEASON_ORDER = ["Winter", "Spring", "Summer", "Fall"]

# Used for the EMD analysis (Fig 4) to capture more data when fish reside in specific biogeographic regimes
EMD_SEASON_MONTHS = {
    "Winter": [1, 2, 3, 4],
    "Summer": [6, 7, 8, 9],
}

# -----------------------------------------------------------------------------
# Habitat / volume
# -----------------------------------------------------------------------------
P_THRESHOLD = 0.5            # probability above which a cell counts as habitat
SURFACE_DEPTH = 2.5          # shallowest model depth bin (m)

# Vertical thickness (m) represented by each model depth bin
DEPTH_BIN_THICKNESS = {
    2.5: 5, 10: 10, 20: 10, 30: 10, 40: 10, 50: 10, 60: 10, 70: 10,
    80: 10, 90: 10, 100: 10, 110: 10, 120: 10, 130: 10, 140: 10, 150: 10,
    160: 10, 170: 11.25, 182.5: 15, 200: 18.75,
    220: 20, 240: 20, 260: 20, 280: 20, 300: 20,
}
GRID_DLAT = 1.0
GRID_DLON = 1.0
EARTH_RADIUS_M = 6.371e6

# -----------------------------------------------------------------------------
# Fish-track figure (Fig 3)
# -----------------------------------------------------------------------------
FOCAL_TAG = 1090269
FOCAL_TAG_FOLD = "LFO_2"   # leave-fish-out fold holding this fish; Fig 3 models are trained without it
TRACK_XLIM = ("2011-08-31", "2013-06-15")

# -----------------------------------------------------------------------------
# Map extents (0-360 longitude)
# -----------------------------------------------------------------------------
MAP_EXTENT = [135, 260, 18.5, 61.5]  # lon_min, lon_max, lat_min, lat_max
MAP_XTICKS = [150, 170, -170, -150, -130, -110]
MAP_YTICKS = [20, 30, 40, 50, 60]

# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------
DOMAIN_COLS = ["time", "depth", "lat", "lon", "month", "year",
               "temp", "oxy", "SST_C", "POC_mg_m3", "Chl_mg_m3"]


def add_season(df, month_col="month", col="season"):
    """Add a season column using SEASON_OF_MONTH (DJF / MAM / JJA / SON)."""
    df[col] = df[month_col].astype(int).map(SEASON_OF_MONTH)
    return df


def save_table(df, basename):
    """Save a large table as parquet if pyarrow is available, else pickle."""
    basename = Path(basename)
    try:
        path = basename.with_suffix(".parquet")
        df.to_parquet(path, index=False)
    except ImportError:
        path = basename.with_suffix(".pkl")
        df.to_pickle(path)
    return path


def load_table(basename):
    basename = Path(basename)
    for suffix, reader in ((".parquet", pd.read_parquet), (".pkl", pd.read_pickle)):
        path = basename.with_suffix(suffix)
        if path.exists():
            return reader(path)
    raise FileNotFoundError(
        f"No saved table at {basename}.parquet/.pkl -- run SDM_train_predict_evaluate.ipynb first.")


def summarize_shape(name, df):
    """One-line description of a table (no data values printed)."""
    print(f"{name}: {len(df):,} rows x {df.shape[1]} columns")


def load_domain(path=DOMAIN_CSV, max_year=MAX_YEAR):
    """Whole-North-Pacific 3D predictor grid used for domain-wide predictions.

    Rows with any missing predictor are dropped so that both SDMs are evaluated
    on exactly the same cells.
    """
    df = pd.read_csv(path, usecols=DOMAIN_COLS)
    df = df.loc[df["year"] <= max_year].dropna().reset_index(drop=True)
    float_cols = df.select_dtypes("float64").columns
    df[float_cols] = df[float_cols].astype("float32")
    return add_season(df)


def load_presences_absences(pres_path=PRESENCES_CSV, abs_path=PSEUDO_ABSENCES_CSV):
    """Presences and their time-matched pseudo-absences"""
    presences = pd.read_csv(pres_path).reset_index(drop=True)
    presences["P/A"] = 1

    absences = pd.read_csv(abs_path)
    absences["P/A"] = 0

    absences = absences[absences.index.isin(presences.index)].dropna()
    presences = presences[presences.index.isin(absences.index)]
    return presences, absences


def presence_table(presences, predictors):
    """Presence rows restricted to the columns used for modeling."""
    return presences[LOCATION_VARS + predictors + ["tag", "datetime", "LFO"]]


def combine_presence_absence(P_df, A_df, predictors):
    """Stack presences and pseudo-absences (outer merge, as in the original analysis).

    Presences and absences never match on 'P/A', so this is a union; the merge
    (rather than concat) is kept so row order -- and hence the XGBoost
    subsampling -- matches the manuscript runs.
    """
    with warnings.catch_warnings():
        # 'month'/'year' are int in one file and float in the other; harmless here
        warnings.filterwarnings("ignore", message="You are merging on int and float")
        pa = pd.merge(P_df, A_df, on=LOCATION_VARS + predictors + ["P/A"], how="outer")
    return pa.astype({"P/A": "int"})


def load_percentile_dives(presences=None, path=PERCENTILE_DIVES_CSV):
    """Daily dive-depth percentiles per tag; adds LFO fold / migratory pattern if given presences."""
    dives = pd.read_csv(path)
    if presences is not None:
        meta_cols = [c for c in ["LFO", "migratory_pattern", "tag"] if c in presences.columns]
        dives = dives.merge(presences[meta_cols].drop_duplicates(), on="tag", how="left")
    dives["month"] = pd.to_datetime(dives["date"]).dt.month
    return dives

# -----------------------------------------------------------------------------
# Model and leave-fish-out split
# -----------------------------------------------------------------------------
def make_model(**overrides):
    """A fresh XGBoost classifier with the manuscript hyperparameters."""
    import xgboost as xgb
    return xgb.XGBClassifier(**{**XGB_PARAMS, **overrides})


def predict_proba_batched(model, X, batch_size=500_000):
    """Probability of presence, predicted in batches to limit memory use."""
    out = np.empty(len(X), dtype="float32")
    for start in range(0, len(X), batch_size):
        stop = min(start + batch_size, len(X))
        out[start:stop] = model.predict_proba(X.iloc[start:stop])[:, 1]
    return out


def split_leave_fish_out(presences, absences, predictors, folds=LFO_FOLDS):
    """Leave-fish-out: each fold holds out a group of tagged fish (column 'LFO')
    together with the pseudo-absences paired to their presences."""
    warnings.filterwarnings("ignore", message="You are merging on int and float")
    P_df = presence_table(presences, predictors)
    A_df = absences
    for fold in folds:
        test_pres = P_df[P_df["LFO"] == fold]
        test_abs = A_df[A_df.index.isin(test_pres.index)]
        test = pd.concat([test_pres, test_abs])

        merged_pres = pd.merge(P_df, test_pres, how="outer", indicator=True)
        train_pres = merged_pres.loc[merged_pres["_merge"] == "left_only"].drop(columns="_merge")
        merged_abs = pd.merge(A_df, test_abs, how="outer", indicator=True)
        train_abs = merged_abs.loc[merged_abs["_merge"] == "left_only"].drop(columns="_merge")
        train = pd.merge(train_pres, train_abs,
                         on=LOCATION_VARS + predictors + ["P/A"], how="outer")

        yield (fold, train[predictors], train[TARGET],
               test[predictors], test[TARGET])


def fit_fold_model(presences, absences, key, fold, model_factory=make_model):
    """Train one SDM with the fish in LFO ``fold`` held out (out-of-sample for those fish)."""
    predictors = PREDICTOR_SETS[key]
    for _, Xtr, ytr, _, _ in split_leave_fish_out(presences, absences, predictors, folds=[fold]):
        model = model_factory()
        model.fit(Xtr, ytr)
        return model

# -----------------------------------------------------------------------------
# Figure style, colormaps and maps
# -----------------------------------------------------------------------------

def apply_style():
    mpl.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": FIG_DPI,
        "savefig.bbox": "tight",
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "legend.fontsize": 11})


def savefig(fig, name, formats=("png", "pdf")):
    """Save ``fig`` to figures/<name>.<fmt> for each format; returns the paths."""
    paths = []
    for fmt in formats:
        path = FIG_DIR / f"{name}.{fmt}"
        fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
        paths.append(path)
    print("Saved:", ", ".join(p.name for p in paths))
    return paths


def panel_label(ax, text, x=-0.06, y=1.04, **kw):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=kw.pop("fontsize", 16), **kw)


def cmap_probability():
    """Probability of occurrence: cmocean 'tempo_r', truncated so 0 is not black."""
    import cmocean
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "tempo_r_trunc", cmocean.cm.tempo_r(np.linspace(0, 0.95, 256)))
    cmap.set_bad("lightgray")
    return cmap


def cmap_difference():
    """Model difference (BGC + temp minus temp): cmocean 'tarn'."""
    import cmocean
    cmap = cmocean.cm.tarn.copy()
    cmap.set_bad("lightgray")
    return cmap


def map_projection():
    import cartopy.crs as ccrs
    return ccrs.PlateCarree(central_longitude=180)


def data_crs():
    import cartopy.crs as ccrs
    return ccrs.PlateCarree()


def setup_map(ax, extent=MAP_EXTENT, left_labels=True, bottom_labels=True,
              land_color="0.92", label_size=10):
    """Land, coastline and lat/lon gridlines on a cartopy GeoAxes."""
    import cartopy.feature as cfeature
    pc = data_crs()
    ax.set_extent(extent, crs=pc)
    land = cfeature.NaturalEarthFeature("physical", "land", "50m",
                                        edgecolor="black", facecolor=land_color)
    ax.add_feature(land, linewidth=0.6)
    gl = ax.gridlines(crs=pc, draw_labels=True, x_inline=False, y_inline=False,
                      linewidth=0.5, color="gray", alpha=0.3, linestyle="-")
    gl.top_labels = False
    gl.right_labels = False
    gl.left_labels = left_labels
    gl.bottom_labels = bottom_labels
    gl.xlabel_style = {"size": label_size}
    gl.ylabel_style = {"size": label_size}
    gl.xlocator = mticker.FixedLocator(MAP_XTICKS)
    gl.ylocator = mticker.FixedLocator(MAP_YTICKS)
    return gl
