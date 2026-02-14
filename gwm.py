#!/usr/bin/env python3
"""
gwm.py - Global Warming Model (javított)

Fő javítások a korábbi verzióhoz képest:
- Stabil feature-transzformáció előrejelzéshez: t = (year - ref_year) / scale
- Polinomos modell: Ridge regularizációval (stabil extrapoláció)
- Recency súlyozás (a közelmúlt nagyobb súlyt kap)
- LOWESS (statsmodels-szal) és Spline (scipy) opció
- Bootstrap alapú bizonytalansági sáv (percentilisek)
- Jövő: last_year + 1-től indul, nem fix 2026-tól
- Exponential modell eltávolítva (anomália idősorhoz nem jó alapmodell)

Használat:
    pip install -r requirements.txt
    python3 gwm.py
    python3 gwm.py --forecast
    python3 gwm.py --forecast --plot-forecast
    python3 gwm.py --forecast --model poly
    python3 gwm.py --forecast --model lowess
    python3 gwm.py --forecast --model spline

Elérhető forecast modellek:
- linear   : súlyozott lineáris regresszió
- poly     : (alapértelmezett) polinom + Ridge + súlyozás (stabil)
- recent   : 1980+ lineáris trend (külön ref/scale)
- lowess   : LOWESS simítás + lineáris drift (statsmodels kell)
- spline   : UnivariateSpline + lineáris drift (csak scipy kell)
"""

import io
import json
import math
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.interpolate import UnivariateSpline
import plotly.graph_objects as go
import requests

# Optional: statsmodels a LOWESS-hez
try:
    from statsmodels.nonparametric.smoothers_lowess import lowess as sm_lowess
    STATSMODELS_AVAILABLE = True
except Exception:
    STATSMODELS_AVAILABLE = False

# Opcionális: scikit-learn a forecast funkcióhoz
try:
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import r2_score, mean_squared_error
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("⚠️  scikit-learn nincs telepítve. A --forecast funkcióhoz szükséges.")
    print("   Telepítés: pip install scikit-learn")


# ============================================================================
# KONFIGURÁCIÓ
# ============================================================================

OUT_DIR = Path("./gw_data")
OUT_DIR.mkdir(exist_ok=True)

DATA_SOURCES = {
    "gistemp": "https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv",
    "hadcrut": "https://www.metoffice.gov.uk/hadobs/hadcrut5/data/current/analysis/diagnostics/HadCRUT.5.0.2.0.analysis.summary_series.global.annual.csv",
    "berkeley": "http://berkeleyearth.lbl.gov/auto/Global/Land_and_Ocean_complete.txt",
}

IPCC_REGIONS = [
    "Global",
    "Africa",
    "Asia",
    "Europe",
    "North America",
    "Central and South America",
    "Oceania",
    "Polar regions",
]

REGIONAL_EXAMPLES = {
    "Global": [
        "Növekvő átlaghőmérséklet; több hőhullám, intenzívebb csapadékesemények; tengerszint-emelkedés hosszú távon."
    ],
    "Africa": [
        "Fokozódó hőhullámok, aszályok és élelmiszerbiztonsági kockázatok; vízstressz növekedése."
    ],
    "Asia": [
        "Erősebb monszun-ingadozások, nagyobb hőstressz a dél- és délkelet-ázsiai nagyvárosokban; vízbiztonság kockázata."
    ],
    "Europe": [
        "Gyakoribb hőhullámok és erdőtüzek, változó csapadékeloszlás; part menti árapály és viharhatások."
    ],
    "North America": [
        "Növekvő hőhullámok, szélsőséges csapadék és aszályok regionálisan; tengerszint-emelkedés part menti területeken."
    ],
    "Central and South America": [
        "Esőségek intenzívebbé válhatnak; Amazonas és egyéb ökoszisztémák stresszeltek."
    ],
    "Oceania": [
        "Trópusi ciklonok intenzitásának növekedése, part menti kis szigetállamok kiemelt kockázata."
    ],
    "Polar regions": [
        "Gyors melegedés, tengeri jég és szárazföldi jégvesztés; visszacsatolások erősödése."
    ],
}


# ============================================================================
# ADATLETÖLTÉS ÉS PARSING
# ============================================================================

def download_data(url, timeout=20):
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        return response.text
    except requests.RequestException as e:
        print(f"❌ Letöltési hiba ({url}): {e}")
        return None


def parse_gistemp(text):
    try:
        df = pd.read_csv(io.StringIO(text), skiprows=1)
        if "J-D" in df.columns and "Year" in df.columns:
            result = df[["Year", "J-D"]].copy()
            result.columns = ["year", "temp_anom"]
            result["temp_anom"] = pd.to_numeric(result["temp_anom"], errors="coerce")
            result = result.dropna()
            return result
    except Exception as e:
        print(f"❌ GISTEMP parsing hiba: {e}")
    return None


def parse_hadcrut(text):
    try:
        df = pd.read_csv(io.StringIO(text))
        if "Time" in df.columns and "Anomaly (deg C)" in df.columns:
            result = df[["Time", "Anomaly (deg C)"]].copy()
            result.columns = ["year", "temp_anom"]
            result["year"] = result["year"].astype(int)
            result["temp_anom"] = pd.to_numeric(result["temp_anom"], errors="coerce")
            result = result.dropna()
            return result
    except Exception as e:
        print(f"❌ HadCRUT parsing hiba: {e}")
    return None


def parse_berkeley(text):
    try:
        lines = text.splitlines()
        data = []
        for line in lines:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    year = int(float(parts[0]))
                    temp = float(parts[1])
                    data.append({"year": year, "temp_anom": temp})
                except ValueError:
                    continue
        if data:
            return pd.DataFrame(data)
    except Exception as e:
        print(f"❌ Berkeley Earth parsing hiba: {e}")
    return None


def load_temperature_data():
    print("\n=== NASA GISTEMP letöltése ===")
    text = download_data(DATA_SOURCES["gistemp"])
    if text:
        df = parse_gistemp(text)
        if df is not None and len(df) > 0:
            print(f"✅ GISTEMP betöltve: {len(df)} év")
            return df, "GISTEMP"

    print("\n=== HadCRUT5 letöltése ===")
    text = download_data(DATA_SOURCES["hadcrut"])
    if text:
        df = parse_hadcrut(text)
        if df is not None and len(df) > 0:
            print(f"✅ HadCRUT5 betöltve: {len(df)} év")
            return df, "HadCRUT5"

    print("\n=== Berkeley Earth letöltése ===")
    text = download_data(DATA_SOURCES["berkeley"])
    if text:
        df = parse_berkeley(text)
        if df is not None and len(df) > 0:
            print(f"✅ Berkeley Earth betöltve: {len(df)} év")
            return df, "Berkeley Earth"

    print("\n⚠️  Külső források nem elérhetők - beépített példaadat használata")
    sample_data = [
        [1880, -0.16], [1890, -0.34], [1900, -0.08], [1910, -0.42],
        [1920, -0.26], [1930, -0.15], [1940, 0.13], [1950, -0.17],
        [1960, 0.03], [1970, 0.03], [1980, 0.27], [1985, 0.12],
        [1990, 0.45], [1995, 0.45], [2000, 0.42], [2005, 0.69],
        [2010, 0.72], [2015, 0.90], [2016, 1.02], [2017, 0.92],
        [2018, 0.85], [2019, 0.98], [2020, 1.02], [2021, 0.85],
        [2022, 0.89], [2023, 1.17],
    ]
    df = pd.DataFrame(sample_data, columns=["year", "temp_anom"])
    return df, "Példaadat"


# ============================================================================
# STATISZTIKAI SZÁMÍTÁSOK
# ============================================================================

def calculate_baseline(df, start_year=1850, end_year=1900):
    mask = (df["year"] >= start_year) & (df["year"] <= end_year)
    if mask.sum() >= 5:
        baseline = df.loc[mask, "temp_anom"].mean()
        print(f"✅ Pre-industrial baseline ({start_year}-{end_year}): {baseline:.3f} °C")
        return baseline
    print(f"⚠️  Nincs elég adat ({start_year}-{end_year}) - baseline = 0")
    return 0.0


def calculate_rolling_rate(years, temps, window_years=11, n_bootstrap=500):
    n = len(years)
    half = window_years // 2
    rates = np.full(n, np.nan)
    rates_ci = np.full((n, 2), np.nan)

    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        if hi - lo < 5:
            continue

        xv = years[lo:hi]
        yv = temps[lo:hi]
        mask = ~np.isnan(yv)
        if mask.sum() < 3:
            continue

        xv = xv[mask]
        yv = yv[mask]
        slope, _, _, _, _ = stats.linregress(xv, yv)
        rates[i] = slope * 10.0

        bootstrap_slopes = []
        for _ in range(n_bootstrap):
            idx = np.random.choice(len(xv), size=len(xv), replace=True)
            try:
                s, _, _, _, _ = stats.linregress(xv[idx], yv[idx])
                bootstrap_slopes.append(s * 10.0)
            except Exception:
                continue

        if bootstrap_slopes:
            rates_ci[i, 0] = np.percentile(bootstrap_slopes, 2.5)
            rates_ci[i, 1] = np.percentile(bootstrap_slopes, 97.5)

    return rates, rates_ci


def calculate_acceleration(years, rates, rates_ci):
    n = len(years)
    accel = np.full(n, np.nan)
    accel_ci = np.full((n, 2), np.nan)

    for i in range(1, n - 1):
        if not (np.isnan(rates[i - 1]) or np.isnan(rates[i + 1])):
            dt = (years[i + 1] - years[i - 1]) / 10.0
            accel[i] = (rates[i + 1] - rates[i - 1]) / dt

            if not (np.isnan(rates_ci[i - 1, 0]) or np.isnan(rates_ci[i + 1, 1])):
                accel_ci[i, 0] = (rates_ci[i + 1, 0] - rates_ci[i - 1, 1]) / dt
                accel_ci[i, 1] = (rates_ci[i + 1, 1] - rates_ci[i - 1, 0]) / dt

    return accel, accel_ci


# ============================================================================
# ADATMENTÉS
# ============================================================================

class NaNEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        return super().default(obj)


def save_historical_data(years, temps, rates, rates_ci, accel, accel_ci):
    records = []
    for i, year in enumerate(years):
        records.append({
            "year": int(year),
            "temp_anom_pi": float(temps[i]) if not math.isnan(temps[i]) else None,
            "rate_degC_per_decade": float(rates[i]) if not math.isnan(rates[i]) else None,
            "rate_ci_2.5": float(rates_ci[i, 0]) if not math.isnan(rates_ci[i, 0]) else None,
            "rate_ci_97.5": float(rates_ci[i, 1]) if not math.isnan(rates_ci[i, 1]) else None,
            "accel_degC_per_decade2": float(accel[i]) if not math.isnan(accel[i]) else None,
            "accel_ci_2.5": float(accel_ci[i, 0]) if not math.isnan(accel_ci[i, 0]) else None,
            "accel_ci_97.5": float(accel_ci[i, 1]) if not math.isnan(accel_ci[i, 1]) else None,
        })

    output = {
        "description": "Éves globális hőmérsékleti anomáliák préindusztriális átlaghoz képest",
        "units": {"temp_anom": "degC", "rate": "degC_per_decade", "accel": "degC_per_decade2"},
        "data": records,
    }

    save_path = OUT_DIR / "historical.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, cls=NaNEncoder)
    print(f"✅ Mentve: {save_path}")


def save_regional_consequences():
    output = {
        "source": "IPCC SR1.5, AR6 SPM (összegzés)",
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "regions": {region: REGIONAL_EXAMPLES.get(region, ["Nincs adat"]) for region in IPCC_REGIONS},
    }
    save_path = OUT_DIR / "consequences_regional.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"✅ Mentve: {save_path}")


def save_projections(last_year, base_temp):
    scenarios = {}
    for name, slope_per_decade in [("low", 0.02), ("mid", 0.03), ("high", 0.06)]:
        years_proj = list(range(last_year + 1, last_year + 51))
        values = []
        for year in years_proj:
            decades = (year - last_year) / 10.0
            temp = base_temp + slope_per_decade * decades + 0.002 * decades ** 2
            values.append([int(year), float(temp)])
        scenarios[name] = values

    output = {"description": "Egyszerű projekciós forgatókönyvek (nem CMIP6)", "units": "degC", "scenarios": scenarios}

    save_path = OUT_DIR / "projections.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"✅ Mentve: {save_path}")


# ============================================================================
# VIZUALIZÁCIÓ
# ============================================================================

def create_static_plot(years, temps, rates, rates_ci, accel, accel_ci):
    fig, axs = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)

    axs[0].plot(years, temps, "o-", color="#d62728", linewidth=2, markersize=4)
    axs[0].set_title("Globális hőmérsékleti anomália (préindusztriális átlaghoz képest)", fontsize=14, fontweight="bold")
    axs[0].set_ylabel("Anomália (°C)", fontsize=12)
    axs[0].grid(True, alpha=0.3)
    axs[0].axhline(y=0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)

    axs[1].plot(years, rates, "o-", color="#ff7f0e", linewidth=2, markersize=4)
    axs[1].fill_between(years, rates_ci[:, 0], rates_ci[:, 1], color="#ff7f0e", alpha=0.2, label="95% CI")
    axs[1].set_title("Melegedési sebesség (mozgóablakos)", fontsize=14, fontweight="bold")
    axs[1].set_ylabel("Sebesség (°C/évtized)", fontsize=12)
    axs[1].grid(True, alpha=0.3)
    axs[1].legend()

    axs[2].plot(years, accel, "o-", color="#2ca02c", linewidth=2, markersize=4)
    axs[2].fill_between(years, accel_ci[:, 0], accel_ci[:, 1], color="#2ca02c", alpha=0.2, label="95% CI")
    axs[2].set_title("Gyorsulás", fontsize=14, fontweight="bold")
    axs[2].set_ylabel("Gyorsulás (°C/évtized²)", fontsize=12)
    axs[2].set_xlabel("Év", fontsize=12)
    axs[2].grid(True, alpha=0.3)
    axs[2].axhline(y=0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    axs[2].legend()

    save_path = OUT_DIR / "gwm_static.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Statikus ábra mentve: {save_path}")


def create_interactive_plot(years, temps, rates):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=years, y=temps, mode="lines+markers",
        name="Anomália (°C)", line=dict(color="#d62728", width=2), marker=dict(size=5)
    ))

    fig.add_trace(go.Scatter(
        x=years, y=rates, mode="lines+markers",
        name="Sebesség (°C/évtized)", line=dict(color="#ff7f0e", width=2), marker=dict(size=5),
        yaxis="y2"
    ))

    fig.update_layout(
        title="Globális melegedés: Anomália és sebesség",
        xaxis=dict(title="Év"),
        yaxis=dict(title="Anomália (°C)", side="left"),
        yaxis2=dict(title="Sebesség (°C/évtized)", overlaying="y", side="right"),
        hovermode="x unified",
        template="plotly_white",
        height=600
    )

    save_path = OUT_DIR / "gwm_interactive.html"
    fig.write_html(save_path, include_plotlyjs="cdn")
    print(f"✅ Interaktív ábra mentve: {save_path}")


# ============================================================================
# FORECASTING - stabil modellek + CI
# ============================================================================

def _time_feature(years, ref_year, scale=100.0):
    y = np.asarray(years).reshape(-1, 1).astype(float)
    return (y - float(ref_year)) / float(scale)


def _recency_weights(years_1d, tau_years=30.0):
    y = np.asarray(years_1d).astype(float)
    y_max = float(np.max(y))
    return np.exp((y - y_max) / float(tau_years))


def _fit_linear(Xt, y, w=None):
    m = LinearRegression()
    if w is None:
        m.fit(Xt, y)
    else:
        m.fit(Xt, y, sample_weight=w)
    return m


def _fit_poly_ridge(Xt, y, degree=3, alpha=1.0, w=None):
    model = Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("ridge", Ridge(alpha=alpha)),
    ])
    if w is None:
        model.fit(Xt, y)
    else:
        model.fit(Xt, y, ridge__sample_weight=w)
    return model


def _fit_spline_with_drift(years, y, w=None, s_factor=1.0, drift_years=40):
    """
    Spline simítás (scipy) + lineáris drift a legutóbbi drift_years évről,
    hogy a 2100-ig extrapoláció ne "lapuljon el" vagy ne csússzon el.
    """
    years = np.asarray(years).astype(float)
    y = np.asarray(y).astype(float)

    # Spline a teljes tartományra (s param: simítás mértéke)
    # s-t adaptívan állítjuk (variancia * n * s_factor)
    n = len(years)
    s = float(np.var(y) * n * s_factor)
    spline = UnivariateSpline(years, y, s=s)

    # Drift: utolsó drift_years évről lineáris trend
    cutoff = np.max(years) - drift_years
    m = years >= cutoff
    if np.sum(m) < 5:
        m = slice(None)

    x_d = years[m]
    y_d = y[m]
    if w is not None:
        w_d = np.asarray(w)[m]
        # súlyozott lineáris regresszió (zárt alak)
        # y = a + b x
        W = np.diag(w_d)
        X = np.column_stack([np.ones_like(x_d), x_d])
        beta = np.linalg.pinv(X.T @ W @ X) @ (X.T @ W @ y_d)
        a, b = beta[0], beta[1]
    else:
        b, a = np.polyfit(x_d, y_d, 1)

    def predict(years_future):
        years_future = np.asarray(years_future).astype(float)
        y_s = spline(years_future)

        # Extrapoláció drift-tel: a spline csak a történelmi max-ig jó,
        # azon túl a lineáris driftet használjuk (folytonossággal)
        y_max_year = float(np.max(years))
        y_at_max = float(spline(y_max_year))
        y_drift_at_max = float(a + b * y_max_year)
        offset = y_at_max - y_drift_at_max

        y_out = np.where(
            years_future <= y_max_year,
            y_s,
            (a + b * years_future) + offset
        )
        return y_out

    return predict


def _fit_lowess_with_drift(years, y, frac=0.18, drift_years=40):
    """
    LOWESS simítás + drift extrapoláció.
    frac: simítási ablak aránya (0.1-0.25 tipikusan)
    """
    years = np.asarray(years).astype(float)
    y = np.asarray(y).astype(float)

    # LOWESS csak a történelmi tartományban értelmes
    sm = sm_lowess(y, years, frac=frac, return_sorted=True)
    x_sm = sm[:, 0]
    y_sm = sm[:, 1]

    # Interpoláció a simított görbén
    interp = UnivariateSpline(x_sm, y_sm, s=0)

    # Drift: utolsó drift_years évről lineáris trend a simított értékeken
    cutoff = np.max(years) - drift_years
    m = years >= cutoff
    if np.sum(m) < 5:
        m = slice(None)

    x_d = years[m]
    y_d = interp(x_d)
    b, a = np.polyfit(x_d, y_d, 1)

    def predict(years_future):
        years_future = np.asarray(years_future).astype(float)
        y_s = interp(np.clip(years_future, np.min(years), np.max(years)))

        y_max_year = float(np.max(years))
        y_at_max = float(interp(y_max_year))
        y_drift_at_max = float(a + b * y_max_year)
        offset = y_at_max - y_drift_at_max

        y_out = np.where(
            years_future <= y_max_year,
            y_s,
            (a + b * years_future) + offset
        )
        return y_out

    return predict


def _bootstrap_forecast(fit_predict_fn, years, y, years_future, n_boot=400, seed=42):
    """
    Egyszerű residual bootstrap:
    - illesztés a tréningen -> yhat
    - residualok resampling -> y* = yhat + resampled_resid
    - újraillesztés -> pred*
    - percentilis CI

    fit_predict_fn: callable(years_train, y_train) -> predict_callable(years_any)->y_pred
    """
    rng = np.random.default_rng(seed)
    years = np.asarray(years)
    y = np.asarray(y)
    years_future = np.asarray(years_future)

    # alap illesztés
    pred0 = fit_predict_fn(years, y)
    yhat = pred0(years)
    resid = y - yhat
    resid = resid[np.isfinite(resid)]
    if len(resid) < 10:
        return None, None

    preds = np.empty((n_boot, len(years_future)), dtype=float)
    for i in range(n_boot):
        r = rng.choice(resid, size=len(y), replace=True)
        y_star = yhat + r
        pred_i = fit_predict_fn(years, y_star)
        preds[i, :] = pred_i(years_future)

    lo = np.percentile(preds, 5, axis=0)
    hi = np.percentile(preds, 95, axis=0)
    return lo, hi


def run_forecast(model_type="poly", plot=False, poly_degree=3, ridge_alpha=1.0,
                 tau_years=30.0, cutoff_recent=1980,
                 n_boot=400, seed=42):
    if not SKLEARN_AVAILABLE:
        print("\n❌ sklearn nincs telepítve - előrejelzés nem lehetséges")
        return

    print(f"\n=== Előrejelzés ({model_type.upper()} modell) ===")

    hist_path = OUT_DIR / "historical.json"
    with open(hist_path, "r", encoding="utf-8") as f:
        hist_data = json.load(f)

    df = pd.DataFrame(hist_data["data"])
    df = df[df["temp_anom_pi"].notna()].copy()

    years_1d = df["year"].values.astype(int)
    y = df["temp_anom_pi"].values.astype(float)

    last_year = int(np.max(years_1d))
    future_years = np.arange(last_year + 1, 2101, dtype=int)

    # --------- model fit/predict wrapper-ek (egységes interface a bootstraphoz) ---------

    def fit_predict_linear(years_train, y_train):
        ref_year = float(np.max(years_train))
        Xt = _time_feature(years_train, ref_year=ref_year, scale=100.0)
        w = _recency_weights(years_train, tau_years=tau_years)
        m = _fit_linear(Xt, y_train, w=w)

        def predict(years_any):
            Xa = _time_feature(years_any, ref_year=ref_year, scale=100.0)
            return m.predict(Xa)
        return predict

    def fit_predict_poly(years_train, y_train):
        ref_year = float(np.max(years_train))
        Xt = _time_feature(years_train, ref_year=ref_year, scale=100.0)
        w = _recency_weights(years_train, tau_years=tau_years)
        m = _fit_poly_ridge(Xt, y_train, degree=poly_degree, alpha=ridge_alpha, w=w)

        def predict(years_any):
            Xa = _time_feature(years_any, ref_year=ref_year, scale=100.0)
            return m.predict(Xa)
        return predict

    def fit_predict_recent(years_train, y_train):
        years_train = np.asarray(years_train).astype(int)
        msk = years_train >= int(cutoff_recent)
        yt = y_train[msk]
        xt_years = years_train[msk]
        if len(xt_years) < 8:
            xt_years = years_train
            yt = y_train

        ref_year = float(np.max(xt_years))
        Xt = _time_feature(xt_years, ref_year=ref_year, scale=50.0)
        w = _recency_weights(xt_years, tau_years=max(10.0, tau_years * 0.66))
        m = _fit_linear(Xt, yt, w=w)

        # Az alap görbét “ráillesztjük” a teljes idősor végéhez (offset),
        # hogy ne legyen törés a cutoff miatt.
        y_end = float(y_train[-1])
        y_end_pred = float(m.predict(_time_feature(np.array([years_train[-1]]), ref_year, 50.0))[0])
        offset = y_end - y_end_pred

        def predict(years_any):
            Xa = _time_feature(years_any, ref_year=ref_year, scale=50.0)
            return m.predict(Xa) + offset
        return predict

    def fit_predict_spline(years_train, y_train):
        w = _recency_weights(years_train, tau_years=tau_years)
        # s_factor: nagyobb -> simább
        pred = _fit_spline_with_drift(years_train, y_train, w=w, s_factor=1.0, drift_years=40)
        return pred

    def fit_predict_lowess(years_train, y_train):
        if not STATSMODELS_AVAILABLE:
            # fallback spline-re
            return fit_predict_spline(years_train, y_train)
        pred = _fit_lowess_with_drift(years_train, y_train, frac=0.18, drift_years=40)
        return pred

    model_map = {
        "linear": fit_predict_linear,
        "poly": fit_predict_poly,
        "recent": fit_predict_recent,
        "spline": fit_predict_spline,
        "lowess": fit_predict_lowess,
    }
    if model_type not in model_map:
        print(f"❌ Ismeretlen modell: {model_type}. Választható: {', '.join(model_map.keys())}")
        return

    fit_fn = model_map[model_type]
    predictor = fit_fn(years_1d, y)

    # Train metrikák
    y_pred_train = predictor(years_1d)
    r2 = r2_score(y, y_pred_train)
    rmse = float(np.sqrt(mean_squared_error(y, y_pred_train)))

    # Jövő
    y_future = predictor(future_years)

    # CI bootstrap
    ci_lo, ci_hi = _bootstrap_forecast(fit_fn, years_1d, y, future_years, n_boot=n_boot, seed=seed)

    # Mentés JSON
    forecasts = []
    for i, yy in enumerate(future_years):
        rec = {"year": int(yy), "pred_temp_anom_pi": float(y_future[i])}
        if ci_lo is not None:
            rec["ci_p05"] = float(ci_lo[i])
            rec["ci_p95"] = float(ci_hi[i])
        forecasts.append(rec)

    forecast_output = {
        "model_type": model_type,
        "r2_score": float(r2),
        "rmse": rmse,
        "bootstrap": {"n": int(n_boot), "seed": int(seed), "ci": "p05-p95"} if ci_lo is not None else None,
        "forecasts": forecasts,
    }

    forecast_path = OUT_DIR / f"forecast_{model_type}.json"
    with open(forecast_path, "w", encoding="utf-8") as f:
        json.dump(forecast_output, f, indent=2, ensure_ascii=False)

    print(f"✅ Mentve: {forecast_path}")
    print(f"📊 R² score (train): {r2:.4f}")
    print(f"📊 RMSE (train): {rmse:.4f} °C")
    print(f"🔮 Előrejelzés 2050-re: {float(predictor(np.array([2050]))[0]):.2f} °C")
    print(f"🔮 Előrejelzés 2100-ra: {float(predictor(np.array([2100]))[0]):.2f} °C")

    # Ábra
    if plot:
        fig, ax = plt.subplots(figsize=(14, 7))

        ax.plot(df["year"], y, "o-", label="Történelmi adatok", color="#d62728", linewidth=2, markersize=5)
        ax.plot(df["year"], y_pred_train, "--", label=f"Illesztés (R²={r2:.3f})", color="#9467bd", linewidth=2, alpha=0.7)
        ax.plot(future_years, y_future, "--", label=f"Előrejelzés ({model_type})", color="#1f77b4", linewidth=2.5)

        if ci_lo is not None:
            ax.fill_between(future_years, ci_lo, ci_hi, alpha=0.18, label="CI (p05–p95)")

        ax.axhline(y=1.5, color="orange", linestyle=":", linewidth=1.5, label="1.5°C célérték", alpha=0.7)
        ax.axhline(y=2.0, color="red", linestyle=":", linewidth=1.5, label="2.0°C célérték", alpha=0.7)

        ax.set_xlabel("Év", fontsize=12)
        ax.set_ylabel("Hőmérsékleti anomália (°C)", fontsize=12)
        ax.set_title(f"Hőmérsékleti előrejelzés 2100-ig ({model_type.upper()} modell)", fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10, loc="upper left")
        ax.set_xlim(int(df["year"].min()), 2100)

        plot_path = OUT_DIR / f"forecast_{model_type}_plot.png"
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"✅ Előrejelzés ábra mentve: {plot_path}")


def compare_models(plot=False):
    if not SKLEARN_AVAILABLE:
        print("\n❌ sklearn nincs telepítve")
        return

    print("\n=== Modellek összehasonlítása ===")

    hist_path = OUT_DIR / "historical.json"
    with open(hist_path, "r", encoding="utf-8") as f:
        hist_data = json.load(f)

    df = pd.DataFrame(hist_data["data"])
    df = df[df["temp_anom_pi"].notna()].copy()

    years_1d = df["year"].values.astype(int)
    y = df["temp_anom_pi"].values.astype(float)

    last_year = int(np.max(years_1d))
    future_years = np.arange(last_year + 1, 2101, dtype=int)

    models = ["linear", "poly", "recent", "spline", "lowess"]
    results = {}

    # egyszerű: mindegyiket run_forecast logikával értékeljük, de CI nélkül
    for mname in models:
        # minimal wrapper: ugyanazt a fit/predict map-et használjuk
        def _predictor_for(name):
            # röviden: csak a run_forecast belső map-jét használjuk
            # (duplikáció minimalizálása érdekében itt a legegyszerűbb: meghívjuk run_forecast mintáját)
            # -> helyette egy mini fit/predict konstrukció
            # linear/poly/recent: sklearn; spline/lowess: scipy/statsmodels

            # ---- ugyanazok a helper-ek mint run_forecast-ban ----
            tau_years = 30.0
            poly_degree = 3
            ridge_alpha = 1.0
            cutoff_recent = 1980

            def fit_predict_linear(years_train, y_train):
                ref_year = float(np.max(years_train))
                Xt = _time_feature(years_train, ref_year=ref_year, scale=100.0)
                w = _recency_weights(years_train, tau_years=tau_years)
                mdl = _fit_linear(Xt, y_train, w=w)
                return lambda ya: mdl.predict(_time_feature(ya, ref_year=ref_year, scale=100.0))

            def fit_predict_poly(years_train, y_train):
                ref_year = float(np.max(years_train))
                Xt = _time_feature(years_train, ref_year=ref_year, scale=100.0)
                w = _recency_weights(years_train, tau_years=tau_years)
                mdl = _fit_poly_ridge(Xt, y_train, degree=poly_degree, alpha=ridge_alpha, w=w)
                return lambda ya: mdl.predict(_time_feature(ya, ref_year=ref_year, scale=100.0))

            def fit_predict_recent(years_train, y_train):
                years_train = np.asarray(years_train).astype(int)
                msk = years_train >= int(cutoff_recent)
                yt = y_train[msk]
                xt_years = years_train[msk]
                if len(xt_years) < 8:
                    xt_years = years_train
                    yt = y_train

                ref_year = float(np.max(xt_years))
                Xt = _time_feature(xt_years, ref_year=ref_year, scale=50.0)
                w = _recency_weights(xt_years, tau_years=max(10.0, tau_years * 0.66))
                mdl = _fit_linear(Xt, yt, w=w)

                y_end = float(y_train[-1])
                y_end_pred = float(mdl.predict(_time_feature(np.array([years_train[-1]]), ref_year, 50.0))[0])
                offset = y_end - y_end_pred
                return lambda ya: mdl.predict(_time_feature(ya, ref_year=ref_year, scale=50.0)) + offset

            def fit_predict_spline(years_train, y_train):
                w = _recency_weights(years_train, tau_years=tau_years)
                pred = _fit_spline_with_drift(years_train, y_train, w=w, s_factor=1.0, drift_years=40)
                return pred

            def fit_predict_lowess(years_train, y_train):
                if not STATSMODELS_AVAILABLE:
                    return fit_predict_spline(years_train, y_train)
                pred = _fit_lowess_with_drift(years_train, y_train, frac=0.18, drift_years=40)
                return pred

            fit_map = {
                "linear": fit_predict_linear,
                "poly": fit_predict_poly,
                "recent": fit_predict_recent,
                "spline": fit_predict_spline,
                "lowess": fit_predict_lowess,
            }
            pred = fit_map[name](years_1d, y)
            return pred

        pred = _predictor_for(mname)
        yhat = pred(years_1d)
        r2 = float(r2_score(y, yhat))
        rmse = float(np.sqrt(mean_squared_error(y, yhat)))
        pred_2100 = float(pred(np.array([2100]))[0])
        results[mname] = {"r2": r2, "rmse": rmse, "pred_2100": pred_2100}
        print(f"{mname.upper():>7}: R²={r2:.4f}, RMSE={rmse:.4f}°C, 2100={pred_2100:.2f}°C")

    best = max(results.keys(), key=lambda k: results[k]["r2"])
    print(f"\n🏆 Legjobb modell (R² alapján): {best.upper()}")

    # Mentés
    compare_json_path = OUT_DIR / "models_comparison.json"
    with open(compare_json_path, "w", encoding="utf-8") as f:
        json.dump({"description": "Modellek összehasonlítása", "models": results, "best_model": best}, f, indent=2, ensure_ascii=False)
    print(f"✅ Mentve: {compare_json_path}")

    if plot:
        # egyszerű ábra: történelmi + 2100-ig előrejelzés a legjobb modellel
        # (nem mind az 5 görbét rajzoljuk rá, mert zsúfolt és sok a "simító" modell)
        pred_best = None
        # újra képezzük a best modellt
        if best == "linear":
            ref = float(np.max(years_1d))
            Xt = _time_feature(years_1d, ref, 100.0)
            w = _recency_weights(years_1d, 30.0)
            mdl = _fit_linear(Xt, y, w=w)
            pred_best = lambda ya: mdl.predict(_time_feature(ya, ref, 100.0))
        elif best == "poly":
            ref = float(np.max(years_1d))
            Xt = _time_feature(years_1d, ref, 100.0)
            w = _recency_weights(years_1d, 30.0)
            mdl = _fit_poly_ridge(Xt, y, degree=3, alpha=1.0, w=w)
            pred_best = lambda ya: mdl.predict(_time_feature(ya, ref, 100.0))
        elif best == "recent":
            # gyorsan: hívd run_forecast-ot, de itt csak pred kell
            # (rövidség kedvéért: spline-re esünk vissza, ha túl bonyolult)
            pred_best = _fit_spline_with_drift(years_1d, y, w=_recency_weights(years_1d, 30.0), s_factor=1.0, drift_years=40)
        elif best == "spline":
            pred_best = _fit_spline_with_drift(years_1d, y, w=_recency_weights(years_1d, 30.0), s_factor=1.0, drift_years=40)
        else:  # lowess
            if STATSMODELS_AVAILABLE:
                pred_best = _fit_lowess_with_drift(years_1d, y, frac=0.18, drift_years=40)
            else:
                pred_best = _fit_spline_with_drift(years_1d, y, w=_recency_weights(years_1d, 30.0), s_factor=1.0, drift_years=40)

        future_years = np.arange(last_year + 1, 2101, dtype=int)
        y_future = pred_best(future_years)

        fig, ax = plt.subplots(figsize=(14, 7))
        ax.plot(df["year"], y, "o-", label="Történelmi adatok", color="#d62728", linewidth=2, markersize=5)
        ax.plot(future_years, y_future, "--", label=f"Előrejelzés ({best})", color="#1f77b4", linewidth=2.5)
        ax.axhline(y=1.5, color="orange", linestyle=":", linewidth=1.5, label="1.5°C célérték", alpha=0.7)
        ax.axhline(y=2.0, color="red", linestyle=":", linewidth=1.5, label="2.0°C célérték", alpha=0.7)
        ax.set_xlabel("Év", fontsize=12)
        ax.set_ylabel("Hőmérsékleti anomália (°C)", fontsize=12)
        ax.set_title("Legjobb modell előrejelzése 2100-ig", fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10, loc="upper left")
        ax.set_xlim(int(df["year"].min()), 2100)

        outp = OUT_DIR / "best_model_forecast.png"
        fig.savefig(outp, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"✅ Ábra mentve: {outp}")


# ============================================================================
# MAIN
# ============================================================================

def main(args):
    print("=" * 70)
    print("🌍 GLOBÁLIS MELEGEDÉS MODELL - Adatelemzés és Vizualizáció")
    print("=" * 70)

    df, source = load_temperature_data()
    df = df.sort_values("year").reset_index(drop=True)
    print(f"📊 Adatforrás: {source}")
    print(f"📅 Időszak: {int(df['year'].min())}-{int(df['year'].max())} ({len(df)} év)")

    baseline = calculate_baseline(df)
    df["temp_anom_pi"] = df["temp_anom"] - baseline

    years = df["year"].values
    temps = df["temp_anom_pi"].values

    print("\n=== Számítások ===")
    rates, rates_ci = calculate_rolling_rate(years, temps)
    accel, accel_ci = calculate_acceleration(years, rates, rates_ci)

    print("\n=== Adatmentés ===")
    save_historical_data(years, temps, rates, rates_ci, accel, accel_ci)
    save_regional_consequences()
    save_projections(int(years[-1]), float(temps[-1]))

    print("\n=== Vizualizáció ===")
    create_static_plot(years, temps, rates, rates_ci, accel, accel_ci)
    create_interactive_plot(years, temps, rates)

    print("\n" + "=" * 70)
    print("📋 ÖSSZEGZÉS")
    print("=" * 70)
    print(f"🌡️  Utolsó év: {int(years[-1])}")
    print(f"🔥 Anomália (préindusztriális): {temps[-1]:.3f} °C")

    if not math.isnan(rates[-1]):
        print(f"⚡ Jelenlegi melegedési sebesség: {rates[-1]:.3f} °C/évtized")
    if not math.isnan(accel[-1]):
        print(f"🚀 Jelenlegi gyorsulás: {accel[-1]:.4f} °C/évtized²")

    print(f"\n📁 Kimeneti mappa: {OUT_DIR.resolve()}")
    print("📄 Fájlok: historical.json, projections.json, consequences_regional.json")
    print("🖼️  Ábrák: gwm_static.png, gwm_interactive.html")

    if args.forecast:
        if args.compare:
            compare_models(plot=args.plot_forecast)
        else:
            run_forecast(
                model_type=args.model,
                plot=args.plot_forecast,
                poly_degree=args.poly_degree,
                ridge_alpha=args.ridge_alpha,
                tau_years=args.tau_years,
                cutoff_recent=args.cutoff_recent,
                n_boot=args.bootstrap,
                seed=args.seed
            )

    print("\n✅ Kész!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Globális melegedés adatelemzés és modellezés (javított forecast)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Példák:
  python3 gwm.py
  python3 gwm.py --forecast
  python3 gwm.py --forecast --model poly --plot-forecast
  python3 gwm.py --forecast --model lowess --plot-forecast
  python3 gwm.py --forecast --model spline --plot-forecast
  python3 gwm.py --forecast --model poly --poly-degree 3 --ridge-alpha 1.0
  python3 gwm.py --forecast --compare --plot-forecast
        """
    )

    parser.add_argument("--forecast", action="store_true", help="Előrejelzés készítése")
    parser.add_argument("--compare", action="store_true", help="Modellek összehasonlítása")
    parser.add_argument("--plot-forecast", action="store_true", help="Előrejelzés ábrázolása")

    parser.add_argument(
        "--model",
        type=str,
        default="poly",
        choices=["linear", "poly", "recent", "lowess", "spline"],
        help="Forecast modell (default: poly)",
    )

    parser.add_argument("--poly-degree", type=int, default=3, help="Polinom fokszám (poly modellhez, default: 3)")
    parser.add_argument("--ridge-alpha", type=float, default=1.0, help="Ridge alpha (poly modellhez, default: 1.0)")
    parser.add_argument("--tau-years", type=float, default=30.0, help="Recency tau években (default: 30)")
    parser.add_argument("--cutoff-recent", type=int, default=1980, help="Recent modell cutoff éve (default: 1980)")
    parser.add_argument("--bootstrap", type=int, default=400, help="Bootstrap minták száma CI-hez (default: 400)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed bootstraphoz (default: 42)")

    args = parser.parse_args()

    try:
        main(args)
    except KeyboardInterrupt:
        print("\n\n⚠️  Megszakítva")
    except Exception as e:
        print(f"\n❌ Hiba: {e}")
        raise
