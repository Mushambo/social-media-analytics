"""Shared feature engineering and model code for the notebook and the Streamlit app."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATS = ["Platform", "Content_Type", "Campaign"]
PLAN_NUM = ["log_spend", "month_sin", "month_cos", "dow_sin", "dow_cos", "is_weekend", "trend"]
LIVE_NUM = PLAN_NUM + ["log_reach", "frequency", "view_rate"]
CUTOFF = pd.Timestamp("2025-09-01")      # train before, test from this date
START = pd.Timestamp("2024-01-01")


def load(path):
    """Read the CSV, parse dates and derive engagement and marketing metrics."""
    d = pd.read_csv(path, parse_dates=["Post_Date"])
    d["Engagements"] = d["Likes"] + d["Comments"] + d["Shares"]
    d["CPE"] = d["Ad_Spend_KES"] / d["Engagements"]                 # cost per engagement
    d["CPM_Reach"] = d["Ad_Spend_KES"] / d["Reach"] * 1000          # cost per 1,000 people reached
    d["Reach_per_KES"] = d["Reach"] / d["Ad_Spend_KES"]
    return add_features(d).sort_values(["Post_Date", "Post_ID"]).reset_index(drop=True)


def add_features(d):
    """Model features. Likes, Comments, Shares and Engagement Rate are never used: they ARE the target."""
    d = d.copy()
    dt = pd.to_datetime(d["Post_Date"])
    m, w = dt.dt.month, dt.dt.dayofweek
    d["log_spend"] = np.log1p(d["Ad_Spend_KES"])
    d["month_sin"], d["month_cos"] = np.sin(2*np.pi*m/12), np.cos(2*np.pi*m/12)
    d["dow_sin"], d["dow_cos"] = np.sin(2*np.pi*w/7), np.cos(2*np.pi*w/7)
    d["is_weekend"] = (w >= 5).astype(int)
    d["trend"] = (dt - START).dt.days / 365.25
    if "Reach" in d:
        d["log_reach"] = np.log(d["Reach"])
        d["frequency"] = d["Impressions"] / d["Reach"]
        d["view_rate"] = d["Video_Views"] / d["Reach"]
    return d


def make_pipe(model, num):
    prep = ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CATS)])
    return Pipeline([("prep", prep), ("model", model)])


def fit_reach_model(d, level=0.80):
    """Final model: log(engagements) = a + b * log(reach). Interval from out-of-fold time-series residuals."""
    d = d.sort_values("Post_Date")
    x, y = np.log(d[["Reach"]].to_numpy(float)), np.log(d["Engagements"].to_numpy(float))
    res = np.concatenate([y[va] - LinearRegression().fit(x[tr], y[tr]).predict(x[va])
                          for tr, va in TimeSeriesSplit(5).split(x)])
    f, a = LinearRegression().fit(x, y), (1 - level) / 2
    return {"intercept": float(f.intercept_), "slope": float(f.coef_[0]), "level": level,
            "lo": float(np.quantile(res, a)), "hi": float(np.quantile(res, 1 - a)),
            "reach_min": int(d["Reach"].min()), "reach_max": int(d["Reach"].max()), "n": int(len(d))}


def predict_from_reach(m, reach):
    """Typical engagements for a post with this reach, with its interval."""
    z = m["intercept"] + m["slope"] * np.log(np.asarray(reach, dtype=float))
    return pd.DataFrame({"estimate": np.exp(z), "low": np.exp(z + m["lo"]), "high": np.exp(z + m["hi"])})


def plan_campaign(history, n_posts, sims=4000, level=0.80, seed=42):
    """Forecast campaign totals by resampling n_posts past posts many times."""
    rng = np.random.default_rng(seed)
    a = (1 - level) / 2
    idx = rng.integers(0, len(history), (sims, int(n_posts)))
    out = {}
    for c in ["Reach", "Engagements"]:
        t = history[c].to_numpy(float)[idx].sum(axis=1)
        out[c] = {"mean": float(history[c].mean() * n_posts), "low": float(np.quantile(t, a)), "high": float(np.quantile(t, 1 - a))}
    return out
