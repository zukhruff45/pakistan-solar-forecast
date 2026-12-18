"""Day-ahead solar energy forecasting for six Pakistani cities.

Setup
  * target: tomorrow's global horizontal irradiation (kWh/m^2/day)
  * training data: target dates 2015-2022; test data: 2023-2024 (never
    shuffled, the model always predicts the future from the past)
  * model selection: expanding-window cross-validation on the training years
    (validate on 2020, 2021 and 2022, each time training on all earlier years)
  * baselines: persistence (tomorrow = today) and climatology (the average
    for that date)
  * ML grid: 2 feature sets x 2 targets (direct GHI vs clearness index) x
    2 models (Ridge regression, gradient boosting) = 8 configurations

Usage:  python -m src.experiments      (outputs go to results/)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import CITIES, load_all
from src.features import FEATURE_SETS, add_climatology, build

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEED = 42
TEST_START = pd.Timestamp("2023-01-01")
CV_YEARS = [2020, 2021, 2022]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct",
          "Nov", "Dec"]


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def make_model(name: str):
    if name == "Ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                         max_leaf_nodes=31, min_samples_leaf=40,
                                         l2_regularization=1.0, random_state=SEED)


def fit_predict(cfg: dict, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    cols = FEATURE_SETS[cfg["features"]]
    model = make_model(cfg["model"])
    if cfg["target"] == "clearness index":
        model.fit(train[cols], train["kt_next"])
        return np.clip(model.predict(test[cols]), 0, 1) * test["ra_next"].values
    model.fit(train[cols], train["ghi_next"])
    return np.clip(model.predict(test[cols]), 0, None)


def baseline(name: str, df: pd.DataFrame) -> np.ndarray:
    if name == "Persistence":
        return df["ghi_0"].values
    return (df["clim_kt_next"] * df["ra_next"]).values  # Climatology


CONFIGS = [{"features": f, "target": t, "model": m}
           for f in FEATURE_SETS
           for t in ["direct GHI", "clearness index"]
           for m in ["Ridge", "GradientBoosting"]]


def label(cfg: dict) -> str:
    return f"{cfg['model']} | {cfg['features']} | {cfg['target']}"


def cross_validate(base: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year in CV_YEARS:
        tr_mask = base["target_date"].dt.year < year
        va_mask = base["target_date"].dt.year == year
        df = add_climatology(base, tr_mask)
        tr, va = df[tr_mask], df[va_mask]
        for name in ["Persistence", "Climatology"]:
            rows.append({"config": name, "year": year,
                         "rmse": rmse(va["ghi_next"], baseline(name, va))})
        for cfg in CONFIGS:
            rows.append({"config": label(cfg), "year": year,
                         "rmse": rmse(va["ghi_next"], fit_predict(cfg, tr, va))})
        print(f"CV fold {year} done")
    cv = pd.DataFrame(rows)
    return (cv.groupby("config")["rmse"].agg(["mean", "std"])
              .sort_values("mean").reset_index())


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    base = build(load_all())
    train_mask = base["target_date"] < TEST_START
    print(f"{len(base)} forecast days | train {train_mask.sum()} | "
          f"test {(~train_mask).sum()}")

    cv = cross_validate(base[train_mask].reset_index(drop=True))
    cv.to_csv(RESULTS / "cv_results.csv", index=False)
    print(cv.to_string(index=False))

    # ---- Final evaluation on 2023-2024 ---------------------------------
    df = add_climatology(base, train_mask)
    train, test = df[train_mask], df[~train_mask].copy()
    preds = {n: baseline(n, test) for n in ["Persistence", "Climatology"]}
    for cfg in CONFIGS:
        preds[label(cfg)] = fit_predict(cfg, train, test)

    best_label = cv[~cv["config"].isin(["Persistence", "Climatology"])].iloc[0]["config"]
    best_cfg = next(c for c in CONFIGS if label(c) == best_label)
    y = test["ghi_next"].values
    rmse_pers = rmse(y, preds["Persistence"])
    rmse_clim = rmse(y, preds["Climatology"])

    overall = pd.DataFrame([{
        "config": k, "rmse": rmse(y, p), "mae": mae(y, p),
        "skill_vs_persistence": 1 - rmse(y, p) / rmse_pers,
        "skill_vs_climatology": 1 - rmse(y, p) / rmse_clim,
    } for k, p in preds.items()]).sort_values("rmse")
    overall.to_csv(RESULTS / "test_overall.csv", index=False)

    # Per city
    test["pred_best"] = preds[best_label]
    test["pred_pers"] = preds["Persistence"]
    test["pred_clim"] = preds["Climatology"]
    city_rows = []
    for city, g in test.groupby("city"):
        r_b, r_p, r_c = (rmse(g["ghi_next"], g[c])
                         for c in ["pred_best", "pred_pers", "pred_clim"])
        city_rows.append({"city": city, "mean_ghi": g["ghi_next"].mean(),
                          "rmse_persistence": r_p, "rmse_climatology": r_c,
                          "rmse_best": r_b, "mae_best": mae(g["ghi_next"], g["pred_best"]),
                          "relative_rmse_best": r_b / g["ghi_next"].mean(),
                          "skill_vs_persistence": 1 - r_b / r_p,
                          "skill_vs_climatology": 1 - r_b / r_c})
    by_city = pd.DataFrame(city_rows).set_index("city").loc[list(CITIES)]
    by_city.to_csv(RESULTS / "test_by_city.csv")

    # Per city and month (error map)
    test["month"] = test["target_date"].dt.month
    monthly = test.groupby(["city", "month"]).apply(
        lambda g: rmse(g["ghi_next"], g["pred_best"]), include_groups=False
    ).unstack().loc[list(CITIES)]
    monthly.to_csv(RESULTS / "test_rmse_city_month.csv")

    # Permutation importance of the best model on the test set
    cols = FEATURE_SETS[best_cfg["features"]]
    model = make_model(best_cfg["model"])
    target_col = "kt_next" if best_cfg["target"] == "clearness index" else "ghi_next"
    model.fit(train[cols], train[target_col])
    imp = permutation_importance(model, test[cols], test[target_col], n_repeats=10,
                                 random_state=SEED, scoring="neg_root_mean_squared_error")
    importance = (pd.Series(imp.importances_mean, index=cols)
                  .drop([c for c in cols if c.startswith("city_")])
                  .sort_values(ascending=False))
    importance.to_csv(RESULTS / "feature_importance.csv", header=["rmse_increase"])

    # Worst days for error analysis
    test["abs_error"] = (test["ghi_next"] - test["pred_best"]).abs()
    worst = test.nlargest(30, "abs_error")[[
        "city", "target_date", "ghi_next", "pred_best", "pred_pers", "kt_0",
        "cloud", "rh", "precip", "dpressure"]]
    worst.round(3).to_csv(RESULTS / "worst_days.csv", index=False)

    summary = {
        "best_config": best_cfg, "n_train_rows": int(train_mask.sum()),
        "n_test_rows": int(len(test)), "test_rmse_best": rmse(y, preds[best_label]),
        "test_mae_best": mae(y, preds[best_label]), "test_rmse_persistence": rmse_pers,
        "test_rmse_climatology": rmse_clim, "mean_test_ghi": float(y.mean()),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))

    make_plots(df, test, by_city, monthly, importance, best_label)
    write_markdown(cv, overall, by_city, monthly, importance, summary, best_label)
    print("\nBest:", best_label)
    print(overall.round(4).to_string(index=False))
    print(by_city.round(3).to_string())


def make_plots(df, test, by_city, monthly, importance, best_label) -> None:
    # 1. Seasonal cycle of the clearness index per city (training years)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    tr = df[df["target_date"] < TEST_START]
    for city in CITIES:
        s = tr[tr["city"] == city].groupby(tr["target_date"].dt.month)["kt_next"].mean()
        ax.plot(range(1, 13), s.values, marker="o", label=city)
    ax.set_xticks(range(1, 13), MONTHS)
    ax.set_ylabel("Mean clearness index (GHI / top-of-atmosphere)")
    ax.set_title("How clear the sky is, month by month (2015-2022)")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "seasonal_clearness.png", dpi=150)
    plt.close(fig)

    # 2. Skill per city
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(by_city))
    ax.bar(x - 0.2, by_city["skill_vs_persistence"] * 100, 0.4, label="vs persistence")
    ax.bar(x + 0.2, by_city["skill_vs_climatology"] * 100, 0.4, label="vs climatology")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, by_city.index)
    ax.set_ylabel("RMSE reduction (%)")
    ax.set_title("Skill of the best model by city (test 2023-2024)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "skill_by_city.png", dpi=150)
    plt.close(fig)

    # 3. Error map city x month
    fig, ax = plt.subplots(figsize=(8, 3.8))
    im = ax.imshow(monthly.values, cmap="Reds", aspect="auto")
    ax.set_xticks(range(12), MONTHS)
    ax.set_yticks(range(len(monthly)), monthly.index)
    for i in range(monthly.shape[0]):
        for j in range(monthly.shape[1]):
            ax.text(j, i, f"{monthly.values[i, j]:.2f}", ha="center", va="center",
                    fontsize=7)
    fig.colorbar(im, ax=ax, label="RMSE (kWh/m²/day)")
    ax.set_title("Where and when the best model fails (test 2023-2024)")
    fig.tight_layout()
    fig.savefig(RESULTS / "error_by_city_month.png", dpi=150)
    plt.close(fig)

    # 4. Feature importance
    fig, ax = plt.subplots(figsize=(6, 4.5))
    top = importance.head(12)[::-1]
    ax.barh(top.index, top.values)
    ax.set_xlabel("Increase in RMSE when the feature is shuffled")
    ax.set_title("Most useful inputs (permutation importance)")
    fig.tight_layout()
    fig.savefig(RESULTS / "feature_importance.png", dpi=150)
    plt.close(fig)

    # 5. Example period: Lahore, monsoon 2023
    g = test[(test["city"] == "Lahore") &
             (test["target_date"].between("2023-06-15", "2023-09-15"))]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(g["target_date"], g["ghi_next"], color="black", lw=1.6, label="Actual")
    ax.plot(g["target_date"], g["pred_best"], lw=1.2, label="Best model")
    ax.plot(g["target_date"], g["pred_pers"], lw=1, ls="--", alpha=0.7,
            label="Persistence")
    ax.set_ylabel("Solar energy (kWh/m²/day)")
    ax.set_title("Lahore, monsoon 2023: day-ahead forecasts")
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(RESULTS / "lahore_monsoon_2023.png", dpi=150)
    plt.close(fig)


def write_markdown(cv, overall, by_city, monthly, importance, s, best_label) -> None:
    L = ["# Results", "", "Generated by `python -m src.experiments`.", "",
         "## Expanding-window cross-validation (RMSE, kWh/m²/day; folds 2020, 2021, 2022)",
         "", "| Configuration | RMSE mean | RMSE std |", "|---|---|---|"]
    L += [f"| {r.config} | {r['mean']:.3f} | {r['std']:.3f} |" for _, r in cv.iterrows()]
    L += ["", "## Test 2023-2024, all cities", "",
          "| Configuration | RMSE | MAE | Skill vs persistence | Skill vs climatology |",
          "|---|---|---|---|---|"]
    L += [f"| {r.config} | {r.rmse:.3f} | {r.mae:.3f} | {r.skill_vs_persistence:+.1%} | "
          f"{r.skill_vs_climatology:+.1%} |" for _, r in overall.iterrows()]
    L += ["", f"Best configuration (chosen by CV): **{best_label}**", "",
          "## Test 2023-2024 by city (best configuration)", "",
          "| City | Mean GHI | RMSE persistence | RMSE climatology | RMSE best | "
          "Relative RMSE | Skill vs persistence | Skill vs climatology |",
          "|---|---|---|---|---|---|---|---|"]
    L += [f"| {c} | {r.mean_ghi:.2f} | {r.rmse_persistence:.3f} | {r.rmse_climatology:.3f} "
          f"| {r.rmse_best:.3f} | {r.relative_rmse_best:.1%} | {r.skill_vs_persistence:+.1%} "
          f"| {r.skill_vs_climatology:+.1%} |" for c, r in by_city.iterrows()]
    L += ["", "## Permutation importance (best model, test set)", "",
          "| Feature | RMSE increase |", "|---|---|"]
    L += [f"| {k} | {v:.4f} |" for k, v in importance.items()]
    L += ["", "![Seasonal clearness](seasonal_clearness.png)", "",
          "![Skill by city](skill_by_city.png)", "",
          "![Error by city and month](error_by_city_month.png)", "",
          "![Feature importance](feature_importance.png)", "",
          "![Lahore monsoon](lahore_monsoon_2023.png)", ""]
    (RESULTS / "RESULTS.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
