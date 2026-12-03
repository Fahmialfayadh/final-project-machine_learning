"""Shared evaluation tables and figures for the PM2.5 experiments.

Every experiment evaluates through `make_predictions` + `evaluate` so the tables
and the 2x2 dashboard stay comparable across model and feature sets.
"""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

BUCKET_EDGES = [0, 10, 20, 30, 50, 100, np.inf]
BUCKET_LABELS = ["<10", "10-20", "20-30", "30-50", "50-100", "≥100"]
EXTREME_THRESHOLD = 100
PERSISTENCE_COL = "pm2_5_mean"

MODEL_COLOR = "#2a9d8f"
BASELINE_COLOR = "#264653"
PERMUTATION_SEED = 42


def make_predictions(
    frame: pd.DataFrame,
    y_pred,
    *,
    label: str,
    target_col: str = "target_pm2_5",
    city_col: str = "city",
    date_col: str = "target_date",
    persistence_col: str = PERSISTENCE_COL,
) -> pd.DataFrame:
    """Build the shared prediction frame: city, target_date, y_true, y_pred, persistence."""
    predictions = pd.DataFrame(
        {
            "city": frame[city_col].to_numpy(),
            "target_date": frame[date_col].to_numpy(),
            "y_true": frame[target_col].to_numpy(dtype=float),
            "y_pred": np.asarray(y_pred, dtype=float).ravel(),
            "label": label,
        }
    )
    if persistence_col in frame:
        predictions["persistence"] = frame[persistence_col].to_numpy(dtype=float)
    return predictions


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size < 2:
        return {"MAE": np.nan, "RMSE": np.nan, "R2": np.nan, "n": int(y_true.size)}
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "R2": float(r2_score(y_true, y_pred)),
        "n": int(y_true.size),
    }


def summary_table(pred: pd.DataFrame, *, threshold: int = EXTREME_THRESHOLD) -> pd.DataFrame:
    """MAE/RMSE/R2 overall and MAE/RMSE split at `threshold`, for the model and persistence."""
    rows = []
    for column in [name for name in ("y_pred", "persistence") if name in pred]:
        for segment, part in (
            ("all", pred),
            (f"<{threshold}", pred[pred["y_true"] < threshold]),
            (f"≥{threshold}", pred[pred["y_true"] >= threshold]),
        ):
            metrics = regression_metrics(part["y_true"], part[column])
            if segment != "all":
                metrics.pop("R2")  # R2 on a slice is dominated by the slice's own variance
            rows.append({"segment": f"{column} · {segment}", **metrics})
    table = pd.DataFrame(rows).set_index("segment")
    table["n"] = table["n"].astype(int)
    return table.round({"MAE": 2, "RMSE": 2, "R2": 3})


def bucket_table(pred: pd.DataFrame) -> pd.DataFrame:
    """Error per actual-target bucket (same buckets as the EDA)."""
    frame = pred.assign(
        bucket=pd.cut(pred["y_true"], BUCKET_EDGES, labels=BUCKET_LABELS, right=False),
        abs_err=(pred["y_true"] - pred["y_pred"]).abs(),
        sq_err=(pred["y_true"] - pred["y_pred"]) ** 2,
    )
    aggs = {
        "n": ("y_true", "size"),
        "MAE": ("abs_err", "mean"),
        "RMSE": ("sq_err", lambda values: np.sqrt(values.mean())),
        "mean_actual": ("y_true", "mean"),
        "mean_pred": ("y_pred", "mean"),
    }
    if "persistence" in frame:
        frame["persistence_abs_err"] = (frame["y_true"] - frame["persistence"]).abs()
        aggs["MAE_persistence"] = ("persistence_abs_err", "mean")
    return frame.groupby("bucket", observed=True).agg(**aggs).round(2).reset_index()


def evaluate(
    pred: pd.DataFrame,
    *,
    label: str | None = None,
    show: bool = True,
    model=None,
    X: pd.DataFrame | None = None,
    features: list[str] | None = None,
    importance_repeats: int = 5,
) -> pd.DataFrame:
    """Draw the shared 2x2 dashboard and return the summary table.

    Pass `model` and its feature frame `X` (same rows as `pred`) to also draw
    permutation importance: the MAE increase when one feature is shuffled.
    """
    label = label or str(pred["label"].iloc[0])
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    _plot_parity(pred, axes[0, 0])
    _plot_bucket_mae(pred, axes[0, 1])
    _plot_timeline(pred, axes[1, 0])
    _plot_city_mae(pred, axes[1, 1])
    fig.suptitle(f"Evaluation · {label}", fontsize=13)
    fig.tight_layout()
    if show:
        plt.show()

    if model is not None:
        if X is None:
            raise ValueError("X is required when model is given")
        if len(X) != len(pred):
            raise ValueError(f"X has {len(X)} rows but pred has {len(pred)}")
        _plot_importance(model, X, features, importance_repeats, pred["y_true"].to_numpy(), show=show)

    return summary_table(pred)


def _plot_importance(model, X, features, repeats: int, y_true, *, show: bool = True) -> None:
    """Permutation importance (ΔMAE) so Ridge, RF, XGBoost, and xRFM share one view."""
    features = list(features or getattr(X, "columns", range(np.asarray(X).shape[1])))
    if len(features) != np.asarray(X).shape[1]:
        raise ValueError(f"{len(features)} feature names for {np.asarray(X).shape[1]} columns")

    result = permutation_importance(
        model,
        X,
        y_true,
        scoring="neg_mean_absolute_error",
        n_repeats=repeats,
        random_state=PERMUTATION_SEED,
        n_jobs=1,  # GPU models cannot be pickled into joblib workers
    )
    table = (
        pd.DataFrame(
            {
                "feature": features,
                "importance": result.importances_mean,
                "std": result.importances_std,
            }
        )
        .sort_values("importance")
        .reset_index(drop=True)
    )

    fig, ax = plt.subplots(figsize=(8, 0.42 * len(table) + 1.4))
    ax.barh(table["feature"], table["importance"], xerr=table["std"], color=MODEL_COLOR, ecolor=BASELINE_COLOR)
    ax.axvline(0, lw=1, color="black")
    for row, value in enumerate(table["importance"]):
        ax.text(value, row, f" {value:.2f} ", va="center", ha="left" if value >= 0 else "right", fontsize=8)
    ax.set(
        xlabel="ΔMAE when shuffled (µg/m³)",
        ylabel="",
        title="Feature importance · permutation on validation",
    )
    fig.tight_layout()
    if show:
        plt.show()


def compare_models(*predictions: pd.DataFrame, show: bool = True) -> pd.DataFrame:
    """Rank models on the same rows; the dashed line marks persistence MAE.

    `evaluate` stays per model so every dashboard keeps the model-vs-persistence
    layout. Pass one frame per model here for the cross-model view.
    """
    if not predictions:
        raise ValueError("pass at least one prediction frame")

    rows = [
        {"model": str(pred["label"].iloc[0]), **regression_metrics(pred["y_true"], pred["y_pred"])}
        for pred in predictions
    ]
    table = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    table["n"] = table["n"].astype(int)

    if show:
        fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(table) + 1.2))
        sns.barplot(data=table, x="MAE", y="model", color=MODEL_COLOR, ax=ax)
        title = "Model comparison · validation"
        if "persistence" in predictions[0]:
            baseline = predictions[0]
            persistence_mae = float((baseline["y_true"] - baseline["persistence"]).abs().mean())
            ax.axvline(persistence_mae, ls="--", lw=1, color=BASELINE_COLOR)
            title += f" (dashed = persistence {persistence_mae:.2f})"
        ax.set(xlabel="MAE (µg/m³)", ylabel="", title=title)
        fig.tight_layout()
        plt.show()

    return table.round({"MAE": 2, "RMSE": 2, "R2": 3})


def _plot_parity(pred: pd.DataFrame, ax) -> None:
    ax.scatter(pred["y_true"], pred["y_pred"], s=12, alpha=0.35, color=MODEL_COLOR, edgecolors="none", label="model")
    if "persistence" in pred:
        ax.scatter(pred["y_true"], pred["persistence"], s=8, alpha=0.15, color=BASELINE_COLOR, edgecolors="none", label="persistence")
    limit = float(np.nanmax([pred["y_true"].max(), pred["y_pred"].max()])) * 1.05
    ax.plot([0, limit], [0, limit], ls="--", lw=1, color="black")
    ax.set(xlim=(0, limit), ylim=(0, limit), xlabel="Actual PM2.5 (µg/m³)", ylabel="Predicted PM2.5 (µg/m³)", title="Parity")
    ax.legend(frameon=False, fontsize=8, loc="upper left")


def _plot_bucket_mae(pred: pd.DataFrame, ax) -> None:
    table = bucket_table(pred)
    columns = [name for name in ("MAE", "MAE_persistence") if name in table]
    plot = table.melt(id_vars=["bucket", "n"], value_vars=columns, var_name="series", value_name="value")
    plot["series"] = plot["series"].map({"MAE": "model", "MAE_persistence": "persistence"})
    sns.barplot(
        data=plot, x="bucket", y="value", hue="series", ax=ax,
        palette={"model": MODEL_COLOR, "persistence": BASELINE_COLOR},
    )
    ax.set_xticks(
        range(len(table)),
        [f"{bucket}\nn={count:,}" for bucket, count in zip(table["bucket"], table["n"])],
        fontsize=8,
    )
    ax.set(xlabel="Actual PM2.5 bucket (µg/m³)", ylabel="MAE (µg/m³)", title="MAE by target bucket")
    ax.legend(title="", frameon=False, fontsize=8)


def _plot_timeline(pred: pd.DataFrame, ax) -> None:
    daily = pred.groupby("target_date")[["y_true", "y_pred"]].mean()
    ax.plot(daily.index, daily["y_true"], color=BASELINE_COLOR, lw=1.4, label="actual")
    ax.plot(daily.index, daily["y_pred"], color=MODEL_COLOR, lw=1.4, label="model")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.tick_params(axis="x", labelsize=8)
    ax.set(xlabel="", ylabel="PM2.5 (µg/m³)", title=f"Daily mean across {pred['city'].nunique()} cities")
    ax.legend(frameon=False, fontsize=8)


def _plot_city_mae(pred: pd.DataFrame, ax) -> None:
    city = (
        pred.assign(abs_err=(pred["y_true"] - pred["y_pred"]).abs())
        .groupby("city", as_index=False)["abs_err"].mean()
        .sort_values("abs_err")
    )
    sns.barplot(data=city, x="abs_err", y="city", color=MODEL_COLOR, ax=ax)
    ax.axvline(city["abs_err"].mean(), ls="--", lw=1, color=BASELINE_COLOR)
    ax.set(xlabel="MAE (µg/m³)", ylabel="", title="MAE by city (dashed = overall)")
    ax.tick_params(axis="y", labelsize=6.5)
