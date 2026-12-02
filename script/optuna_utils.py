"""Shared walk-forward CV and Optuna helpers for the PM2.5 experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

FitModel = Callable[[object, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series], None]


@dataclass(frozen=True)
class WalkForwardFold:
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp


def make_walk_forward_folds(
    frame: pd.DataFrame,
    *,
    date_col: str = "target_date",
    n_splits: int = 4,
    val_days: int = 120,
    gap_days: int = 14,
) -> list[WalkForwardFold]:
    """Build expanding-window folds over unique target dates."""
    dates = np.sort(frame[date_col].unique())
    splitter = TimeSeriesSplit(n_splits=n_splits, test_size=val_days, gap=gap_days)
    folds = []
    for fold_id, (train_idx, val_idx) in enumerate(splitter.split(dates), start=1):
        train_dates = dates[train_idx]
        val_dates = dates[val_idx]
        folds.append(
            WalkForwardFold(
                fold=fold_id,
                train_start=pd.Timestamp(train_dates[0]),
                train_end=pd.Timestamp(train_dates[-1]),
                val_start=pd.Timestamp(val_dates[0]),
                val_end=pd.Timestamp(val_dates[-1]),
            )
        )
    return folds


def fit_without_eval(model, X_train, y_train, X_val, y_val) -> None:
    """Default fit for models without an eval set."""
    model.fit(X_train, y_train)


def _fold_masks(dates: pd.Series, fold: WalkForwardFold) -> tuple[pd.Series, pd.Series]:
    return (
        dates.between(fold.train_start, fold.train_end),
        dates.between(fold.val_start, fold.val_end),
    )


def tune_model(
    model_factory: Callable[[optuna.Trial], object],
    frame: pd.DataFrame,
    features: Sequence[str],
    folds: Sequence[WalkForwardFold],
    *,
    target_col: str = "target_pm2_5",
    date_col: str = "target_date",
    n_trials: int = 50,
    timeout: int | None = None,
    metric: Callable[[np.ndarray, np.ndarray], float] = mean_absolute_error,
    direction: str = "minimize",
    fit_model: FitModel = fit_without_eval,
    study_name: str | None = None,
    storage: str | None = None,
    seed: int = 42,
    show_progress_bar: bool = True,
) -> optuna.Study:
    """Tune a model with walk-forward CV; objective is mean metric across folds."""
    if storage is not None and study_name is None:
        raise ValueError("study_name is required when storage is set.")

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    X = frame.loc[:, features]
    y = frame.loc[:, target_col]
    dates = frame.loc[:, date_col]

    valid = X.notna().all(axis=1) & y.notna()
    X, y, dates = X.loc[valid], y.loc[valid], dates.loc[valid]

    def objective(trial: optuna.Trial) -> float:
        scores = []
        for fold in folds:
            train_mask, val_mask = _fold_masks(dates, fold)
            model = model_factory(trial)
            fit_model(
                model,
                X.loc[train_mask],
                y.loc[train_mask],
                X.loc[val_mask],
                y.loc[val_mask],
            )
            predictions = model.predict(X.loc[val_mask])
            scores.append(float(metric(y.loc[val_mask], predictions)))
            trial.report(float(np.mean(scores)), step=fold.fold)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=storage is not None,
        direction=direction,
        sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1),
    )
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        show_progress_bar=show_progress_bar,
    )
    return study
