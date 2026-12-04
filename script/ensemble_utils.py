"""Ensemble helpers: OOF blending and stacking for the PM2.5 experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

from eval_utils import make_predictions
from optuna_utils import WalkForwardFold


def build_ensembles(
    models: Mapping[str, BaseEstimator],
    *,
    frame: pd.DataFrame,
    features: Sequence[str],
    folds: Sequence[WalkForwardFold],
    val_df: pd.DataFrame,
    target_name: str,
    date_col: str,
    seed: int = 42,
    n_trials: int = 200,
    dump_path: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Return Avg/Blend/Stack predictions on `val_df`.

    `models` must already be fitted on the full train block. The OOF matrix is
    rebuilt by refitting a clone of each model on every fold's train window, so
    neither `val_df` nor its labels touch the blend weights or the meta-learner.
    """
    names = list(models)

    parts = []
    for fold in folds:
        fold_train = frame[frame[date_col].between(fold.train_start, fold.train_end)]
        fold_val = frame[frame[date_col].between(fold.val_start, fold.val_end)]
        part = fold_val[[date_col, target_name]].copy()
        for name, model in models.items():
            fitted = clone(model).fit(fold_train[features], fold_train[target_name])
            part[name] = fitted.predict(fold_val[features])
        parts.append(part)
    oof = pd.concat(parts, ignore_index=True)

    def blend_objective(trial: optuna.Trial) -> float:
        raw = np.array([trial.suggest_float(name, 0.0, 1.0) for name in names])
        if raw.sum() == 0:
            return 1e9
        weights = raw / raw.sum()
        return mean_absolute_error(oof[target_name], oof[names].to_numpy() @ weights)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(blend_objective, n_trials=n_trials)
    blend_weights = np.array([study.best_params[name] for name in names])
    blend_weights /= blend_weights.sum()

    stack_model = Ridge(alpha=1.0).fit(oof[names].to_numpy(), oof[target_name])

    val_matrix = np.column_stack(
        [np.ravel(model.predict(val_df[features])) for model in models.values()]
    )
    predictions = {
        "ens avg": val_matrix.mean(axis=1),
        "ens blend": val_matrix @ blend_weights,
        "ens stack": stack_model.predict(val_matrix),
    }
    preds = {
        name: make_predictions(val_df, values, label=f"val · {name}")
        for name, values in predictions.items()
    }

    if dump_path is not None:
        dump_path = Path(dump_path)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "base_names": names,
                "features": list(features),
                "blend_weights": blend_weights,
                "stack_model": stack_model,
                "oof_mae": {
                    name: mean_absolute_error(oof[target_name], oof[name])
                    for name in names
                },
            },
            dump_path,
        )

    return preds
