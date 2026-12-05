# final-project-machine_learning
Dataset : https://www.kaggle.com/datasets/danielaijdkx/indonesia-air-quality-hourly-pm25

On progress...
Proposal lihat di `rencana.md`

INSTALL XRFM DI GPU :
pip install -U "xrfm[cu12]"

## Random Forest backend (CPU / GPU)

`script/model_utils.py` selects the Random Forest implementation used by every
experiment notebook:

- `cuml` when RAPIDS cuML and an NVIDIA GPU are available
  (`cuml.ensemble.RandomForestRegressor`, histogram/quantile splits).
- `sklearn` otherwise (`sklearn.ensemble.RandomForestRegressor`).

Install the CPU stack, then the optional GPU backend:

```bash
pip install -r requirements.txt
pip install -r requirements-gpu.txt
python -c "from cuml.ensemble import RandomForestRegressor; print('cuML OK')"
```

Control the backend with `RF_BACKEND`:

```bash
export RF_BACKEND=auto     # default: cuML if usable, else scikit-learn
export RF_BACKEND=cuml     # fail if cuML is unavailable
export RF_BACKEND=sklearn  # force CPU
```

Notes:

- The Optuna search space and parameter names are unchanged, so `study_rf` and
  the OOF ensemble code work with either backend.
- cuML uses quantile binning (`n_bins=128`), so scores may differ slightly from
  scikit-learn's exact splits.
- `save_model()` converts a fitted cuML forest with `as_sklearn()` before
  `joblib.dump`, keeping `best_rf_model_e*.pkl` loadable on CPU-only machines.
- Each `experiments/experiment*/laporan.md` states which backend produced its
  numbers; re-running on the other backend may produce slightly different
  results.

## Ensemble artifacts (e2–e4)

Every modeled experiment (`e2`, `e3`, `e4`) builds the same three variants from
its four base models via `script/ensemble_utils.py::build_ensembles`:

- **Avg** — unweighted mean of the four predictions.
- **Blend** — Optuna-optimized weights fitted on the OOF walk-forward matrix.
- **Stack** — `Ridge(alpha=1.0)` meta-learner fitted on the same OOF matrix.

Each notebook's evaluation cell writes `experiments/experiment<k>/model/ensemble_<k>.pkl`.
That file is **metadata only**, not a standalone estimator:

| Key | Contents |
|---|---|
| `base_names` | `["ridge", "rf", "xgb", "xrfm"]` (prediction column order) |
| `features` | feature list used by the base models |
| `blend_weights` | weights for the OOF-weighted blend |
| `stack_model` | fitted `Ridge(alpha=1.0)` meta-learner |
| `oof_mae` | out-of-fold MAE per base model |

The four fitted base models are saved separately as
`best_<name>_model_<k>.pkl`. The `avg` variant has no learned parameters, so
nothing is stored for it.

Status:

| Experiment | Ensemble code | `ensemble_<k>.pkl` |
|---|---|---|
| e2 | yes | present |
| e3 | yes | regenerate by rerunning the notebook |
| e4 | yes | regenerate by rerunning the notebook |
| e1 | not yet — notebook is still the data→split template | — |

Reconstruct the ensemble predictions (`exp` = `"e2"`, `"e3"`, or `"e4"`):

```python
from pathlib import Path

import joblib
import numpy as np

exp = "e2"
model_dir = Path(f"experiments/experiment{exp[1]}/model")
meta = joblib.load(model_dir / f"ensemble_{exp}.pkl")

base = {
    name: joblib.load(model_dir / f"best_{name}_model_{exp}.pkl")
    for name in meta["base_names"]
}

X = val_df[meta["features"]]
P = np.column_stack([model.predict(X) for model in base.values()])

avg = P.mean(axis=1)
blend = P @ meta["blend_weights"]
stack = meta["stack_model"].predict(P)
```

Notes:

- Column order of `P` must follow `meta["base_names"]`; otherwise the blend
  weights and stack coefficients are applied to the wrong models.
- Large RF artifacts (`best_rf_model_e*.pkl`) are listed in `.gitignore`, so a
  fresh clone must regenerate them before loading an ensemble.
- Artifacts written with a different scikit-learn version may emit
  `InconsistentVersionWarning`; regenerate them in the runtime you deploy with.
