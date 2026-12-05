"""Random Forest factory with an optional RAPIDS cuML (GPU) backend.

The experiments tune one ``make_random_forest`` factory through Optuna. On a
machine with an NVIDIA GPU and ``cuml`` installed, that factory returns a
cuML-backed estimator; otherwise it falls back to scikit-learn so the same
notebook still runs on CPU.

Backend selection is controlled by the ``RF_BACKEND`` environment variable:

``auto`` (default)
    Use cuML when it is importable and a CUDA device is visible, else sklearn.
``cuml``
    Require cuML; raise a clear error when it is unavailable.
``sklearn``
    Always use scikit-learn, even on a GPU machine.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor as SklearnRandomForestRegressor

BACKEND_ENV = "RF_BACKEND"
_VALID_BACKENDS = {"auto", "cuml", "sklearn"}


def _import_cuml_random_forest():
    """Return cuml's RandomForestRegressor class, or None when unavailable."""
    try:
        from cuml.ensemble import RandomForestRegressor
    except Exception:
        return None
    return RandomForestRegressor


def _cuda_device_count() -> int:
    """Return the number of visible CUDA devices, or 0 when CUDA is unavailable."""
    try:
        import cupy

        return int(cupy.cuda.runtime.getDeviceCount())
    except Exception:
        return 0


def cuml_available() -> bool:
    """True when cuML imports and at least one CUDA device is visible."""
    return _import_cuml_random_forest() is not None and _cuda_device_count() > 0


def resolve_backend(backend: str | None = None) -> str:
    """Resolve ``auto``/``cuml``/``sklearn`` to the backend that will be used."""
    selected = (backend or os.environ.get(BACKEND_ENV, "auto")).lower()
    if selected not in _VALID_BACKENDS:
        raise ValueError(
            f"Unknown {BACKEND_ENV}={selected!r}; expected one of {sorted(_VALID_BACKENDS)}"
        )

    if selected == "auto":
        return "cuml" if cuml_available() else "sklearn"

    if selected == "cuml" and not cuml_available():
        raise ImportError(
            "RF_BACKEND=cuml was requested, but cuML is not usable here. "
            "Install it with `pip install -r requirements-gpu.txt` on a Linux "
            "machine with an NVIDIA GPU, or set RF_BACKEND=sklearn."
        )

    return selected


class CumlRandomForestRegressor(RegressorMixin, BaseEstimator):
    """Scikit-learn compatible adapter around ``cuml.ensemble.RandomForestRegressor``.

    The adapter keeps the constructor surface small and explicit so that
    ``sklearn.base.clone`` works inside the OOF ensemble code, and it converts
    pandas/numpy input to dense float32 arrays so permutation importance and
    other sklearn helpers can call it without special-casing the GPU model.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        min_samples_leaf: int = 1,
        max_features: float = 1.0,
        random_state: int | None = None,
        n_bins: int = 128,
        n_streams: int = 4,
    ) -> None:
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.n_bins = n_bins
        self.n_streams = n_streams

    def fit(self, X, y):
        cuml_rf = _import_cuml_random_forest()
        if cuml_rf is None:
            raise ImportError("cuML is not importable; use RF_BACKEND=sklearn instead")

        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        X_array = np.asarray(X, dtype=np.float32)
        y_array = np.asarray(y, dtype=np.float32).ravel()
        if not np.isfinite(X_array).all() or not np.isfinite(y_array).all():
            raise ValueError("X and y must not contain NaN or inf before fitting")

        self.n_features_in_ = X_array.shape[1]
        self.model_ = cuml_rf(
            n_estimators=int(self.n_estimators),
            min_samples_leaf=int(self.min_samples_leaf),
            max_features=float(self.max_features),
            random_state=self.random_state,
            n_bins=int(self.n_bins),
            n_streams=int(self.n_streams),
            bootstrap=True,  # same as scikit-learn's RandomForestRegressor
            output_type="numpy",  # keep downstream code on numpy arrays
        )
        self.model_.fit(X_array, y_array)
        return self

    def predict(self, X):
        if not hasattr(self, "model_"):
            raise RuntimeError("This CumlRandomForestRegressor is not fitted yet")
        X_array = np.asarray(X, dtype=np.float32)
        return np.asarray(self.model_.predict(X_array), dtype=float).ravel()

    @property
    def feature_importances_(self):
        if not hasattr(self, "model_"):
            raise RuntimeError("This CumlRandomForestRegressor is not fitted yet")
        return np.asarray(self.model_.feature_importances_)

    def as_sklearn(self):
        """Convert the fitted forest to an equivalent CPU scikit-learn estimator."""
        if not hasattr(self, "model_"):
            raise RuntimeError("This CumlRandomForestRegressor is not fitted yet")
        if not hasattr(self.model_, "as_sklearn"):
            raise AttributeError("This cuML version does not provide as_sklearn()")
        return self.model_.as_sklearn()


def make_random_forest(trial, *, seed: int = 42, backend: str | None = None):
    """Optuna factory used by every experiment notebook.

    The search space and parameter names are identical for both backends so a
    study produced on CPU can be re-evaluated on GPU without renaming anything.
    """
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 600, step=200),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        "max_features": trial.suggest_float("max_features", 0.3, 1.0),
    }
    selected = resolve_backend(backend)

    if selected == "cuml":
        return CumlRandomForestRegressor(random_state=seed, **params)

    return SklearnRandomForestRegressor(random_state=seed, n_jobs=-1, **params)


def to_cpu_estimator(model):
    """Return a CPU-safe estimator, converting cuML forests when possible.

    Plain scikit-learn and numpy-based estimators (Ridge, XGBoost, the xRFM
    wrapper) are returned unchanged. A cuML forest is converted with
    ``as_sklearn()`` so the saved pickle can be loaded on a machine without a
    GPU. If the installed cuML version lacks that method, the original model is
    returned and still requires GPU + cuML to load.
    """
    is_cuml = isinstance(model, CumlRandomForestRegressor) or type(
        model
    ).__module__.startswith("cuml")
    if is_cuml:
        try:
            return model.as_sklearn()
        except Exception as exc:
            warnings.warn(
                "Could not convert the cuML forest to scikit-learn; the saved "
                f"artifact will require GPU + cuML to load ({exc})",
                RuntimeWarning,
                stacklevel=2,
            )
            return model
    return model


def save_model(model, path) -> object:
    """Joblib-dump ``model`` to ``path``, converting GPU forests to CPU first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = to_cpu_estimator(model)
    joblib.dump(cpu_model, path)
    return cpu_model
