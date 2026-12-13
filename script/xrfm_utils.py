"""sklearn-compatible xRFM wrapper shared by experiments e5, e7, and e8.

The implementation is a verbatim extraction of the wrapper that used to be
copied into each notebook. Keeping it in one module avoids three divergent
copies while preserving the exact fit/predict behaviour.
"""

import copy

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler
from xrfm import xRFM

# xRFM fits its internal AGOP/split models with these params. That fit is the one
# that usually goes singular, so its ridge term must stay large enough on its own,
# independent of the (possibly tiny) `reg` picked during tuning.
STABLE_RFM_PARAMS = {
    "model": {
        "kernel": "l2_high_dim",
        "exponent": 1.0,
        "bandwidth": 10.0,
        "diag": False,
        "bandwidth_mode": "constant",
    },
    "fit": {
        "get_agop_best_model": True,
        "return_best_params": False,
        "reg": 1e-2,
        "iters": 0,
        "early_stop_rfm": False,
    },
}


def _move_tensors(obj, device, _seen=None):
    """Recursively move any torch.Tensor / torch.device inside `obj` to `device`."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device)
    if isinstance(obj, torch.device):
        return device
    if isinstance(obj, (int, float, str, bool, bytes, type(None))):
        return obj

    if _seen is None:
        _seen = set()
    obj_id = id(obj)
    if obj_id in _seen:
        return obj
    _seen.add(obj_id)

    if isinstance(obj, dict):
        return {k: _move_tensors(v, device, _seen) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_tensors(v, device, _seen) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_tensors(v, device, _seen) for v in obj)
    if isinstance(obj, set):
        return {_move_tensors(v, device, _seen) for v in obj}
    if hasattr(obj, "__dict__"):
        for k, v in list(obj.__dict__.items()):
            setattr(obj, k, _move_tensors(v, device, _seen))
    return obj


class XRFMWrapperFM(RegressorMixin, BaseEstimator):
    """sklearn-compatible xRFM: scales on inner train and splits a holdout when X_val is None."""

    def __init__(
        self,
        rfm_params=None,
        n_trees=1,
        max_leaf_size=60_000,
        val_fraction=0.1,
        tuning_metric="mae",
        scale=True,
        device=None,
        random_state=None,
        verbose=False,
        reg_retries=3,
    ):
        self.rfm_params = rfm_params
        self.n_trees = n_trees
        self.max_leaf_size = max_leaf_size
        self.val_fraction = val_fraction
        self.tuning_metric = tuning_metric
        self.scale = scale
        self.device = device
        self.random_state = random_state
        self.verbose = verbose
        self.reg_retries = reg_retries

    def _scaled_params(self, reg_scale):
        """Copy params with the ridge term multiplied, so a singular solve can retry."""
        params = copy.deepcopy(
            self.rfm_params if self.rfm_params is not None else STABLE_RFM_PARAMS
        )
        fit_params = params.setdefault("fit", {})
        fit_params["reg"] = fit_params.get("reg", 1e-3) * reg_scale
        return params

    def _scaled_defaults(self, reg_scale):
        params = copy.deepcopy(STABLE_RFM_PARAMS)
        params["fit"]["reg"] *= reg_scale
        return params

    def to(self, device):
        """Move the fitted xRFM model and tensors to `device` (e.g., 'cpu' or 'cuda')."""
        target_device = torch.device(device)
        model = getattr(self, "model_", None)
        if model is not None:
            if hasattr(model, "to"):
                model.to(target_device)
            _move_tensors(model, target_device)
            self.device_ = target_device
        return self

    def __getstate__(self):
        """Always serialize fitted tensors on CPU so artifacts load without CUDA."""
        state = self.__dict__.copy()
        model = state.get("model_")
        if model is not None:
            cpu_device = torch.device("cpu")
            model_copy = copy.deepcopy(model)
            if hasattr(model_copy, "to"):
                model_copy.to(cpu_device)
            _move_tensors(model_copy, cpu_device)
            state["model_"] = model_copy
            state["device_"] = cpu_device
        return state

    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float32)
        self._y_ndim = y.ndim
        self.n_features_in_ = X.shape[1]

        if X_val is None:
            if not 0 < self.val_fraction < 1:
                raise ValueError("val_fraction must be in (0, 1) when X_val is not given")
            split_idx = int(len(X) * (1 - self.val_fraction))
            X, X_val, y, y_val = X[:split_idx], X[split_idx:], y[:split_idx], y[split_idx:]
        else:
            X_val = np.asarray(X_val, dtype=np.float64)
            y_val = np.asarray(y_val, dtype=np.float32)

        for array_name, values in (("X", X), ("y", y), ("X_val", X_val), ("y_val", y_val)):
            if not np.isfinite(values).all():
                raise ValueError(
                    f"{array_name} contains NaN or inf; drop or impute those rows before fitting"
                )

        if self.scale:
            self.scaler_ = StandardScaler()
            X = self.scaler_.fit_transform(X).astype(np.float32, copy=False)
            X_val = self.scaler_.transform(X_val).astype(np.float32, copy=False)
        else:
            self.scaler_ = None
            X = X.astype(np.float32, copy=False)
            X_val = X_val.astype(np.float32, copy=False)

        if y.ndim == 1:
            y = y.reshape(-1, 1)
        if y_val.ndim == 1:
            y_val = y_val.reshape(-1, 1)

        device = torch.device(
            self.device
            if self.device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.device_ = device

        if device.type == "cuda":
            # TF32 matmuls drop ~13 mantissa bits and push the kernel matrix toward
            # numerical singularity on GPU builds that LAPACK still solves on CPU.
            torch.set_float32_matmul_precision("highest")

        last_error = None
        for attempt in range(self.reg_retries + 1):
            reg_scale = 10.0 ** attempt
            model = xRFM(
                rfm_params=self._scaled_params(reg_scale),
                default_rfm_params=self._scaled_defaults(reg_scale),
                n_trees=self.n_trees,
                max_leaf_size=self.max_leaf_size,
                tuning_metric=self.tuning_metric,
                device=device,
                random_state=self.random_state,
                verbose=self.verbose,
            )
            try:
                model.fit(
                    torch.as_tensor(X, dtype=torch.float32, device=device),
                    torch.as_tensor(y, dtype=torch.float32, device=device),
                    torch.as_tensor(X_val, dtype=torch.float32, device=device),
                    torch.as_tensor(y_val, dtype=torch.float32, device=device),
                )
            except torch.linalg.LinAlgError as exc:
                last_error = exc
                if self.verbose:
                    print(f"singular kernel (attempt {attempt + 1}); retrying with 10x reg")
                continue

            self.model_ = model
            return self

        raise last_error

    def predict(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        if self.scaler_ is not None:
            X_arr = self.scaler_.transform(X_arr)

        X_tensor = torch.as_tensor(
            X_arr.astype(np.float32, copy=False),
            dtype=torch.float32,
            device=self.device_,
        )
        preds = self.model_.predict(X_tensor)
        if isinstance(preds, torch.Tensor):
            preds = preds.detach().cpu().numpy()
        return np.ravel(preds) if self._y_ndim == 1 else np.asarray(preds)
