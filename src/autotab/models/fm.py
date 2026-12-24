"""Optional tabular foundation model plugin.

Registered only when the package is installed and (by default) a CUDA GPU exists.
These wrappers follow the scikit-learn style APIs published by the TabICL and
TabPFN projects; they have not been exercised on real weights in this repo's CI
(the dev machine is CPU-only without torch), only the registration/skip logic is tested.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from typing import Any

from autotab.data import category_codes
from autotab.hardware import cuda_available
from autotab.metrics import BINARY, MULTICLASS, REGRESSION
from autotab.models.base import BaseModel, Capabilities


class _FoundationModel(BaseModel):
    module_name: str = ""
    classifier_name: str = ""
    regressor_name: str | None = None

    def _make(self) -> Any:
        module = importlib.import_module(self.module_name)
        name = self.classifier_name if self.task.is_classification else self.regressor_name
        cls = getattr(module, str(name))
        kw: dict[str, Any] = dict(self.params)
        if "device" in inspect.signature(cls).parameters:
            kw.setdefault("device", "cuda" if cuda_available() else "cpu")
        return cls(**kw)

    def _fit(self, X, y, X_val, y_val, deadline):
        self.model = self._make()
        self.model.fit(category_codes(X).to_numpy(dtype=float), y)

    def _predict(self, X):
        Xn = category_codes(X).to_numpy(dtype=float)
        if self.task.is_classification:
            return self.model.predict_proba(Xn)
        return self.model.predict(Xn)


class TabICLModel(_FoundationModel):
    family = "tabicl"
    module_name = "tabicl"
    classifier_name = "TabICLClassifier"
    capabilities = Capabilities(problem_types=(BINARY, MULTICLASS), max_rows=50_000, max_features=500, license="BSD-3")


class TabPFNModel(_FoundationModel):
    family = "tabpfn"
    module_name = "tabpfn"
    classifier_name = "TabPFNClassifier"
    regressor_name = "TabPFNRegressor"
    capabilities = Capabilities(
        problem_types=(BINARY, MULTICLASS, REGRESSION),
        max_rows=10_000,
        max_features=500,
        max_classes=10,
        license="noncommercial (TabPFN >= 2.5 weights)",
    )


FM_MODELS: list[type[_FoundationModel]] = [TabICLModel, TabPFNModel]


def available_fm_models(use_gpu_models: bool | str, allow_noncommercial: bool) -> list[type[BaseModel]]:
    """FM classes to add to the portfolio. use_gpu_models: True, False or "auto" (only with CUDA)."""
    if use_gpu_models is False or (use_gpu_models == "auto" and not cuda_available()):
        return []
    found: list[type[BaseModel]] = []
    for cls in FM_MODELS:
        if cls.capabilities.license.startswith("noncommercial") and not allow_noncommercial:
            continue
        if importlib.util.find_spec(cls.module_name) is not None:
            found.append(cls)
    return found
