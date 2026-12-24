from __future__ import annotations

from autotab.models.base import BaseModel
from autotab.models.fm import FM_MODELS
from autotab.models.gbdt import CatBoostModel, LightGBMModel, XGBoostModel
from autotab.models.sklearn_models import (
    DummyModel,
    ExtraTreesModel,
    KNNModel,
    LinearModel,
    MLPModel,
    RandomForestModel,
)

_BUILTIN: list[type[BaseModel]] = [
    DummyModel,
    LinearModel,
    LightGBMModel,
    XGBoostModel,
    CatBoostModel,
    RandomForestModel,
    ExtraTreesModel,
    KNNModel,
    MLPModel,
    *FM_MODELS,
]
MODEL_REGISTRY: dict[str, type[BaseModel]] = {cls.family: cls for cls in _BUILTIN}


def register_model(cls: type[BaseModel]) -> type[BaseModel]:
    """Add a custom model family. Usable as a decorator."""
    MODEL_REGISTRY[cls.family] = cls
    return cls


def get_model_class(family: str) -> type[BaseModel]:
    if family not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model family '{family}'. Registered: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[family]
