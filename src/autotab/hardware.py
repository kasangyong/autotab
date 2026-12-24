from __future__ import annotations

import importlib.util
import os


def cuda_available() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    return bool(torch.cuda.is_available())


def cpu_count() -> int:
    return os.cpu_count() or 1
