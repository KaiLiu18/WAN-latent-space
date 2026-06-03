# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Wan package entrypoint.

Top-level model classes are loaded lazily so lightweight utility modules can be
imported without pulling every inference dependency into the process.
"""

from importlib import import_module

__all__ = [
    "configs",
    "distributed",
    "modules",
    "WanI2V",
    "WanS2V",
    "WanT2V",
    "WanTI2V",
    "WanAnimate",
]

_LAZY_ATTRS = {
    "WanI2V": (".image2video", "WanI2V"),
    "WanS2V": (".speech2video", "WanS2V"),
    "WanT2V": (".text2video", "WanT2V"),
    "WanTI2V": (".textimage2video", "WanTI2V"),
    "WanAnimate": (".animate", "WanAnimate"),
}


def __getattr__(name):
    if name in {"configs", "distributed", "modules"}:
        value = import_module(f".{name}", __name__)
    elif name in _LAZY_ATTRS:
        module_name, attr = _LAZY_ATTRS[name]
        value = getattr(import_module(module_name, __name__), attr)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value
