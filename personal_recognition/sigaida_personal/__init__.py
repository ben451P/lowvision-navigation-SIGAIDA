"""Public API. Load encoders only when used; storage/matching do not require torch."""
from importlib import import_module

__all__ = [
    "MODELS", "make_embedder", "pick_device", "ItemStore", "TemporalSmoother",
    "crop", "direction", "haptic_intensity", "is_mine", "item_scores", "proximity",
]

def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = 'embedders' if name in ('MODELS', 'make_embedder', 'pick_device') else (
        'store' if name == 'ItemStore' else 'matcher')
    value = getattr(import_module(f'.{module}', __name__), name)
    globals()[name] = value
    return value
