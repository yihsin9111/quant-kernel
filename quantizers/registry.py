"""name -> Quantizer registry. Import a scheme module to register it."""
from __future__ import annotations
_REG = {}

def register(cls):
    _REG[cls.name] = cls
    return cls

def get(name, **kw):
    if name not in _REG:
        raise KeyError(f"unknown quantizer '{name}'; have {sorted(_REG)}")
    return _REG[name](**kw)

def available():
    return sorted(_REG)
