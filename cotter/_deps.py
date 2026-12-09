"""Optional-dependency loading with install hints."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType


class MissingDependencyError(ImportError):
    """A feature was used whose optional dependency is not installed."""


def require(module: str, extra: str, purpose: str) -> ModuleType:
    """Import an optional dependency or explain which extra provides it."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise MissingDependencyError(
            f"{purpose} needs '{module.split('.')[0]}', which is not installed; "
            f"install it with: pip install \"cotterbot[{extra}]\""
        ) from exc


def is_instance_of(obj: object, module: str, name: str) -> bool:
    """isinstance check against a class from a module that may not be installed."""
    loaded = sys.modules.get(module)
    cls = getattr(loaded, name, None) if loaded is not None else None
    return cls is not None and isinstance(obj, cls)
