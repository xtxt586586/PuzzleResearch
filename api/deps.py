from __future__ import annotations

import sys
from typing import Any


def main_attr(name: str) -> Any:
    """Resolve runtime symbols from main so tests patching main.* keep working."""
    main_mod = sys.modules.get("main")
    if main_mod is None:
        import main as main_mod
    return getattr(main_mod, name)


def set_main_attr(name: str, value: Any) -> None:
    """Update mutable runtime globals on main."""
    main_mod = sys.modules.get("main")
    if main_mod is None:
        import main as main_mod
    setattr(main_mod, name, value)
