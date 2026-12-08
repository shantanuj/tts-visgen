"""Readable labels for stored strategy identifiers (reports and viewer)."""

from .router_contract import ACTION_IDS, action_shape
from .schedules import DISPLAY_NAMES


def display_name(identifier: str) -> str:
    if identifier in ACTION_IDS:
        budget, roots, edits = action_shape(identifier)
        composition = "iterative_refinement" if roots == 1 else "parallel(iterative_refinement)"
        root_label = "root" if roots == 1 else "roots"
        edit_label = "edit" if edits == 1 else "edits"
        return f"{composition} · {roots} {root_label} × {edits} {edit_label} · B{budget}"
    return DISPLAY_NAMES.get(identifier, identifier)


def strategy_display_names() -> dict[str, str]:
    return {**DISPLAY_NAMES, **{action: display_name(action) for action in ACTION_IDS}}
