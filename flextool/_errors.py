"""The errors that every part of FlexTool raises; importing them loads nothing else (the engine's own are in
``engine/input/_solve_state.py``)."""


class FlexToolError(Exception):
    """Base exception for all FlexTool errors."""


class FlexToolConfigError(FlexToolError):
    """Raised for configuration / input data errors."""
