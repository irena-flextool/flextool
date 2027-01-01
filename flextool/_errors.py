"""The errors that every part of FlexTool raises; importing them loads nothing else (the engine's own are in
``engine/input/_solve_state.py``)."""


class FlexToolError(Exception):
    """Base exception for all FlexTool errors."""


class FlexToolConfigError(FlexToolError):
    """Raised for configuration / input data errors."""


class InputTooSlowError(FlexToolConfigError):
    """An input file was not read within the time that the caller gives it."""


class InputInUseError(FlexToolConfigError):
    """The input *name* that another program was still using after *wait* seconds; *by_flextool*: that this program itself was
    reading, in another place, as a nodal-db file is read by one reader at a time."""

    def __init__(self, name: str, wait: float, *, by_flextool: bool = False) -> None:
        super().__init__(
            f"FlexTool is still reading {name} for something else (waited {wait:g} s): run the step again in a moment." if by_flextool
            else f"{name} is in use by another program (waited {wait:g} s): close it, or let it finish, and run the step again.")
        self.by_flextool = by_flextool


class InputVersionError(FlexToolConfigError):
    """An input database that is not at this FlexTool's data version or Spine schema. *state* says how, for a program
    that words the refusal itself: ``older`` and ``newer`` (with the data version *found*), ``schema`` (another Spine
    schema), ``no_version`` (not a FlexTool database) and ``unreadable`` (a version that is no whole number, or is lost)."""

    def __init__(self, message: str, state: str, found: int | None = None) -> None:
        super().__init__(message)
        self.state = state
        self.found = found
