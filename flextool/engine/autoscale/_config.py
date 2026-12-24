"""FlexTool-side configuration for the autoscaler.

After Phase R2 the autoscaler's policy primitives (``ScalingMode`` enum,
``ScalingConfig`` dataclass, ``mode_enables_layer1`` / ``mode_enables_layer3``
predicates) live in :mod:`polar_high.autoscale._config`.  This module
keeps the FlexTool-specific resolver — ``resolve_scaling_config`` — which
honours ``--scaling`` / ``FLEXTOOL_SCALING`` (the run's options) over a solve's ``solve.scaling``.

Layer 2 (semantic per-quantity scaling) stays in FlexTool because it
needs FlexTool's parameter taxonomy.  Layer 2 fires only when
``mode == ScalingMode.FULL``.

The ``--user-bound-scale N`` range lives here too (:func:`clamp_user_bound_scale`): the value is a HiGHS option
the operator sets (``_highs_options._operator_highs_overrides``), which Layer 3 respects in every scaling mode.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from polar_high.autoscale import (
    ScalingConfig,
    ScalingMode,
)

if TYPE_CHECKING:
    from flextool.run_options import RunOptions


# The range of ``--user-bound-scale`` / ``FLEXTOOL_USER_BOUND_SCALE`` (power-of-two exponent).  HiGHS itself accepts
# ``[-30, 30]`` (``polar_high.autoscale.USER_SCALE_CLAMP_*``); FlexTool caps the operator's value at ``[-10, 0]``
# because (a) positive scales expand already-large bounds, and (b) ``2**-10`` ≈ ``1e-3`` is plenty for the LP shapes
# FlexTool produces.
USER_BOUND_SCALE_MIN: int = -10
USER_BOUND_SCALE_MAX: int = 0


def clamp_user_bound_scale(value: int) -> tuple[int, str | None]:
    """``(exponent, warning)`` of a ``--user-bound-scale`` value: the value clamped to ``[USER_BOUND_SCALE_MIN,
    USER_BOUND_SCALE_MAX]``, and a warning naming the given and the used value when it was outside (else ``None``)."""
    n = min(max(int(value), USER_BOUND_SCALE_MIN), USER_BOUND_SCALE_MAX)
    if n == value:
        return n, None
    return n, (f"--user-bound-scale / FLEXTOOL_USER_BOUND_SCALE {value} is outside [{USER_BOUND_SCALE_MIN}, "
               f"{USER_BOUND_SCALE_MAX}]; HiGHS gets user_bound_scale {n}.")


def _coerce_cli_scaling(raw: Any) -> Optional[ScalingMode]:
    """Coerce an ``args.scaling`` value to ``ScalingMode | None``.

    Accepts the four enum-value strings (``"off"`` / ``"solver_only"`` /
    ``"basic"`` / ``"full"``), an already-typed ``ScalingMode``, and
    ``None`` (CLI unset → fall through to env / default).  Unrecognised
    values raise so a typo surfaces loudly rather than silently picking
    a different policy.
    """
    if raw is None:
        return None
    if isinstance(raw, ScalingMode):
        return raw
    if isinstance(raw, str):
        v = raw.strip().lower()
        if not v:
            return None
        for m in ScalingMode:
            if v == m.value:
                return m
        raise ValueError(
            f"scaling must be one of {[m.value for m in ScalingMode]!r}, "
            f"ScalingMode, or None; got {raw!r}"
        )
    raise ValueError(
        f"scaling must be a string, ScalingMode, or None; got {raw!r}"
    )


def resolve_scaling_config(
    cli_args: Any = None,
    *,
    run_options: "RunOptions | None" = None,
    db_scaling: Optional[str] = None,
) -> ScalingConfig:
    """Build a :class:`ScalingConfig` from the run's options and a solve's database value.

    Precedence for the mode is **flag > environment variable > database > default-full**
    (:mod:`flextool.run_options`):

    * ``run_options`` carries the flag (``--scaling``) and the environment
      variable (``FLEXTOOL_SCALING``) tiers; ``None`` reads the environment
      (:meth:`RunOptions.from_env`), the form of a library caller or test.
    * ``db_scaling`` is the active solve's ``solve.scaling``; the cascade
      passes it per sub-solve.  ``None`` = the solve does not set it.
    * Default ``ScalingMode.FULL`` — the full autoscaler is on.
    * ``cli_args.scaling`` (``"off"`` / ``"solver_only"`` / ``"basic"`` /
      ``"full"`` / ``ScalingMode`` / ``None``), when given and set, wins over
      all of them.

    ``user_bound_scale`` stays unset: ``--user-bound-scale`` is a HiGHS option of the operator
    (:func:`clamp_user_bound_scale`).  ``cli_args.autoscale_report_yaml``
    overrides the default YAML report path; otherwise ``_orchestration``
    picks ``work_folder/solve_data/autoscale_<solve>.yaml``.

    Returns a frozen :class:`ScalingConfig` (from
    :mod:`polar_high.autoscale`).
    """
    from flextool.run_options import RunOptions

    options = run_options if run_options is not None else RunOptions.from_env()
    mode = _coerce_cli_scaling(options.with_db("scaling", db_scaling).value) or ScalingMode.FULL
    report_yaml_path: Optional[Path] = None

    if cli_args is not None:
        cli_mode = _coerce_cli_scaling(getattr(cli_args, "scaling", None))
        if cli_mode is not None:
            mode = cli_mode
        cli_yaml = getattr(cli_args, "autoscale_report_yaml", None)
        if cli_yaml is not None:
            report_yaml_path = Path(cli_yaml)

    return ScalingConfig(
        mode=mode,
        report_yaml_path=report_yaml_path,
    )


__all__ = [
    "ScalingConfig",
    "ScalingMode",
    "USER_BOUND_SCALE_MAX",
    "USER_BOUND_SCALE_MIN",
    "clamp_user_bound_scale",
    "resolve_scaling_config",
]
