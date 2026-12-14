"""YAML audit report for the autoscaler.

Layer 1 writes the four ranges + trigger flag.  Layer 2 / Layer 3 will
extend the same file with their decisions (column scalers per quantity,
``user_bound_scale`` value applied, etc.) — the structure is kept flat
and self-documenting so the operator can read it without consulting
schema docs.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from polar_high.autoscale import Layer3Plan, RangeReport

from ._layer2 import Layer2Plan

if TYPE_CHECKING:
    from ._guard import GuardOutcome


def _decades(span: tuple[float, float]) -> Any:
    """Return the spread of a range as decades (log10(hi/lo)).

    ``(nan, nan)`` (empty group) returns ``None`` — the caller renders
    that as ``"empty"`` in the console line.
    """
    lo, hi = span
    if math.isnan(lo) or math.isnan(hi):
        return None
    if lo <= 0.0:
        return None
    if hi <= 0.0:
        return None
    return math.log10(hi / lo)


def _fmt_decades(value: Any) -> str:
    """Render a decade spread as ``"7.1d"`` or ``"empty"``."""
    if value is None:
        return "empty"
    return f"{value:.1f}d"


def _coerce_range(span: tuple[float, float]) -> dict[str, Any]:
    """Render a ``(lo, hi)`` tuple as a small YAML dict.

    NaN entries (the "no finite non-zero entries" sentinel) become the
    string ``"empty"`` so the YAML is still valid (YAML disallows bare
    NaN in most loaders) and the meaning is unambiguous in a manual read.
    """
    lo, hi = span
    if math.isnan(lo) or math.isnan(hi):
        return {"status": "empty"}
    return {
        "min": float(lo),
        "max": float(hi),
        "ratio": float(hi) / float(lo) if lo != 0 else None,
    }


def _coerce_cross_ratio(value: float) -> Any:
    """Render the cross-group ratio, mapping NaN → ``None``."""
    if math.isnan(value):
        return None
    return float(value)


def _render_layer1(report: RangeReport) -> dict[str, Any]:
    """Build the ``layer1`` section of the autoscaler audit YAML.

    Kept as a small pure function so Layer 2 / Layer 3 sections can be
    composed alongside it without :func:`write_report` growing branches.
    """
    return {
        "ranges": {
            "matrix": _coerce_range(report.matrix),
            "cost": _coerce_range(report.cost),
            "bound": _coerce_range(report.bound),
            "rhs": _coerce_range(report.rhs),
        },
        "cross_group_max_ratio": _coerce_cross_ratio(report.cross_group_max_ratio),
        "trigger": bool(report.trigger),
    }


def _dump_simple_yaml(obj: Any, indent: int = 0) -> str:
    """Tiny dependency-free YAML emitter.

    Avoids a hard PyYAML dependency for this stub — the autoscaler only
    ever writes scalar / mapping / list trees with no anchors, references
    or tags, so the surface stays trivial.  Keys are emitted in insertion
    order (Python 3.7+ dict semantics) so the operator-visible layout is
    stable.  Floats are rendered with ``repr`` so round-tripping into a
    real YAML loader recovers the bit-pattern.

    If a future phase needs richer YAML (e.g. multi-line strings),
    swap to :mod:`yaml`; the API of :func:`write_report` does not change.
    """
    pad = " " * indent
    if isinstance(obj, Mapping):
        if not obj:
            return "{}"
        lines: list[str] = []
        for k, v in obj.items():
            if isinstance(v, (Mapping, list)):
                rendered = _dump_simple_yaml(v, indent + 2)
                if isinstance(v, Mapping) and v:
                    lines.append(f"{pad}{k}:")
                    lines.append(rendered)
                elif isinstance(v, list) and v:
                    lines.append(f"{pad}{k}:")
                    lines.append(rendered)
                else:
                    lines.append(f"{pad}{k}: {rendered}")
            else:
                lines.append(f"{pad}{k}: {_scalar(v)}")
        return "\n".join(lines)
    if isinstance(obj, list):
        if not obj:
            return "[]"
        return "\n".join(
            f"{pad}- {_dump_simple_yaml(item, indent + 2).lstrip() if isinstance(item, (Mapping, list)) else _scalar(item)}"
            for item in obj
        )
    return _scalar(obj)


#: Plain words a YAML 1.1 loader (PyYAML ``safe_load``) reads as booleans or
#: null; quoted so that a string such as the guard mode ``off`` stays a string.
_YAML_NON_STRINGS = frozenset({
    "y", "n", "yes", "no", "on", "off", "true", "false", "null", "~",
})


def _scalar(v: Any) -> str:
    """Render a scalar leaf for the YAML emitter."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        if math.isnan(v):
            return ".nan"
        if math.isinf(v):
            return ".inf" if v > 0 else "-.inf"
        return repr(v)
    if isinstance(v, int):
        return str(v)
    s = str(v)
    if (any(c in s for c in (":", "#", "\n", "{", "}", "[", "]", "&", "*")) or s.strip() != s
            or s.lower() in _YAML_NON_STRINGS):
        # Escape via single-quoted scalar — YAML's safest form.
        return "'" + s.replace("'", "''") + "'"
    return s


def render_layer2(plan: Layer2Plan) -> dict[str, Any]:
    """Build the ``layer2`` section of the autoscaler audit YAML.

    Captures the per-type exponents, the count of skipped rows /
    integer columns, and the per-type before/after magnitude ranges.
    Also surfaces the post-scale RHS range of the
    ``ladder_tier_cap_annual_roll`` family for the H2_trade sanity
    check — the family the regression handoff identifies as the
    Layer-2 trigger.
    """
    exponents = {t.value: int(e) for t, e in plan.type_exponents.items()}
    type_ranges_before = {
        t.value: _coerce_range(r) for t, r in plan.type_buckets_before.items()
    }
    type_ranges_after = {
        t.value: _coerce_range(r) for t, r in plan.type_buckets_after.items()
    }
    return {
        "type_exponents": exponents,
        "skipped_rows_count": len(plan.skipped_rows),
        "skipped_rows": list(plan.skipped_rows),
        "skipped_integer_cols_count": len(plan.skipped_integer_cols),
        "n_cols": int(plan.col_factors.shape[0]),
        "n_rows": int(plan.row_factors.shape[0]),
        "type_ranges_before": type_ranges_before,
        "type_ranges_after": type_ranges_after,
    }


def render_layer3(plan: Layer3Plan) -> dict[str, Any]:
    """Build the ``layer3`` section of the autoscaler audit YAML.

    Surfaces the three HiGHS options Layer 3 set and the reasoning
    string so the operator can correlate the YAML entry with the
    one-line log emitted at apply time.
    """
    out: dict[str, Any] = {
        "user_objective_scale": int(plan.user_objective_scale),
        "user_bound_scale": int(plan.user_bound_scale),
        "simplex_scale_strategy": int(plan.simplex_scale_strategy),
        "reasoning": str(plan.reasoning),
        "bound_source": str(getattr(plan, "bound_source", "") or ""),
        "bound_tag": str(getattr(plan, "bound_tag", "") or ""),
    }
    tol = getattr(plan, "primal_feasibility_tolerance", None)
    if tol is not None:
        out["primal_feasibility_tolerance"] = float(tol)
    window = getattr(plan, "bound_window", None)
    if window is not None:
        out["bound_window"] = {
            "n_min": int(window.n_min),
            "n_max": int(window.n_max),
            "small_end_factor": float(window.small_end_factor),
            "fits": bool(window.fits),
        }
    return out


def _render_extreme(ext: Any) -> dict[str, Any]:
    return {
        "family": ext.family,
        "component": ext.component,
        "post": float(ext.post),
        "model": float(ext.model),
    }


def _render_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    dims = entry.get("dims") or {}
    out: dict[str, Any] = {
        "family": entry.get("family"),
        "dims": ", ".join(f"{k}={v}" for k, v in dims.items()),
        "post": float(entry.get("post", math.nan)),
        "model": float(entry.get("model", math.nan)),
    }
    column = entry.get("column")
    if column:
        cdims = column.get("dims") or {}
        out["column"] = f"{column.get('family')}(" + ", ".join(f"{k}={v}" for k, v in cdims.items()) + ")"
    if entry.get("count_within_factor"):
        out["count_within_factor"] = int(entry["count_within_factor"])
    return out


def render_guard(outcome: "GuardOutcome") -> dict[str, Any]:
    """Build the ``guard`` section of the autoscaler audit YAML: the verdict
    after the policy, the inputs it was judged at and every finding with its
    numbers, the families at each end and the entries named there."""
    out: dict[str, Any] = {
        "verdict": outcome.level,
        "mode": outcome.mode,
        "solver": outcome.solver,
    }
    if outcome.region is not None:
        out["region"] = outcome.region
    if outcome.adjusted_bound_scale is not None:
        out["roll_user_bound_scale"] = int(outcome.adjusted_bound_scale)
    v = outcome.verdict
    if v is None:
        return out
    out.update({
        "primal_tolerance": float(v.primal_tol),
        "dual_tolerance": float(v.dual_tol),
        "tolerance_source": outcome.tol_source,
        "window": {"lo": float(v.window[0]), "hi": float(v.window[1])},
        "user_bound_scale": int(v.bound_scale),
        "user_objective_scale": int(v.objective_scale),
        "bound_source": v.bound_source,
    })
    printed = {m.group: m.level for m in outcome.messages}
    findings: dict[str, Any] = {}
    info: dict[str, Any] = {}
    for f in v.findings:
        rec: dict[str, Any] = {"level": printed.get(f.group, f.level), "kind": f.kind}
        if f.group != "info":
            rec["solver_level"] = f.level
            rec["caused_by_layer2"] = bool(f.caused_by_prescale)
        rec["numbers"] = {k: float(x) for k, x in f.numbers.items()}
        if f.extremes:
            rec["extremes"] = {side: _render_extreme(e) for side, e in f.extremes.items()}
        located = outcome.located.get(f.group)
        if located:
            rec["entries"] = {side: [_render_entry(e) for e in entries]
                              for side, entries in located.items()}
        if f.group == "info":
            info[f.kind] = rec
        else:
            findings[f.group] = rec
    out["findings"] = findings
    if info:
        out["info"] = info
    return out


def write_report(result: Mapping[str, Any], path: Path | str) -> Path:
    """Serialise the autoscaler result tree to ``path`` as YAML.

    ``result`` is a mapping whose top-level keys are layer names
    (``"layer1"``, later ``"layer2"`` / ``"layer3"``) and whose values
    are the per-layer payloads.  Layer 1 hands a :class:`RangeReport`;
    we render it via :func:`_render_layer1`.  Unknown payload types pass
    through to the generic dumper — keeps the door open for later
    phases without coupling the layers via shared schema.

    Returns the resolved :class:`Path` that was written, for caller
    bookkeeping (the wire-in logs it).
    """
    rendered: dict[str, Any] = {}
    for key, payload in result.items():
        if isinstance(payload, RangeReport):
            rendered[key] = _render_layer1(payload)
        else:
            rendered[key] = payload

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _dump_simple_yaml(rendered)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def format_console_summary(
    *,
    ranges_pre: RangeReport,
    ranges_post: "RangeReport | None",
    layer2_plan: "Layer2Plan | None",
    layer3_plan: "Layer3Plan | None",
    threshold_decades: float,
    guard: "GuardOutcome | None" = None,
) -> str:
    """Compose the one-line console summary surfaced when autoscale fires.

    Renders the four pre-Layer-1 spreads in decades, the per-type Layer 2
    exponents, the Layer 3 ``user_*_scale`` + ``simplex_scale_strategy``
    values, and the post-action four-range spreads so the operator sees
    "before → after" at a glance.

    When ``ranges_pre.trigger`` is False the function returns the quieter
    "within comfort zone" confirmation — callers can branch on that path
    by inspecting the report themselves, but exposing the message here
    keeps the format definition in one place.

    ``guard`` (the scaling guard's outcome) adds ``guard=ok|warn|error``
    (``off`` when the check did not run); without it the line is as before.
    """
    flag = "" if guard is None else f" guard={guard.level}"
    if not ranges_pre.trigger:
        return (
            "Autoscale by polar-high: within HiGHS comfort zone "
            f"(spreads <= {threshold_decades:g} decades), not scaled" + (f";{flag}" if flag else "")
        )

    pre_matrix = _fmt_decades(_decades(ranges_pre.matrix))
    pre_cost = _fmt_decades(_decades(ranges_pre.cost))
    pre_bound = _fmt_decades(_decades(ranges_pre.bound))
    pre_rhs = _fmt_decades(_decades(ranges_pre.rhs))

    parts: list[str] = [
        f"Autoscale by polar-high: ranges pre Matrix={pre_matrix} Cost={pre_cost} "
        f"Bound={pre_bound} RHS={pre_rhs}"
    ]

    if layer2_plan is not None:
        items = [f"{t.value}:{e:+d}" for t, e in layer2_plan.type_exponents.items()]
        skipped = len(layer2_plan.skipped_rows)
        tokens = [f"L2 exponents {{{', '.join(items)}}}"] if len(items) < 2 else (
            [f"L2 exponents {{{items[0]},"] + [f"{i}," for i in items[1:-1]] + [f"{items[-1]}}}"])
        if skipped:
            tokens.append(f"skipped_rows={skipped}")
        # Greedy lines of at most 94 characters (a continuation line adds "  -> "): many quantity types wrap.
        line = tokens[0]
        for token in tokens[1:]:
            if len(line) + 1 + len(token) > 94:
                parts.append(line)
                line = token
            else:
                line += " " + token
        parts.append(line)
    else:
        parts.append("L2 skipped")

    if layer3_plan is not None:
        parts.append(
            f"L3 user_obj={layer3_plan.user_objective_scale} "
            f"user_bnd={layer3_plan.user_bound_scale} "
            f"simplex={layer3_plan.simplex_scale_strategy}"
        )
    else:
        parts.append("L3 skipped")

    if ranges_post is not None:
        post_matrix = _fmt_decades(_decades(ranges_post.matrix))
        post_cost = _fmt_decades(_decades(ranges_post.cost))
        post_bound = _fmt_decades(_decades(ranges_post.bound))
        post_rhs = _fmt_decades(_decades(ranges_post.rhs))
        parts.append(
            f"ranges post Matrix={post_matrix} Cost={post_cost} "
            f"Bound={post_bound} RHS={post_rhs}"
        )

    if flag:
        parts[-1] += flag
    flat = " -> ".join(parts)
    if len(flat) <= 100:
        return flat
    return parts[0] + "".join(f"\n  -> {p}" for p in parts[1:])


def format_nonoptimal_hint(ranges: RangeReport, *, highs_parallel: bool = False) -> str:
    """Compose the scaling-related *possibility* hint for a rejected solve.

    Returns the empty string unless ``ranges.trigger`` is ``True``.  The
    caller must pass the ranges of the *actually solved* (post-autoscale)
    LP — a still-tripped trigger there means the autoscaler could NOT tame
    the range spread, so scaling is a plausible (not proven) contributor to
    the failure.  Framed as a possibility with remediations, never as the
    certified cause: a wide range does not by itself explain a non-optimal
    status, and passing the raw pre-autoscale ranges here (which are always
    wide for FlexTool's commodity ladders) would make the hint fire on
    essentially every failure regardless of cause.

    ``highs_parallel`` says the solve ran HiGHS in parallel mode (``parallel`` not ``off``); only then does the
    hint suggest a single-thread re-run, which a serial solve has already done.
    """
    if not ranges.trigger:
        return ""

    def _span_decades(span: tuple[float, float]) -> str:
        d = _decades(span)
        if d is None:
            return "empty"
        return f"{d:.1f} decades"

    rhs_span = _span_decades(ranges.rhs)
    cost_span = _span_decades(ranges.cost)

    threads_line = (
        "  - Re-run with --highs-threads 1 to bypass parallel-mode "
        "brittleness\n"
    ) if highs_parallel else ""
    return (
        "The solved (post-autoscale) LP is still wide-ranged "
        f"(RHS spans {rhs_span}, Cost spans {cost_span}), so scaling MAY be "
        "a contributing factor. Possible remediations:\n"
        "  - Check unit conventions on commodity-ladder entities "
        "(set unitsize so quantity/unitsize <= 1e+6)\n"
        f"{threads_line}"
        "  - Re-run with --scaling=solver_only if you suspect the "
        "autoscaler interferes (HiGHS' internal scaling still runs)"
    )


__all__ = [
    "format_console_summary",
    "format_nonoptimal_hint",
    "render_guard",
    "render_layer2",
    "render_layer3",
    "write_report",
]
