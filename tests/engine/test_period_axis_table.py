"""``PERIOD_AXIS_PARAMS`` (the input checks' period-axis parameters) agrees with the schema descriptions.

The table is the period-axis keys of ``PARAM_ALLOWED_SHAPES`` plus the period-axis parameters other readers read.
Each parameter description states its shapes in a sentence ("Constant or period.", "Constant, period, time or
period+time."); the period-key check used to parse that prose, and missed the per-period ladder.  This test keeps the
two statements from drifting: every description naming ``period`` is in the table with the same time flag, and the
only table entries whose description names no period are the two whose description has no shape sentence.
"""
from __future__ import annotations

from flextool.assistant.inputs._schema import shape_sentence, shape_tokens
from flextool.engine.input._param_shapes import PERIOD_AXIS_PARAMS
from flextool.update_flextool.shipped_schema import shipped_schema

#: Table entries whose description has no shape sentence: the ladder ("a map tier → {price, quantity}, or period →
#: tier → {price, quantity}") and the part-load curve ("load → efficiency, or period → load → efficiency").
WITHOUT_SHAPE_SENTENCE = {("commodity", "price_ladder_annual"), ("commodity", "price_ladder_cumulative"),
                          ("unit", "piecewise_linear_efficiency")}


def _from_descriptions() -> dict[tuple[str, str], bool]:
    out: dict[tuple[str, str], bool] = {}
    for (cls, par), definition in shipped_schema().parameters.items():
        if cls in ("solve", "model"):
            continue
        sentence = shape_sentence(definition.description)
        tokens = set(shape_tokens(sentence)) if sentence else set()
        if tokens & {"period", "period+time"}:
            out[(cls, par)] = bool(tokens & {"time", "period+time"}) or any("stochastic time" in t for t in tokens)
    return out


def test_period_axis_table_matches_the_descriptions() -> None:
    described = _from_descriptions()
    schema_keys = {key: PERIOD_AXIS_PARAMS[key] for key in PERIOD_AXIS_PARAMS if key in shipped_schema().parameters}
    assert {key: flag for key, flag in schema_keys.items() if key not in WITHOUT_SHAPE_SENTENCE} == described


def test_parameters_without_a_shape_sentence_have_none() -> None:
    for key in WITHOUT_SHAPE_SENTENCE:
        assert key in PERIOD_AXIS_PARAMS
        assert shape_sentence(shipped_schema().parameters[key].description) is None
