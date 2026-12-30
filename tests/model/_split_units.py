"""A small model of units with flows at several nodes, on the fixture ``tests.json`` with a few time steps of one hour.  The hand values are in
the tests."""
from __future__ import annotations

import polars as pl

from tests.engine._unit_db import RunCache, unitsize, utf8
from tests.db_utils import b64

RESERVE = "reserve__upDown__unit__node"


def _value(v):
    return v if isinstance(v, list) else b64(v)


def by_step(*values: float) -> list:
    """The time series *values* of the first steps."""
    return b64({"index_type": "str", "index_name": "time", "data": [[f"t{i:04d}", v] for i, v in enumerate(values, 1)]}, "map")


class Model:
    """The entities and values of a model with *hours* steps and the balance nodes *demand* ``{node: MW}``."""

    def __init__(self, demand: dict[str, float], hours: int = 2) -> None:
        self.entities: list = []
        self.values: list = [["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", float(hours)]]}, "map")]]
        for node, mw in demand.items():
            self.add("node", node, node_type="balance", penalty_up=10000.0, penalty_down=10000.0, inflow=mw if isinstance(mw, list) else -mw)

    def add(self, cls: str, name, **values) -> "Model":
        self.entities.append([cls, name, None])
        self.values += [[cls, name, k, _value(v)] for k, v in values.items()]
        return self

    def fuel(self, node: str, price: float) -> "Model":
        self.add("node", node, node_type="commodity").add("commodity", f"c_{node}", price=price)
        return self.add("commodity__node", [f"c_{node}", node])

    def unit(self, name: str, mw: float, outputs: "dict[str, dict] | None" = None, inputs: "dict[str, dict] | None" = None, **values) -> "Model":
        """*outputs* and *inputs*: ``{node: {parameter: value}}``."""
        self.add("unit", name, **{"existing": mw, "conversion_method": "constant_efficiency" if inputs else "none", **values})
        for side, nodes in (("output", outputs), ("input", inputs)):
            for node, given in (nodes or {}).items():
                self.add(f"unit__{side}Node", [name, node], **given)
        return self

    def profile(self, unit: str, node: str, value, method: str = "upper_limit", name: str = "wind", **values) -> "Model":
        if ["profile", name, None] not in self.entities:
            self.add("profile", name, profile=value)
        return self.add("unit__node__profile", [unit, node, name], profile_method=method, **values)

    def rows(self, *extra) -> tuple[list, list]:
        return self.entities, self.values + list(extra)

    def solve(self, runs: RunCache, tmp_path_factory, alt: str, *, only: bool = True, results: bool = False):
        got = runs.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=self.entities, values=self.values, results=results)
        return got if results else next(iter(got[0].values())) if only else got[0]


#: Classes whose entities all models of :func:`side_by_side` share, by the name of the class or of a dimension.
_SHARED = {"timeset", "solve", "model", "reserve", "upDown"}


def side_by_side(models: "dict[str, object]") -> Model:
    """The *models* ``{key: model}`` (with ``entities`` and ``values``) in one, none joined to another: each name of an entity after the key of its model."""
    out, there, given = Model({}), set(), set()
    out.values = []
    for key, model in models.items():
        def named(cls: str, name, key=key):
            if isinstance(name, str):
                return name if cls in _SHARED else key + name
            return [part if dim in _SHARED else key + part for dim, part in zip(cls.split("__"), name, strict=True)]
        for cls, name, rest in model.entities:
            if (row := (cls, str(named(cls, name)))) not in there:
                there.add(row)
                out.entities.append([cls, named(cls, name), rest])
        for cls, name, parameter, value in model.values:
            if (row := (cls, str(named(cls, name)), parameter)) not in given:
                given.add(row)
                out.values.append([cls, named(cls, name), parameter, value])
    return out


def flows(step, unit: str, var: str = "v_flow") -> dict[str, list[float]]:
    """``{node: MW of each step}`` of *unit*: its flows, or with *var* ``v_reserve`` its reserves."""
    keys = [pl.col("n").alias("node")] if var == "v_reserve" else [pl.when(pl.col("sink") == unit).then("source").otherwise("sink").alias("node")]
    rows = utf8(step.solution.value(var)).filter(pl.col("p") == unit).with_columns(keys).sort("d", "t")
    size = unitsize(step, unit)
    return {node[0]: [round(v * size, 6) for v in part["value"]] for node, part in rows.group_by("node", maintain_order=True)}
