"""Shared helpers of the ``lp_snapshot`` fixture patches: the repository paths, the Spine packed-value and map
encoders and :func:`_overlay` (an override alternative and scenario on top of a fixture scenario).

The lowest module of the package: it imports no other fixture module (and never ``lp_snapshot``, which runs
as ``__main__``).
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TESTS_DIR = REPO / "tests"
CANONICAL_PREFIX = "flextool/schemas/canonical_databases/"



# ---------------------------------------------------------------------------
# JSON patches (applied to the fixture JSON before import)
# ---------------------------------------------------------------------------

def _no_patch(data: dict) -> dict:
    return data


def _pack(x) -> list:
    """Spine import-format packed value (tests/fixtures JSON encoding)."""
    if isinstance(x, bool):
        raise TypeError("use 'yes'/'no' strings")
    if isinstance(x, (int, float)):
        payload, kind = float(x), "float"
    elif isinstance(x, str):
        payload, kind = x, "str"
    elif isinstance(x, dict) and x.get("type") == "array":
        payload = {k: v for k, v in x.items() if k != "type"}
        kind = "array"
    elif isinstance(x, dict):
        payload, kind = x, "map"
    else:
        raise TypeError(f"cannot pack {x!r}")
    return [base64.b64encode(json.dumps(payload).encode()).decode(), kind]


def _pmap(values: dict, index_name: str = "period") -> dict:
    """1-d str-indexed map."""
    return {"index_type": "str", "index_name": index_name,
            "data": [[k, v] for k, v in values.items()]}


def _tmap(values: list[float], start: int = 1) -> dict:
    """time map t0001.. over ``values``."""
    return _pmap({f"t{start + i:04d}": v for i, v in enumerate(values)},
                 "time")


def _chain(data: dict, scenario: str) -> list[str]:
    rows = [r for r in data["scenario_alternatives"] if r[0] == scenario]
    if not rows:
        raise KeyError(f"scenario {scenario!r} not in fixture JSON")
    nxt = {a: b for _, a, b in rows}
    first = [a for a in nxt if a not in set(nxt.values())]
    assert len(first) == 1, f"ambiguous alternative chain for {scenario!r}"
    chain, alt = [], first[0]
    while alt is not None:
        chain.append(alt)
        alt = nxt.get(alt)
    return chain


_ACTIVATED_CLASSES = ("node", "unit", "connection", "storage")


def _storage(node: str, **kwargs) -> tuple[list, list]:
    """``tests/db_utils.storage_rows``: the entities and values of a ``node_is_the_storage`` storage on *node*
    (``_overlay`` activates the storage in the override alternative)."""
    sys.path.insert(0, str(TESTS_DIR))
    from db_utils import storage_rows

    return storage_rows(node, **kwargs)


def _overlay(data: dict, *, name: str, base: str | list[str],
             values: list, entities: list = (),
             param_defs: list = (), inactive: list = ()) -> dict:
    """Append override alternative ``name`` (entities, values) on top of
    the alternative chain of scenario ``base`` (or an explicit chain) and
    register scenario ``name``.  New node/unit/connection/storage entities are
    activated in the override alternative; the ``inactive`` entities
    ``[class, byname list]`` are made inactive in it."""
    chain = _chain(data, base) if isinstance(base, str) else list(base)
    data["alternatives"].append([name, ""])
    known = {(e[0], json.dumps(e[1])) for e in data["entities"]}
    for cls, ent in entities:
        if (cls, json.dumps(ent)) not in known:
            data["entities"].append([cls, ent, None])
            known.add((cls, json.dumps(ent)))
        if cls in _ACTIVATED_CLASSES:
            data["entity_alternatives"].append([cls, [ent], name, True])
    for cls, byname in inactive:
        data["entity_alternatives"].append([cls, list(byname), name, False])
    for cls, pname, desc in param_defs:
        data["parameter_definitions"].append(
            [cls, pname, ["bnVsbA==", None], None, desc, None])
    for cls, ent, param, val in values:
        data["parameter_values"].append([cls, ent, param, _pack(val), name])
    data["scenarios"].append([name, False, ""])
    full = chain + [name]
    for a, before in zip(full, full[1:] + [None]):
        data["scenario_alternatives"].append([name, a, before])
    return data

