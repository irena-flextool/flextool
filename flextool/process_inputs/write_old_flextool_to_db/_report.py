"""The import report: what an FT2 import wrote, failed to write and did not translate (:class:`ImportReport`,
:class:`UnmappedItem`, the write counters).

Part of :mod:`flextool.process_inputs.write_old_flextool_to_db` (see the package docstring)."""

from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Counters for summary logging
# ---------------------------------------------------------------------------

#: Report topics, in the order the report lists them (by FT2 sheet).
_TOPICS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Time and costs", ("master",)),
    ("Units", ("unit_type", "units", "ts_unit")),
    ("Nodes and connections", ("gridNode", "nodeGroup", "nodeNode")),
    ("Time series", ("ts_cf", "ts_inflow")),
)


@dataclass
class UnmappedItem:
    """A FlexTool 2 input the importer could not translate (or that works
    differently in FlexTool 4).  ``reason`` is a plain sentence: what it means
    for the model and what to do."""
    sheet: str
    column: str
    entities: list[str]
    reason: str

    def line(self) -> str:
        where = f" ({', '.join(self.entities)})" if self.entities else ""
        return f"'{self.column}' on sheet {self.sheet}{where}: {self.reason}"

    @property
    def topic(self) -> str:
        if self.sheet.startswith("Sensitivity"):
            return "Sensitivities"
        for topic, sheets in _TOPICS:
            if self.sheet in sheets:
                return topic
        return "Other inputs"


class ImportStrictError(RuntimeError):
    """Raised by a ``strict`` import when a parameter value could not be written."""


class _Counters:
    """What was written, what failed and what could not be translated."""

    def __init__(self, strict: bool = False) -> None:
        self.entities: int = 0
        self.relationships: int = 0
        self.parameters: int = 0
        self.entity_alternatives: int = 0
        self.strict = strict
        #: Every write the database refused (entities, their activity, parameter values).
        self.failed: list[str] = []
        #: Inputs that have no FlexTool 4 counterpart (or lack their data).
        self.unmapped: list[UnmappedItem] = []
        #: How an input was interpreted where FlexTool 2 and 4 differ.
        self.assumptions: list[str] = []

    def summary(self) -> str:
        return (
            f"entities={self.entities}, relationships={self.relationships}, "
            f"parameters={self.parameters}, entity_alternatives={self.entity_alternatives}"
        )


@dataclass
class ImportReport:
    """End-of-import summary: what was written, failed and not translated."""
    written: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    unmapped: list[UnmappedItem] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    #: Behaviour-change markers the migration wrote and the import removed.
    markers_removed: list[str] = field(default_factory=list)

    def add(self, label: str, counters: _Counters) -> None:
        self.written.append(f"{label}: {counters.summary()}")
        self.failed.extend(counters.failed)
        self.unmapped.extend(counters.unmapped)
        self.assumptions.extend(counters.assumptions)

    def format(self) -> str:
        """The report as plain text for a reader who is not a modeller."""
        lines = ["FlexTool 2 import report", "", "Written to the database:"]
        lines += [f"  {w}" for w in self.written]
        if self.failed:
            lines += ["", f"{len(self.failed)} item(s) could not be written. "
                      "They are missing from the database; the list below "
                      "names them. Please report this, with the workbook, as "
                      "an importer bug."]
            lines += [f"  - {f}" for f in self.failed]
        lines.append("")
        if not self.unmapped and not self.assumptions:
            lines.append("Every FlexTool 2 input in the workbook was carried over.")
            return "\n".join(lines)
        lines.append(
            "These FlexTool 2 inputs were not carried over, or work "
            "differently in FlexTool 4, so the FlexTool 4 model differs from "
            "the FlexTool 2 model where listed. Each line says what it means "
            "and what to do.")
        topics = [t for t, _ in _TOPICS] + ["Sensitivities", "Other inputs"]
        for topic in topics:
            items = [u for u in self.unmapped if u.topic == topic]
            if not items:
                continue
            lines += ["", f"{topic}:"]
            lines += [f"  - {u.line()}" for u in items]
        if self.assumptions:
            lines += ["", "How some inputs were read:"]
            lines += [f"  - {a}" for a in self.assumptions]
        return "\n".join(lines)
