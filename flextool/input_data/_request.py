"""What a caller of :func:`flextool.input_data.load_input` asks for, and the errors that a loader of any format raises in the
same words."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from flextool._errors import FlexToolConfigError
from flextool.input_data._data import ByName, ParameterKey
from flextool.update_flextool.shipped_schema import shipped_schema

#: What the input is read for, in the words of a refusal: a run, the export to a workbook, or any other use.
Purpose = Literal["run", "export", "use"]

#: How many seconds a run waits for its input, which another program is using, and a load that is told no time: spinedb-api's own.
LONGEST_WAIT = 1800.0


def check_alternatives(alternatives: str, scenario: str | None) -> None:
    """Refuse (``ValueError``) what the two options of ``load_input`` cannot be together."""
    if alternatives not in ("scenario", "all"):
        raise ValueError(f"alternatives must be 'scenario' or 'all', not {alternatives!r}")
    if alternatives == "all" and scenario is not None:
        raise ValueError("a load of all alternatives takes no scenario")


def no_such_scenario(scenario: str) -> FlexToolConfigError:
    return FlexToolConfigError(f"The input database has no scenario '{scenario}'.")


def filtered_scenario(source: str, name: str, scenario: str | None, alternatives: str) -> str | None:
    """The scenario to read from the nodal-db file *name* with the address *source*: *scenario*, else that of a scenario filter
    of the address (``?spinedbfilter=...``, from Spine Toolbox). Spine applies every other filter, so one is refused here, as is
    a scenario filter beside a request for something else."""
    if "?" not in source:
        return scenario
    from flextool.update_flextool.db_handle import scenario_names, url_filters

    filters = url_filters(source)
    if not filters:
        return scenario
    names = scenario_names(filters)
    if len(names) != 1 or len(filters) != 1:
        raise FlexToolConfigError(
            f"The address of {name} has filters that FlexTool applies only to a Spine database. {name} is a nodal-db file: its "
            "address can have one scenario filter and no other.")
    if alternatives == "all" or scenario not in (None, names[0]):
        asked = "all its alternatives are" if alternatives == "all" else f"scenario '{scenario}' is"
        raise FlexToolConfigError(
            f"The address of {name} has a filter for scenario '{names[0]}', but {asked} to be read: leave the filter out.")
    return names[0]


def empty_scenario() -> FlexToolConfigError:
    return FlexToolConfigError("No alternatives in the scenario, i.e. empty scenario.")


def unreadable_value(
    key: ParameterKey, byname: ByName, alternative: str, type_: str | None, reason: object
) -> FlexToolConfigError:
    return FlexToolConfigError(
        "Input data found in a parameter could not be read."
        f"\nEntity class: {key[0]}"
        f"\nEntity: {','.join(byname)}"
        f"\nAlternative: {alternative}"
        f"\nParameter: {key[1]}"
        f"\nParameter type: {type_}"
        f"\nReason: {reason}"
    )


def wanted_of(
    parameters: Iterable[str | ParameterKey] | Literal["names"] | None, classes: Iterable[str] | None = None
) -> Wanted:
    """What the options *parameters* and *classes* of ``load_input`` ask for."""
    if isinstance(classes, str):
        raise ValueError(f"classes must be None or a list, not {classes!r}")
    entities_of = None if classes is None else frozenset(classes)
    if parameters is None:
        return Wanted(entities_of=entities_of)
    if parameters == "names":
        return Wanted(frozenset(), frozenset(), entities_of)
    if isinstance(parameters, str):
        raise ValueError(f"parameters must be None, 'names' or a list, not {parameters!r}")
    listed = list(parameters)
    return Wanted(
        frozenset(p for p in listed if isinstance(p, str)),
        frozenset(tuple(p) for p in listed if not isinstance(p, str)),
        entities_of,
    )


@dataclass(frozen=True)
class Wanted:
    """The classes and parameters whose values are read (both ``None``: all), and the classes whose entities are
    (``None``: all)."""

    classes: frozenset[str] | None = None
    parameters: frozenset[ParameterKey] | None = None
    entities_of: frozenset[str] | None = None

    @property
    def all(self) -> bool:
        return self.classes is None

    @property
    def names_only(self) -> bool:
        return not self.all and not self.classes and not self.parameters

    def among(self, known: set[ParameterKey], read_classes: frozenset[str] | None) -> frozenset[ParameterKey] | None:
        """The wanted ones of the *known* parameters; ``None`` for all. A name that is not known, or whose class is not
        one of the *read_classes*, is an error of the caller."""
        if self.all:
            return None if read_classes is None else frozenset(key for key in known if key[0] in read_classes)
        if read_classes is not None:
            unread = sorted((self.classes | {cls for cls, _ in self.parameters}) - read_classes)
            if unread:
                raise ValueError(f"values of classes whose entities are not read: {', '.join(unread)}")
        missing = [*sorted(self.classes - {cls for cls, _ in known}), *map(".".join, sorted(self.parameters - known))]
        if missing:
            raise ValueError(f"no such class or parameter: {', '.join(missing)}")
        return frozenset(key for key in known if key[0] in self.classes or key in self.parameters)

    def classes_to_read(self, dimensions: Mapping[str, Sequence[str]]) -> frozenset[str] | None:
        """The classes whose entities are read, with the classes that they are made of; ``None`` for all. *dimensions*
        are those of each class of the source."""
        if self.entities_of is None:
            return None
        if missing := sorted(self.entities_of - set(dimensions) - set(shipped_schema().classes)):
            raise ValueError(f"no such class: {', '.join(missing)}")
        found: set[str] = set()
        to_add = list(self.entities_of)
        while to_add:
            name = to_add.pop()
            if name not in found:
                found.add(name)
                to_add += dimensions.get(name, ())
        return frozenset(found)
