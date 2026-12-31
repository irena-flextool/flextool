"""The changes that a tool can make to input data, in FlexTool's names: no ids, ranks or stored forms.

A value is a number, a text, a boolean, ``None``, a :class:`~flextool.input_data.MapValue` or an
:class:`~flextool.input_data.ArrayValue`.  An entity is named by its class and its *byname*: its name in a tuple, or the names
that a link is made of."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from flextool._errors import FlexToolConfigError
from flextool.input_data import ArrayValue, MapValue

ByName = tuple[str, ...]
Value = float | int | str | bool | MapValue | ArrayValue | None


class InputWriteError(FlexToolConfigError):
    """Input data that was not written; the message says whether the database is as it was.  *problems* has a line for each change that does not
    fit the database, and is empty when it was in use or could not be written."""

    def __init__(self, message: str, problems: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.problems = list(problems)


class Written(NamedTuple):
    """What :func:`~flextool.input_writer.write_input` did: how many items it changed (0: everything was so already) and the
    extensions that it added."""

    changed: int
    extensions: tuple[str, ...]


def _texts(owner: object, *attributes: str) -> None:
    """A name that is no text is a fault of the tool, and not a name that the database lacks."""
    for attribute in attributes:
        if not isinstance(getattr(owner, attribute), str):
            raise ValueError(f"{attribute} of {type(owner).__name__} is a text, not {getattr(owner, attribute)!r}")


def _description(owner: AddAlternative | SetScenario) -> None:
    if owner.description is not None:
        _texts(owner, "description")


def _names(owner: object, attribute: str) -> None:
    """Make the sequence of names *attribute* of the change *owner* a tuple.  A single text would be read letter by letter."""
    names = getattr(owner, attribute)
    if isinstance(names, str) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"{attribute} of {type(owner).__name__} is a tuple of names, not {names!r}")
    object.__setattr__(owner, attribute, tuple(names))


@dataclass(frozen=True, slots=True)
class AddAlternative:
    """An alternative that is there stays; a *description* that is given replaces its own."""

    name: str
    description: str | None = None

    def __post_init__(self) -> None:
        _texts(self, "name")
        _description(self)


@dataclass(frozen=True, slots=True)
class RemoveAlternative:
    """The alternative goes with its values and its places in scenarios; nothing if it is not there."""

    name: str

    def __post_init__(self) -> None:
        _texts(self, "name")


@dataclass(frozen=True, slots=True)
class SetScenario:
    """The whole list of *alternatives*, the lowest rank first; the scenario is made if it is not there."""

    name: str
    alternatives: Sequence[str]
    description: str | None = None

    def __post_init__(self) -> None:
        _texts(self, "name")
        _names(self, "alternatives")
        _description(self)


@dataclass(frozen=True, slots=True)
class AddToScenario:
    """The alternative goes on top of the scenario, unless it is in it; the ranks of the others stay.  With *on_top* one that is
    in it goes on top too.  Those of *below* that are in the scenario then stay above it."""

    scenario: str
    alternative: str
    on_top: bool = False
    below: Sequence[str] = ()

    def __post_init__(self) -> None:
        _texts(self, "scenario", "alternative")
        _names(self, "below")


@dataclass(frozen=True, slots=True)
class AddEntity:
    """An entity that is there stays.  The entities that a link is made of are there or among the changes."""

    cls: str
    byname: ByName

    def __post_init__(self) -> None:
        _texts(self, "cls")
        _names(self, "byname")


@dataclass(frozen=True, slots=True)
class SetActivity:
    """Whether the entity is active in the alternative."""

    cls: str
    byname: ByName
    alternative: str
    active: bool

    def __post_init__(self) -> None:
        _texts(self, "cls", "alternative")
        _names(self, "byname")
        if not isinstance(self.active, bool):           # ("false" would be true)
            raise ValueError(f"active of SetActivity is True or False, not {self.active!r}")


@dataclass(frozen=True, slots=True)
class SetValue:
    """The value replaces the stored one as a whole.  ``None`` writes a null, which hides the value of a lower
    alternative; :class:`RemoveValues` shows that again."""

    cls: str
    byname: ByName
    parameter: str
    alternative: str
    value: Value

    def __post_init__(self) -> None:
        _texts(self, "cls", "parameter", "alternative")
        _names(self, "byname")


@dataclass(frozen=True, slots=True)
class RemoveValues:
    """The values of a class in an alternative go: all, or those of one *parameter* and of one *entity* (its byname); nothing if
    there are none."""

    cls: str
    alternative: str
    parameter: str | None = None
    entity: ByName | None = None

    def __post_init__(self) -> None:
        _texts(self, "cls", "alternative", *(() if self.parameter is None else ("parameter",)))
        if self.entity is not None:
            _names(self, "entity")


@dataclass(frozen=True, slots=True)
class KeptValues:
    """What :func:`~flextool.input_writer.keep_values` kept, for :class:`PutBack`: the rows are the writer's own."""

    cls: str
    alternative: str
    rows: Mapping[tuple[ByName, str], Any] = field(repr=False)


@dataclass(frozen=True, slots=True)
class PutBack:
    """The values of the class in the alternative become the *kept* ones, exactly as they were stored; others go."""

    kept: KeptValues


Change = (AddAlternative | RemoveAlternative | SetScenario | AddToScenario | AddEntity | SetActivity | SetValue
          | RemoveValues | PutBack)
