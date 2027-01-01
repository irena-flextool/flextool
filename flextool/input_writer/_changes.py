"""The changes that a tool can make to input data, in FlexTool's names: no ids, ranks or stored forms.

A value is a number, a text, a boolean, ``None``, a :class:`~flextool.input_data.MapValue` or an
:class:`~flextool.input_data.ArrayValue`.  An entity is named by its class and its *byname*: its name in a tuple, or the names
that a link is made of.

A change that comes from a user's file has *where*: the place in the file, for the messages (its text is shown).  A value that
no parameter can hold is then a change that does not fit, like a name that the database does not have."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from flextool._errors import FlexToolConfigError
from flextool.input_data import ArrayValue, MapValue

ByName = tuple[str, ...]
Value = float | int | str | bool | MapValue | ArrayValue | None


class Refusal(NamedTuple):
    """A change that does not fit the database: *what* it is about, the *fault*, and *where* it stands in the user's file."""

    what: str
    fault: str
    where: object = None

    def __str__(self) -> str:
        return f"{self.what}: {self.fault}" + ("" if self.where is None else f" ({self.where})")


class Rest(NamedTuple):
    """What can be written without the changes that do not fit: how many values, and how many entities, alternatives and scenarios
    that the database does not have; how many of its own items change (*others*: an activity, a description, the alternatives of a
    scenario); and what is left out too, because it needs something that does not fit."""

    values: int
    entities: int
    alternatives: int
    scenarios: int
    others: int = 0
    left_out: tuple[Refusal, ...] = ()


class InputWriteError(FlexToolConfigError):
    """Input data that was not written; the message says whether the database is as it was.  *refused* has each change that does not
    fit the database, and is empty when it was in use or could not be written; *rest* is what fits."""

    def __init__(self, message: str, refused: Sequence[Refusal] = (), rest: Rest | None = None) -> None:
        super().__init__(message)
        self.refused = list(refused)
        self.rest = rest

    @property
    def problems(self) -> list[str]:
        """A line for each of :attr:`refused`."""
        return [str(refusal) for refusal in self.refused]


class Written(NamedTuple):
    """What :func:`~flextool.input_writer.write_input` did: how many items it changed (0: everything was so already), the
    extensions that it added, and with *keep_existing* what the database had and kept."""

    changed: int
    extensions: tuple[str, ...]
    kept: tuple[str, ...] = ()


def _texts(owner: object, *attributes: str) -> None:
    """A name that is no text is a fault of the tool, and not a name that the database lacks."""
    for attribute in attributes:
        if not isinstance(getattr(owner, attribute), str):
            raise ValueError(f"{attribute} of {type(owner).__name__} is a text, not {getattr(owner, attribute)!r}")


def _description(owner: AddAlternative | AddEntity | SetScenario) -> None:
    if owner.description is not None:
        _texts(owner, "description")


def _names(owner: object, attribute: str) -> None:
    """Make the sequence of names *attribute* of the change *owner* a tuple.  A single text would be read letter by letter."""
    names = getattr(owner, attribute)
    if isinstance(names, str) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"{attribute} of {type(owner).__name__} is a tuple of names, not {names!r}")
    object.__setattr__(owner, attribute, tuple(names))


@dataclass(frozen=True, slots=True)
class RemoveAll:
    """All alternatives and scenarios go with every value, and the entities too unless *keep_entities*; what the other changes
    write comes after.  The classes, the parameters and the metadata stay."""

    keep_entities: bool = False


@dataclass(frozen=True, slots=True)
class CannotWrite:
    """Something in the user's file that no change can be made of: *what* it is, and its *fault*.  It is refused with the changes
    that do not fit."""

    what: str
    fault: str
    where: object = field(default=None, compare=False)


@dataclass(frozen=True, slots=True)
class SetMetadata:
    """The rows of the metadata with this name become one with this value.  *joined* gives the value from the stored one and the new one,
    where there is one."""

    name: str
    value: str
    joined: Callable[[str, str], str] | None = None

    def __post_init__(self) -> None:
        _texts(self, "name", "value")


@dataclass(frozen=True, slots=True)
class AddAlternative:
    """An alternative that is there stays; a *description* that is given replaces its own."""

    name: str
    description: str | None = None
    where: object = field(default=None, compare=False)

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
    where: object = field(default=None, compare=False)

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
    """An entity that is there stays; a *description* that is given replaces its own.  The entities that a link is made of are there
    or among the changes."""

    cls: str
    byname: ByName
    description: str | None = None
    where: object = field(default=None, compare=False)

    def __post_init__(self) -> None:
        _texts(self, "cls")
        _names(self, "byname")
        _description(self)


@dataclass(frozen=True, slots=True)
class SetActivity:
    """Whether the entity is active in the alternative."""

    cls: str
    byname: ByName
    alternative: str
    active: bool
    where: object = field(default=None, compare=False)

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
    where: object = field(default=None, compare=False)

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


Change = (RemoveAll | AddAlternative | RemoveAlternative | SetScenario | AddToScenario | AddEntity | SetActivity | SetValue
          | RemoveValues | PutBack | SetMetadata | CannotWrite)
