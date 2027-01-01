"""The changes of one write, sorted (:class:`Plan`), and what of them does not fit a database (:func:`problems`).

Nothing here knows the format of a database: the writer of a format gives the function that makes the stored form of a value
and what the database has (:class:`Facts`).  It writes without further checks of its library where that is slow, so whatever does not fit is
found here."""

from __future__ import annotations

from collections.abc import Callable, Collection, Container, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

from flextool._errors import FlexToolConfigError
from flextool.common_utils.did_you_mean import did_you_mean
from flextool.input_data import ArrayValue, InputBuilder, MapValue, StoredValue
from flextool.input_data._builder import scalar_type
from flextool.input_derivation._validators._common import value_label
from flextool.input_derivation._validators._value_types import wrong_types
from flextool.input_writer._changes import (
    AddAlternative,
    AddEntity,
    AddToScenario,
    ByName,
    CannotWrite,
    Change,
    PutBack,
    Refusal,
    RemoveAll,
    RemoveAlternative,
    RemoveValues,
    Rest,
    SetActivity,
    SetMetadata,
    SetScenario,
    SetValue,
)
from flextool.update_flextool.extensions import EXTENSIONS, items_by_extension
from flextool.update_flextool.shipped_schema import shipped_schema

_TITLES = {extension.name: extension.title for extension in EXTENSIONS}
#: How many names a suggestion is looked for in: each takes a while.
_SUGGESTED_FROM = 1000


class Choice(NamedTuple):
    """A value as a member of a value list: its type counts, so ``1``, ``"1"`` and ``True`` are three.  What is no scalar (a
    duration, a map) is there in its stored form."""

    type: str | None
    value: float | str | bool | bytes | None


class PlannedValue(NamedTuple):
    """A value to write: its stored form, which only the writer of the format reads, and what it is in a value list
    (``None`` for a map or an array that a tool gives); and where it stands in the user's file."""

    stored: Any
    choice: Choice | None
    where: object = None


ValueKey = tuple[str, ByName, str, str]
#: A change that does not fit, as :meth:`Plan.leave_out` finds it: the mapping of the plan that holds it, and its key there.
Place = tuple[str, Any]


class Plan:
    """The *changes*, read once.  Each value is turned into its stored form as it comes (*stored_form*, which also gives the
    value with its keys as they are stored, for the checks), and only that is kept;
    the rule of a run about *types* is asked of an input object that shares the keys of the maps.  Raises ``ValueError`` for what only
    a fault of the calling tool can give; a value of a user's file (a change with *where*) is refused instead."""

    def __init__(self, changes: Iterable[Change], stored_form: Callable[[Any], tuple[Any, Any]], *, types: bool = True) -> None:
        self.remove_all: RemoveAll | None = None
        self.metadata: dict[str, SetMetadata] = {}
        self.cannot: list[CannotWrite] = []
        #: ``{(mapping, key): where}`` of the changes other than values that come from a user's file.
        self.where: dict[Place, object] = {}
        self.removed_alternatives: dict[str, None] = {}
        self.removals: list[RemoveValues] = []
        self.alternatives: dict[str, str | None] = {}
        #: ``{class: {byname: description}}``.
        self.entities: dict[str, dict[ByName, str | None]] = {}
        self.activity: dict[tuple[str, ByName, str], bool] = {}
        self.values: dict[ValueKey, PlannedValue] = {}
        self.scenarios: dict[str, SetScenario] = {}
        self.appended: dict[AddToScenario, None] = {}
        self.wrong: dict[ValueKey, str] = {}
        self._stored_form = stored_form
        self._inputs: dict[str, tuple[InputBuilder, dict[str, set[ByName]]]] = {}
        take = {AddAlternative: self._alternative, RemoveAlternative: self._remove_alternative, SetScenario: self._scenario,
                AddToScenario: self._append, AddEntity: self._entity, SetActivity: self._activity, SetValue: self._value,
                RemoveValues: self.removals.append, PutBack: self._put_back, CannotWrite: self.cannot.append,
                RemoveAll: self._remove_all, SetMetadata: self._metadata}
        for change in changes:
            if type(change) not in take:
                raise ValueError(f"no change of input data: {change!r}")
            take[type(change)](change)
        while self._inputs:
            alternative, (builder, _) = self._inputs.popitem()
            for (cls, parameter), value, text in wrong_types(builder.build()) if types else ():
                key = cls, value.entity, parameter, alternative
                self.wrong[key] = text.removeprefix(f"{_label(key)}: ")

    @property
    def classes(self) -> set[str]:
        """The classes whose entities or values the changes concern."""
        return {*self.entities, *(cls for cls, *_ in self.activity), *(cls for cls, *_ in self.values),
                *(removal.cls for removal in self.removals)}

    def _remove_all(self, change: RemoveAll) -> None:
        self.remove_all = change

    def _metadata(self, change: SetMetadata) -> None:
        _once(self.metadata, change.name, change, f"the metadata '{change.name}'")

    def _alternative(self, change: AddAlternative) -> None:
        self.alternatives[change.name] = self.alternatives.get(change.name) if change.description is None else change.description
        self._stands(("alternatives", change.name), change.where)

    def _stands(self, place: Place, where: object) -> None:
        if where is not None:
            self.where.setdefault(place, where)

    def _remove_alternative(self, change: RemoveAlternative) -> None:
        self.removed_alternatives[change.name] = None

    def _scenario(self, change: SetScenario) -> None:
        _once(self.scenarios, change.name, change, f"the scenario '{change.name}'")
        self._stands(("scenarios", change.name), change.where)

    def _append(self, change: AddToScenario) -> None:
        self.appended[change] = None

    def _entity(self, change: AddEntity) -> None:
        of_class = self.entities.setdefault(change.cls, {})
        of_class[change.byname] = of_class.get(change.byname) if change.description is None else change.description
        self._stands(("entities", (change.cls, change.byname)), change.where)

    def _activity(self, change: SetActivity) -> None:
        _once(self.activity, (change.cls, change.byname, change.alternative), change.active,
              f"the activity of {_activity_label(change.cls, change.byname, change.alternative)}")
        self._stands(("activity", (change.cls, change.byname, change.alternative)), change.where)

    def _put_back(self, change: PutBack) -> None:
        kept = change.kept
        self.removals.append(RemoveValues(kept.cls, kept.alternative))
        for (byname, parameter), value in kept.rows.items():
            key = kept.cls, byname, parameter, kept.alternative
            _once(self.values, key, value, _label(key))

    def _value(self, change: SetValue) -> None:
        key = change.cls, change.byname, change.parameter, change.alternative
        value = change.value
        whole = isinstance(value, (MapValue, ArrayValue))
        type_ = ("map" if isinstance(value, MapValue) else "array") if whole else scalar_type(value)
        try:
            stored, value = self._stored_form(value)
        except ValueError as exc:
            if change.where is None:
                raise ValueError(f"{_label(key)}: {exc}") from exc
            self.cannot.append(CannotWrite(_label(key), str(exc), change.where))
            return
        _once(self.values, key, PlannedValue(stored, None if whole else Choice(type_, value), change.where), _label(key))
        builder, entities = self._input_of(change.alternative)
        if change.cls not in entities:
            builder.add_class(change.cls)
            entities[change.cls] = set()
        if change.byname not in entities[change.cls]:
            builder.add_entity(change.cls, change.byname)
            entities[change.cls].add(change.byname)
        try:
            builder.add_value(change.cls, change.parameter, change.byname, change.alternative, value, type_)
        except FlexToolConfigError as twice:            # a key that stands twice: its first line, the others are the label
            self.wrong[key] = str(twice).splitlines()[0]
        except OverflowError as exc:
            raise ValueError(f"{_label(key)}: {exc}") from exc

    def leave_out(self, places: Iterable[Place], facts: Facts) -> tuple[Refusal, ...]:
        """Take the changes at *places* out, and those that need one of them, which are returned with what they need: a link of an
        entity, its values and activity, and what is in an alternative or a scenario."""
        gone: dict[str, set] = {}
        for kind, key in places:
            gone.setdefault(kind, set()).add(key)
        self.cannot.clear()
        self.removals = [removal for number, removal in enumerate(self.removals) if number not in gone.get("removals", ())]
        for name in gone.get("alternatives", ()):
            del self.alternatives[name]
        left_out: list[Refusal] = []

        def entity(cls: str, byname: ByName) -> str | None:
            there = byname in self.entities.get(cls, ()) or byname in facts.entities.get(cls, ())
            return None if there else _entity_label(cls, byname)

        def alternative(name: str) -> str | None:
            return None if name in self.alternatives or name in facts.alternatives else f"the alternative '{name}'"

        def take_out(changes: dict, place: Callable[[Any], Place], needs: Callable[[Any], Iterable[str | None]],
                     what: Callable[[Any], str]) -> None:
            for key in list(changes):
                kind, of_kind = place(key)
                if of_kind in gone.get(kind, ()):
                    del changes[key]
                elif lacking := next(filter(None, needs(key)), None):
                    where = changes[key].where if kind == "values" else self.where.get((kind, of_kind))
                    left_out.append(Refusal(what(key), f"needs {lacking}", where))
                    del changes[key]

        for cls in sorted(self.entities, key=lambda cls: len(facts.dimensions.get(cls, ()))):      # a link after what it is made of
            of = facts.dimensions.get(cls, ())
            take_out(self.entities[cls], lambda byname, cls=cls: ("entities", (cls, byname)),
                     lambda byname, of=of: (entity(part, (name,)) for part, name in zip(of, byname)),
                     lambda byname, cls=cls: _entity_label(cls, byname))
        self.entities = {cls: bynames for cls, bynames in self.entities.items() if bynames}     # (a class may be unknown)
        take_out(self.activity, lambda key: ("activity", key), lambda key: (entity(*key[:2]), alternative(key[2])),
                 lambda key: _activity_label(*key))
        take_out(self.values, lambda key: ("values", key), lambda key: (entity(*key[:2]), alternative(key[3])), _label)
        take_out(self.scenarios, lambda key: ("scenarios", key), lambda name: map(alternative, self.scenarios[name].alternatives),
                 lambda name: f"scenario '{name}'")
        scenarios = {*self.scenarios, *facts.scenarios}
        take_out(self.appended, lambda key: ("appended", key), lambda change: (
            None if change.scenario in scenarios else f"the scenario '{change.scenario}'", alternative(change.alternative)),
            lambda change: f"scenario '{change.scenario}'")
        return tuple(left_out)

    def rest(self, left_out: tuple[Refusal, ...], facts: Facts, *, keep_existing: bool) -> Rest:
        """What the plan holds, without what the database has already."""
        bynames = [(cls, byname, text) for cls, of_class in self.entities.items() for byname, text in of_class.items()]
        there = {
            "entities": [((cls, byname), text) for cls, byname, text in bynames if byname in facts.entities.get(cls, ())],
            "alternatives": [(name, text) for name, text in self.alternatives.items() if name in facts.alternatives],
            "scenarios": [(name, scenario.description) for name, scenario in self.scenarios.items() if name in facts.scenarios]}

        def other_list(name: str) -> bool:
            ranks, alternatives = facts.scenarios[name], self.scenarios[name].alternatives
            return bool(set(alternatives) - set(ranks)) or not keep_existing and sorted(ranks, key=ranks.__getitem__) != list(alternatives)

        others = len(self.activity) + sum(
            text is not None and not facts.has_description(kind, key, text) or kind == "scenarios" and other_list(key)
            for kind, items in there.items() for key, text in items)
        return Rest(len(self.values), len(bynames) - len(there["entities"]), len(self.alternatives) - len(there["alternatives"]),
                    len(self.scenarios) - len(there["scenarios"]), others, left_out)

    def _input_of(self, alternative: str) -> tuple[InputBuilder, dict[str, set[ByName]]]:
        if alternative not in self._inputs:
            self._inputs[alternative] = InputBuilder([alternative], {}), {}
        return self._inputs[alternative]


def _once(to: dict, key: Any, value: Any, what: str) -> None:
    if key in to:
        raise ValueError(f"{what} is set twice in one write")
    to[key] = value


@dataclass(frozen=True)
class Facts:
    """What a database has of what the changes name."""

    #: The classes that each class is made of.
    dimensions: Mapping[str, tuple[str, ...]]
    #: The classes that FlexTool does not write to: a superclass, and one that is made of one or of links.
    not_written: Container[str]
    #: ``{(class, parameter): the name of its value list}``.
    definitions: Mapping[tuple[str, str], str | None]
    lists: Mapping[str, Collection[Choice]]
    #: The superclass of each class that has one: the entities of its classes share their names.
    superclasses: Mapping[str, str]
    alternatives: Collection[str]
    #: The alternatives of each scenario by their ranks, lowest first.
    scenarios: Mapping[str, Mapping[str, int]]
    #: The entities of the classes of the changes, of the classes that these are made of, and of those that share the names of a
    #: class with new entities.
    entities: Mapping[str, Collection[ByName]]
    #: ``(class, byname)`` of entities that are there twice.
    doubled: Container[tuple[str, ByName]]
    #: Whether an item that is there has this description: ``(the mapping of the plan, its key there, the description)``.
    has_description: Callable[[str, Any, str], bool]
    #: Whether the database is at the data version of this FlexTool: only then its schema is the shipped one.
    current: bool = True


def problems(plan: Plan, facts: Facts, *, keep_existing: bool = False) -> dict[Place, Refusal]:
    """The changes that do not fit."""
    return dict(_Checks(plan, facts, keep_existing).found())


class _Checks:
    def __init__(self, plan: Plan, facts: Facts, keep_existing: bool) -> None:
        self._plan, self._facts, self._keep_existing = plan, facts, keep_existing
        self._alternatives = (set(facts.alternatives) - set(plan.removed_alternatives)) | set(plan.alternatives)
        self._class_faults: dict[str, str | None] = {}
        self._parameter_faults: dict[tuple[str, str], str | None] = {}
        self._suggested: dict[tuple[str, str], str] = {}

    def found(self) -> Iterator[tuple[Place, Refusal]]:
        plan = self._plan

        def refused(kind: str, key: Any, what: str, fault: str, where: object = None) -> tuple[Place, Refusal]:
            return (kind, key), Refusal(what, fault, where or plan.where.get((kind, key)))

        for number, change in enumerate(plan.cannot):
            yield refused("cannot", number, change.what, change.fault, change.where)
        for number, removal in enumerate(plan.removals):
            if fault := self._of_removal(removal):
                yield refused("removals", number, removal.cls, fault)
        if "" in plan.alternatives:
            yield refused("alternatives", "", "alternative ''", "a name is empty")
        for cls, bynames in plan.entities.items():
            for byname in bynames:
                if fault := self._class(cls) or self._new_entity(cls, byname):
                    yield refused("entities", (cls, byname), _entity_label(cls, byname), fault)
        for cls, byname, alternative in plan.activity:
            faults = [self._class(cls)] if self._class(cls) else [self._entity(cls, byname), self._alternative(alternative)]
            if any(faults):
                yield refused("activity", (cls, byname, alternative), _activity_label(cls, byname, alternative),
                              "; ".join(filter(None, faults)))
        for key, value in plan.values.items():
            if faults := self._of_value(key, value):
                yield refused("values", key, _label(key), faults, value.where)
        for kind, key, name, faults in self._of_scenarios():
            yield refused(kind, key, f"scenario '{name}'", "; ".join(faults))

    def _of_removal(self, removal: RemoveValues) -> str | None:
        """Only a name that FlexTool does not know either: nothing is there of an extension that the database lacks."""
        shipped = shipped_schema()
        if removal.cls not in shipped.classes and (fault := self._class(removal.cls)):
            return fault
        key = removal.cls, removal.parameter
        return None if removal.parameter is None or key in shipped.parameters else self._parameter(*key)

    def _of_value(self, key: ValueKey, value: PlannedValue) -> str:
        cls, byname, parameter, alternative = key
        if fault := self._class(cls):
            return fault
        parameter_fault = self._parameter(cls, parameter)
        value_fault = None
        if not parameter_fault:
            value_fault = self._choice(cls, parameter, value.choice) or self._plan.wrong.get(key)
        return "; ".join(filter(None, (self._entity(cls, byname), parameter_fault, self._alternative(alternative), value_fault)))

    def _of_scenarios(self) -> Iterator[tuple[str, Any, str, list[str]]]:
        plan = self._plan
        for name, scenario in plan.scenarios.items():
            faults = [] if name else ["a name is empty"]
            faults += [fault for alternative in dict.fromkeys(scenario.alternatives) if (fault := self._alternative(alternative))]
            faults += [f"the alternative '{alternative}' is in the list twice" for alternative in dict.fromkeys(scenario.alternatives)
                       if scenario.alternatives.count(alternative) > 1]
            there = self._facts.scenarios.get(name, {}) if self._keep_existing else {}
            at_rank = {rank: alternative for alternative, rank in there.items()}
            faults += [f"the database has '{at_rank[rank]}' as alternative {rank} of the scenario, where '{alternative}' would come"
                       for rank, alternative in enumerate(scenario.alternatives, 1) if alternative not in there and rank in at_rank]
            if faults:
                yield "scenarios", name, name, faults
        known = {*self._facts.scenarios, *plan.scenarios}
        for change in plan.appended:
            name, alternative = change.scenario, change.alternative
            no_scenario = None if name in known else f"there is no scenario '{name}'{self._similar('scenario', name, known)}"
            if faults := [fault for fault in (no_scenario, self._alternative(alternative)) if fault]:
                yield "appended", change, name, faults

    # Each of these gives what is wrong with one name, or None.

    def _class(self, cls: str) -> str | None:
        if cls not in self._class_faults:
            fault = None
            if cls not in self._facts.dimensions:
                fault = self._of_extension([cls]) or (
                    f"there is no class '{cls}'{did_you_mean(cls, self._facts.dimensions)}")
            elif cls in self._facts.not_written:
                fault = "FlexTool does not write to a superclass, or to a class that is made of one or of links"
            self._class_faults[cls] = fault
        return self._class_faults[cls]

    def _parameter(self, cls: str, parameter: str) -> str | None:
        key = cls, parameter
        if key not in self._parameter_faults:
            self._parameter_faults[key] = None if key in self._facts.definitions else (
                self._of_extension((), [key])
                or f"{cls} has no parameter '{parameter}'"
                   f"{did_you_mean(parameter, [name for of, name in self._facts.definitions if of == cls])}")
        return self._parameter_faults[key]

    def _alternative(self, name: str) -> str | None:
        if name in self._alternatives:
            return None
        return f"there is no alternative '{name}'{self._similar('alternative', name, self._alternatives)}"

    def _known(self, cls: str, byname: ByName) -> bool:
        return byname in self._facts.entities.get(cls, ()) or byname in self._plan.entities.get(cls, ())

    def _entity(self, cls: str, byname: ByName) -> str | None:
        if self._known(cls, byname):
            return "the database has two entities of this name" if (cls, byname) in self._facts.doubled else None
        return self._count(cls, byname) or f"there is no {_entity_label(cls, byname)}{self._similar_entity(cls, byname)}"

    def _new_entity(self, cls: str, byname: ByName) -> str | None:
        """What is wrong with an entity that is to be added."""
        if fault := self._count(cls, byname):
            return fault
        if "" in byname:
            return "a name is empty"
        missing = [f"there is no {_entity_label(of, (name,))}{self._similar_entity(of, (name,))}"
                   for of, name in zip(self._facts.dimensions[cls], byname) if not self._known(of, (name,))]
        return "; ".join(missing) or self._taken(cls, byname)

    def _taken(self, cls: str, byname: ByName) -> str | None:
        superclass = self._facts.superclasses.get(cls)
        if superclass is None or byname in self._facts.entities.get(cls, ()):
            return None
        return next((f"the name is taken by {_entity_label(other, byname)}, and the classes of the superclass '{superclass}' share their "
                     "names" for other, its in self._facts.superclasses.items()
                     if its == superclass and other != cls and self._known(other, byname)), None)

    def _count(self, cls: str, byname: ByName) -> str | None:
        of = self._facts.dimensions[cls]
        if len(byname) == max(len(of), 1):
            return None
        names = f"{len(of)} names ({', '.join(of)})" if of else "1 name"
        return f"an entity of {cls} has {names}, not {len(byname)}"

    def _choice(self, cls: str, parameter: str, choice: Choice | None) -> str | None:
        """What is wrong with a value of a parameter that has a value list; a null is no choice."""
        name = self._facts.definitions[cls, parameter]
        if name is None or choice is not None and (choice.type is None or choice in self._facts.lists[name]):
            return None
        if choice is None:
            return f"{parameter} takes one of its list: {_shown(self._facts.lists[name])}"
        return (self._of_extension((), (), [(cls, parameter, choice.value)], what=f"the choice '{choice.value}' ")
                or f"'{_member(choice)}' is not in the list of {parameter}: {_shown(self._facts.lists[name])}")

    def _of_extension(self, classes: Iterable[str] = (), parameters: Iterable[tuple[str, str]] = (), choices: Iterable[tuple] = (),
                      what: str = "") -> str | None:
        """The words for something of the shipped schema that is missing because its extension is."""
        names = items_by_extension(classes, parameters, choices) if self._facts.current else ()
        return next((f"{what}belongs to the extension {_TITLES[name]} ({name}), which the database does not have" for name in names), None)

    def _similar_entity(self, cls: str, byname: ByName) -> str:
        """A suggestion for an entity without elements, and for a link none: its elements are named on their own."""
        if len(byname) != 1:
            return ""
        there, new = self._facts.entities.get(cls, ()), self._plan.entities.get(cls, ())
        if len(there) + len(new) > _SUGGESTED_FROM:
            return ""
        return self._similar(cls, byname[0], [name for (name, *_) in (*there, *new)])

    def _similar(self, what: str, name: str, names: Collection[str]) -> str:
        if (what, name) not in self._suggested:
            self._suggested[what, name] = did_you_mean(name, names)
        return self._suggested[what, name]


def _label(key: ValueKey) -> str:
    cls, byname, parameter, alternative = key
    return value_label(cls, parameter, StoredValue(byname, alternative, None, None))


def _entity_label(cls: str, byname: ByName) -> str:
    return f"{cls} '{', '.join(byname)}'"


def _activity_label(cls: str, byname: ByName, alternative: str) -> str:
    return f"{_entity_label(cls, byname)} (alternative '{alternative}')"


def _shown(members: Collection[Choice]) -> str:
    return ", ".join(sorted(map(_member, members)))


def _member(choice: Choice) -> str:
    return choice.value.decode() if isinstance(choice.value, bytes) else str(choice.value)
