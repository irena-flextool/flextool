"""The links of a storage's old connection or units that its conversion carries to the storage
(:mod:`flextool.update_flextool.flatten_storages`): the connection's reserves (``reserve__upDown__storage``) and the
flows at the storage's node in a flow group (``flowGroup__storage``).  Each function takes the conversion plan
(``_Plan``: its links, the pattern's parts and its refusals) and the conversion it adds to.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flextool.update_flextool.flatten_storages import Converted, _Plan


def carry_reserves(self: _Plan, conv: Converted) -> None:
    """A reserve of the connection becomes the storage's (its connection holds it by its net position); a reserve
    of the units is refused (each unit holds its own, another model)."""
    d, s, y = self.d, self.s, self.y
    for cls, b in self.links:
        if not cls.startswith("reserve__"):
            continue
        r, ud, part, node = b
        if cls.endswith("unit__node"):
            self.refuse(f"{cls} {'__'.join(b)}: unit {part} holds reserve of its own (a built-in storage holds it "
                        "on its one connection, by its net position)")
            continue
        if node != y:
            self.refuse(f"{cls} {'__'.join(b)} is a reserve at node {node} (a storage reserve is at its node {y})")
            continue
        target = ("reserve__upDown__storage", (r, ud, s))
        if d.active_default.get(target[0], True) != d.active_default.get(cls, True):
            self.refuse(f"{cls} {'__'.join(b)}: its class and {target[0]} differ in whether an entity is active by "
                        "default")
            continue
        conv.add_entities.append(target)
        if d.activity.get((cls, b)):
            conv.activity[target] = dict(d.activity[(cls, b)])
        for p in d.params_of(cls, b):
            for alt, v in d.by_alt(cls, b, p).items():
                conv.writes[(*target, p, alt)] = v
                conv.origins[(*target, p, alt)] = f"{cls} {'__'.join(b)}"
            self.checked.append(((*target, p), (cls, b, p), None))

def carry_flow_groups(self: _Plan, conv: Converted) -> None:
    """A flow group of the pattern's flows at Y counts the storage's net flow at Y (``flowGroup__storage``):
    every flow of the pattern at Y (the connection's, or each unit's) must be in it, active in the same
    alternatives; a flow at X is refused by :meth:`scan_references`."""
    d, s = self.d, self.s
    parts = {self.c} if self.c else {u for u in (self.u_c, self.u_d) if u}
    members: dict[str, dict[str, tuple]] = {}
    for cls, b in self.links:
        if cls.startswith("flowGroup__"):
            members.setdefault(b[0], {})[b[1]] = (cls, b)
    target_class = "flowGroup__storage"
    for g, by_part in sorted(members.items()):
        missing = sorted(parts - set(by_part))
        if missing:
            self.refuse(f"flowGroup {g} has the flows at {self.y} of {', '.join(sorted(by_part))} but not of "
                        f"{', '.join(missing)} (the storage's net flow at {self.y} is one member)")
            continue
        links = list(by_part.values())
        activities = [d.activity.get(link, {}) for link in links]
        if any(a != activities[0] for a in activities[1:]):
            self.refuse(f"flowGroup {g}: the flows of the storage at {self.y} are active in different alternatives")
            continue
        if any(d.active_default.get(target_class, True) != d.active_default.get(cls, True) for cls, _b in links):
            self.refuse(f"flowGroup {g}: {target_class} and {links[0][0]} differ in whether an entity is active "
                        "by default")
            continue
        target = (target_class, (g, s))
        conv.add_entities.append(target)
        if activities[0]:
            conv.activity[target] = dict(activities[0])
