"""The checkpoint of a session as plain JSON data and back, strictly (:meth:`Session.on_checkpoint` /
:meth:`Session.restore`, item 216)."""
from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from typing import TYPE_CHECKING

from flextool.assistant.llm_adapter import (
    Message,
    Request,
    Usage,
)
from flextool.assistant._session_data import RequestTokens, _Carried, _TurnState

if TYPE_CHECKING:
    from flextool.assistant.store import Conversation


class CheckpointMismatch(Exception):
    """A checkpoint that cannot be resumed here; *reason* says why in a few words (:data:`MISMATCH_REASONS`)."""

    def __init__(self, reason: str) -> None:
        super().__init__(MISMATCH_REASONS[reason])
        self.reason = reason


#: Why a checkpoint is not resumed, in the calibration runner's words.
MISMATCH_REASONS = {
    "format": "a checkpoint of another format",
    "tools": "the instructions or tools changed",
    "model": "the checkpoint was made with another model",
    "request": "the checkpoint no longer gives the same request",
}

#: The format of :meth:`Session.on_checkpoint`'s snapshots.  Bump it whenever a key below, a field of
#: :class:`_TurnState`, :class:`Message`, :class:`ToolCall`, :class:`Usage`, :class:`RequestTokens`,
#: :class:`_Carried` or :class:`~flextool.assistant.budget.TokenCorrection` is added or changed: a snapshot of another
#: format is never restored with defaults (tests/assistant/llm/test_session_checkpoint.py pins every one).
SNAPSHOT_FORMAT = 1
SNAPSHOT_KEYS = ("format", "conversation", "turn_no", "last_block", "free_notice_shown", "hint_asked", "correction",
                 "notes_sent", "known_paths", "turn_usage", "state", "pending")
SNAPSHOT_CONVERSATION_KEYS = ("id", "origin", "system_hash", "tools_hash", "usage", "messages")
SNAPSHOT_PENDING_KEYS = ("site", "tool_choice", "overflow_done", "history_done", "request_sha256", "body_sha256",
                         "est_input")
SNAPSHOT_CORRECTION_KEYS = ("factor", "recent")



# --- the checkpoint's plain data (Session.on_checkpoint / Session.restore) ----------------------------------------
def _canonical(data: object) -> str:
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _request_json(req: Request) -> dict:
    """*req* as plain data, for a backend without a request body of its own."""
    from flextool.assistant.store import message_to_json

    return {"system": list(req.system), "tools": [[t.name, t.description, t.input_schema] for t in req.tools],
            "messages": [message_to_json(m) for m in req.messages], "max_output_tokens": req.max_output_tokens,
            "tool_choice": req.tool_choice, "prefix_key": req.prefix_key, "cache": req.cache}


def _conversation_json(conv: Conversation) -> dict:
    from flextool.assistant.store import message_to_json

    return {"id": conv.id, "origin": list(conv.origin) if conv.origin is not None else None,
            "system_hash": conv.system_hash, "tools_hash": conv.tools_hash, "usage": dict(conv.usage),
            "messages": [message_to_json(m) for m in conv.messages]}


def _keys(value: object, keys: tuple[str, ...]) -> dict:
    """*value* as an object with exactly *keys*; else :class:`CheckpointMismatch` (another format)."""
    if not isinstance(value, dict) or set(value) != set(keys):
        raise CheckpointMismatch("format")
    return value


def _list(value: object) -> list:
    if not isinstance(value, list):
        raise CheckpointMismatch("format")
    return value


def _typed(value: object, kind: type | tuple[type, ...]) -> object:
    kinds = kind if isinstance(kind, tuple) else (kind,)
    if isinstance(value, bool) and bool not in kinds:
        raise CheckpointMismatch("format")
    if not isinstance(value, kinds):
        raise CheckpointMismatch("format")
    return value


def _choice(value: object, allowed: tuple[str, ...]) -> str:
    if value not in allowed:
        raise CheckpointMismatch("format")
    return str(value)


#: The keys :func:`~flextool.assistant.store.message_to_json` writes: always, and only when not the default.
_MESSAGE_ALWAYS = frozenset({"role", "text", "turn"})
_MESSAGE_OPTIONAL = frozenset({"tool_calls", "tool_call_id", "tool_name", "is_error", "provider_extra", "origin",
                               "compacted", "kind"})
_CALL_ALWAYS = frozenset({"id", "name", "arguments", "raw_arguments"})
_CALL_OPTIONAL = frozenset({"provider_extra"})


def _message_strict(value: object) -> Message:
    """A stored message of the checkpoint: the keys the chat format writes, no other (a field added to
    :class:`Message` later is another format)."""
    from flextool.assistant.store import message_from_json

    if not isinstance(value, dict) or not _MESSAGE_ALWAYS <= set(value) <= _MESSAGE_ALWAYS | _MESSAGE_OPTIONAL:
        raise CheckpointMismatch("format")
    for call in value.get("tool_calls") or []:
        if not isinstance(call, dict) or not _CALL_ALWAYS <= set(call) <= _CALL_ALWAYS | _CALL_OPTIONAL:
            raise CheckpointMismatch("format")
    return message_from_json(value)


_USAGE_KEYS = tuple(f.name for f in dataclasses.fields(Usage))
_CARRIED_KEYS = tuple(f.name for f in dataclasses.fields(_Carried))
_REQUEST_TOKENS_KEYS = tuple(f.name for f in dataclasses.fields(RequestTokens))


def _usage_from_json(value: object) -> Usage:
    return Usage(**_keys(value, _USAGE_KEYS))


def _carried_from_json(value: object) -> _Carried:
    d = _keys(value, _CARRIED_KEYS)
    return _Carried(_typed(d["label"], str), _typed(d["text"], str), _typed(d["ok"], bool), _typed(d["outcome"], str))


def _carried_list(value: object) -> list[_Carried]:
    return [_carried_from_json(c) for c in _list(value)]


def _request_tokens(value: object) -> RequestTokens:
    d = _keys(value, _REQUEST_TOKENS_KEYS)
    reported = d["reported"]
    return RequestTokens(_typed(d["text"], int), _typed(d["tools"], int),
                         None if reported is None else _typed(reported, int))


def _int(value: object) -> int:
    return _typed(value, int)


def _bool(value: object) -> bool:
    return _typed(value, bool)


def _text(value: object) -> str:
    return _typed(value, str)


#: Each :class:`_TurnState` field as plain data and back.  A field without an entry fails the checkpoint loudly.
_STATE_CODECS: dict[str, tuple[Callable[[object], object], Callable[[object], object]]] = {
    "calls": (int, _int),
    "total_calls": (int, _int),
    "limit_hit": (bool, _bool),
    "fit_notice": (bool, _bool),
    "requests": (lambda v: [dataclasses.asdict(r) for r in v], lambda v: [_request_tokens(r) for r in _list(v)]),
    "rounds": (int, _int),
    "part_rounds": (int, _int),
    "part": (int, _int),
    "carried": (lambda v: [dataclasses.asdict(c) for c in v], _carried_list),
    "ran": (list, lambda v: [_text(x) for x in _list(v)]),
    "outcomes": (dict, lambda v: {_text(k): _text(x) for k, x in _typed(v, dict).items()}),
    "seen": (sorted, lambda v: {_text(x) for x in _list(v)}),
    "tried": (lambda v: [dataclasses.asdict(c) for c in v], _carried_list),
    "repeated": (bool, _bool),
    "limit_reached": (bool, _bool),
    "final_text": (str, _text),
    "note_candidates": (lambda v: [dataclasses.asdict(c) for c in v], _carried_list),
}


def _state_json(state: _TurnState) -> dict:
    return {f.name: _STATE_CODECS[f.name][0](getattr(state, f.name)) for f in dataclasses.fields(_TurnState)}


def _state_from_json(value: object) -> _TurnState:
    names = tuple(f.name for f in dataclasses.fields(_TurnState))
    d = _keys(value, names)
    return _TurnState(**{name: _STATE_CODECS[name][1](d[name]) for name in names})

