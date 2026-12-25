"""The conversation's history: the continuation note and its ``Keep:`` line, the earlier answers a request
carries, the `/new carry` summary, repairing a history for every provider, and asking a question again (item 220)."""
from __future__ import annotations

import dataclasses
import re
from typing import Literal

from flextool.assistant import caps as caps_module
from flextool.assistant import prompt
from flextool.assistant.llm_adapter import (
    ANTHROPIC_BLOCKS_KEY,
    Message,
)
from flextool.assistant._session_data import (
    CONTROL_KINDS,
    SESSION_MESSAGES,
    SUMMARY_ANSWER_MAX,
    SUMMARY_MAX,
    normalise_tool_name,
)


#: The note's last line naming the tool results to keep (``Keep: 1, 3`` / ``Keep: none``; Markdown bold allowed).
_KEEP_LINE = re.compile(r"^[\s*_]*keep[\s*_]*:(.*)$", re.IGNORECASE)


def continuing_text(part: int, of: int) -> str:
    """The front ends' line when a question goes on with a fresh context."""
    return SESSION_MESSAGES["continuing"].format(part=part, of=of)


def continuation_part(m: Message) -> tuple[int, int] | None:
    """(part, of) of a stored first message of a fresh context, else ``None`` (for a reopened chat)."""
    if m.kind != "continuation":
        return None
    found = re.search(r"part (\d+) of (\d+)", m.text)
    return (int(found.group(1)), int(found.group(2))) if found else None


def parse_note(text: str) -> tuple[str, list[int] | None]:
    """The model's note without its ``Keep:`` line, and the numbers that line names (``[]`` for "none",
    ``None`` when there is no such line)."""
    lines = text.rstrip().splitlines()
    for i in range(len(lines) - 1, -1, -1):
        found = _KEEP_LINE.match(lines[i].strip())
        if found:
            value = found.group(1)
            numbers = [int(n) for n in re.findall(r"\d+", value)]
            keep = numbers if numbers else ([] if "none" in value.lower() else None)
            return "\n".join(lines[:i] + lines[i + 1:]).strip(), keep
        if lines[i].strip():
            break
    return text.strip(), None


#: The value of a leaked ``Keep:`` line: result numbers or "none" only (a sentence such as "Keep: in mind …" is not one).
_KEEP_VALUE = re.compile(r"^[\s*_]*(none|\d+(\s*,\s*\d+)*)[\s.*_]*$", re.IGNORECASE)


def is_keep_line(line: str) -> bool:
    """Whether *line* is a note's ``Keep: 1, 3`` / ``Keep: none`` line (Markdown bold allowed)."""
    found = _KEEP_LINE.match(line.strip())
    return found is not None and _KEEP_VALUE.match(found.group(1)) is not None


def without_keep_line(text: str) -> str:
    """*text* without a last line that is a note's ``Keep:`` line (:func:`is_keep_line`, :func:`parse_note`), as a
    model leaks it into its answer after a note request; *text* itself when there is none or nothing else."""
    lines = text.rstrip().splitlines()
    if not lines or not is_keep_line(lines[-1]):
        return text
    stripped, _keep = parse_note(text)
    return stripped if stripped else text


#: A start of a ``Keep:`` line (:func:`may_become_keep_line`): "K" … "keep", then ":" and a start of numbers / "none".
_KEEP_START = re.compile(r"^[\s*_]*(k(e(e(p([\s*_]*(:[\s*_]*(n(o(n(e)?)?)?|\d+(\s*,\s*\d*)*)?[\s.*_]*)?)?)?)?)?)$",
                         re.IGNORECASE)


def may_become_keep_line(line: str) -> bool:
    """Whether *line*, the last line of an answer still arriving, is or may still become a ``Keep:`` line that
    :func:`without_keep_line` leaves out: the chat window holds it back until the answer goes on or ends."""
    return bool(line.strip()) and _KEEP_START.match(line.strip()) is not None


def _answer_without_keep_line(message: Message) -> Message:
    """*message* (an answer) without a leaked ``Keep:`` line: in its text and in its Anthropic text block, which is
    replayed instead of the text."""
    text = without_keep_line(message.text)
    if text == message.text:
        return message
    extra = dict(message.provider_extra)
    blocks = extra.get(ANTHROPIC_BLOCKS_KEY)
    if isinstance(blocks, list):
        blocks = [dict(b) if isinstance(b, dict) else b for b in blocks]
        for block in reversed(blocks):
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                block["text"] = without_keep_line(block["text"])
                break
        extra[ANTHROPIC_BLOCKS_KEY] = blocks
    return dataclasses.replace(message, text=text, provider_extra=extra)


def _answer(messages: list[Message]) -> Message | None:
    """The answer among the *messages* of one question: the last text the model wrote, its working notes apart.
    ``None`` when there is none, also when the question reached its limit and the model wrote nothing after it was
    asked to answer: an earlier "Let me look." is no answer."""
    for m in reversed(messages):
        if m.kind == "limit":
            return None
        if m.role == "assistant" and m.kind != "note" and m.text.strip():
            return m
    return None


def answers_history(messages: list[Message], turns: int | None) -> tuple[list[Message], str]:
    """Earlier questions with their final answers as plain text (P3 §4.7): one user and one assistant message per
    answered question, the question as stored (with its context block, if it had one), without tool calls or
    provider data; the last *turns* of them (``None``: all).  A question without an answer goes with the next one;
    the second value is the text of the last ones (to put before the current question), else empty."""
    pairs: list[tuple[str, Message]] = []
    pending = ""
    groups: dict[int, list[Message]] = {}
    for m in messages:
        groups.setdefault(m.turn, []).append(m)
    for turn, group in groups.items():
        asked = [m.text for m in group if m.role == "user" and m.kind not in CONTROL_KINDS]
        question = "\n\n".join(q for q in [pending, *asked] if q.strip())
        answer = _answer(group)
        if answer is None:
            pending = question
            continue
        pending = ""
        pairs.append((question, Message("assistant", answer.text, origin=answer.origin, turn=turn)))
    if turns is not None:
        pairs = pairs[-turns:] if turns > 0 else []
    out: list[Message] = []
    for question, answer in pairs:
        out += [Message("user", question or SESSION_MESSAGES["question_not_shown"], turn=answer.turn), answer]
    return out, pending


def carry_summary(messages: list[Message]) -> str:
    """The seed of `/new carry`: each earlier question and the first characters of its final answer, made here
    without a request."""
    lines = [SESSION_MESSAGES["summary_head"]]
    asked = [i for i, m in enumerate(messages) if m.role == "user" and m.kind not in CONTROL_KINDS]
    for start, end in zip(asked, [*asked[1:], len(messages)]):
        lines.append(f"Question: {prompt.strip_context_block(messages[start].text).strip()}")
        answer = _answer(messages[start:end])
        if answer is not None:
            lines.append(f"Answer: {caps_module.cap_text(answer.text.strip(), SUMMARY_ANSWER_MAX)}")
    return caps_module.cap_text("\n".join(lines), SUMMARY_MAX)


def repair_history(messages: list[Message]) -> bool:
    """Make *messages* a history every provider accepts: each tool call answered once, right after its call and
    in call order (a missing result becomes "Stopped by the user."), no result without its call.  Changes the
    list in place; returns whether anything changed."""
    out: list[Message] = []
    changed = False
    i = 0
    while i < len(messages):
        m = messages[i]
        if m.role == "tool":
            changed = True                  # a result without its call
            i += 1
            continue
        out.append(m)
        i += 1
        if m.role != "assistant" or not m.tool_calls:
            continue
        results: dict[str, Message] = {}
        start = i
        while i < len(messages) and messages[i].role == "tool":
            results.setdefault(messages[i].tool_call_id or "", messages[i])
            i += 1
        expected = [c.id for c in m.tool_calls]
        found = [r.tool_call_id for r in messages[start:i]]
        if found != expected:
            changed = True
        for call in m.tool_calls:
            result = results.get(call.id)
            if result is None:
                result = Message("tool", SESSION_MESSAGES["stopped"], tool_call_id=call.id,
                                 tool_name=normalise_tool_name(call.name), is_error=True, turn=m.turn)
            out.append(result)
    if changed:
        messages[:] = out
    return changed


# --- asking a question again (item 220) -------------------------------------------------------------------------
class RewindRefused(ValueError):
    """A question that cannot be asked again here; *reason* is ``"checkpoint"`` (a restored checkpoint waits for
    :meth:`Session.resume_turn`) or ``"unknown"`` (no question of that number in the chat)."""

    def __init__(self, reason: Literal["checkpoint", "unknown"], turn: int) -> None:
        super().__init__(REWIND_REFUSALS[reason].format(turn=turn))
        self.reason = reason
        self.turn = turn


#: Why :class:`RewindRefused` (for the log and the front ends' fallback; the window says it in its own words).
REWIND_REFUSALS = {
    "checkpoint": "Question {turn} cannot be asked again while a saved request waits to be sent.",
    "unknown": "This chat has no question {turn}.",
}


def next_turn(messages: list[Message], rewind: int | None = None) -> int:
    """The number the next question gets, exactly as :meth:`Session.run_turn` numbers it: the session's own
    messages left unanswered at the end are dropped; a question without an answer at the end is asked again with
    the next one under its number; else one more than the highest.  With *rewind*, after the questions from
    *rewind* on are dropped (:func:`rewind`)."""
    msgs = list(messages)
    if rewind is not None:
        msgs = msgs[:_rewind_start(msgs, rewind)]
    while msgs and msgs[-1].role == "user" and msgs[-1].kind in CONTROL_KINDS:
        msgs.pop()
    last = msgs[-1] if msgs else None
    if last is not None and last.role == "user" and last.turn:
        return last.turn
    return max((m.turn for m in msgs), default=0) + 1


def _rewind_start(messages: list[Message], turn: int) -> int:
    """The index of the first message of question *turn* and later (the end when there is none)."""
    return next((i for i, m in enumerate(messages) if m.turn >= turn), len(messages))


def _question_message(messages: list[Message], turn: int) -> Message:
    """The stored question of *turn* (its first message); :class:`RewindRefused` when there is none."""
    if turn >= 1:
        first = next((m for m in messages if m.turn == turn), None)
        if first is not None and first.role == "user" and first.kind not in CONTROL_KINDS:
            return first
    raise RewindRefused("unknown", turn)


def _question_parts(messages: list[Message], turn: int, seed: str | None) -> tuple[str, bool]:
    """(the question of *turn* as the user typed it, whether it started with *seed*)."""
    text = prompt.remove_context_blocks(_question_message(messages, turn).text)
    if seed and text.startswith(f"{seed}\n\n"):
        return text[len(seed) + 2:], True
    return text, False


def question_text(messages: list[Message], turn: int, seed: str | None = None) -> str:
    """The stored question of *turn* without its context blocks (a question merged with an unanswered one keeps
    both questions' text) and without *seed* (the summary a new chat's first question started with, removed only
    when the text starts with it and a blank line).  :class:`RewindRefused` when the chat has no such question."""
    return _question_parts(messages, turn, seed)[0]


def rewind(messages: list[Message], turn: int, seed: str | None = None) -> str:
    """Delete the messages of question *turn* and every later one from *messages* (in place; their provider data
    goes with them, the messages kept are not changed) and return the question as :func:`question_text` gives it.
    :class:`RewindRefused` (and nothing deleted) when the chat has no such question."""
    text = question_text(messages, turn, seed)
    del messages[_rewind_start(messages, turn):]
    return text

