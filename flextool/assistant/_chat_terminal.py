"""What the terminal chat says (plain English, no abbreviations, no links) and the terminal it says it in: the
streams, the line editor and the renderer of a turn's events."""
from __future__ import annotations

import json
import os
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TextIO

from flextool.assistant import prompt
from flextool.assistant.llm_adapter import (
    Continuing,
    Event,
    Notice,
    RetryWait,
    TextDelta,
    Thinking,
    ToolDone,
    ToolRunning,
    ToolWaiting,
    Waiting,
)
from flextool.cli._console import ask, let_ctrl_c_end_a_read


# --- what the chat says (plain English, no abbreviations, no links) -------------------------------------------------
#: The condensed welcome (the owner-approved window text, P2 §8.2, shortened for the terminal).
WELCOME = (
    "How the AI assistant works\n"
    "Starting this chat sends none of your data to an AI service: your data leaves this computer only when you "
    "send a question here. The assistant reads what it needs from your input data, results and run logs with "
    "read-only tools and gives advice; it cannot change your model.\n"
    "You need an account with an AI provider and its key, or an AI model running on this computer. Free plans "
    "work, but they limit how many questions you can send and often let the provider use your data for training; "
    "paid plans have higher limits and may more often let you limit how your data is used. Check the provider's "
    "current policies yourself. A model running on this computer keeps your data here, but it needs a powerful "
    "computer. Some models offered through programs on this computer still run elsewhere, such as Ollama's cloud "
    "models; FlexTool tells you when that happens.\n"
    "FlexTool picks the assistant level (basic, standard or advanced) from the model name and its context size; "
    "you can choose a lower level with --tier. Type /help for the commands."
)
HELP = (
    "Commands:\n"
    "  /help          this list\n"
    "  /new           start a new conversation\n"
    "  /new carry     start a new conversation with a short summary of this one\n"
    "  /retry         ask your last question again; its answer is replaced\n"
    "  /edit          change your last question and ask it again; its answer is replaced\n"
    "  /model NAME    use another model of this provider (/model alone lists them)\n"
    "  /provider      choose another provider\n"
    "  /privacy       where the data goes and the privacy settings sent with each request\n"
    "  /usage         the tokens used today and by month, provider and model\n"
    "  /context       what the assistant is told about your choices, and the model's context size\n"
    "  /welcome       how the assistant works\n"
    "  /save          keep this provider, model and level (and --free-tier) for the next start\n"
    "  /quit          leave (Ctrl-D or Ctrl-C at the prompt also leaves)\n"
    "End a line with \\ to continue the question on the next line. Ctrl-C stops an answer."
)
TEXTS: dict[str, str] = {
    "needs_terminal": "The interactive chat needs a terminal; use -q for a single question.",
    "no_provider": ("No AI provider is set up. Run flextool-assistant {project} once without -q to choose one."),
    "unknown_saved_provider": "The saved provider {preset} is not known to this FlexTool; choose one again.",
    "no_model": ("No model is chosen for {provider}. Add --model NAME; flextool-assistant --list-models --provider "
                 "{preset} lists the models."),
    "no_address": ("{provider} needs the address of the endpoint: add --base-url, for example "
                   "--base-url http://localhost:8000/v1."),
    "not_accepted": ("The data notice for {provider} at {endpoint} has not been accepted. Run once without -q, or "
                     "add --accept-data-notice."),
    "consent_question": "Type yes to send data to {provider}, anything else to stop: ",
    "nothing_sent": "Nothing was sent to {provider}.",
    "accepted_lasting": ("The data notice is accepted for {provider} at {endpoint}; it is asked again only when the "
                         "provider, the address, the proxy or the notice changes."),
    "accept_not_kept": "The acceptance could not be kept ({reason}); it holds for this session only.",
    "stopped": "Stopped.",
    "partial_not_sent": "The unfinished question was not sent.",
    "unknown_command": "There is no command {command}. Type /help for the commands.",
    "choose_provider": "Choose the AI service:",
    "choose_number": "Number (Enter to stop): ",
    "not_a_choice": "That is not one of the numbers.",
    "address": "Address of the endpoint [{default}]: ",
    "address_needed": "Address of the endpoint, for example http://localhost:8000/v1: ",
    "key_found": "Using the key from {source}.",
    "key_prompt": "Paste the key for {provider} (it is not shown): ",
    "key_prompt_optional": "Paste the key for {provider} (it is not shown; Enter for none): ",
    "key_needed": "{provider} needs a key; nothing was set up.",
    "key_stored": "The key is stored in {source}.",
    "key_file_question": "Type yes to store it there, anything else to use it for this session only: ",
    "key_session": "The key is used for this session only.",
    "key_removed": "The stored key for {provider} is removed.",
    "forget_question": "Remove the stored {provider} key? [y/N] ",
    "forget_kept": "The stored key for {provider} is kept.",
    "forget_terminal": ("Removing the stored key asks first, and there is no terminal to ask in; add --yes to "
                        "remove it without asking."),
    "yes_only_with_forget": "--yes goes with --forget-key.",
    "key_terminal": "Storing a key needs a terminal, so the key is never read from piped text.",
    "key_file_only_with_set": "--key-file goes with --set-key.",
    "key_not_needed": "{provider} needs no key.",
    "models_head": "Models of {provider}:",
    "hidden_models": "Not shown: {kinds}; add --all to list them.",
    "hidden_model": "Not shown: {kinds}; add --all to list it.",
    "hidden_pre-release": "{n} pre-releases",
    "hidden_pre-release_one": "1 pre-release",
    "hidden_alias": "{n} -latest aliases",
    "hidden_alias_one": "1 -latest alias",
    "hidden_older": "{n} older versions",
    "hidden_older_one": "1 older version",
    "hidden_not-chat": "{n} models that are not chat models",
    "hidden_not-chat_one": "1 model that is not a chat model",
    "hidden_unavailable": "{n} models a test found not available to your account",
    "hidden_unavailable_one": "1 model a test found not available to your account",
    "all_only_with_list": "--all goes with --list-models.",
    "testing": "Testing {model} of {provider}…",
    "model_choice": "Model (number or name; Enter to stop): ",
    "model_name": "Model name (Enter to stop): ",
    "no_models": "{provider} lists no models.",
    "save_question": "Type yes to use this provider and model also next time, anything else for this time only: ",
    "saved": "Saved: the chat starts with {provider} and {model} next time.",
    "save_failed": "The settings could not be saved: {reason}",
    "conversation_new": "A new conversation.",
    "conversation_carry": "A new conversation; your next question starts with a short summary of the last one.",
    "conversation_continued": "Continuing the conversation of {created} ({n} questions so far).",
    "conversation_missing": "There is no saved conversation {which}for this project; starting a new one.",
    "no_retry": "No question to ask again.",
    "no_edit": "No question to edit.",
    "asking_again": "Asking again: {question}",
    "edit_line": "Change the question and press Enter; an empty line keeps the question and its answer.",
    "edit_copy": ("Your last question is below. Type or paste it with your changes; an empty line keeps the "
                  "question and its answer."),
    "edit_kept": "Nothing changed: the question and its answer are kept.",
    "model_switched": "The next question goes to {model}.",
    "provider_switched": "The next question goes to {provider}, model {model}.",
    "give_provider": "Give the provider with --provider, one of: {ids}.",
    "tier_not_allowed": ("The level {level} is not available for this model, so nothing was sent. {why} Levels it "
                         "allows: {allowed}."),
}
#: The parts of the banner.
BANNER = "FlexTool assistant · project {project}"
BANNER_MODEL = "Model {model} · {key}"
BANNER_FREE = "Free plan: on, so each question uses fewer steps."
#: The level line of the banner; *why* is the reason the model is at its level, or :data:`LEVEL_CHOSEN`.
LEVEL_LINE = "Level: {level} ({why})"
LEVEL_CHOSEN = "chosen; the automatic level for this model is {automatic}"
BANNER_SENT = "Sent with every request: {reports}."
BANNER_END = "Type /help for the commands and /quit to leave."
WAITING = "Waiting for the model ({seconds} s) — Ctrl-C stops"
THINKING = "thinking…"
TOOL_WAITING = "· {name} waits for another tool call to finish"
PRIVACY_NONE = "Sent with every request: no privacy setting (this service has none per request)."
PRIVACY_ACCOUNT = "Set in your provider account (FlexTool cannot set these):"
#: What /privacy says of the context block's model facts (sent with each question that has a scenario).
PRIVACY_FACTS = ("With each question about a scenario (--scenario) the assistant is also sent its model facts: the "
                 "names of its solves, periods, forecast branches and timesets, its time steps, and the run folder "
                 "name and state of its latest run, with that run's error message.")
CONTEXT_LINE = ("Context: {window} tokens ({source}); tool results up to {chars} characters; earlier results "
                "shortened every {every}.")
#: The longest /context waits for a tool call to finish before it shows the block without the model facts.
SHOW_CONTEXT_LOCK_WAIT = 5.0
CONTEXT_NOT_YET = "Context: not known yet (FlexTool checks it before the first question)."
#: Where the context size of :data:`CONTEXT_LINE` came from (``Budget.window_source``).
WINDOW_SOURCES: dict[str, str] = {
    "loaded": "as the model is loaded on its server",
    "model": "as the provider reports it for this model",
    "model_list": "from the provider's model list",
    "assumed": "assumed: this service does not report it",
}
#: ``--free-tier`` -> the setting (``None``: automatic).
FREE_TIER_FLAG: dict[str, bool | None] = {"on": True, "off": False, "auto": None}

LEVEL_NAMES: dict[str, str] = {internal: name for name, internal in prompt.LEVELS.items()}
ARGS_MAX = 80


# --- the terminal -----------------------------------------------------------------------------------------------
def _isatty(stream: Any) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError, OSError):
        return False


def enable_windows_colour() -> bool:
    """Turn on the escape sequences of a Windows console (virtual-terminal mode); ``False`` when it cannot be."""
    if os.name != "nt":
        return True
    try:
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.GetStdHandle(-11)                 # STD_OUTPUT_HANDLE
        mode = ctypes.c_ulong()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))     # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except (AttributeError, OSError):
        return False


@dataclass
class Terminal:
    """The streams of the chat.  *interrupt* is a second way to press Ctrl-C (tests set it); *secret_reader*
    replaces :func:`getpass.getpass`."""

    stdin: TextIO
    stdout: TextIO
    stderr: TextIO
    color: bool = False
    interrupt: threading.Event = field(default_factory=threading.Event)
    secret_reader: Callable[[str], str | None] | None = None

    @classmethod
    def real(cls, *, no_color: bool) -> Terminal:
        for stream in (sys.stdout, sys.stderr):
            reconfigure = getattr(stream, "reconfigure", None)
            if reconfigure is not None:
                reconfigure(encoding="utf-8", errors="replace")
        color = not no_color and _isatty(sys.stdout) and enable_windows_colour()
        return cls(sys.stdin, sys.stdout, sys.stderr, color=color)

    @property
    def interactive(self) -> bool:
        return _isatty(self.stdin)

    def _is_console(self) -> bool:
        return self.stdin is sys.stdin and self.stdout is sys.stdout and self.interactive

    def read_line(self, text: str) -> str | None:
        """One line typed after *text*; ``None`` at the end of the input.  Ctrl-C raises KeyboardInterrupt."""
        if self._is_console():
            try:
                return ask(text)
            except EOFError:
                return None
        self.stdout.write(text)
        self.stdout.flush()
        line = self.stdin.readline()
        if line == "":
            return None
        return line.rstrip("\r\n")

    def secret(self, text: str) -> str | None:
        """A line typed without echo (a key)."""
        if self.secret_reader is not None:
            return self.secret_reader(text)
        import getpass

        let_ctrl_c_end_a_read()
        try:
            return getpass.getpass(text)
        except EOFError:
            return None

    def say(self, text: str, *, err: bool = False) -> None:
        stream = self.stderr if err else self.stdout
        stream.write(text + "\n")
        stream.flush()


def line_editor() -> Any | None:
    """GNU readline, imported only when asked (importing it changes how :func:`input` reads); ``None`` without it
    or with libedit (macOS), whose startup hook does not put text on the line the same way."""
    try:
        import readline
    except ImportError:
        return None
    if getattr(readline, "backend", "readline") == "editline" or "libedit" in (readline.__doc__ or ""):
        return None
    if not (hasattr(readline, "set_startup_hook") and hasattr(readline, "insert_text")):
        return None
    return readline


def _dim(text: str, color: bool) -> str:
    return f"\033[2m{text}\033[0m" if color else text


def args_text(arguments: str) -> str:
    """A tool call's arguments as ``key="value"`` pairs, at most :data:`ARGS_MAX` characters."""
    from flextool.assistant.caps import cap_text

    try:
        value = json.loads(arguments) if arguments else {}
    except ValueError:
        value = None
    if isinstance(value, dict):
        text = " ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in value.items())
    else:
        text = " ".join(arguments.split())
    return cap_text(text, ARGS_MAX)


def _seconds(value: float) -> str:
    return f"{value:.1f} s"


class Renderer:
    """Shows the events of a turn.  The answer streams to stdout (in ``-q`` only the final answer, at the end);
    tool lines, waits and notices are dim lines on stdout in the REPL and plain lines on stderr in ``-q``.  On a
    terminal, waits and running tools are one line that is rewritten; elsewhere each kind is written once."""

    def __init__(self, term: Terminal, *, quiet: bool) -> None:
        self.term = term
        self.quiet = quiet
        self.info = term.stderr if quiet else term.stdout
        self.color = term.color and not quiet
        self.rewrite = _isatty(self.info)
        self._lock = threading.Lock()
        self._transient = False
        self._last_kind: object = None
        self._open_line = False

    def _clear(self) -> None:
        if self._transient:
            self.info.write("\r\033[K")
            self._transient = False

    def _end_answer_line(self) -> None:
        if self._open_line:
            self.term.stdout.write("\n")
            self._open_line = False

    def _line(self, text: str) -> None:
        self._clear()
        if not self.quiet:
            self._end_answer_line()
        self.info.write(_dim(text, self.color) + "\n")
        self.info.flush()
        self._last_kind = None

    def _passing(self, kind: object, text: str) -> None:
        if self.rewrite:
            if not self.quiet:
                self._end_answer_line()
            self.info.write("\r\033[K" + _dim(text, self.color))
            self.info.flush()
            self._transient = True
        elif kind != self._last_kind:
            self._line(text)
        self._last_kind = kind

    def event(self, ev: Event) -> None:
        with self._lock:
            if isinstance(ev, TextDelta):
                if self.quiet or not ev.text:
                    return
                self._clear()
                self.term.stdout.write(ev.text)
                self.term.stdout.flush()
                self._open_line = not ev.text.endswith("\n")
            elif isinstance(ev, Thinking):
                self._passing("thinking", THINKING)
            elif isinstance(ev, Waiting):
                self._passing("waiting", WAITING.format(seconds=ev.seconds))
            elif isinstance(ev, RetryWait):
                self._passing(("retry", ev.attempt), ev.reason)
            elif isinstance(ev, ToolRunning):
                if self.rewrite:            # elsewhere the line of the finished call is enough
                    self._passing(("tool", ev.name), f"· {ev.name} {args_text(ev.args_preview)}…")
            elif isinstance(ev, ToolWaiting):
                self._passing(("tool wait", ev.name), TOOL_WAITING.format(name=ev.name))
            elif isinstance(ev, ToolDone):
                outcome = ev.summary if ev.ok else f"failed: {ev.summary}"
                self._line(f"· {ev.name} {args_text(ev.arguments)} → {outcome} ({_seconds(ev.seconds)})")
            elif isinstance(ev, Notice):
                self._line(ev.text)
            elif isinstance(ev, Continuing):
                from flextool.assistant.session import continuing_text

                self._line(continuing_text(ev.part, ev.of))

    def note(self, text: str) -> None:
        """A line of the chat itself (not of the model)."""
        with self._lock:
            self._line(text)

    def message(self, text: str) -> None:
        """An error or a stop: on stderr, after the answer so far."""
        with self._lock:
            self._clear()
            self._end_answer_line()
            self.term.stdout.flush()
            self.term.stderr.write(text + "\n")
            self.term.stderr.flush()
            self._last_kind = None

    def finish(self) -> None:
        """The end of an answer: the streamed line closed."""
        with self._lock:
            self._clear()
            self._end_answer_line()
            self.term.stdout.flush()

