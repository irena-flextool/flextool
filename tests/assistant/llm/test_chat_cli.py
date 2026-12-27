"""The chat in the terminal.

``chat_cli.main`` runs in this process with scripted input (a stdin that says it is a terminal, or one that does
not) and :class:`FakeBackend` from the backend factory, so each test sees exactly what reached the model.  The data
notice: ``-q`` without an acceptance exits 3 and sends nothing; ``--accept-data-notice`` is lasting; another
endpoint, a proxy and a model that Ollama forwards to its cloud ask again; an endpoint on this computer asks
nothing.  The welcome is shown once and never in ``-q``; in ``-q`` stdout holds only the answer; a chat whose
input is not a terminal exits 2; Ctrl-C while a real backend waits for the first byte of a loopback server returns
within a second; Ctrl-C at a prompt inside a question or a command never escapes as a traceback and stops a
running turn; Ctrl-D on a continuation line sends nothing.  One test runs the installed ``flextool-assistant`` command against a loopback server.
"""
from __future__ import annotations

import io
import json
import re
import os
import subprocess
import sys
import sysconfig
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from flextool.assistant import chat_cli, endpoint, registry
from flextool.assistant.chat_cli import WELCOME, Terminal
from flextool.assistant.llm_adapter import Message, ModelEntry, Reply, ToolCall, Usage
from flextool.assistant.registry import make_tool
from flextool.assistant.session import TurnWorker
from flextool.assistant.settings import load_settings
from tests.assistant.llm.fake_backend import FakeBackend
from tests.assistant.llm.local_server import FakeServer, start_serving
from tests.assistant.llm.wire import openai_sse

REMOTE = "https://llm.example.test/v1"
USAGE = Usage(120, 0, 0, 15)
NOT_ACCEPTED = ("The data notice for Custom endpoint at llm.example.test has not been accepted. Run once without "
                "-q, or add --accept-data-notice.")
NOTICE_START = ("Your questions, the case data the assistant reads (input parameters, results, logs) and the names "
                "of your project and scenarios are sent to Custom endpoint at llm.example.test.")
WELCOME_HEAD = "How the AI assistant works"
PROXY_VARIABLES = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY",
                   "no_proxy")


# --- the terminal and the model -----------------------------------------------------------------------------------
class TtyInput(io.StringIO):
    def isatty(self) -> bool:
        return True


def terminal(lines: list[str] = (), *, tty: bool = True) -> Terminal:
    """A terminal whose input is *lines*; a key typed without echo is read from the same lines."""
    text = "".join(line + "\n" for line in lines)
    term = Terminal(TtyInput(text) if tty else io.StringIO(text), io.StringIO(), io.StringIO())

    def secret(prompt: str) -> str | None:
        term.stdout.write(prompt)
        line = term.stdin.readline()
        return None if line == "" else line.rstrip("\n")

    term.secret_reader = secret
    return term


def say(text: str) -> Reply:
    return Reply(Message("assistant", text), "end", None, USAGE)


def echo_call(text: str, *, before: str = "") -> Reply:
    call = ToolCall(f"call{text}", "echo", {"text": text}, json.dumps({"text": text}))
    return Reply(Message("assistant", before, tool_calls=[call]), "tools", None, USAGE)


class Models:
    """The backend factory: every backend the chat builds is a :class:`FakeBackend` taking its replies from one
    script, and is kept (with its connection) for the checks."""

    def __init__(self, script: list[object], fake_backends: list[FakeBackend], models: list[ModelEntry] = ()) -> None:
        self.script = script
        self.made: list[FakeBackend] = []
        self.connections: list = []
        self.models = list(models)
        self._registry = fake_backends

    def __call__(self, preset, conn):
        backend = FakeBackend(self.script, origin=(preset.id, conn.base_url, conn.model), models=self.models)
        backend.script = self.script            # one script shared by every backend of the run
        self.made.append(backend)
        self.connections.append(conn)
        self._registry.append(backend)
        return backend

    @property
    def requests(self) -> list:
        return [r for b in self.made for r in b.requests]


@pytest.fixture
def echo_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model's only tool is ``echo``."""
    props = {"text": {"type": "string", "description": "a text"}}
    tool = make_tool(name="echo", title="echo", description="The echo tool.", properties=props,
                     handler=lambda _ctx, args: {"items": [args.get("text", "")]}, area="orientation",
                     small_tier=True)
    monkeypatch.setattr(registry, "_tools", {"echo": tool})


@pytest.fixture(autouse=True)
def no_proxy_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    folder = tmp_path / "Chat project"
    folder.mkdir()
    return folder


def remote(project: Path, *extra: str, url: str = REMOTE) -> list[str]:
    return ["--project-path", str(project), "--provider", "openai_compatible", "--base-url", url,
            "--model", "example-model", *extra]


def acks(config: Path) -> list[dict]:
    path = config / "acknowledgements.json"
    return json.loads(path.read_text(encoding="utf-8")).get("acks", []) if path.exists() else []


# --- the data notice ----------------------------------------------------------------------------------------------
def test_q_without_an_accepted_notice_exits_3_and_sends_nothing(project, fake_backends, echo_tool):
    models = Models([say("never")], fake_backends)
    term = terminal()
    assert chat_cli.main(remote(project, "-q", "What is it?"), backend_factory=models, terminal=term) == 3
    assert models.made == []
    assert term.stdout.getvalue() == ""
    assert NOT_ACCEPTED in term.stderr.getvalue()


def test_accept_data_notice_is_lasting(project, fake_backends, echo_tool, user_config_in_tmp):
    models = Models([say("Answer one."), say("Answer two.")], fake_backends)
    first = terminal()
    assert chat_cli.main(remote(project, "-q", "One?", "--accept-data-notice"), backend_factory=models,
                         terminal=first) == 0
    assert first.stdout.getvalue() == "Answer one.\n"
    err = first.stderr.getvalue()
    assert NOTICE_START in err and "Data goes to: Custom endpoint (llm.example.test)." in err
    assert "it is asked again only when the provider, the address, the proxy or the notice changes" in err
    [ack] = acks(user_config_in_tmp)
    assert (ack["preset"], ack["endpoint"], ack["proxy"], ack["forwarded_to"]) == (
        "openai_compatible", "https://llm.example.test/v1", None, None)
    assert ack["notice"] == endpoint.NOTICE_HASH and ack["at"].endswith("Z")
    second = terminal()
    assert chat_cli.main(remote(project, "-q", "Two?"), backend_factory=models, terminal=second) == 0
    assert second.stdout.getvalue() == "Answer two.\n"
    assert NOTICE_START not in second.stderr.getvalue()


def test_an_acceptance_in_the_flextool_window_covers_the_terminal(project, fake_backends, echo_tool,
                                                                   user_config_in_tmp):
    """The window accepts the notice under the same key from its saved settings."""
    from flextool.assistant.settings import ProviderSettings, Settings

    saved = Settings(provider=ProviderSettings(preset="openai_compatible", base_url=REMOTE, model="example-model"))
    route = endpoint.route_from_settings(saved)
    key = endpoint.consent_key("openai_compatible", REMOTE, route)
    assert endpoint.needs_consent(key)
    endpoint.record_consent(key)
    models = Models([say("Answer.")], fake_backends)
    term = terminal()
    assert chat_cli.main(remote(project, "-q", "Q?"), backend_factory=models, terminal=term) == 0
    assert term.stdout.getvalue() == "Answer.\n"
    assert NOTICE_START not in term.stderr.getvalue()
    assert len(acks(user_config_in_tmp)) == 1


def test_another_endpoint_or_a_proxy_asks_again(project, fake_backends, echo_tool, monkeypatch):
    models = Models([say("ok")], fake_backends)
    assert chat_cli.main(remote(project, "-q", "Q", "--accept-data-notice"), backend_factory=models,
                         terminal=terminal()) == 0
    other = terminal()
    assert chat_cli.main(remote(project, "-q", "Q", url="https://other.example.test/v1"), backend_factory=models,
                         terminal=other) == 3
    assert "The data notice for Custom endpoint at other.example.test has not been accepted." in other.stderr.getvalue()
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.test:3128")
    proxied = terminal()
    assert chat_cli.main(remote(project, "-q", "Q"), backend_factory=models, terminal=proxied) == 3
    assert NOT_ACCEPTED in proxied.stderr.getvalue()
    assert len(models.made) == 1                            # nothing was sent on the new routes


def test_the_notice_names_the_proxy(project, fake_backends, echo_tool, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.test:3128")
    models = Models([say("ok")], fake_backends)
    term = terminal()
    assert chat_cli.main(remote(project, "-q", "Q", "--accept-data-notice"), backend_factory=models,
                         terminal=term) == 0
    err = term.stderr.getvalue()
    assert ("Your network settings send this data through the proxy proxy.example.test, which can also see it."
            in err)
    assert "Data goes to: Custom endpoint (llm.example.test). It is sent through the proxy proxy.example.test." in err


@pytest.fixture
def ollama() -> Iterator[FakeServer]:
    server = FakeServer()
    yield server
    server.close()


def _ollama_routes(server: FakeServer, model: str, show_extra: dict | None = None) -> list[str]:
    server.routes[("POST", "/api/show")] = (200, {"capabilities": ["completion", "tools"],
                                                  "model_info": {"general.architecture": "qwen3",
                                                                 "qwen3.context_length": 65536},
                                                  **(show_extra or {})})
    server.routes[("POST", "/api/generate")] = (200, {"model": model, "done": True})
    server.routes[("GET", "/api/ps")] = (200, {"models": [{"name": model, "model": model, "size": 10,
                                                           "size_vram": 10, "context_length": 65536}]})
    return ["--provider", "ollama", "--base-url", f"http://127.0.0.1:{server.port}/v1", "--model", model]


def test_a_model_ollama_forwards_to_its_cloud_asks_for_the_notice(project, fake_backends, echo_tool, ollama):
    flags = _ollama_routes(ollama, "gpt-oss:120b", {"remote_host": "https://ollama.com:443",
                                                    "remote_model": "gpt-oss:120b"})
    models = Models([say("from the cloud")], fake_backends)
    term = terminal()
    assert chat_cli.main(["--project-path", str(project), *flags, "-q", "Q"], backend_factory=models,
                         terminal=term) == 3
    err = term.stderr.getvalue()
    assert "Data goes to: Ollama cloud (ollama.com), forwarded by Ollama on this computer." in err
    assert ("The data notice for Ollama cloud at ollama.com has not been accepted. Run once without -q, or add "
            "--accept-data-notice.") in err
    assert models.made == [] and "/api/generate" not in ollama.paths       # nothing loaded, nothing sent


def test_a_model_on_this_computer_needs_no_notice(project, fake_backends, echo_tool, ollama):
    flags = _ollama_routes(ollama, "qwen3:14b")
    models = Models([say("from here")], fake_backends)
    term = terminal()
    assert chat_cli.main(["--project-path", str(project), *flags, "-q", "Q"], backend_factory=models,
                         terminal=term) == 0
    assert term.stdout.getvalue() == "from here\n"
    assert models.connections[0].route.kind == "loopback"


# --- the welcome, the output streams, the terminal ----------------------------------------------------------------
def test_welcome_once_and_never_in_q(project, fake_backends, echo_tool):
    models = Models([say("ok")], fake_backends)
    quiet = terminal()
    assert chat_cli.main(remote(project, "-q", "Q", "--accept-data-notice"), backend_factory=models,
                         terminal=quiet) == 0
    assert WELCOME_HEAD not in quiet.stdout.getvalue() + quiet.stderr.getvalue()
    assert not endpoint.welcome_seen()
    first = terminal(["/quit"])
    assert chat_cli.main(remote(project), backend_factory=models, terminal=first) == 0
    assert first.stdout.getvalue().startswith(WELCOME + "\n")
    assert endpoint.welcome_seen()
    again = terminal(["/welcome", "/quit"])
    assert chat_cli.main(remote(project), backend_factory=models, terminal=again) == 0
    assert again.stdout.getvalue().count(WELCOME_HEAD) == 1           # only the one /welcome asked for
    assert len(models.made) == 1                                       # starting the chat sent nothing


def test_q_stdout_holds_only_the_answer(project, fake_backends, echo_tool):
    models = Models([echo_call("a", before="Let me look."), say("The answer.")], fake_backends)
    term = terminal()
    assert chat_cli.main(remote(project, "-q", "Q", "--accept-data-notice"), backend_factory=models,
                         terminal=term) == 0
    assert term.stdout.getvalue() == "The answer.\n"
    err = term.stderr.getvalue()
    assert '· echo text="a" → 1 items (' in err
    assert "tokens 240 in · 30 out · conversation 240 in · 30 out" in err
    assert len(models.requests) == 2


def test_q_with_a_provider_error_exits_1(project, fake_backends, echo_tool):
    from flextool.assistant.llm_errors import ErrorContext, QuotaExhausted, make_error

    err = make_error(QuotaExhausted, "quota", ErrorContext(provider="Custom endpoint"))
    models = Models([err], fake_backends)
    term = terminal()
    assert chat_cli.main(remote(project, "-q", "Q", "--accept-data-notice"), backend_factory=models,
                         terminal=term) == 1
    assert term.stdout.getvalue() == ""
    assert "Your Custom endpoint quota is used up for now." in term.stderr.getvalue()


def test_q_with_an_unexpected_fault_exits_1_and_does_not_wait(project, fake_backends, echo_tool):
    """An exception that is not a model error (a bug, a failing save) ends the question with the internal-fault
    message; the terminal does not wait for an answer that never comes."""
    import threading

    def boom(_req):
        raise RuntimeError("boom")

    models = Models([boom], fake_backends)
    term = terminal()
    box: dict = {}
    thread = threading.Thread(target=lambda: box.setdefault("code", chat_cli.main(
        remote(project, "-q", "Q", "--accept-data-notice"), backend_factory=models, terminal=term)), daemon=True)
    thread.start()
    thread.join(20)
    assert not thread.is_alive(), "the terminal chat waits forever"
    assert box["code"] == 1
    assert "The assistant stopped because of an internal fault (RuntimeError). Please report it." in \
        term.stderr.getvalue()


def test_the_interactive_chat_needs_a_terminal(project, fake_backends):
    models = Models([], fake_backends)
    term = terminal(["yes", "Q"], tty=False)
    assert chat_cli.main(remote(project), backend_factory=models, terminal=term) == 2
    assert term.stderr.getvalue().strip() == "The interactive chat needs a terminal; use -q for a single question."
    assert models.made == [] and not endpoint.welcome_seen()


def test_q_without_a_provider_exits_2(project, fake_backends):
    term = terminal()
    assert chat_cli.main(["--project-path", str(project), "-q", "Q"], terminal=term) == 2
    assert term.stderr.getvalue().strip() == (
        f"No AI provider is set up. Run flextool-assistant --project-path {project} once without -q to choose one.")


# --- the interactive chat -----------------------------------------------------------------------------------------
def test_repl_asks_for_the_notice_before_the_first_question(project, fake_backends, echo_tool, user_config_in_tmp):
    models = Models([say("Streamed answer.")], fake_backends)
    term = terminal(["What is it?", "yes", "/quit"])
    assert chat_cli.main(remote(project), backend_factory=models, terminal=term) == 0
    out = term.stdout.getvalue()
    assert out.index(NOTICE_START) < out.index("Type yes to send data to Custom endpoint, anything else to stop: ")
    assert "Streamed answer.\n" in out and "tokens 120 in · 15 out" in out
    assert len(acks(user_config_in_tmp)) == 1
    assert [m.role for m in models.requests[0].messages] == ["user"]


def test_repl_anything_but_yes_sends_nothing(project, fake_backends, echo_tool, user_config_in_tmp):
    models = Models([], fake_backends)
    term = terminal(["What is it?", "no", "/quit"])
    assert chat_cli.main(remote(project), backend_factory=models, terminal=term) == 0
    assert "Nothing was sent to Custom endpoint." in term.stdout.getvalue()
    assert models.made == [] and acks(user_config_in_tmp) == []


def test_first_run_setup_lists_the_models_and_saves(project, fake_backends, echo_tool):
    from flextool.assistant.providers import PRESETS

    number = list(PRESETS).index("openai_compatible") + 1
    models = Models([], fake_backends, models=[ModelEntry("model-a"), ModelEntry("model-b", note="a note")])
    term = terminal([str(number), REMOTE, "", "2", "yes", "/quit"])
    assert chat_cli.main(["--project-path", str(project)], backend_factory=models, terminal=term) == 0
    out = term.stdout.getvalue()
    assert "  2. model-b  (a note)" in out
    assert "Saved: the chat starts with Custom endpoint and model-b next time." in out
    saved = load_settings().provider
    assert (saved.preset, saved.base_url, saved.model) == ("openai_compatible", REMOTE, "model-b")
    assert models.requests == []                    # the model list only; no question was sent


def test_continue_goes_on_with_the_newest_conversation(project, fake_backends, echo_tool):
    models = Models([say("First answer."), say("Second answer.")], fake_backends)
    assert chat_cli.main(remote(project, "-q", "First question", "--accept-data-notice"), backend_factory=models,
                         terminal=terminal()) == 0
    term = terminal()
    assert chat_cli.main(remote(project, "-q", "Second question", "--continue"), backend_factory=models,
                         terminal=term) == 0
    texts = [m.text for m in models.made[-1].requests[0].messages]
    assert any(t.endswith("First question") for t in texts) and "First answer." in texts
    assert texts[-1] == "Second question"           # the context block is not sent again unchanged


def test_ctrl_c_at_the_prompt_leaves(project, fake_backends):
    class Interrupted(TtyInput):
        def readline(self, *args: object) -> str:
            raise KeyboardInterrupt

    term = Terminal(Interrupted(""), io.StringIO(), io.StringIO())
    endpoint.mark_welcome_seen()
    assert chat_cli.main(remote(project), backend_factory=Models([], fake_backends), terminal=term) == 0


class _CtrlC:
    """In a :class:`Scripted` input: Ctrl-C at this prompt."""


class Scripted(TtyInput):
    """A terminal input of lines, with Ctrl-C (:class:`_CtrlC`) at chosen prompts; then the end of the input."""

    def __init__(self, items: list[object]) -> None:
        super().__init__("")
        self.items = list(items)

    def readline(self, *args: object) -> str:
        if not self.items:
            return ""
        item = self.items.pop(0)
        if item is _CtrlC:
            raise KeyboardInterrupt
        return f"{item}\n"


def _scripted(items: list[object]) -> Terminal:
    return Terminal(Scripted(items), io.StringIO(), io.StringIO())


def test_ctrl_c_at_the_data_notice_sends_nothing_and_goes_on(project, fake_backends, echo_tool):
    """Ctrl-C at the consent question is a no; the chat reads the next line."""
    models = Models([say("never")], fake_backends)
    term = _scripted(["What is it?", _CtrlC, "/quit"])
    endpoint.mark_welcome_seen()
    assert chat_cli.main(remote(project), backend_factory=models, terminal=term) == 0
    assert "Nothing was sent to Custom endpoint." in term.stdout.getvalue()
    assert models.requests == []
    assert acks(endpoint.acks_path().parent) == []


def test_ctrl_c_in_the_model_chooser_goes_on(project, fake_backends):
    """Ctrl-C at /model's prompt stops the command, not the chat."""
    term = _scripted(["/model", _CtrlC, "/quit"])
    endpoint.mark_welcome_seen()
    assert chat_cli.main(remote(project), backend_factory=Models([], fake_backends), terminal=term) == 0
    assert "Stopped." in term.stdout.getvalue()


def test_ctrl_c_in_the_startup_chooser_leaves_with_2(project, fake_backends):
    term = _scripted([_CtrlC])
    endpoint.mark_welcome_seen()
    argv = ["--project-path", str(project), "--provider", "openai_compatible", "--base-url", REMOTE]
    assert chat_cli.main(argv, backend_factory=Models([], fake_backends), terminal=term) == 2


def test_ctrl_c_at_the_key_prompt_leaves_with_130(fake_keyring):
    term = terminal()

    def interrupted(_prompt: str) -> str | None:
        raise KeyboardInterrupt

    term.secret_reader = interrupted
    assert chat_cli.main(["--set-key", "--provider", "mistral"], terminal=term) == 130


def test_ctrl_c_before_the_wait_stops_the_turn(project, fake_backends, echo_tool, monkeypatch):
    """A Ctrl-C that escapes the question while the turn runs (before the wait took over)
    stops the turn; the chat goes on and no turn is left running."""
    from tests.assistant.llm.fake_backend import Block

    block = Block(then=say("never shown"))
    models = Models([block], fake_backends)

    wait = chat_cli.Chat._wait

    def interrupted_wait(self, done, stop):
        """The probe's wait as it is; the turn's is interrupted before it starts."""
        deadline = time.monotonic() + 10
        while not done.is_set() and not block.started.is_set() and time.monotonic() < deadline:
            time.sleep(0.01)
        if block.started.is_set() and not done.is_set():
            raise KeyboardInterrupt
        return wait(self, done, stop)

    monkeypatch.setattr(chat_cli.Chat, "_wait", interrupted_wait)
    term = _scripted(["What is it?", "/quit"])
    endpoint.mark_welcome_seen()
    assert chat_cli.main(remote(project, "--accept-data-notice"), backend_factory=models, terminal=term) == 0
    assert "Stopped." in term.stdout.getvalue()
    assert not block.release.is_set()
    assert models.made[-1].aborted.is_set()
    assert not [t for t in threading.enumerate() if t.name == "flextool-assistant-turn" and t.is_alive()]


def test_ctrl_d_on_a_continuation_line_sends_nothing(project, fake_backends, echo_tool):
    """The end of the input on ``...>`` leaves without asking the unfinished question."""
    models = Models([say("never")], fake_backends)
    term = terminal(["first \\"])
    endpoint.mark_welcome_seen()
    assert chat_cli.main(remote(project, "--accept-data-notice"), backend_factory=models, terminal=term) == 0
    assert "The unfinished question was not sent." in term.stdout.getvalue()
    assert models.requests == []


def test_set_key_needs_a_terminal_and_stores_in_the_keyring(fake_keyring):
    piped = terminal(["sk-piped"], tty=False)
    assert chat_cli.main(["--set-key", "--provider", "mistral"], terminal=piped) == 2
    assert "never read from piped text" in piped.stderr.getvalue()
    typed = terminal(["sk-typed-key"])
    assert chat_cli.main(["--set-key", "--provider", "mistral"], terminal=typed) == 0
    assert "The key is stored in the system keyring." in typed.stdout.getvalue()
    assert "sk-typed-key" not in typed.stdout.getvalue()
    from flextool.assistant import keys
    from flextool.assistant.providers import PRESETS

    assert keys.resolve_key(PRESETS["mistral"])[0] == "sk-typed-key"


@pytest.mark.parametrize(("lines", "flags", "tty", "code", "removed"), [
    (["y"], [], True, 0, True),
    (["Y"], [], True, 0, True),
    (["n"], [], True, 1, False),
    ([""], [], True, 1, False),                 # Enter: the default is No
    ([], [], True, 1, False),                   # the end of the input (Ctrl-D)
    ([], ["--yes"], True, 0, True),
    ([], ["--yes"], False, 0, True),            # a script: --yes needs no terminal
    (["y"], [], False, 2, False),               # piped text never answers the question
])
def test_forget_key_asks_first(fake_keyring, lines, flags, tty, code, removed):
    """``--forget-key`` asks "Remove the stored … key? [y/N]"; only y removes it, ``--yes`` skips the question and
    without a terminal and ``--yes`` it refuses with exit 2.  Before, the key was removed without asking."""
    fake_keyring.passwords[("flextool-assistant", "mistral")] = "sk-stored"
    term = terminal(lines, tty=tty)
    assert chat_cli.main(["--forget-key", "--provider", "mistral", *flags], terminal=term) == code
    assert (("flextool-assistant", "mistral") not in fake_keyring.passwords) is removed
    out = term.stdout.getvalue()
    asked = "Remove the stored Mistral key? [y/N] " in out
    assert asked is (tty and not flags)
    if removed:
        assert "The stored key for Mistral is removed." in out
    elif code == 1:
        assert "The stored key for Mistral is kept." in out
    else:
        assert "add --yes to remove it without asking" in term.stderr.getvalue()


def test_yes_goes_only_with_forget_key(fake_keyring, capsys):
    with pytest.raises(SystemExit) as exc:
        chat_cli.main(["--set-key", "--provider", "mistral", "--yes"], terminal=terminal(["sk-x"]))
    assert exc.value.code == 2
    assert "--yes goes with --forget-key." in capsys.readouterr().err
    assert fake_keyring.passwords == {}


# --- Ctrl-C while the model has not answered yet --------------------------------------------------------------------
class SlowServer:
    """A loopback chat endpoint that holds every request until released (as a loading model would)."""

    def __init__(self, answer: bytes = b"") -> None:
        self.got = threading.Event()
        self.release = threading.Event()
        self.answer = answer
        slow = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                slow.got.set()
                if not slow.answer:
                    slow.release.wait()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(slow.answer)))
                self.end_headers()
                self.wfile.write(slow.answer)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        start_serving(self.server)

    def close(self) -> None:
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


def test_ctrl_c_before_the_first_byte_stops_the_question(project, echo_tool, monkeypatch):
    """The server never answers.  The Stop ends the request: the chat does not have to give it up after its wait for it
    (2 s) and close the connection."""
    server = SlowServer()
    ended: list[bool] = []
    join = TurnWorker.join

    def joined(self, timeout: float | None = None) -> bool:
        ended.append(join(self, timeout))
        return ended[-1]

    monkeypatch.setattr(TurnWorker, "join", joined)
    term = terminal()
    box: dict[str, int] = {}
    argv = ["--project-path", str(project), "--provider", "openai_compatible", "--base-url", server.url,
            "--model", "slow-model", "-q", "Q"]
    worker = threading.Thread(target=lambda: box.update(code=chat_cli.main(argv, terminal=term)), daemon=True)
    try:
        worker.start()
        assert server.got.wait(30), term.stderr.getvalue()
        term.interrupt.set()
        worker.join(5)
        assert not worker.is_alive()
        assert ended and all(ended), "the Stop did not end the request; the chat gave it up"
    finally:
        server.close()
    assert box["code"] == 130
    assert term.stderr.getvalue().strip().endswith("Stopped.")


# --- the installed command ----------------------------------------------------------------------------------------
def _script() -> Path:
    name = "flextool-assistant.exe" if sys.platform == "win32" else "flextool-assistant"
    path = Path(sysconfig.get_path("scripts")) / name
    if not path.is_file():
        pytest.fail(f"{path} is missing: reinstall FlexTool (pip install -e .) to get the flextool-assistant command")
    return path


def test_the_installed_command_answers_one_question(project):
    chunks = [{"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1767225600, "model": "m",
               "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Forty-two."},
                            "finish_reason": None}]},
              {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1767225600, "model": "m",
               "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
    server = SlowServer(openai_sse(chunks))
    env = {k: v for k, v in os.environ.items() if k not in PROXY_VARIABLES}
    env["PYTHON_KEYRING_BACKEND"] = "keyring.backends.null.Keyring"       # never the real keyring
    try:
        result = subprocess.run([str(_script()), "--project-path", str(project), "--provider", "openai_compatible",
                                 "--base-url", server.url, "--model", "m", "-q", "What is the answer?"],
                                capture_output=True, text=True, encoding="utf-8", timeout=180, env=env,
                                stdin=subprocess.DEVNULL)
    finally:
        server.close()
    assert result.returncode == 0, result.stderr
    assert result.stdout == "Forty-two.\n"
    assert "tokens not reported by Custom endpoint" in result.stderr


# --- levels and the free plan -----------------------------------------------------------------------------
NAME_ONLY = "The level comes from the model name; it may be lowered when FlexTool sees the model's context size."
LOWERED = "The level chosen before (advanced) is above this model's level, so the automatic level is used."


def _model(project: Path, model: str, *extra: str) -> list[str]:
    argv = remote(project, *extra)
    argv[argv.index("example-model")] = model
    return argv


def test_the_banner_gives_the_level_and_why(project, fake_backends, user_config_in_tmp):
    term = terminal(["/quit"])
    endpoint.mark_welcome_seen()
    assert chat_cli.main(_model(project, "qwen2.5-14b"), backend_factory=Models([], fake_backends),
                         terminal=term) == 0
    lines = term.stdout.getvalue().splitlines()
    at = lines.index("Level: basic (a model of about 14 billion parameters)")
    assert lines[at + 1:at + 3] == ["Higher levels are not available for it.", NAME_ONLY]
    assert not any(line.startswith("Free plan") for line in lines)


def test_q_with_a_level_above_the_model_exits_2_and_sends_nothing(project, fake_backends, echo_tool,
                                                                  user_config_in_tmp):
    models = Models([say("never")], fake_backends)
    term = terminal()
    argv = _model(project, "gpt-5-mini", "-q", "Q", "--tier", "advanced", "--accept-data-notice")
    assert chat_cli.main(argv, backend_factory=models, terminal=term) == 2
    assert term.stdout.getvalue() == ""
    assert term.stderr.getvalue().strip() == (
        "The level advanced is not available for this model, so nothing was sent. This model is placed at the basic "
        "level from its name (a small model of its family (mini)). Higher levels are not available for it. Levels "
        "it allows: basic.")
    assert models.made == [] and acks(user_config_in_tmp) == []


def test_q_with_an_allowed_lower_level_is_answered(project, fake_backends, echo_tool):
    models = Models([say("Answer.")], fake_backends)
    term = terminal()
    argv = remote(project, "-q", "Q", "--tier", "basic", "--accept-data-notice")
    assert chat_cli.main(argv, backend_factory=models, terminal=term) == 0
    assert term.stdout.getvalue() == "Answer.\n"
    assert any(layer.startswith("Your level: basic.") for layer in models.requests[0].system)


def test_the_interactive_chat_lowers_a_level_above_the_model_with_a_notice(project, fake_backends,
                                                                           user_config_in_tmp):
    term = terminal(["/quit"])
    endpoint.mark_welcome_seen()
    assert chat_cli.main(_model(project, "gpt-5-mini", "--tier", "advanced"),
                         backend_factory=Models([], fake_backends), terminal=term) == 0
    lines = term.stdout.getvalue().splitlines()
    at = lines.index("Level: basic (a small model of its family (mini))")
    assert lines[at + 1:at + 4] == ["Higher levels are not available for it.", NAME_ONLY, LOWERED]


def test_free_tier_flag_saved_and_automatic(project, fake_backends, echo_tool, user_config_in_tmp):
    free_notice = ("Free plan: the assistant uses at most 4 steps for each question to stay within the provider's "
                   "request limits.")
    models = Models([say("One."), say("Two."), say("Three.")], fake_backends)
    term = terminal(["/save", "/quit"])
    endpoint.mark_welcome_seen()
    assert chat_cli.main(remote(project, "--free-tier", "on"), backend_factory=models, terminal=term) == 0
    assert "Free plan: on, so each question uses fewer steps." in term.stdout.getvalue()
    assert load_settings().free_tier is True
    saved = terminal()
    assert chat_cli.main(remote(project, "-q", "Q", "--accept-data-notice"), backend_factory=models,
                         terminal=saved) == 0
    assert free_notice in saved.stderr.getvalue()
    auto = terminal()
    assert chat_cli.main(remote(project, "-q", "Q", "--free-tier", "auto"), backend_factory=models,
                         terminal=auto) == 0
    assert "Free plan" not in auto.stderr.getvalue()
    off = terminal()
    assert chat_cli.main(remote(project, "-q", "Q", "--free-tier", "off"), backend_factory=models,
                         terminal=off) == 0
    assert "Free plan" not in off.stderr.getvalue()
    assert load_settings().free_tier is True          # only /save keeps the flag


def test_context_command_gives_the_window_caps_and_rhythm(project, fake_backends, echo_tool, user_config_in_tmp):
    models = Models([say("Answer.")], fake_backends)
    term = terminal(["/context", "Q", "yes", "/context", "/quit"])
    endpoint.mark_welcome_seen()
    assert chat_cli.main(remote(project), backend_factory=models, terminal=term) == 0
    out = term.stdout.getvalue()
    assert "Context: not known yet (FlexTool checks it before the first question)." in out
    assert ("Context: 128 000 tokens (assumed: this service does not report it); tool results up to 20 000 "
            "characters; earlier results shortened every 6 questions.") in out


def test_a_continuation_is_one_line_in_the_terminal(project, fake_backends, echo_tool):
    """At basic the fourth step goes on with a fresh context; -q prints one line on stderr and only the
    final answer on stdout (the note is not shown)."""
    models = Models([echo_call("a"), echo_call("b"), echo_call("c"), say("A note.\nKeep: 1"), say("Answer.")],
                    fake_backends)
    term = terminal()
    argv = remote(project, "-q", "Q", "--tier", "basic", "--accept-data-notice")
    assert chat_cli.main(argv, backend_factory=models, terminal=term) == 0
    assert term.stdout.getvalue() == "Answer.\n"
    assert term.stderr.getvalue().count("Continuing with a fresh context (part 2 of 3)…") == 1
    assert "A note." not in term.stderr.getvalue()
    assert len(models.requests) == 5


NOT_ANSWERED = "The tool limit for this question was reached before the model gave an answer."


@pytest.mark.parametrize("before,out,message", [("Let me look.", "Let me look.\n", NOT_ANSWERED),
                                                ("", "", "The model returned an empty answer.")])
@pytest.mark.parametrize("at_limit", [echo_call("d"), say("\n")], ids=["another call", "blank"])
def test_q_at_the_tool_limit_without_an_answer_exits_1(project, fake_backends, echo_tool, at_limit, before, out,
                                                       message):
    """Basic: three steps, a blank note (so no fresh context), then the request for an answer without tools gets
    another call or a blank reply.  Stdout has what the model wrote, stderr says that it is no answer."""
    models = Models([echo_call("a"), echo_call("b"), echo_call("c", before=before), say("\n"), at_limit],
                    fake_backends)
    term = terminal()
    argv = remote(project, "-q", "Q", "--tier", "basic", "--accept-data-notice")
    assert chat_cli.main(argv, backend_factory=models, terminal=term) == 1
    assert term.stdout.getvalue() == out
    assert message in term.stderr.getvalue().splitlines()
    assert len(models.requests) == 5


def test_the_chat_says_that_the_limit_came_before_an_answer(project, fake_backends, echo_tool):
    models = Models([echo_call("a", before="Let me look."), echo_call("b"), echo_call("c"), say("\n"), echo_call("d"),
                     say("Next.")], fake_backends)
    term = terminal(["Q", "yes", "second", "/quit"])
    endpoint.mark_welcome_seen()
    assert chat_cli.main(remote(project, "--tier", "basic"), backend_factory=models, terminal=term) == 0
    assert "Let me look.\n" in term.stdout.getvalue() and "Next." in term.stdout.getvalue()
    assert term.stderr.getvalue().splitlines().count(NOT_ANSWERED) == 1


# --- the model list -----------------------------------------------------------------------------------------------
def test_list_models_shows_the_newest_stable_versions_and_all_with_all(fake_backends, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    listed = [ModelEntry("gemini-2.5-flash"), ModelEntry("gemini-3-flash", "a note"),
              ModelEntry("gemini-3.1-flash-preview"), ModelEntry("gemini-3.1-pro-preview"),
              ModelEntry("gemini-flash-latest")]
    models = Models([], fake_backends, models=listed)
    term = terminal(tty=False)
    assert chat_cli.main(["--provider", "gemini", "--list-models"], backend_factory=models, terminal=term) == 0
    assert term.stdout.getvalue() == "gemini-3-flash  a note\n"
    assert term.stderr.getvalue() == ("Not shown: 2 pre-releases, 1 -latest alias, 1 older version; add --all to "
                                      "list them.\n")
    every = terminal(tty=False)
    assert chat_cli.main(["--provider", "gemini", "--list-models", "--all"], backend_factory=models,
                         terminal=every) == 0
    assert every.stdout.getvalue().splitlines() == [
        "gemini-2.5-flash", "gemini-3-flash  a note", "gemini-3.1-flash-preview", "gemini-3.1-pro-preview",
        "gemini-flash-latest"]
    assert every.stderr.getvalue() == ""
    one = terminal(tty=False)
    models = Models([], fake_backends, models=[ModelEntry("gemini-3-flash"), ModelEntry("gemini-3.1-flash-preview")])
    assert chat_cli.main(["--provider", "gemini", "--list-models"], backend_factory=models, terminal=one) == 0
    assert one.stderr.getvalue() == "Not shown: 1 pre-release; add --all to list it.\n"
    chat = terminal(tty=False)
    models = Models([], fake_backends, models=[ModelEntry("gemini-3-flash"), ModelEntry("gemini-3.8-flash-tts"),
                                               ModelEntry("gemini-embedding-2")])
    assert chat_cli.main(["--provider", "gemini", "--list-models"], backend_factory=models, terminal=chat) == 0
    assert chat.stdout.getvalue() == "gemini-3-flash\n"
    assert chat.stderr.getvalue() == "Not shown: 2 models that are not chat models; add --all to list them.\n"


def test_list_models_of_a_server_on_this_computer_hides_only_the_non_chat_models(fake_backends):
    listed = [ModelEntry("nomic-embed-text:latest"), ModelEntry("qwen2.5:7b"), ModelEntry("qwen3:8b")]
    models = Models([], fake_backends, models=listed)
    term = terminal(tty=False)
    assert chat_cli.main(["--provider", "ollama", "--list-models"], backend_factory=models, terminal=term) == 0
    assert term.stdout.getvalue().splitlines() == ["qwen2.5:7b", "qwen3:8b"]
    assert term.stderr.getvalue() == "Not shown: 1 model that is not a chat model; add --all to list it.\n"
    every = terminal(tty=False)
    assert chat_cli.main(["--provider", "ollama", "--list-models", "--all"], backend_factory=models,
                         terminal=every) == 0
    assert every.stdout.getvalue().splitlines() == ["nomic-embed-text:latest", "qwen2.5:7b", "qwen3:8b"]


def test_the_help_shows_how_to_list_another_services_models(monkeypatch):
    from flextool.assistant.cli import build_parser

    monkeypatch.setenv("COLUMNS", "400")                         # no line break inside the example
    help_text = build_parser().format_help()
    assert "List another service's models: flextool-assistant --list-models --provider ollama" in help_text


# --- --test-model -------------------------------------------------------------------------------------------------
def test_test_model_needs_the_data_notice_and_reports_the_answer(project, fake_backends):
    import re

    models = Models([say("OK")], fake_backends)
    term = terminal(tty=False)
    assert chat_cli.main(remote(project, "--test-model"), backend_factory=models, terminal=term) == 3
    assert models.made == [] and NOT_ACCEPTED in term.stderr.getvalue()
    term = terminal(["yes"])
    assert chat_cli.main(remote(project, "--test-model"), backend_factory=models, terminal=term) == 0
    assert NOTICE_START in term.stdout.getvalue()
    assert re.search(r"example-model is available: the answer started after \d+\.\d s and ended after \d+\.\d s\.\n$",
                     term.stdout.getvalue())
    (request,) = models.requests
    assert request.tools == ()
    assert "Testing example-model of Custom endpoint…" in term.stderr.getvalue()


def test_test_model_marks_a_model_closed_to_the_account(project, fake_backends, monkeypatch):
    from flextool.assistant.llm_errors import ErrorContext, classify_status

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    ctx = ErrorContext(preset_id="gemini", provider="Google Gemini", model="gemini-2.5-pro")
    body = [{"error": {"code": 404, "status": "NOT_FOUND",
                       "message": "This model models/gemini-2.5-pro is no longer available to new users."}}]
    listed = [ModelEntry("gemini-2.5-pro"), ModelEntry("gemini-3.8-flash")]
    models = Models([classify_status(404, body, None, ctx), say("OK")], fake_backends, models=listed)
    argv = ["--provider", "gemini", "--model", "gemini-2.5-pro", "--test-model", "--accept-data-notice"]
    term = terminal(tty=False)
    assert chat_cli.main(argv, backend_factory=models, terminal=term) == 1
    assert term.stdout.getvalue().startswith(
        "Google Gemini refused the test request: This model models/gemini-2.5-pro is no longer available to new users")
    shown = terminal(tty=False)
    assert chat_cli.main(["--provider", "gemini", "--list-models"], backend_factory=models, terminal=shown) == 0
    assert shown.stdout.getvalue() == "gemini-3.8-flash\n"
    assert shown.stderr.getvalue() == ("Not shown: 1 model a test found not available to your account; add --all to "
                                       "list it.\n")
    every = terminal(tty=False)
    assert chat_cli.main(["--provider", "gemini", "--list-models", "--all"], backend_factory=models,
                         terminal=every) == 0
    assert every.stdout.getvalue() == "gemini-2.5-pro  not available to your account\ngemini-3.8-flash\n"
    # A test that succeeds removes the mark.
    again = terminal(tty=False)
    assert chat_cli.main(argv, backend_factory=models, terminal=again) == 0
    listed_again = terminal(tty=False)
    assert chat_cli.main(["--provider", "gemini", "--list-models"], backend_factory=models,
                         terminal=listed_again) == 0
    assert listed_again.stdout.getvalue() == "gemini-2.5-pro\ngemini-3.8-flash\n"



def test_a_changed_key_in_the_environment_ends_the_marks(project, fake_backends, monkeypatch, user_cache_in_tmp):
    """The marks keep a fingerprint of the key, never the key: the same key keeps them, a key changed in the
    environment variable does not see them."""
    from flextool.assistant import model_list_cache
    from flextool.assistant.llm_errors import ErrorContext, classify_status

    key = "test-key-abcdef0123456789"
    monkeypatch.setenv("GEMINI_API_KEY", key)
    ctx = ErrorContext(preset_id="gemini", provider="Google Gemini", model="gemini-2.5-pro")
    body = [{"error": {"code": 404, "status": "NOT_FOUND",
                       "message": "This model models/gemini-2.5-pro is no longer available to new users."}}]
    listed = [ModelEntry("gemini-2.5-pro"), ModelEntry("gemini-3.8-flash")]
    models = Models([classify_status(404, body, None, ctx)], fake_backends, models=listed)
    argv = ["--provider", "gemini", "--model", "gemini-2.5-pro", "--test-model", "--accept-data-notice"]
    assert chat_cli.main(argv, backend_factory=models, terminal=terminal(tty=False)) == 1
    text = (user_cache_in_tmp / "assistant" / model_list_cache.FILE).read_text(encoding="utf-8")
    assert "gemini-2.5-pro" in text
    assert all(key[i:i + 6] not in text for i in range(len(key) - 5))

    def listing() -> str:
        term = terminal(tty=False)
        assert chat_cli.main(["--provider", "gemini", "--list-models"], backend_factory=models, terminal=term) == 0
        return term.stdout.getvalue()

    assert listing() == "gemini-3.8-flash\n"                       # the same key: still marked
    monkeypatch.setenv("GEMINI_API_KEY", "another-key-9876543210")
    assert listing() == "gemini-2.5-pro\ngemini-3.8-flash\n"      # another key: not marked
    monkeypatch.setenv("GEMINI_API_KEY", key)
    assert listing() == "gemini-3.8-flash\n"                       # back to the key of the test


def test_q_with_an_advanced_model_runs_at_advanced(project, fake_backends, echo_tool):
    """An advanced model is never held at basic; the conversation keeps only
    the user's level (none here), not the resolved one."""
    from flextool.assistant import _files
    from flextool.assistant.store import open_store

    models = Models([say("Answer.")], fake_backends)
    term = terminal()
    argv = _model(project, "claude-opus-5-5", "-q", "Q", "--accept-data-notice")
    assert chat_cli.main(argv, backend_factory=models, terminal=term) == 0
    assert any(layer.startswith("Your level: advanced.") for layer in models.requests[0].system)
    folder = open_store().project_dir(_files.project_key(project.resolve()))
    saved = [json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")
             if not p.name.endswith(".title.json")]
    assert saved and all("tier" not in data and data["level"] is None for data in saved)


# --- asking again: /retry and /edit (item 220) ----------------------------------------------------------------------
def _questions(models: Models) -> list[str]:
    """The questions of each request, without context blocks."""
    from flextool.assistant import prompt

    return [prompt.remove_context_blocks(r.messages[-1].text) for r in models.requests]


def test_retry_asks_the_last_question_again_with_the_same_history(project, fake_backends, echo_tool):
    models = Models([say("First answer."), say("Second answer."), say("Second answer again.")], fake_backends)
    term = terminal(["q1", "q2", "/retry", "/quit"])
    endpoint.mark_welcome_seen()
    assert chat_cli.main(remote(project, "--accept-data-notice"), backend_factory=models, terminal=term) == 0
    first, second, again = models.requests
    assert again.messages == second.messages
    assert "Asking again: q2" in term.stdout.getvalue()
    assert "Second answer again." in term.stdout.getvalue()


def test_retry_and_edit_without_a_question(project, fake_backends):
    term = terminal(["/retry", "/edit", "/quit"])
    endpoint.mark_welcome_seen()
    models = Models([], fake_backends)
    assert chat_cli.main(remote(project, "--accept-data-notice"), backend_factory=models, terminal=term) == 0
    out = term.stdout.getvalue()
    assert "No question to ask again." in out and "No question to edit." in out
    assert models.requests == []


def test_retry_in_a_continued_chat(project, fake_backends, echo_tool):
    """``--continue``: the chat has no session yet when /retry comes; the question is replaced all the same."""
    models = Models([say("First answer."), say("Second answer.")], fake_backends)
    assert chat_cli.main(remote(project, "-q", "First question", "--accept-data-notice"), backend_factory=models,
                         terminal=terminal()) == 0
    term = terminal(["/retry", "/quit"])
    endpoint.mark_welcome_seen()
    assert chat_cli.main(remote(project, "--continue"), backend_factory=models, terminal=term) == 0
    again = models.made[-1].requests[0]
    assert [m.role for m in again.messages] == ["user"]
    assert _questions(models) == ["First question", "First question"]
    assert "First answer." not in json.dumps([m.text for m in again.messages])


def test_edit_prints_the_question_to_copy_without_line_editing(project, fake_backends, echo_tool):
    models = Models([say("Answer."), say("Changed answer.")], fake_backends)
    term = terminal(["first line\\", "second line", "/edit", "changed\\", "question", "/quit"])
    endpoint.mark_welcome_seen()
    assert chat_cli.main(remote(project, "--accept-data-notice"), backend_factory=models, terminal=term) == 0
    out = term.stdout.getvalue()
    assert ("Your last question is below. Type or paste it with your changes; an empty line keeps the question and "
            "its answer.\nfirst line \\\nsecond line\n") in out
    assert _questions(models) == ["first line\nsecond line", "changed\nquestion"]
    assert [m.role for m in models.requests[-1].messages] == ["user"]


def test_an_empty_edit_keeps_the_question_and_its_answer(project, fake_backends, echo_tool, user_config_in_tmp):
    from flextool.assistant import _files
    from flextool.assistant.store import open_store

    models = Models([say("Answer.")], fake_backends)
    term = terminal(["q1", "/edit", "", "/quit"])
    endpoint.mark_welcome_seen()
    assert chat_cli.main(remote(project, "--accept-data-notice"), backend_factory=models, terminal=term) == 0
    assert "Nothing changed: the question and its answer are kept." in term.stdout.getvalue()
    assert len(models.requests) == 1
    folder = open_store().project_dir(_files.project_key(project.resolve()))
    saved = [json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")
             if not p.name.endswith(".title.json")]
    assert [m["text"] for m in saved[0]["messages"]][-1] == "Answer."


class _Readline:
    """A stand-in for GNU readline: the startup hook and the text it puts on the line are recorded."""

    __doc__ = "Importing this module enables command line editing using GNU readline."

    def __init__(self) -> None:
        self.hook = None
        self.hooks: list[object] = []
        self.inserted: list[str] = []

    def set_startup_hook(self, hook=None) -> None:
        self.hook = hook
        self.hooks.append(hook)

    def insert_text(self, text: str) -> None:
        self.inserted.append(text)


def _console(monkeypatch, lines: list[object], editor: _Readline) -> list[str]:
    """The chat's console reads *lines* with :func:`input` (an item ``KeyboardInterrupt`` raises it), calling
    the startup hook first as readline does; returns the prompts shown."""
    import builtins

    shown: list[str] = []
    items = list(lines)

    def fake_input(prompt_text: str = "") -> str:
        shown.append(prompt_text)
        if editor.hook is not None:
            editor.hook()
        if not items:
            raise EOFError
        item = items.pop(0)
        if item is KeyboardInterrupt:
            raise KeyboardInterrupt
        return str(item)

    monkeypatch.setitem(sys.modules, "readline", editor)
    monkeypatch.setattr(builtins, "input", fake_input)
    monkeypatch.setattr(chat_cli.Terminal, "_is_console", lambda self: True)
    return shown


def test_edit_puts_the_question_on_the_line_with_readline(project, fake_backends, echo_tool, monkeypatch):
    editor = _Readline()
    _console(monkeypatch, ["q1", "/edit", "q1 changed", "/quit"], editor)
    models = Models([say("Answer."), say("Changed answer.")], fake_backends)
    term = terminal()
    endpoint.mark_welcome_seen()
    assert chat_cli.main(remote(project, "--accept-data-notice"), backend_factory=models, terminal=term) == 0
    assert editor.inserted == ["q1"]
    assert editor.hook is None and editor.hooks[-1] is None         # cleared after the line
    assert "Change the question and press Enter" in term.stdout.getvalue()
    assert _questions(models) == ["q1", "q1 changed"]


def test_ctrl_c_while_editing_clears_the_hook_and_keeps_the_question(project, fake_backends, echo_tool,
                                                                     monkeypatch):
    editor = _Readline()
    _console(monkeypatch, ["q1", "/edit", KeyboardInterrupt, "/quit"], editor)
    models = Models([say("Answer.")], fake_backends)
    term = terminal()
    endpoint.mark_welcome_seen()
    assert chat_cli.main(remote(project, "--accept-data-notice"), backend_factory=models, terminal=term) == 0
    assert editor.inserted == ["q1"] and editor.hook is None
    assert "Stopped." in term.stdout.getvalue()
    assert len(models.requests) == 1


def test_libedit_or_a_question_of_several_lines_is_printed_to_copy(project, fake_backends, echo_tool,
                                                                  monkeypatch):
    editor = _Readline()
    editor.__doc__ = "Importing this module enables command line editing using libedit readline."
    _console(monkeypatch, ["q1", "/edit", "q1 changed", "/quit"], editor)
    models = Models([say("Answer."), say("Changed answer.")], fake_backends)
    term = terminal()
    endpoint.mark_welcome_seen()
    assert chat_cli.main(remote(project, "--accept-data-notice"), backend_factory=models, terminal=term) == 0
    assert editor.inserted == [] and editor.hooks == []
    assert "Your last question is below." in term.stdout.getvalue()
    assert _questions(models) == ["q1", "q1 changed"]


def test_the_help_lists_retry_and_edit_in_plain_words():
    lines = [line for line in chat_cli.HELP.splitlines() if line.lstrip().startswith(("/retry", "/edit"))]
    assert len(lines) == 2
    texts = lines + [chat_cli.TEXTS[k] for k in ("no_retry", "no_edit", "asking_again", "edit_line", "edit_copy",
                                                 "edit_kept")]
    for text in texts:
        assert not re.search(r"\b(rewind|turn|prompt)", text, re.IGNORECASE), text
