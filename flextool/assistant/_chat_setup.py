"""The provider of a terminal chat: the choice of provider, address, model and level (flags over the saved
settings), its key and connection, the live model list, and the interactive setup that asks for them."""
from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from flextool.assistant import endpoint
from flextool.assistant.llm_adapter import (
    Backend,
    Connection,
    Route,
)
from flextool.assistant.providers import PRESETS, Preset, model_id
from flextool.assistant._chat_terminal import FREE_TIER_FLAG, LEVEL_CHOSEN, LEVEL_LINE, TEXTS, Terminal

if TYPE_CHECKING:
    from flextool.assistant.probes import ModelFacts
    from flextool.assistant.settings import Settings
    from flextool.assistant.tiers import TierChoice


BackendFactory = Callable[[Preset, Connection], Backend]

# --- the provider -----------------------------------------------------------------------------------------------
class SetupProblem(Exception):
    """The chat cannot start or go on; the message says why.  *code* is the exit code."""

    def __init__(self, text: str, code: int = 2) -> None:
        super().__init__(text)
        self.code = code


@dataclass
class Choice:
    """The provider, address, model and level of this session (flags over the saved settings)."""

    preset: Preset
    base_url: str
    model: str | None
    tier: str | None                    # the user's level (basic / standard / advanced); None: from the model
    knobs: dict[str, object]
    session_key: str | None = field(default=None, repr=False)      # typed in, kept for this session only

    def tier_choice(self, facts: ModelFacts | None = None) -> TierChoice:
        """The level of this model (P3 §3): with the probe's *facts*, else with the facts FlexTool last found for
        it (the name alone when there are none).  Raises :class:`~flextool.assistant.tiers.WindowTooSmall` only
        for the probe's facts."""
        from flextool.assistant import probes, tiers

        model = self.model or ""
        if facts is not None:
            route = endpoint.route_for(self.preset, self.base_url, facts=facts)
            return tiers.resolve_tier(self.preset, model, facts, self.tier, route)
        route = endpoint.route_for(self.preset, self.base_url, model=model)
        cached = probes.cached_facts(self.preset.id, self.base_url, model) if model else None
        try:
            return tiers.resolve_tier(self.preset, model, cached, self.tier, route)
        except tiers.WindowTooSmall:
            return tiers.resolve_tier(self.preset, model, None, self.tier, route)

    @property
    def level(self) -> str:
        """The internal level name before the probe (:meth:`tier_choice`)."""
        return self.tier_choice().chosen



def level_lines(tier: TierChoice, *, chosen: bool) -> list[str]:
    """The banner's level line and the sentences about the level (P3 §5): the reason in the line, then why higher
    levels are left out, the context's ceiling, the name-only and lowered notices.  *chosen*: the user gave the
    level (``--tier`` or the saved one) and it is in use."""
    from flextool.assistant import tiers

    if chosen:
        why = LEVEL_CHOSEN.format(automatic=tier.automatic_name)
    else:
        why = tier.reason
    lines = tier.lines()
    if tier.source != "fallback":
        placement = tier.placement()
        lines = [line for line in lines if line != placement]
        if placement.endswith(tiers.NO_HIGHER):
            lines.insert(0, tiers.NO_HIGHER)
    return [LEVEL_LINE.format(level=tier.level_name, why=why), *lines]


def free_tier_setting(args: argparse.Namespace, settings: Settings) -> bool | None:
    """The free-plan setting of this session: ``--free-tier``, else the saved one (``None``: automatic)."""
    flag = getattr(args, "free_tier", None)
    return settings.free_tier if flag is None else FREE_TIER_FLAG[flag]


def _check_address(url: str) -> str:
    from flextool.assistant.net import BaseUrlRefused, check_base_url

    try:
        return check_base_url(url)
    except BaseUrlRefused as exc:
        raise SetupProblem(str(exc)) from None


def choice_from(args: argparse.Namespace, settings: Settings, term: Terminal | None = None) -> Choice | None:
    """The provider of this session: the flags, then the saved settings of the same provider; ``None`` when no
    provider is set."""
    saved = settings.provider
    preset_id = args.provider or saved.preset
    if not preset_id:
        return None
    preset = PRESETS.get(preset_id)
    if preset is None:
        if term is not None:
            term.say(TEXTS["unknown_saved_provider"].format(preset=preset_id), err=True)
        return None
    same = preset_id == saved.preset
    base_url = args.base_url or (saved.base_url if same else None) or preset.base_url
    if not base_url:
        raise SetupProblem(TEXTS["no_address"].format(provider=preset.label))
    return Choice(preset=preset, base_url=_check_address(base_url), model=args.model or (saved.model if same else None),
                  tier=args.tier or (saved.tier if same else None), knobs=dict(saved.knobs))


def resolve_key(choice: Choice) -> tuple[str, str, str | None]:
    """``(key or "", where it came from, a note on the keyring)`` of *choice*."""
    from flextool.assistant import keys

    if choice.session_key:
        return choice.session_key, "what you typed in this session", None
    key, source, note = keys.resolve_key(choice.preset, choice.base_url)
    if key:
        return key, source.describe(choice.preset), None
    return "", "", note


def connection_for(choice: Choice, route: Route | None = None) -> Connection:
    """The connection of *choice*; its route from the model name until the probe settles it."""
    key, source, _note = resolve_key(choice)
    if route is None:
        route = endpoint.route_for(choice.preset, choice.base_url, model=choice.model)
    return Connection(base_url=choice.base_url, model=model_id(choice.preset.id, choice.model or ""), api_key=key,
                      key_source=source,
                      knobs=dict(choice.knobs), route=route)


def default_backend_factory(verbose: bool) -> BackendFactory:
    def make(preset: Preset, conn: Connection) -> Backend:
        from flextool.assistant.llm_adapter import make_backend

        return make_backend(preset, conn, verbose=verbose)
    return make


def _error_text(err: Exception) -> str:
    from flextool.assistant.llm_errors import LLMError, message_for

    return message_for(err, "terminal") if isinstance(err, LLMError) else str(err)


def list_models(choice: Choice, factory: BackendFactory, conn: Connection | None = None) -> list:
    """The live model list of *choice*'s provider (sends the key, no case data); *conn*: its connection, when the
    caller already has it."""
    backend = factory(choice.preset, conn or connection_for(choice))
    try:
        return backend.list_models()
    finally:
        backend.close()


# --- the interactive setup ----------------------------------------------------------------------------------------
def _ask_number(term: Terminal, count: int) -> int | None:
    while True:
        answer = term.read_line(TEXTS["choose_number"])
        if answer is None or not answer.strip():
            return None
        if answer.strip().isdigit() and 1 <= int(answer.strip()) <= count:
            return int(answer.strip()) - 1
        term.say(TEXTS["not_a_choice"])


def _setup_key(term: Terminal, choice: Choice) -> bool:
    """Find or ask for the key of *choice*; ``False`` when a needed key was not given."""
    from flextool.assistant import keys

    preset = choice.preset
    if not (preset.key_required or preset.key_optional):
        return True
    key, source, note = keys.resolve_key(preset, choice.base_url)
    if key:
        term.say(TEXTS["key_found"].format(source=source.describe(preset)))
        return True
    if note:
        term.say(note)
    asked = TEXTS["key_prompt" if preset.key_required else "key_prompt_optional"].format(provider=preset.label)
    typed = (term.secret(asked) or "").strip()
    if not typed:
        if preset.key_required:
            term.say(TEXTS["key_needed"].format(provider=preset.label))
            return False
        return True
    _store_key(term, preset, choice.base_url, typed, choice)
    return True


def _store_key(term: Terminal, preset: Preset, base_url: str | None, key: str, choice: Choice | None,
               *, to_file: bool = False) -> bool:
    """Store *key* in the keyring (or the key file after its warning); a key that cannot be stored is used for
    this session only (with *choice*)."""
    from flextool.assistant import keys

    if not to_file:
        try:
            source = keys.store_key(preset, base_url, key)
            term.say(TEXTS["key_stored"].format(source=source.describe(preset)))
            return True
        except keys.KeyStoreError as exc:
            term.say(str(exc))
    term.say(keys.key_file_warning())
    answer = term.read_line(TEXTS["key_file_question"])
    if answer is not None and answer.strip().lower() == "yes":
        try:
            source = keys.store_key(preset, base_url, key, to_file=True)
        except keys.KeyStoreError as exc:
            term.say(str(exc))
        else:
            term.say(TEXTS["key_stored"].format(source=source.describe(preset)))
            return True
    if choice is not None:
        choice.session_key = key
        term.say(TEXTS["key_session"])
    return False


def _choose_model(term: Terminal, choice: Choice, factory: BackendFactory) -> str | None:
    from flextool.assistant.llm_errors import LLMError, render

    try:
        models = list_models(choice, factory)
    except LLMError as exc:
        term.say(render("model_list", reason=_error_text(exc).rstrip(".")))
        models = None
    if models:
        from flextool.assistant.providers import shown_models

        shown = set(shown_models(choice.preset, [e.id for e in models]))
        models = [e for e in models if e.id in shown]
        term.say(TEXTS["models_head"].format(provider=choice.preset.label))
        for i, entry in enumerate(models, 1):
            term.say(f"  {i}. {entry.id}" + (f"  ({entry.note})" if entry.note else ""))
        answer = term.read_line(TEXTS["model_choice"])
        if answer is None or not answer.strip():
            return None
        text = answer.strip()
        if text.isdigit() and 1 <= int(text) <= len(models):
            return models[int(text) - 1].id
        return text
    if models is not None:
        term.say(TEXTS["no_models"].format(provider=choice.preset.label))
    answer = term.read_line(TEXTS["model_name"])
    return answer.strip() if answer and answer.strip() else None


def interactive_setup(term: Terminal, settings: Settings, factory: BackendFactory,
                      tier: str | None = None) -> Choice | None:
    """Choose the provider, its address, key and model in the terminal; offer to save them.  ``None``: stopped."""
    presets = list(PRESETS.values())
    term.say(TEXTS["choose_provider"])
    for i, preset in enumerate(presets, 1):
        where = " (a model on this computer)" if preset.local else ""
        term.say(f"  {i}. {preset.label}{where}")
    index = _ask_number(term, len(presets))
    if index is None:
        return None
    preset = presets[index]
    base_url = preset.base_url
    if preset.base_url is None or preset.local:
        while True:
            asked = TEXTS["address"].format(default=preset.base_url) if preset.base_url else TEXTS["address_needed"]
            answer = term.read_line(asked)
            if answer is None:
                return None
            text = answer.strip() or (preset.base_url or "")
            if not text:
                continue
            try:
                base_url = _check_address(text)
                break
            except SetupProblem as exc:
                term.say(str(exc))
    assert base_url is not None
    choice = Choice(preset=preset, base_url=base_url, model=None, tier=tier, knobs=dict(settings.provider.knobs))
    if not _setup_key(term, choice):
        return None
    choice.model = _choose_model(term, choice, factory)
    if not choice.model:
        return None
    answer = term.read_line(TEXTS["save_question"])
    if answer is not None and answer.strip().lower() == "yes":
        save_choice(term, settings, choice)
    return choice


def save_choice(term: Terminal, settings: Settings, choice: Choice) -> bool:
    from flextool.assistant import _files
    from flextool.assistant.settings import save_settings

    provider = settings.provider
    provider.preset = choice.preset.id
    provider.base_url = None if choice.base_url == choice.preset.base_url else choice.base_url
    provider.model = choice.model
    provider.tier = choice.tier
    provider.knobs = dict(choice.knobs)
    try:
        save_settings(settings)
    except (_files.NewerFormat, _files.LockTimeout, OSError) as exc:
        term.say(TEXTS["save_failed"].format(reason=exc))
        return False
    term.say(TEXTS["saved"].format(provider=choice.preset.label, model=choice.model))
    return True

