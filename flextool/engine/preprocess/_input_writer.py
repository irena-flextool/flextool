"""Cascade-input Provider population from the run's input.

The live cascade's pre-solve "write_input" responsibility lives here:
:func:`write_workdir_inputs` runs the :mod:`flextool.input_derivation`
pipeline on the run's :class:`~flextool.input_data.InputData` and populates the
caller-supplied :class:`FlexDataProvider` with every derived frame the
cascade's downstream readers consume.

Pure in-memory
--------------

The :mod:`flextool.input_derivation` pipeline dispatches ``emit_*``
functions that push every derived frame into the caller-supplied
Provider directly — no monkey-patching, no disk I/O on this path.
Downstream readers
(:func:`flextool.engine.preprocess.flex_data.load_flextool`,
:func:`flextool.engine.output._writer.write_outputs_for_solve`,
the per-solve preprocessing dispatched by
:func:`flextool.engine.solve._run_model.native_run_model`)
resolve every input through the Provider.

For the ``--csv-dump`` debug path the cascade calls
:meth:`FlexDataProvider.snapshot_processed_inputs` separately; that is
the only on-disk emission of the derived frames the cascade produces.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from flextool.input_data import InputData


__all__ = ["write_workdir_inputs"]


def write_workdir_inputs(
    db_url: str,
    scenario_name: str | None,
    work_folder: Path,
    *,
    provider: "FlexDataProvider",
    logger: logging.Logger | None = None,
    memory_recorder=None,
    input_data: "InputData | None" = None,
) -> None:
    """Populate *provider* with every cascade-input frame derived from
    the run's input.

    Pure in-memory: each ``emit_*`` in the
    :mod:`flextool.input_derivation` pipeline pushes its derived
    frame into *provider* directly under its canonical key — no
    disk I/O on this path.

    Parameters
    ----------
    db_url : str
        Spine SQLite / postgres URL.  Already canonicalised to
        ``sqlite:///<path>`` / ``postgresql://...`` form.
    scenario_name : str | None
        Scenario filter; ``None``: the scenario of the filter in *db_url*.
    work_folder : Path
        Workdir.  Created if absent.  Forwarded to
        :func:`flextool.input_derivation.run` for the not-yet-Provider-
        only writers' fallback path (becomes optional once every
        writer is Provider-only).
    provider : FlexDataProvider
        Required cascade-input Provider.  Every derivation in the
        :mod:`flextool.input_derivation` pipeline ``put``'s its
        materialised frames here; downstream cascade readers resolve
        them via
        :meth:`flextool.engine.preprocess._flex_data_provider.FlexDataProvider.get`.
    logger : logging.Logger, optional
        Logger to use during emission.  ``None`` builds a default
        named logger.
    input_data : InputData, optional
        The run's input (:func:`flextool.input_data.load_input`), for the
        input checks; ``None`` loads it.
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    work_folder = Path(work_folder)
    work_folder.mkdir(parents=True, exist_ok=True)

    from flextool.input_derivation import run as _input_derivation_run

    _input_derivation_run(
        db_url,
        provider,
        logger,
        scenario_name=scenario_name,
        work_folder=work_folder,
        memory_recorder=memory_recorder,
        input_data=input_data,
    )


