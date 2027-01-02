import logging
from pathlib import Path

from flextool import run_record
from flextool.engine.input._period_order import with_ordered_periods
from flextool.engine.input._solve_config import SolveConfig
from flextool.engine.input._timeline import TimelineConfig
from flextool.engine.input._solve_state import PathConfig, RunnerState
from flextool.input_data import InputData, load_input
from flextool.cli._timing import TimingRecorder
from flextool.run_options import RunOptions


class FlexToolRunner:
    """Thin coordinator that builds RunnerState for the native cascade.

    The cascade derives the input itself (``engine.solve._orchestration``); this class only assembles the
    run state.

    *input_data* is the run's input as the loader made it; without it the scenario *scenario_name* (or that of the
    URL's scenario filter) is read here.  A database that cannot be run raises ``FlexToolConfigError`` with the
    reason (:func:`flextool.input_data.load_input`); the CLI logs it and records it as the run's error.
    """

    def __init__(
        self,
        input_db_url=None,
        output_path=None,
        scenario_name=None,
        flextool_dir=None,
        solver_config_dir=None,
        root_dir=None,
        work_folder=None,
        highs_threads=None,
        timing_recorder: "TimingRecorder | None" = None,
        run_options: "RunOptions | None" = None,
        timeset_warned: "set[tuple] | None" = None,
        logger: "logging.Logger | None" = None,
        input_data: InputData | None = None,
    ):
        # The logger of the configuration loads and the run checks (run_chain_from_db passes the run's).
        logger = logger if logger is not None else logging.getLogger(__name__)
        # Resolve work_folder: default to cwd for backward compatibility
        resolved_work_folder = Path(work_folder) if work_folder is not None else Path.cwd()
        # delete highs.log from previous run
        highs_log = resolved_work_folder / "HiGHS.log"
        if highs_log.exists():
            highs_log.unlink()
        # make a directory for solve data
        (resolved_work_folder / "solve_data").mkdir(exist_ok=True)
        # Build PathConfig — defaults are PyPI-friendly: the
        # ``flextool`` package directory for static data, CWD for
        # outputs; the solver option folder as a run resolves it
        # (``flextool._solver_config_source``; ``run_chain_from_db`` passes its own).
        from flextool._resources import package_data_path
        from flextool._solver_config_source import read_solver_option_files, resolve_solver_config_source
        _pkg_dir = package_data_path("")
        # Read the files here: a ladder of several folders is read file by file (its top folder alone would lose
        # the lower ones), and a folder found outside a workspace or project this computer set up keeps the
        # database's rules (item 240 B3; ``run_chain_from_db`` hands its own files to the solves).
        solver_option_files = None
        if solver_config_dir is None:
            source = resolve_solver_config_source(run_options=run_options, input_db_url=input_db_url)
            solver_config_dir = source.dir
            solver_option_files = read_solver_option_files(source)
        paths = PathConfig(
            flextool_dir=Path(flextool_dir) if flextool_dir is not None else _pkg_dir,
            solver_config_dir=Path(solver_config_dir) if solver_config_dir is not None else None,
            root_dir=Path(root_dir) if root_dir is not None else Path.cwd(),
            output_path=Path(output_path) if output_path is not None else Path.cwd(),
            work_folder=resolved_work_folder,
            solver_option_files=solver_option_files,
        )
        # A direct caller's load; the run gives the input it has read (``input_data``).
        if input_data is None:
            input_data = with_ordered_periods(load_input(input_db_url, scenario_name, logger=logger), warn=True)
        # The run record lists the scenario's alternatives in rank order.
        run_record.active().note_input(alternatives=list(input_data.alternatives))
        # Solve-level fields — delegated to SolveConfig
        solve = SolveConfig.load(input_data, logger)
        # The run's solver settings are checked before anything else of the run (the timeline included):
        # an option a solver refuses stops the run before its first solve.
        from flextool.engine.solve._solver_dispatch import check_run_solver_settings
        check_run_solver_settings(solve, logger)
        # Timeline-level fields — delegated to TimelineConfig
        timeline = TimelineConfig.load(input_data)

        # Initialization of timeline
        timeline.create_assumptive_parts(solve)
        solve.check_contained_solves_have_timesets()
        # ``timeset_warned``: the warnings this run printed already (see validate_timeset_blocks).
        timeline.validate_timeset_blocks(solve, timeset_warned)
        timeline.create_timeline_from_timestep_duration(solve)

        # Assemble RunnerState — the single cross-cutting state container
        self.state = RunnerState(
            paths=paths, solve=solve, timeline=timeline, logger=logging.getLogger(__name__),
        )
        # The run's operator options (``None`` = read the environment when a reader needs them).
        self.state.run_options = run_options
        # HiGHS thread count (CLI override; solver_runner defaults to 4 when None).
        self.state.highs_threads = highs_threads
        # Phase-timing recorder.  The CLI constructs one earlier and
        # passes it in; direct callers (tests) get a fresh recorder
        # bootstrapped here so timings.csv coverage is consistent
        # across both entry points.  The recorder always lives on
        # ``state.timing_recorder``.
        if timing_recorder is not None:
            self.state.timing_recorder = timing_recorder
        elif self.state.timing_recorder is None:
            self.state.timing_recorder = TimingRecorder(work_folder=resolved_work_folder)
