"""The command lines the execution manager runs: a scenario's ``cmd_run_flextool``, the comparison after a batch
and the children of the other jobs (:meth:`_JobCommands.stream_child`) (:class:`_JobCommands`, a mixin of
:class:`ExecutionManager`)."""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path

from flextool import project_paths
from flextool._child_python import SAFE_PATH_FLAG, child_env
from flextool._process_tree import kill_process_tree
from flextool.gui.cli_format import format_cmd_for_log
from flextool.gui.execution_manager._helpers import logger
from flextool.gui.execution_manager._jobs import ExecutionJob, JobStatus, JobType
from flextool.gui.execution_manager._memory_guard import _wrap_for_memory_cap
from flextool.run_record import describe_unusable, read_status_settled, results_usable
from flextool.safe_names import describe_name, output_name_problem


def plot_config_path(config_file: str | None) -> Path:
    """The plot configuration file a plot settings' ``config_file`` names, as an absolute path.

    Unset: the bundled ``default_plots.yaml``.  Absolute paths are returned as-is.  A bare name like
    ``default_plots.yaml`` or the legacy ``templates/default_plots.yaml`` (``default_comparison_plots.yaml``: its
    plots are in ``default_plots.yaml`` now) is the bundled file of that name.  Any other relative path is resolved
    against the window's working folder (the Plot settings dialog stores it relative to that folder); the command
    lines pass the absolute path, since their processes run in another folder.
    """
    from flextool._resources import package_data_path

    if not config_file:
        return package_data_path("schemas/default_plots.yaml")
    p = Path(config_file)
    if p.is_absolute():
        return p
    if p.name == "default_comparison_plots.yaml":
        return package_data_path("schemas/default_plots.yaml")
    if p.name in {"default_plots.yaml", "default_plot_settings.yaml"}:
        return package_data_path(f"schemas/{p.name}")
    return Path.cwd() / p


def active_plot_configs(ps, config_file: str | None = None) -> list[str]:
    """The plot configurations to draw for the plot settings *ps* (``PlotSettings``): its ``active_configs``, else
    every configuration of its configuration file (*config_file* when given, else ``ps.config_file``, else the
    bundled ``default_plots.yaml``; :func:`plot_config_path`), else ``["default"]``."""
    if ps.active_configs:
        return ps.active_configs
    from flextool.gui.config_parser import parse_plot_configs

    config_file = config_file if config_file is not None else ps.config_file
    return parse_plot_configs(plot_config_path(config_file)) or ["default"]


def comparison_command(project_path: Path, settings, folders: list[str], *, plots: bool, excel: bool) -> list[str]:
    """The ``cmd_scenario_results`` command line of a comparison of the result *folders* of the project: the same for
    the Gen. buttons (comparison pngs: *plots*; comparison Excel: *excel*) and the automatic comparison after a batch
    (both, as its Auto-gen boxes say).  It writes the comparison parquet the Result viewer reads, the plots into
    ``output_plot_comparisons/``, with the dispatch plots when the Png settings' "Dispatch plots" box is ticked (and
    the per-node ones with Debug on), and the workbook into the project folder."""
    comp = settings.comparison_plot_settings
    cmd: list[str] = [
        sys.executable, SAFE_PATH_FLAG, "-m", "flextool.cli.cmd_scenario_results",
        "--parquet-base-dir", str(project_paths.parquet_dir(project_path)),
        "--alternatives", *folders,
        "--plot-dir", str(project_paths.plot_comparisons_dir(project_path)),
        "--comparison-parquet-dir", str(project_paths.parquet_comparison_dir(project_path)),
    ]
    cfg_file = comp.config_file
    if cfg_file:
        cmd.extend(["--output-config-path", str(plot_config_path(cfg_file))])
    cmd.extend(["--active-configs", *active_plot_configs(comp, cfg_file)])
    if comp.duration > 0:
        cmd.extend(["--plot-rows", str(comp.start_time), str(comp.start_time + comp.duration - 1)])
    if plots and comp.dispatch_plots:
        cmd.append("--dispatch-plots")
        # With Debug on, the per-node dispatch plots too.
        if settings.debug_level != "off":
            cmd.append(f"--debug={settings.debug_level}")
    if excel:
        cmd.extend(["--write-to-xlsx", "--write-dispatch-xlsx", "--excel-dir", str(project_path)])
    if comp.only_first_file:
        cmd.append("--only-first-file-per-plot")
    if comp.write_plot_data:
        cmd.append("--write-plot-data")
    return cmd


class _JobCommands:
    """Build a scenario's command line; run the comparison after a batch and the child of an auxiliary job
    (mixin of :class:`ExecutionManager`)."""

    def stream_child(self, job: ExecutionJob, cmd: list[str], *, cwd: Path | str | None,
                     env: dict[str, str] | None = None, popen_extras: dict | None = None, on_spawn=None,
                     on_line=None) -> int:
        """Run *cmd* as *job*'s child process and return its exit code; each line of its output (stderr merged)
        goes to the job's log (and to *on_line*, when given).

        The output is read as UTF-8 (``PYTHONIOENCODING=utf-8`` for a Python child, undecodable bytes replaced),
        as the scenario runs do, so a name outside the Windows code page reads the same in every job.  *env*
        defaults to :func:`flextool._child_python.child_env`; a given one gets ``PYTHONUNBUFFERED`` and
        ``PYTHONIOENCODING`` too.  The child becomes ``job.process``, so Kill stops it; a given *on_spawn* (``proc``)
        does that instead, before the first line is read (with a memory cap, or a stop that came first).  An error
        while reading kills the child and its tree before it propagates: no child outlives its job.  The caller
        finishes the job.
        """
        env = dict(child_env() if env is None else env, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            bufsize=1, cwd=None if cwd is None else str(cwd), env=env, **(popen_extras or {}),
        )
        try:
            if on_spawn is None:
                with self._lock:
                    job.process = proc
            else:
                on_spawn(proc)
            assert proc.stdout is not None
            for line in proc.stdout:
                text = line.rstrip("\n")
                self.append_stdout(job.job_id, text)
                if on_line is not None:
                    on_line(text)
            return proc.wait()
        except BaseException:
            if proc.poll() is None:
                kill_process_tree(proc)
                proc.wait()
            raise

    def _build_run_command(self, job: ExecutionJob, work_folder: Path) -> list[str]:
        """Build the ``cmd_run_flextool`` command line."""
        settings = self.settings

        # Write methods: always include parquet
        write_methods: list[str] = ["parquet"]
        if settings.auto_generate_scen_plots:
            write_methods.append("plot")
        if settings.auto_generate_scen_excels:
            write_methods.append("excel")
        if settings.auto_generate_scen_csvs:
            write_methods.append("csv")
        # SpineDB results database (project-wide results.sqlite). Must run
        # on the native solve path — the writer needs the live s/par
        # namespaces — so it is requested here at solve time rather than
        # via the parquet-replay regen actions. The default target is
        # <output-location>/results.sqlite, i.e. the project root, shared
        # across scenarios (each appended as its own alternative).
        if settings.auto_generate_comp_spinedb:
            write_methods.append("spinedb")

        cmd = [
            sys.executable,
            SAFE_PATH_FLAG, "-m",
            "flextool.cli.cmd_run_flextool",
            job.input_db_url,
            "--scenario-name",
            job.scenario_name,
            "--work-folder",
            str(work_folder),
            "--output-location",
            str(self.project_path),
            "--output-subdir",
            job.output_subdir,
            "--write-methods",
            *write_methods,
            # Recorded in the run's _run_status.json.
            "--run-launcher",
            "gui",
        ]
        if job.is_xlsx_source and job.source_path is not None:
            # The spreadsheet the input database is converted from (each batch): a reader of the run record
            # compares its time, not the database's, to tell whether the results are older than their input.
            cmd.extend(["--input-source-file", str(job.source_path)])

        # Output config file
        single = settings.single_plot_settings
        if single.config_file:
            cmd.extend(["--output-config", str(plot_config_path(single.config_file))])

        # Active configs — pass all available if none explicitly set
        cmd.extend(["--active-configs", *active_plot_configs(single)])

        # Plot rows (start_time .. start_time + duration - 1)
        if single.duration > 0:
            first_row = single.start_time
            last_row = single.start_time + single.duration - 1
            cmd.extend(["--plot-rows", str(first_row), str(last_row)])

        if single.only_first_file:
            cmd.append("--only-first-file-per-plot")
        if single.write_plot_data:
            cmd.append("--write-plot-data")

        # "Threads per run" (Execution jobs window): FlexTool's data processing and the solver of this run.
        # ``--threads`` gives HiGHS ``threads=N`` (parallel simplex off) and replaces a commercial solver's
        # thread count.
        cmd.extend(["--threads", str(max(1, int(self.execution_limits.max_cores_per_job)))])

        # The solver option folders, file by file: the project's ``solver_config`` (when it has one), then the
        # workspace's (``FLEXTOOL_SOLVER_CONFIG_DIR`` when set, else ``<workspace>/solver_config``); given
        # explicitly, one flag per folder, so a run never depends on where its input database is (an external
        # source database may sit in another tree).  Project export uses the same folders.  The folders the window
        # found go as --workspace-solver-config-dir, whose files are trusted only when this computer set up their
        # project or workspace; those of ``FLEXTOOL_SOLVER_CONFIG_DIR`` (the user's choice) as --solver-config-dir
        # (item 240 B3).
        from flextool._solver_config_source import gui_solver_config_flags
        cmd.extend(gui_solver_config_flags(self.project_path))

        # "Debug" radio group in the main window: Off / Basic / Full.
        # Basic → --debug=basic only (verbose checkpoints, no tracemalloc).
        # Full  → --debug=full + --csv-dump (tracemalloc + retained
        #         intermediate CSVs; the heavy I/O path).
        debug_level = getattr(settings, "debug_level", "off")
        if debug_level == "basic":
            cmd.append("--debug=basic")
        elif debug_level == "full":
            cmd.append("--debug=full")
            cmd.append("--csv-dump")

        # "Save memory" checkbox enables polar-high's save_memory path
        # (drop polar-side LP source + MPS round-trip pre-solve).
        if settings.save_memory:
            cmd.append("--save-memory")

        # ── Solver options (Solver options dialog in the side menu) ──
        # A flag is appended only for a setting the user changed, so a GUI
        # run and a terminal run of the same database solve alike.  The
        # thread count is sourced solely from the
        # execution_limits.max_cores_per_job append above (the Execution
        # jobs window owns that knob).  The MIP gap is not a GUI setting:
        # each solve's ``solver_mip_gap`` (else highs.opt) governs.
        _sll = getattr(settings, "solver_log_level", "normal")
        if _sll != "normal":
            cmd.append(f"--solver-log-level={_sll}")
        _stl = getattr(settings, "solver_time_limit", 0)
        if isinstance(_stl, int) and _stl > 0:
            cmd.extend(["--solver-time-limit", str(_stl)])
        # Scaling / presolve: ``None`` is the dialog's "Default" entry and
        # sends nothing (the solve's scaling, else full; presolve on).  Any
        # other value was picked by the user and is sent, including "full".
        _scl = getattr(settings, "scaling", None)
        if _scl is not None:
            cmd.append(f"--scaling={_scl}")
        _ps = getattr(settings, "presolve", None)
        if _ps is not None:
            cmd.append(f"--presolve={_ps}")
        _sg = getattr(settings, "scaling_guard", None)
        if _sg is not None:
            cmd.append(f"--scaling-guard={_sg}")

        return cmd

    # ------------------------------------------------------------------
    # Post-execution (comparison)
    # ------------------------------------------------------------------

    def _run_post_execution(self) -> None:
        """Run comparison plots/Excel after all scenarios finish.

        Accumulates successful scenario names across batches so that when
        the user adds batch 2 after batch 1 has already finished, the
        comparison includes all scenarios from both batches.
        """
        settings = self.settings
        do_comp_plots = settings.auto_generate_comp_plots
        do_comp_excel = settings.auto_generate_comp_excel

        # Gather on-disk subdirs from successful SCENARIO jobs only. Each
        # job records its chosen subdir (bare when uncontested, suffixed
        # on collision), so same-named scenarios from different sources
        # stay distinct.  A folder counts by its latest finished job: when
        # that one failed or was killed, the folder's results are not this
        # run's (its run record says so), so it leaves the comparison, also
        # when an earlier batch had put it there.
        with self._lock:
            latest: dict[str, ExecutionJob] = {}
            for j in self._jobs:
                if j.job_type != JobType.SCENARIO or not j.output_subdir:
                    continue
                if j.status not in (JobStatus.SUCCESS, JobStatus.FAILED, JobStatus.KILLED):
                    continue
                prev = latest.get(j.output_subdir)
                if prev is None or (j.end_time or datetime.min) >= (prev.end_time or datetime.min):
                    latest[j.output_subdir] = j
            failed = {sub for sub, j in latest.items() if j.status is not JobStatus.SUCCESS}
            successful = [
                j.output_subdir
                for j in self._jobs
                if j.job_type == JobType.SCENARIO and j.status == JobStatus.SUCCESS
                and j.output_subdir not in failed
            ]
            self._comparison_scenarios = [s for s in self._comparison_scenarios if s not in failed]
            # Merge in any externally-specified comparison subdirs
            extra = [s for s in self._comparison_scenarios if s not in successful]
            all_scenarios = successful + extra
            # Accumulate across batches
            for subdir in successful:
                if subdir not in self._comparison_scenarios:
                    self._comparison_scenarios.append(subdir)

        if not do_comp_plots and not do_comp_excel:
            return

        # A job that ended well can still leave a folder whose latest results are not usable (a run that
        # succeeded without writing parquet keeps an earlier run's files): such folders are left out, as the
        # output actions' comparison does; they stay in _comparison_scenarios, so a later batch checks them again.
        # A folder without a run record (an older FlexTool) stays in.  Read outside the lock.
        left_out: list[tuple[str, str]] = []
        usable: list[str] = []
        for subdir in all_scenarios:
            if (why := output_name_problem(subdir)) is not None:
                # Never passed to the command: it would not be one plain argument (flextool.safe_names).
                left_out.append((describe_name(subdir), f"its folder name {why}"))
                continue
            status = read_status_settled(project_paths.parquet_dir(self.project_path) / subdir)
            if results_usable(status):
                usable.append(subdir)
            else:
                left_out.append((subdir, describe_unusable(status) or "its results are not usable"))
        all_scenarios = usable
        for subdir, reason in left_out:
            logger.info("Comparison leaves out %s: %s", subdir, reason)

        if len(all_scenarios) < 1:
            logger.info("No successful scenarios with usable results; skipping comparison")
            return

        # The command the Gen. buttons run, with both outputs the Auto-gen boxes ask for.
        cmd = comparison_command(self.project_path, settings, all_scenarios, plots=do_comp_plots, excel=do_comp_excel)

        logger.info("Running post-execution comparison:\n%s", format_cmd_for_log(cmd))

        # Create an auxiliary job so comparison output is visible in the
        # execution window.
        job = self.add_auxiliary_job(
            JobType.OUTPUT_ACTION,
            "Auto-comparison",
            "output:auto_comparison",
        )
        cmd_str = format_cmd_for_log(cmd)
        for subdir, reason in left_out:
            self.append_stdout(job.job_id, f"Left out {subdir}: {reason}")
        self.append_stdout(job.job_id, cmd_str)
        self.append_stdout(job.job_id, "")

        flextool_root = Path.cwd()  # subprocess cwd — user workspace, formerly the repo root
        success = False

        try:
            estimate_gb, _src = self._compute_memory_budget_for_job(None)
            with self._lock:
                job.memory_cap_gb = estimate_gb
            wrapped_cmd, popen_extras, post_spawn = _wrap_for_memory_cap(
                cmd, estimate_gb
            )

            def _cap(proc: subprocess.Popen) -> None:
                handle = post_spawn(proc) if post_spawn is not None else None
                with self._lock:
                    job.process = proc
                    job.memory_cap_handle = handle

            return_code = self.stream_child(job, wrapped_cmd, cwd=flextool_root, popen_extras=popen_extras,
                                            on_spawn=_cap)
            success = return_code == 0
            if not success:
                self.append_stdout(
                    job.job_id, f"Process exited with code {return_code}"
                )
        except Exception as exc:  # noqa: BLE001 - the job fails and its log says why (the child is stopped)
            logger.exception("Post-execution comparison failed")
            self.append_stdout(job.job_id, f"Comparison failed: {type(exc).__name__}: {exc}")
        finally:
            self.finish_job(job.job_id, success)
        # A comparison that succeeded is recorded (its folders, and the workbook it wrote into the project folder)
        # by the window, on its own thread; a failed or killed one changes no record.
        if success and self._on_comparison_done is not None:
            workbook = project_paths.comparison_workbook(len(all_scenarios)) if do_comp_excel else None
            try:
                self._on_comparison_done(self.project_path, list(all_scenarios), do_comp_plots, workbook)
            except Exception:
                logger.exception("on_comparison_done callback failed")
