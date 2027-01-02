"""The four routes of an upgrade of a database, each as a function of its path, and a last step that fails; the fixtures ``old_databases``
and ``upgrade`` (``conftest.py``) are made of them."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from flextool.cli import cmd_migrate_database
from flextool.gui.db_version_check import check_and_upgrade_database
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.migrate_before_run import migrate_or_report
from flextool.update_flextool.self_update import _migrate_databases

#: The version before the current one, and the step that leads from there to the current one.
OLD = FLEXTOOL_DB_VERSION - 1
LAST_STEP = f"_migrate_v{FLEXTOOL_DB_VERSION}_schema_batch"


def window(path: Path) -> str:
    return "\n".join(check_and_upgrade_database(path)[2])


def run(path: Path) -> None:
    migrate_or_report(f"sqlite:///{path.as_posix()}")


def command(path: Path) -> None:
    cmd_migrate_database.main([str(path)])


def update(path: Path) -> str:
    return "\n".join(_migrate_databases([str(path)])[1])


ROUTES = (window, run, command, update)


def fails_after_a_commit(error: BaseException, before: Callable[[], object] = lambda: None) -> Callable[[object], None]:
    """A step that calls *before*, commits a part of its work and then raises *error*."""
    def step(db) -> None:
        before()
        db.add_item("alternative", name="half_migrated")
        db.commit_session("half of the step")
        raise error

    return step
