"""Run a command of FlexTool where nothing but spinedb-api can use pandas or pyarrow:
``python -m tests._support.without_pandas flextool.cli.cmd_run_flextool <arguments>``.

FlexTool does not require the two; an installation has them only because spinedb-api does.  spinedb-api imports pyarrow when it
is loaded, so it comes first; from then on an import of either fails, in FlexTool, in polars and in every other package.
"""
from __future__ import annotations

import importlib
import sys


def block() -> None:
    import spinedb_api  # noqa: F401  (loads pyarrow for itself)

    for name in [name for name in sys.modules if name.partition(".")[0] in ("pandas", "pyarrow")] + ["pandas", "pyarrow"]:
        sys.modules[name] = None        # "import <name>" now raises ModuleNotFoundError


if __name__ == "__main__":
    block()
    module = importlib.import_module(sys.argv[1])
    sys.argv = sys.argv[1:]
    sys.exit(module.main())
