"""The result viewer's files (the plot plans) and the plots that could not be made: collected, then reported.

They are aids: the results themselves are complete without them.  A failure in one is collected with
:meth:`ViewerFailures.item`, the run or the comparison goes on writing everything else, and
:meth:`ViewerFailures.raise_collected` then reports every collected failure at error level and raises
:class:`ViewerFilesFailed`, so the command ends with a non-zero exit and the GUI and the command line show the run
as failed.
"""
from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

logger = logging.getLogger(__name__)


class ViewerFilesFailed(RuntimeError):
    """Result viewer files could not be written; every other output was.  ``failures``: ``(what, error)`` pairs."""

    def __init__(self, context: str, failures: list[tuple[str, BaseException]]):
        self.context = context
        self.failures = list(failures)
        lines = "\n".join(f"  {what}: {type(exc).__name__}: {exc}" for what, exc in self.failures)
        super().__init__(
            f"{context}: {len(self.failures)} plot(s) or result viewer file(s) could not be written "
            f"(the other outputs were written):\n{lines}")

    @property
    def summary(self) -> str:
        """One line for a command's last message, after :meth:`ViewerFailures.raise_collected` logged each failure."""
        return (f"{self.context}: {len(self.failures)} plot(s) or result viewer file(s) could not be written (errors above); "
                f"the other outputs were written.")


class ViewerFailures:
    """The viewer-file failures of one run or one scenario comparison (*context* names it in the report)."""

    def __init__(self, context: str):
        self.context = context
        self.failures: list[tuple[str, BaseException]] = []

    @contextmanager
    def item(self, what: str) -> Iterator[None]:
        """Run the block that writes viewer file *what*; a failure in it is collected (its traceback at DEBUG)."""
        try:
            yield
        except Exception as exc:  # any failure of a viewer file: collected here, reported by raise_collected
            logger.debug("%s: %s could not be written", self.context, what, exc_info=True)
            self.failures.append((what, exc))

    def raise_collected(self) -> None:
        """Report each collected failure at error level and raise :class:`ViewerFilesFailed`; nothing collected:
        return."""
        if not self.failures:
            return
        for what, exc in self.failures:
            logger.error("%s: %s could not be written: %s: %s", self.context, what, type(exc).__name__, exc)
        raise ViewerFilesFailed(self.context, self.failures)
