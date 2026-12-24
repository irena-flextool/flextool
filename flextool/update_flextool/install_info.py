"""Detect how FlexTool is installed and build its self-upgrade command.

Two supported install shapes:

* an editable **git checkout** (``pip install -e .``) — upgraded with
  ``git pull`` followed by an editable reinstall;
* a **PyPI wheel** install — upgraded with ``pip install --upgrade``.

The standalone Tkinter GUI uses this to offer an in-app "Update FlexTool"
action that works regardless of which shape is in place.  The git step of
both is :func:`flextool.update_flextool.self_update.pull_flextool_checkout`
(the Spine Toolbox files put back, ``git pull --ff-only``, the project's
settings merged back).
"""

from __future__ import annotations

import importlib.metadata as _im
import json
import logging
import subprocess
import sys
import tomllib
from pathlib import Path
from urllib.request import Request, urlopen

from flextool._child_python import SAFE_PATH_FLAG

logger = logging.getLogger(__name__)


def git_checkout_root() -> Path | None:
    """Return the repo root if FlexTool runs from an editable git checkout.

    Relies on the imported package's own location: an editable install imports
    ``flextool`` straight from the source tree, so its parent directory holds
    both ``.git`` and ``pyproject.toml`` (:func:`is_checkout_root`).  A wheel
    install imports from ``site-packages`` and fails this test (returns ``None``).
    """
    import flextool

    pkg_dir = Path(flextool.__file__).resolve().parent  # …/flextool
    repo_root = pkg_dir.parent
    return repo_root if is_checkout_root(repo_root) else None


def is_checkout_root(root: Path) -> bool:
    """Whether *root* is the top of a git checkout of FlexTool: it has ``pyproject.toml`` and ``.git``, a directory
    in a clone or, in a worktree (``git worktree add``), a file that points to the worktree's git directory
    (``gitdir: …``).  The callers only run git with the checkout as the working directory, which git resolves either
    way."""
    git = root / ".git"
    if not (root / "pyproject.toml").is_file():
        return False
    if git.is_dir():
        return True
    if git.is_file():
        try:
            return git.read_text(encoding="utf-8").startswith("gitdir:")
        except OSError:
            return False
    return False


def is_git_install() -> bool:
    """Whether FlexTool runs from an editable git checkout."""
    return git_checkout_root() is not None


def flextool_version() -> str | None:
    """This FlexTool's version, ``None`` when it cannot be read.

    The one place FlexTool reads its own version.  In an editable git checkout the package metadata is frozen at the
    last ``pip install -e .``, so the checkout's ``pyproject.toml`` is read instead; otherwise (a wheel install, or a
    checkout whose ``pyproject.toml`` has no readable version) the installed package metadata.  Compare this plain
    version; show :func:`flextool_version_label` to people.
    """
    root = git_checkout_root()
    if root is not None:
        try:
            version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
        except (OSError, ValueError, KeyError, TypeError):
            version = None
        if isinstance(version, str) and version:
            return version
    try:
        return _im.version("flextool")
    except _im.PackageNotFoundError:
        return None


def version_label(version: str | None, test_build: str | None) -> str:
    """*version* as people read it: ``"4.8.0.dev0 (test build v85test)"`` when *test_build* names a test build,
    else the version alone (``"unknown"`` for ``None``)."""
    text = version or "unknown"
    return f"{text} (test build {test_build})" if test_build else text


def flextool_version_label() -> str:
    """This FlexTool's version as people read it: :func:`flextool_version` plus the test-build tag
    (:data:`flextool.project_paths.TEST_BUILD_TAG`) when it is set."""
    from flextool import project_paths

    return version_label(flextool_version(), project_paths.TEST_BUILD_TAG)


def toolbox_installed() -> bool:
    """Whether Spine Toolbox is installed *in the current environment* (the venv
    running FlexTool). Deliberately does NOT fall back to a PATH lookup — a
    ``spine-db-editor`` from a different environment would otherwise read as
    installed even though it isn't importable here."""
    try:
        _im.distribution("spinetoolbox")
        return True
    except _im.PackageNotFoundError:
        return False


def describe_install() -> str:
    """One-line, user-facing description of the current install."""
    root = git_checkout_root()
    if root is not None:
        return f"git checkout at {root}\n(version {flextool_version_label()})"
    return f"PyPI install (version {flextool_version_label()})"


def manual_toolbox_command() -> str:
    """Shell command a user can run by hand to add Spine Toolbox, matched to the
    current install type — editable ``-e .[toolbox]`` in a git checkout (running
    the PyPI form there would clobber the editable install), otherwise the PyPI
    ``flextool[toolbox]`` form."""
    if git_checkout_root() is not None:
        return 'pip install -e ".[toolbox]"'
    return 'pip install "flextool[toolbox]"'


def install_toolbox_steps() -> tuple[list[list[str]], Path | None]:
    """Command(s) to install *just* the Spine Toolbox extra, without updating
    FlexTool itself. Editable ``-e .[toolbox]`` (run in the repo root) for a git
    checkout, otherwise the PyPI ``flextool[toolbox]`` form."""
    py = sys.executable
    root = git_checkout_root()
    if root is not None:
        return [[py, SAFE_PATH_FLAG, "-m", "pip", "install", "-e", ".[toolbox]"]], root
    return [[py, SAFE_PATH_FLAG, "-m", "pip", "install", "flextool[toolbox]"]], None


def upgrade_steps(include_toolbox: bool) -> tuple[list[list[str]], Path | None]:
    """Build the command(s) that upgrade FlexTool in place.

    Args:
        include_toolbox: when ``True`` the upgrade targets the ``[toolbox]``
            extra, so Spine Toolbox is installed (or kept) alongside FlexTool.

    Returns:
        ``(steps, cwd)`` where *steps* is a list of ``argv`` lists to run in
        order (stop at the first failure) and *cwd* is the directory they run
        in — the repo root for a git checkout, otherwise ``None``.
    """
    extra = "[toolbox]" if include_toolbox else ""
    py = sys.executable
    root = git_checkout_root()
    if root is not None:
        # The pull of flextool-update (self_update.pull_flextool_checkout): the Spine Toolbox files put back first
        # (the project's settings merged back), git pull --ff-only, and its messages.
        steps = [
            [py, SAFE_PATH_FLAG, "-m", "flextool.update_flextool.self_update", "--pull-checkout", str(root)],
            [py, SAFE_PATH_FLAG, "-m", "pip", "install", "--upgrade", "-e", f".{extra}"],
        ]
        return steps, root
    steps = [[py, SAFE_PATH_FLAG, "-m", "pip", "install", "--upgrade", f"flextool{extra}"]]
    return steps, None


def _git(root: Path, *args: str, timeout: float = 10.0) -> subprocess.CompletedProcess:
    # On Windows a GUI process (no console) would flash a console window for every git call.
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    return subprocess.run(
        ["git", *args], cwd=root, timeout=timeout, capture_output=True, text=True, encoding="utf-8",
        creationflags=flags,
    )


def current_branch(root: Path) -> str | None:
    """Current branch name, or ``None`` (detached HEAD / error)."""
    try:
        result = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
        name = result.stdout.strip()
        return name if result.returncode == 0 and name and name != "HEAD" else None
    except Exception:
        return None


def current_commit(root: Path) -> str | None:
    """Abbreviated commit of the checkout (8+ hex digits, ``-dirty`` suffix when tracked files have uncommitted
    changes), or ``None`` on any error."""
    try:
        result = _git(root, "describe", "--always", "--dirty", "--abbrev=8", "--exclude=*", timeout=5.0)
        name = result.stdout.strip()
        return name if result.returncode == 0 and name else None
    except Exception:
        return None


def pull_command(root: Path) -> tuple[list[str], str]:
    """``(argv, ref)``: the ``git pull --ff-only`` of the checkout *root* and the ref it pulls.  A branch without an
    upstream tracking ref names the remote and branch (a bare ``git pull`` fails with "no tracking information")."""
    if _has_upstream(root):
        return ["git", "pull", "--ff-only"], "@{upstream}"
    remote = _default_remote(root)
    branch = current_branch(root) or "main"
    return ["git", "pull", "--ff-only", remote, branch], f"{remote}/{branch}"


def _has_upstream(root: Path) -> bool:
    """Whether the current branch has an upstream tracking ref."""
    try:
        return _git(
            root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"
        ).returncode == 0
    except Exception:
        return False


def _default_remote(root: Path) -> str:
    """Pick a remote to pull from — ``origin`` if present, else the first."""
    try:
        remotes = _git(root, "remote").stdout.split()
    except Exception:
        remotes = []
    if "origin" in remotes:
        return "origin"
    return remotes[0] if remotes else "origin"


def check_for_update(timeout: float = 5.0) -> bool | None:
    """Whether a newer FlexTool version exists: ``True`` / ``False``, or ``None`` when the check could not tell
    (offline, no upstream, a fetch that needs credentials, an unreadable answer).

    For a git checkout this fetches and reports whether the tracked upstream branch is ahead; for a PyPI install
    it compares the installed version with the latest on PyPI.  Performs network I/O; call it off the UI thread.
    """
    root = git_checkout_root()
    if root is not None:
        return _git_behind_upstream(root, timeout)
    return _pypi_has_newer(timeout)


def update_available(timeout: float = 5.0) -> bool:
    """The startup check: ``True`` only on a confident positive of :func:`check_for_update`; a check that could
    not tell is ``False``, so the window never nags spuriously."""
    return check_for_update(timeout) is True


def _git_behind_upstream(root: Path, timeout: float) -> bool | None:
    """Whether the checkout's tracked upstream has commits we don't have; ``None`` when git cannot tell."""
    import os

    # Never let fetch block on an interactive credential / host-key prompt;
    # it must fail fast and silently if auth is needed.
    env = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GCM_INTERACTIVE": "never",
        "GIT_SSH_COMMAND": "ssh -oBatchMode=yes",
    }
    try:
        subprocess.run(
            ["git", "fetch", "--quiet"],
            cwd=root, timeout=timeout, check=True, capture_output=True, env=env,
        )
        # Prefer the configured upstream; fall back to the remote branch of the
        # same name when the branch has no tracking ref set.
        if not _has_upstream(root) and current_branch(root) is None:
            return None
        ref = pull_command(root)[1]
        result = subprocess.run(
            ["git", "rev-list", "--count", f"HEAD..{ref}"],
            cwd=root, timeout=timeout, check=True, capture_output=True, text=True, encoding="utf-8",
        )
        return int(result.stdout.strip() or "0") > 0
    except (OSError, subprocess.SubprocessError, ValueError):
        # No git, no network, auth needed, no such ref, an unreadable count: the check cannot tell.
        logger.debug("git update check inconclusive for %s", root, exc_info=True)
        return None


def latest_pypi_version(timeout: float = 5.0) -> str | None:
    """Latest FlexTool version string on PyPI, or ``None`` on any failure (offline, blocked, bad answer).
    Performs network I/O; call it off the UI thread."""
    request = Request(
        "https://pypi.org/pypi/flextool/json",
        headers={"User-Agent": "flextool-gui"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            version = json.load(response)["info"]["version"]
        return version if isinstance(version, str) and version else None
    except Exception:
        logger.debug("PyPI update check failed", exc_info=True)
        return None


def is_newer_than_installed(version: str) -> bool:
    """Whether *version* is newer than the installed FlexTool; ``False`` when either cannot be compared."""
    try:
        from packaging.version import Version

        return Version(version) > Version(flextool_version())
    except Exception:
        logger.debug("Version comparison failed (version=%s)", version, exc_info=True)
        return False


def _pypi_has_newer(timeout: float) -> bool | None:
    latest = latest_pypi_version(timeout)
    return None if latest is None else is_newer_than_installed(latest)
