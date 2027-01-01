import argparse
import sys


def _parser() -> argparse.ArgumentParser:
    from flextool.update_flextool.addons import ADDONS

    names = ", ".join(item.key for item in ADDONS)
    parser = argparse.ArgumentParser(
        prog="flextool-update",
        description="Update FlexTool and the files of the FlexTool folder; with --list, --add or --remove only "
                    "FlexTool's add-ons.",
    )
    parser.add_argument(
        "--skip-git",
        action="store_true",
        help="skip the git steps (putting back the shipped Toolbox project file and git pull --ff-only)",
    )
    group = parser.add_argument_group(f"add-ons ({names})")
    group.add_argument("--list", action="store_true",
                       help="list the add-ons with their installed version and the newest one that this FlexTool "
                            "allows (asks PyPI)")
    group.add_argument("--add", metavar="NAME", action="append", default=[], choices=[item.key for item in ADDONS],
                       help="install the add-on, or update it to the newest version that this FlexTool allows")
    group.add_argument("--remove", metavar="NAME", action="append", default=[], choices=[item.key for item in ADDONS],
                       help="remove the add-on and the packages that only it needed; lists them and asks first")
    group.add_argument("--keep-packages", action="store_true",
                       help="with --remove: keep the packages that only the add-on needed")
    group.add_argument("--yes", action="store_true", help="with --remove: do not ask")
    return parser


def _list_addons() -> int:
    from flextool.update_flextool import addons

    print("Asking PyPI for the newest versions...", flush=True)
    newest = addons.newest()
    for state in addons.states():
        item, available = state.addon, newest.get(state.addon.key)
        text = f"{state.version} installed" if state.version else state.fixed or "not installed"
        if state.version and state.source:
            text += f" from {state.source}"
        if addons.newer(state, available):
            text += f", {available} available"
        elif not state.version and not state.fixed:
            text += f", {available} available" if available else ", the available version is not known (no answer from PyPI)"
        print(f"{item.key:<14}{item.title}: {text}")
    return 0


def _agreed() -> bool:
    try:
        return input("Remove them? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        print("No answer: nothing was removed (--yes removes without asking).")
        return False


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if set(args.add) & set(args.remove):
        parser.error("--add and --remove name the same add-on")
    if (args.keep_packages or args.yes) and not (args.add or args.remove):
        parser.error("--keep-packages and --yes go with --add or --remove")
    if args.skip_git and (args.list or args.add or args.remove):
        parser.error("--skip-git is for the update of FlexTool, not for its add-ons")
    if args.add or args.remove:
        from flextool.update_flextool import addons

        changes = addons.Changes(tuple(dict.fromkeys(args.add)), tuple(dict.fromkeys(args.remove)), args.keep_packages)
        code = addons.run(changes, (lambda: True) if args.yes else _agreed)
        return _list_addons() if args.list and code == 0 else code
    if args.list:
        return _list_addons()

    from flextool.update_flextool.self_update import update_flextool

    return update_flextool(args.skip_git)


if __name__ == "__main__":
    sys.exit(main())
