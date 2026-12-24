import argparse
import sys

from flextool.update_flextool.self_update import update_flextool


def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument(
        "--skip-git",
        action="store_true",
        help="skip the git steps (putting back the shipped Toolbox project file and git pull --ff-only)",
    )
    args = arg_parser.parse_args()
    return update_flextool(args.skip_git)


if __name__ == "__main__":
    sys.exit(main())
