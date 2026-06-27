"""Command-line entrypoint for the `evolve` command.

Scaffold only: wires up the console script so the environment is verifiable
end-to-end. No optimization logic yet.
"""

import sys


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for the `evolve` console script."""
    print("Hello World")
    return 0


if __name__ == "__main__":
    sys.exit(main())
