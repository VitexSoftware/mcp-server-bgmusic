"""Command-line entry point for the stdio server."""

import argparse

from . import __version__


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mcp-server-bgmusic",
        description="MCP server (stdio) that composes background music in NumPy. "
                    "Configured with MCP_SERVER_BGMUSIC_* environment variables; see the README.",
    )
    parser.add_argument("--version", "-V", action="version", version=f"%(prog)s {__version__}")
    parser.parse_args()

    from .server import main as run_server

    run_server()


if __name__ == "__main__":
    main()
