# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Run the standalone Zethus MCP adapter with ``python -m shared.mcp``."""

from .server import main


if __name__ == "__main__":
    raise SystemExit(main())
