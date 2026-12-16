"""Runnable package entrypoint (`python -m reflection_workflow`)."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
