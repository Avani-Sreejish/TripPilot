"""Entry point for `adk web` / `adk run trip_pilot_adk` (ADK's dev UI looks for `root_agent`)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agents import build_root_agent  # noqa: E402

root_agent = build_root_agent()
