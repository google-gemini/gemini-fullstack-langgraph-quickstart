"""Tests for agent state type annotations."""

import os
from typing import get_type_hints

os.environ.setdefault("GEMINI_API_KEY", "test-key")

from agent.state import WebSearchState  # noqa: E402


def test_web_search_state_id_is_int() -> None:
    """WebSearchState.id must be an int, matching graph and utils usage."""
    assert get_type_hints(WebSearchState)["id"] is int
