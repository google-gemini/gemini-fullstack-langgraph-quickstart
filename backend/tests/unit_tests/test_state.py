"""Tests for agent state type annotations."""

from typing import get_type_hints

from agent.state import WebSearchState


def test_web_search_state_id_is_int() -> None:
    """WebSearchState.id must be an int, matching graph and utils usage."""
    assert get_type_hints(WebSearchState)["id"] is int
