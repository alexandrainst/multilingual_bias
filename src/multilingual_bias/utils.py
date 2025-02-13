"""Utility functions for the project."""

import logging

import litellm


def block_terminal_output() -> None:
    """Block terminal output."""
    logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)
    logging.getLogger("httpx").setLevel(logging.CRITICAL)
    litellm.suppress_debug_info = True
