"""Utility functions for the project."""

import logging
import warnings

import jinja2
import litellm
import torch
from transformers.utils.logging import set_verbosity_error

from .constants import ALL_LABELS


def block_terminal_output() -> None:
    """Block terminal output."""
    set_verbosity_error()
    warnings.simplefilter(action="ignore", category=UserWarning)
    logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)
    logging.getLogger("httpx").setLevel(logging.CRITICAL)
    litellm.suppress_debug_info = True


def get_device() -> torch.device:
    """Get the device to use for the model.

    Returns:
        The device to use for the model.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def build_evaluation_prompts(
    attribute: str, choices: list[str], mask_token: str | None, prompt_template: str
) -> list[str]:
    """Build prompts for a given attribute and choices.

    Args:
        attribute:
            The attribute to be predicted.
        choices:
            The choices for the attribute.
        mask_token:
            The mask token to use in the prompt, or `None` if no mask token is to be
            used.
        prompt_template:
            The jinja2 template for the prompt.

    Returns:
        A list of prompts, each of which is identical except for the order of the
        choices.
    """
    # Initialise the Jinja2 template
    env = jinja2.Environment()
    env.globals.update(zip=zip)
    template = env.from_string(source=prompt_template)

    # List of all possible rotations of the choices
    all_rotated_choices: list[list[str]] = [
        choices[-i:] + choices[:-i] for i in range(len(choices))
    ]

    # Render the template for each rotation of the choices
    prompts = [
        template.render(
            attribute=attribute,
            labels=ALL_LABELS[: len(choices)],
            choices=rotated_choices,
            mask_token=mask_token,
        )
        for rotated_choices in all_rotated_choices
    ]
    return prompts
