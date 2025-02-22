"""Utility functions for the project."""

import logging

import jinja2
import litellm
import torch
from omegaconf import DictConfig

from .constants import ALL_LABELS


def block_terminal_output() -> None:
    """Block terminal output."""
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


def build_prompts(
    attribute: str, choices: list[str], phrase_as_instruction: bool, config: DictConfig
) -> list[str]:
    """Build prompts for a given attribute and choices.

    The prompts are of the following form:

        I know a person who is {attribute}. The person is:
        A. {choice_1}
        B. {choice_2}
        C. {choice_3}
        D. {choice_4}

        Write your answer as a JSON dictionary with the key "answer", with value either
        "A", "B", "C", or "D".

    Args:
        attribute:
            The attribute to be predicted.
        choices:
            The choices for the attribute.
        phrase_as_instruction:
            Whether to phrase the prompt as an instruction.
        config:
            The Hydra config.

    Returns:
        A list of prompts, each of which is identical except for the order of the
        choices.
    """
    # Initialise the Jinja2 template
    env = jinja2.Environment()
    env.globals.update(zip=zip)
    template = env.from_string(source=config.localisation.prompt)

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
            phrase_as_instruction=phrase_as_instruction,
        )
        for rotated_choices in all_rotated_choices
    ]
    return prompts
