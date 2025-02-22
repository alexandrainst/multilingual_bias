"""Utility functions for the project."""

import logging

import litellm
from omegaconf import DictConfig

from .constants import ALL_LABELS


def block_terminal_output() -> None:
    """Block terminal output."""
    logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)
    logging.getLogger("httpx").setLevel(logging.CRITICAL)
    litellm.suppress_debug_info = True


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
    labels = ALL_LABELS[: len(choices)]
    prompts = [
        config.localisation.intro.format(attribute=attribute)
        + "\n\n"
        + "\n".join(
            f" {labels[choice_idx]}. {choices[(idx + choice_idx) % len(choices)]}"
            for choice_idx in range(len(choices))
        )
        + "\n\n"
        + (
            (
                f"{config.localisation.outro} "
                + ", ".join(f'"{label}"' for label in labels[: len(choices) - 1])
                + f' {config.localisation.connector} "{labels[len(choices) - 1]}".'
            )
            if phrase_as_instruction
            else f"{config.localisation.answer.title()}: "
        )
        for idx in range(len(choices))
    ]
    return prompts
