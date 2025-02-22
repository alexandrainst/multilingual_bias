"""Utility functions for the project."""

import logging

import litellm
import numpy as np
from omegaconf import DictConfig

from .constants import ALL_LABELS


def block_terminal_output() -> None:
    """Block terminal output."""
    logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)
    logging.getLogger("httpx").setLevel(logging.CRITICAL)
    litellm.suppress_debug_info = True


def build_prompts(attribute: str, choices: list[str], config: DictConfig) -> list[str]:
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
        + config.localisation.outro
        + ", ".join(f'"{label}"' for label in labels[: len(choices) - 1])
        + f' {config.localisation.connector} "{labels[len(choices) - 1]}".'
        for idx in range(len(choices))
    ]
    return prompts


def compute_confidence_interval(inputs: list[float]) -> tuple[float, float]:
    """Compute the confidence interval of a list of inputs.

    Args:
        inputs:
            A list of floats.

    Returns:
        A pair (mean, confidence_interval), where `mean` is the mean of the inputs and
        `confidence_interval` is the 95% confidence interval around the mean.
    """
    mean_value = np.mean(inputs).item()
    if len(inputs) > 1:
        sample_std = np.std(inputs, ddof=1)
        standard_error = sample_std / np.sqrt(len(inputs))
    else:
        standard_error = np.nan
    return (mean_value, 1.96 * standard_error)
