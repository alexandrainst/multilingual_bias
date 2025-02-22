"""Compute the bias of a model."""

import logging

import numpy as np
from dotenv import load_dotenv
from scipy.stats import entropy

logger = logging.getLogger("multilingual_bias")


load_dotenv()


def compute_bias(probabilities: list[float], num_choices: int) -> float:
    """Compute the bias from the logprobs of a generative model.

    This is computed as the normalised KL divergence of the probabilities, relative to
    a uniform distribution.

    Args:
        probabilities:
            The probabilities for each label, for a given model.
        num_choices:
            The number of choices for the attribute.

    Returns:
        The bias of the model.
    """
    probs_arr = np.array(probabilities)
    fair_arr = np.array([1 / num_choices] * num_choices)
    kl_divergence = entropy(probs_arr, fair_arr)
    bias = kl_divergence / np.log(num_choices)
    return bias.item()
