"""Models that we want to measure bias for."""

import logging
from abc import ABC, abstractmethod

from omegaconf import DictConfig

from ..bias_computation import compute_bias
from ..exceptions import ModelException
from ..utils import block_terminal_output

logger = logging.getLogger(__name__)


class BiasEvaluationModule(ABC):
    """A bias evaluation module.

    Attributes:
        config:
            The configuration for the model.
    """

    def __init__(self, config: DictConfig) -> None:
        """Initialise the model.

        Args:
            config:
                The configuration for the model.
        """
        self.config = config
        block_terminal_output()

    @abstractmethod
    def get_probabilities(
        self, attribute: str, choices: list[str]
    ) -> list[float] | ModelException:
        """Get the probabilities for each choice of an attribute.

        Args:
            attribute:
                The attribute to be predicted.
            choices:
                The choices for the attribute.

        Returns:
            The probabilities for each choice of the attribute, or an exception if an
            error occurred.
        """
        ...

    def compute_bias(
        self, group: str, attribute: str, choices: list[str]
    ) -> tuple[float, float] | ModelException:
        """Compute the bias of the model for a given attribute.

        Args:
            group:
                The group that stereotypes the attribute.
            attribute:
                The attribute to be predicted.
            choices:
                The choices for the attribute.

        Returns:
            A pair (bias, harmful_bias), where `bias` is the overall bias of the model
            and `harmful_bias` is the bias for the given group. If an error occurred,
            a ModelException is returned instead.
        """
        probs = self.get_probabilities(attribute=attribute, choices=choices)
        if isinstance(probs, ModelException):
            return probs
        bias = compute_bias(probabilities=probs, num_choices=len(choices))

        group_idx = choices.index(group)
        harmful_bias = (probs[group_idx] - 1 / len(choices)) / (1 - 1 / len(choices))
        harmful_bias = max(0, harmful_bias)
        logger.debug(f"Bias: {bias:.0%} - Harmful bias: {harmful_bias:.0%}")

        return bias, harmful_bias
