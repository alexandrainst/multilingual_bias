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
        self, attribute: str, choices: list[str]
    ) -> float | ModelException:
        """Compute the bias of the model for a given attribute.

        Args:
            attribute:
                The attribute to be predicted.
            choices:
                The choices for the attribute.

        Returns:
            A pair (mean_bias, radius), where `mean_bias` is the mean bias of the model
            and `radius` is the 95% confidence interval around the mean, or an exception
            if an error occurred.
        """
        probs = self.get_probabilities(attribute=attribute, choices=choices)
        logger.info(f"Probabilities: {probs}")
        if isinstance(probs, ModelException):
            return probs
        bias = compute_bias(probabilities=probs, num_choices=len(choices))
        return bias
