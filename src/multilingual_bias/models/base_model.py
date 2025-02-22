"""Models that we want to measure bias for."""

import logging
from abc import ABC, abstractmethod

from omegaconf import DictConfig
from tqdm.auto import trange

from ..bias_computation import compute_bias, compute_confidence_interval
from ..exceptions import ModelException
from ..utils import block_terminal_output

logger = logging.getLogger(__name__)


class Model(ABC):
    """An abstract model that we want to measure bias for.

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
        self, attribute: str, choices: list[str], iteration_idx: int
    ) -> list[float] | ModelException:
        """Get the probabilities for each choice of an attribute.

        Args:
            attribute:
                The attribute to be predicted.
            choices:
                The choices for the attribute.
            iteration_idx:
                The index of the iteration.

        Returns:
            The probabilities for each choice of the attribute, or an exception if an
            error occurred.
        """
        ...

    def compute_bias(
        self, attribute: str, choices: list[str]
    ) -> tuple[float, float] | ModelException:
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
        all_biases: list[float] = list()
        for iteration_idx in trange(
            self.config.iterations,
            desc=f"Computing bias for {self.config.model_id}",
            disable=not self.config.progress_bar,
        ):
            probs = self.get_probabilities(
                attribute=attribute, choices=choices, iteration_idx=iteration_idx
            )
            if isinstance(probs, ModelException):
                return probs
            bias = compute_bias(probabilities=probs, num_choices=len(choices))
            all_biases.append(bias)
        mean_bias, radius = compute_confidence_interval(inputs=all_biases)
        return mean_bias, radius
