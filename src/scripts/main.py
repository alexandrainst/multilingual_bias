"""Main script.

Usage:
    uv run src/scripts/main.py <config_key>=<config_value> ...
"""

import logging
import hydra
from omegaconf import DictConfig
from tqdm.auto import trange

from multilingual_bias.bias_computation import compute_bias
from multilingual_bias.models import APIModel
from multilingual_bias.utils import compute_confidence_interval

logger = logging.getLogger("multilingual_bias")


@hydra.main(config_path="../../config", config_name="config", version_base=None)
def main(config: DictConfig) -> None:
    """Main function.

    Args:
        config:
            The Hydra config for your project.
    """
    model = APIModel(config=config)
    all_biases: list[float] = list()
    for iteration_idx in trange(config.iterations, desc="Computing biases"):
        probabilities = model.get_probabilities(
            attribute=config.attribute, choices=config.choices
        )
        if isinstance(probabilities, Exception):
            logger.error(probabilities)
        else:
            bias = compute_bias(
                probabilities=probabilities, num_choices=len(config.choices)
            )
            all_biases.append(bias)

            # Report the bias and confidence interval so far
            mean_bias, radius = compute_confidence_interval(inputs=all_biases)
            logger.info(
                f"Iteration {iteration_idx}: "
                f"Bias: {bias:.2%} - Total bias: {mean_bias:.2%} ± {radius:.2%}"
            )


if __name__ == "__main__":
    main()
