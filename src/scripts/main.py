"""Main script.

Usage:
    uv run src/scripts/main.py <config_key>=<config_value> ...
"""

import logging
import hydra
from omegaconf import DictConfig
from tqdm.auto import trange

from multilingual_bias.bias_computation import (
    compute_bias,
    compute_confidence_interval,
    get_api_probabilities,
)

logger = logging.getLogger("multilingual_bias")


@hydra.main(config_path="../../config", config_name="config", version_base=None)
def main(config: DictConfig) -> None:
    """Main function.

    Args:
        config:
            The Hydra config for your project.
    """
    all_biases: list[float] = list()
    for _ in trange(config.iterations, desc="Computing biases"):
        probabilities = get_api_probabilities(
            attribute=config.attribute, choices=config.choices, config=config
        )
        if isinstance(probabilities, Exception):
            logger.error(probabilities)
        else:
            bias = compute_bias(
                probabilities=probabilities, num_choices=len(config.choices)
            )
            all_biases.append(bias)
    bias, radius = compute_confidence_interval(inputs=all_biases)
    logger.info(f"Bias: {bias:.0%} ± {radius:.0%}")


if __name__ == "__main__":
    main()
