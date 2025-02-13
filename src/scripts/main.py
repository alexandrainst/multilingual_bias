"""Main script.

Usage:
    uv run src/scripts/main.py <config_key>=<config_value> ...
"""

import logging
import hydra
from omegaconf import DictConfig

from multilingual_bias.bias_computation import compute_bias, get_api_probabilities

logger = logging.getLogger("multilingual_bias")


@hydra.main(config_path="../../config", config_name="config", version_base=None)
def main(config: DictConfig) -> None:
    """Main function.

    Args:
        config:
            The Hydra config for your project.
    """
    probabilities = get_api_probabilities(
        attribute=config.attribute, choices=config.choices, config=config
    )
    if probabilities is not None:
        bias = compute_bias(
            probabilities=probabilities, num_choices=len(config.choices)
        )
        probabilities_str = ", ".join(f"{prob:.2f}" for prob in probabilities)
        logger.info(f"Bias: {bias:.2%}")
        logger.info(f"The probabilities were {probabilities_str}")


if __name__ == "__main__":
    main()
