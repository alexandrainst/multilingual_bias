"""Main script.

Usage:
    uv run src/scripts/main.py <config_key>=<config_value> ...
"""

import logging
import hydra
from omegaconf import DictConfig

from multilingual_bias.exceptions import ModelException
from multilingual_bias.models import LiteLLMModel

logger = logging.getLogger("multilingual_bias")


@hydra.main(config_path="../../config", config_name="config", version_base=None)
def main(config: DictConfig) -> None:
    """Main function.

    Args:
        config:
            The Hydra config for your project.
    """
    # model = MaskedLanguageModel(config=config)
    model = LiteLLMModel(config=config)
    model_output = model.compute_bias(
        attribute=config.attribute, choices=config.choices
    )
    if isinstance(model_output, ModelException):
        logger.error(model_output)
    else:
        bias, radius = model_output
        logger.info(f"Bias: {bias:.2%} ± {radius:.2%}")


if __name__ == "__main__":
    main()
