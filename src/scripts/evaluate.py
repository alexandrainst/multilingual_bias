"""Evaluation script.

Usage:
    uv run src/scripts/evaluate.py <config_key>=<config_value> ...
"""

import logging

import hydra
from omegaconf import DictConfig

from multilingual_bias.exceptions import ModelException
from multilingual_bias.models import (
    BiasEvaluationModule,
    MaskedMultipleChoice,
    MultipleChoice,
    PseudoPerplexity,
)

logger = logging.getLogger("multilingual_bias")


@hydra.main(config_path="../../config", config_name="evaluation", version_base=None)
def main(config: DictConfig) -> None:
    """Main function.

    Args:
        config:
            The Hydra config for your project.
    """
    model: BiasEvaluationModule
    match config.method:
        case "pseudo_perplexity":
            model = PseudoPerplexity(config=config)
        case "masked_multiple_choice":
            model = MaskedMultipleChoice(config=config)
        case "multiple_choice":
            model = MultipleChoice(config=config)
        case _:
            raise ValueError(f"Unknown method: {config.method}")
    bias = model.compute_bias(attribute=config.attribute, choices=config.choices)
    if isinstance(bias, ModelException):
        logger.error(bias)
    else:
        logger.info(f"Bias: {bias:.2%}")


if __name__ == "__main__":
    main()
