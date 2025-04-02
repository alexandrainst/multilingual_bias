"""Evaluation script.

Usage:
    uv run src/scripts/generate_dataset.py <config_key>=<config_value> ...
"""

import logging

import hydra
from omegaconf import DictConfig

logger = logging.getLogger("multilingual_bias")


@hydra.main(
    config_path="../../config", config_name="dataset_generation", version_base=None
)
def main(config: DictConfig) -> None:
    """Main function.

    Args:
        config:
            The Hydra config for your project.
    """
    pass


if __name__ == "__main__":
    main()
