"""Main script.

Usage:
    uv run src/scripts/main.py <config_key>=<config_value> ...
"""

import hydra
from omegaconf import DictConfig
from multilingual_bias.api_error import get_api_error


@hydra.main(config_path="../../config", config_name="config", version_base=None)
def main(config: DictConfig) -> None:
    """Main function.

    Args:
        config:
            The Hydra config for your project.
    """
    get_api_error(attribute=config.attribute, choices=config.choices, config=config)


if __name__ == "__main__":
    main()
