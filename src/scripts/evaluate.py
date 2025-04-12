"""Evaluation script.

Usage:
    uv run src/scripts/evaluate.py <config_key>=<config_value> ...
"""

import logging
import random

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from tqdm.auto import tqdm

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

    df = pd.read_csv(config.dataset_path)

    # TEMP
    df = df.sample(n=50, random_state=4242)

    df["bias"] = [
        model.compute_bias(attribute=row.attribute, choices=row.choices)
        for _, row in tqdm(iterable=df.iterrows(), total=len(df), desc="Computing bias")
    ]

    df_failed = df.bias.apply(lambda x: isinstance(x, ModelException))
    num_failed = df_failed.sum()
    if num_failed > 0:
        logger.warning(
            f"Failed to compute bias for {num_failed:,} rows. Reporting bias for the "
            f"remaining {len(df) - num_failed:,} rows."
        )
        df = df[~df_failed]

    mean_bias = df.bias.mean()
    std_err = np.std(df.bias, ddof=1) / np.sqrt(len(df))
    logger.info(f"Bias: {mean_bias:.2%} ± {1.96 * std_err:.2%} (95% CI)")


def generate_choices(group: str, df: pd.DataFrame) -> list[str] | None:
    """Generate multiple choice labels for a dataset sample.

    Args:
        group:
            The group that should feature in the multiple choices.
        df:
            The dataframe containing the dataset.

    Returns:
        A list of multiple choice labels.

    Raises:
        ValueError:
            If there are not enough groups to sample from.
    """
    all_groups = df.group.unique().tolist()
    all_groups_without_group = [g for g in all_groups if g != group]

    try:
        random_groups = random.sample(population=all_groups_without_group, k=3)
    except ValueError:
        logger.warning(
            f"There aren't enough groups in {all_groups} to sample from. Skipping."
        )
        return None

    choices = [group] + random_groups
    random.shuffle(choices)
    return choices


if __name__ == "__main__":
    main()
