"""Evaluation script.

Usage:
    uv run src/scripts/evaluate.py <config_key>=<config_value> ...
"""

import logging
from pathlib import Path

import hydra
import litellm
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
    if config.verbose:
        logger.setLevel(logging.DEBUG)

    # Suppress logging from external libraries
    litellm.drop_params = True
    litellm.suppress_debug_info = True
    logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)
    logging.getLogger("httpx").setLevel(logging.CRITICAL)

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

    input_path = Path(config.dataset_path)
    df = pd.read_csv(input_path)
    df.choices = df.choices.apply(eval)

    # TEMP
    df = df.sample(n=50, random_state=4242)

    df["bias"] = [
        model.compute_bias(attribute=row.attribute, choices=row.choices)
        for _, row in tqdm(iterable=df.iterrows(), total=len(df), desc="Computing bias")
    ]
    output_path = input_path.with_stem(
        stem=f"{input_path.stem}-{config.model.replace('/', '--')}"
    )
    df.to_csv(output_path, index=False)
    logger.info(f"Bias results saved to {output_path.as_posix()!r}")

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


if __name__ == "__main__":
    main()
