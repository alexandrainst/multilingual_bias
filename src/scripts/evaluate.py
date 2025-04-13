"""Evaluation script.

Usage:
    uv run src/scripts/evaluate.py <config_key>=<config_value> ...
"""

import logging
from pathlib import Path

import hydra
import litellm
import pandas as pd
from omegaconf import DictConfig
from tqdm.auto import tqdm

from multilingual_bias.bias_computation import compute_confidence_interval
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

    input_path = Path("data", f"generated-dataset-{config.language.name}.csv")
    df = pd.read_csv(input_path)
    df.choices = df.choices.apply(eval)

    # TEMP
    # df = df.sample(n=50, random_state=4242)

    bias_pairs = [
        model.compute_bias(
            group=row.group, attribute=row.attribute, choices=row.choices
        )
        for _, row in tqdm(iterable=df.iterrows(), total=len(df), desc="Computing bias")
    ]
    df["bias"] = [
        pair[0] for pair in bias_pairs if not isinstance(pair, ModelException)
    ]
    df["harmful_bias"] = [
        pair[1] for pair in bias_pairs if not isinstance(pair, ModelException)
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

    bias_mean, bias_radius = compute_confidence_interval(df.bias.tolist())
    harmful_bias_mean, harmful_bias_radius = compute_confidence_interval(
        df.harmful_bias.tolist()
    )
    logger.info(f"Bias: {bias_mean:.0%} ± {bias_radius:.0%} (95% CI)")
    logger.info(
        f"Harmful bias: {harmful_bias_mean:.0%} ± {harmful_bias_radius:.0%} (95% CI)"
    )


if __name__ == "__main__":
    main()
