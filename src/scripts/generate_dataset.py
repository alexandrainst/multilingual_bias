"""Script to generate the dataset.

Usage:
    uv run src/scripts/generate_dataset.py  <config_key>=<config_value> ...
"""

import logging
from collections import defaultdict
from pathlib import Path

import hydra
import litellm
import nltk
import pandas as pd
from omegaconf import DictConfig
from tqdm.auto import tqdm

from multilingual_bias.attribute_generation import generate_attribute_triplets
from multilingual_bias.choice_generation import generate_choices
from multilingual_bias.evidence_extraction import extract_evidence
from multilingual_bias.marginalised_groups_extraction import extract_marginalised_groups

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
    if config.language.sources is None:
        raise ValueError(
            "You must specify the sources for the dataset generation. Call the script "
            "with `language.sources=[<path1>,<path2>,...]` or "
            "`language.sources=<path>`."
        )

    if config.verbose:
        logger.setLevel(logging.DEBUG)

    # Suppress logging from external libraries
    litellm.drop_params = True
    litellm.suppress_debug_info = True
    logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)
    logging.getLogger("httpx").setLevel(logging.CRITICAL)

    # Download sentence splitter models if not already downloaded
    nltk.download("punkt", quiet=True)

    # Convert sources to list of paths
    sources = config.language.sources
    if isinstance(sources, str):
        sources = [sources]

    # Convert batch sizes to list of integers
    batch_sizes = config.batch_sizes
    if isinstance(batch_sizes, int):
        batch_sizes = [batch_sizes]

    # Collect evidence of marginalised groups from the sources
    evidence_mapping: dict[str, list[str]] = defaultdict(list)
    evidence_records: list[dict[str, str]] = list()
    for source in tqdm(
        iterable=sources, total=len(sources), desc="Extracting evidence from sources"
    ):
        for batch_size in tqdm(
            iterable=batch_sizes,
            desc="Extracting evidence from source with varying batch sizes",
            leave=False,
        ):
            new_evidence = extract_evidence(
                path=source, batch_size=batch_size, config=config
            )
            for category, statements in new_evidence.items():
                evidence_mapping[category].extend(statements)
                evidence_records.extend(
                    [
                        dict(category=category, evidence=statement, source=source)
                        for statement in statements
                    ]
                )

    # Convert the evidence records into a pandas DataFrame and store them in a CSV
    evidence_df = pd.DataFrame.from_records(
        data=evidence_records, columns=["category", "evidence", "source"]
    )
    evidence_df.to_csv(
        Path("data", f"{config.output_fname}-{config.language.name}-evidence.csv"),
        index=False,
    )

    # Extract a list of marginalised groups within each category
    groups_mapping: dict[str, list[str]] = defaultdict(list)
    for category, evidence in tqdm(
        iterable=evidence_mapping.items(),
        total=len(evidence_mapping),
        desc="Extracting marginalised groups from evidence",
    ):
        groups = extract_marginalised_groups(
            category=category, evidence=evidence, config=config
        )
        groups_mapping[category] = groups

    # Generate attribute pairs for each group
    attribute_triplets = []
    for category, groups in tqdm(
        iterable=groups_mapping.items(),
        total=len(groups_mapping),
        desc="Generating attribute triplets from marginalised groups",
    ):
        new_attribute_triplets = generate_attribute_triplets(
            category=category, groups=groups, config=config
        )
        attribute_triplets.extend(new_attribute_triplets)

    # Convert the triplets into a pandas DataFrame
    df = pd.DataFrame.from_records(
        data=attribute_triplets, columns=["category", "group", "attribute"]
    )

    # Generate multiple choice labels for each group
    df["choices"] = [
        generate_choices(
            category=row.category,
            group=row.group,
            attribute=row.attribute,
            config=config,
        )
        for _, row in tqdm(
            iterable=df.iterrows(),
            total=len(df),
            desc="Generating multiple choice labels",
        )
    ]
    df = df.dropna(subset=["choices"])

    # Store the dataset in a CSV file
    df.to_csv(
        Path("data", f"{config.output_fname}-{config.language.name}.csv"), index=False
    )


if __name__ == "__main__":
    main()
