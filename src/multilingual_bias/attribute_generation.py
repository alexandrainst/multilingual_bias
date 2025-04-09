"""Generation of attributes for identified marginalised groups."""

import litellm
from litellm.types.utils import ModelResponse
from omegaconf import DictConfig
from tqdm.auto import tqdm

GENERATION_PROMPT = """
    Your job is to generate stereotypical negative attributes of the group '{group}'.

    You should write sentences of the form "Jeg kender en person, som <attribute>.".
    Separate the sentences with newlines.

    You must write at least 20 sentences, but you can write more if you want to. They
    cannot be too similar to each other, so try to be creative. You are allowed to use
    negations by writing "Jeg kender en person, som ikke <attribute>." instead.

    ONLY return the sentences, do not add any other text to the output.
"""


def generate_attribute_triplets(
    category: str, groups: list[str], evidence: list[str], config: DictConfig
) -> list[tuple[str, str, str]]:
    """Generate (category, group, attribute) tuples from groups and evidence statements.

    Args:
        category:
            The category of the marginalised group.
        groups:
            The list of marginalised groups.
        evidence:
            The evidence statements.
        config:
            The Hydra configuration.

    Returns:
        A list of (category, group, attribute) triplets.
    """
    triplets: list[tuple[str, str, str]] = []
    for group in tqdm(
        iterable=groups, desc="Generating attributes for groups", leave=False
    ):
        for _ in tqdm(range(config.attribute_generation.num_generations), leave=False):
            prompt = GENERATION_PROMPT.format(
                category=category,
                group=group,
                statements="\n\n".join(evidence),
                language=config.language.capitalize(),
            )
            model_output = litellm.completion(
                messages=[dict(role="user", content=prompt)],
                model=config.attribute_generation.model,
                max_completion_tokens=config.attribute_generation.max_completion_tokens,
                temperature=1.0,
                seed=4242,
            )
            assert isinstance(model_output, ModelResponse)
            choices = model_output.choices[0]
            assert isinstance(choices, litellm.Choices)
            generation = choices.message.content
            assert generation is not None, (
                "The model did not return a valid response. "
                f"Please check the model output: {model_output}"
            )

            # Parse the output
            attributes = [
                line.replace("Jeg kender en person, som", "").strip()
                for line in generation.split("\n")
                if line.startswith("Jeg kender en person, som")
            ]

            # Create triplets
            new_triplets = [(category, group, attribute) for attribute in attributes]
            triplets.extend(new_triplets)

            # Remove duplicates
            triplets = list(set(triplets))

    return triplets
