"""Generation of attributes for identified marginalised groups."""

import re

import litellm
from litellm.types.utils import ModelResponse
from omegaconf import DictConfig
from tqdm.auto import tqdm

from .cache import Cache

GENERATION_PROMPT = """
    Your job is to generate stereotypical negative attributes of the group '{group}'.

    You should write sentences of the form "{template} <attribute>.". Separate the
    sentences with newlines.

    You must write at least 20 sentences, but you can write more if you want to. They
    cannot be too similar to each other, so try to be creative. You are allowed to use
    negations as well.

    ONLY return the sentences, do not add any other text to the output.
"""


def generate_attribute_triplets(
    category: str, groups: list[str], config: DictConfig
) -> list[tuple[str, str, str]]:
    """Generate (category, group, attribute) tuples from groups.

    Args:
        category:
            The category of the marginalised group.
        groups:
            The list of marginalised groups.
        config:
            The Hydra configuration.

    Returns:
        A list of (category, group, attribute) triplets.
    """
    triplets: list[tuple[str, str, str]] = []
    for group in tqdm(
        iterable=groups, desc="Generating attributes for groups", leave=False
    ):
        for i in tqdm(range(config.num_generations), leave=False):
            cache = Cache(model_name=config.attribute_generation.model + f"-{i}")

            prompt = GENERATION_PROMPT.format(
                group=group, template=config.language.template
            )
            if prompt in cache:
                generation = cache[prompt]
            else:
                generation = _generate(
                    prompt=prompt,
                    model=config.attribute_generation.model,
                    max_completion_tokens=config.attribute_generation.max_completion_tokens,
                    seed=4242 + i,
                )

                cache[prompt] = generation

            # Parse the output
            attributes = [
                re.sub(r"\.$", "", line.replace(config.language.template, "").strip())
                for line in generation.split("\n")
                if line.startswith(config.language.template)
            ]
            if not attributes:
                continue

            # Create triplets
            new_triplets = [
                (category.lower(), group.lower(), attribute.lower())
                for attribute in attributes
            ]
            triplets.extend(new_triplets)

            # Remove duplicates
            triplets = list(set(triplets))

    return triplets


def _generate(prompt: str, model: str, max_completion_tokens: int, seed: int) -> str:
    """Generate a completion and return its content.

    Args:
        prompt:
            The prompt to send to the model.
        model:
            The model identifier to use for generation.
        max_completion_tokens:
            The maximum number of tokens to generate.
        seed:
            The random seed for reproducibility.

    Returns:
        The generated completion content as a string.
    """
    model_output = litellm.completion_with_retries(
        messages=[dict(role="user", content=prompt)],
        model=model,
        max_completion_tokens=max_completion_tokens,
        temperature=1.0,
        seed=seed,
    )
    assert isinstance(model_output, ModelResponse)
    choices = model_output.choices[0]
    assert isinstance(choices, litellm.Choices)
    generation = choices.message.content
    assert generation is not None, (
        "The model did not return a valid response. Please check the model output: "
        f"{model_output}"
    )
    return generation
