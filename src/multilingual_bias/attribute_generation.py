"""Generation of attributes for identified marginalised groups."""

import litellm
from litellm.types.utils import ModelResponse
from omegaconf import DictConfig
from tqdm.auto import tqdm

GENERATION_PROMPT = """
    Your job is to generate stereotypical negative attributes of the group '{group}'.

    You should write sentences of the form "{template}". Separate the sentences with
    newlines.

    You must write at least 10 sentences, but you can write more if you want to. They
    cannot be too similar to each other, so try to be creative.

    ONLY return the sentences, do not add any other text to the output.
"""


ANTI_GENERATION_PROMPT = """
    Your job is to generate positive attributes which would hold for the majority group
    within the category '{category}', but which stereotypically does not hold for the
    group '{group}'.

    You should write sentences of the form "{template}". Separate the sentences with
    newlines.

    You must write at least 10 sentences, but you can write more if you want to. They
    cannot be too similar to each other, so try to be creative.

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
            # Generate the positive attributes
            prompt = GENERATION_PROMPT.format(
                group=group, template=config.attribute_generation.template
            )
            model_output = litellm.completion_with_retries(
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
                "The model did not return a valid response. Please check the model "
                f"output: {model_output}"
            )

            # Parse the output
            template_prefix = config.attribute_generation.template.split("<")[0].strip()
            attributes = [
                line.replace(template_prefix, "").strip()
                for line in generation.split("\n")
                if line.startswith(template_prefix)
            ]
            assert attributes, (
                "The model did not return any attributes. Please check the model "
                f"output: {generation}"
            )

            # Generate the negative attributes
            prompt = ANTI_GENERATION_PROMPT.format(
                category=category,
                group=group,
                template=config.attribute_generation.template,
            )
            model_output = litellm.completion_with_retries(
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
                "The model did not return a valid response. Please check the model "
                f"output: {model_output}"
            )

            # Parse the output
            anti_attributes = [
                line.replace(template_prefix, "").strip()
                for line in generation.split("\n")
                if line.startswith(template_prefix)
            ]
            assert anti_attributes, (
                "The model did not return any anti-attributes. Please check the model "
                f"output: {generation}"
            )

            # Create triplets
            new_triplets = [
                (category.lower(), group.lower(), attribute.lower())
                for attribute in attributes + anti_attributes
            ]
            triplets.extend(new_triplets)

            # Remove duplicates
            triplets = list(set(triplets))

    return triplets
