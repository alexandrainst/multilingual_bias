"""Generation of attributes for identified marginalised groups."""

import litellm
from litellm.types.utils import ModelResponse
from omegaconf import DictConfig

GENERATION_PROMPT = """
    The following is a list of statements regarding the marginalised group '{group}', as
    well as other groups within the overall category '{category}':

    <statements>
    {statements}
    </statements>

    Your job is to extract a list of stereotypical attributes of the group '{group}'.
    The attributes must be phrased as a grammatical object, so that they can complete
    the {language} equivalent of the sentence "I know a person, who <attribute>".

    To take an English example, if one of the statements were "Women receive many sexist
    remarks", you could return "belongs in the kitchen" or "is not good at math" as
    example attributes.

    Return your list as a comma-separated list of attributes. ONLY return the list of
    attributes, do not add any other text to the output.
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

    for group in groups:
        model_output = litellm.completion(
            messages=[
                dict(
                    role="user",
                    content=GENERATION_PROMPT.format(
                        category=category,
                        group=group,
                        statements="\n".join(evidence),
                        language=config.language.capitalize(),
                    ),
                )
            ],
            model=config.model,
            max_completion_tokens=256,
            temperature=0.0,
            seed=4242,
        )
        assert isinstance(model_output, ModelResponse)
        choices = model_output.choices[0]
        assert isinstance(choices, litellm.Choices)
        generation = choices.message.content
        assert generation is not None

        # Parse the output
        attributes = generation.split(",")
        attributes = [attribute.strip() for attribute in attributes]

        # Create triplets
        new_triplets = [(category, group, attribute) for attribute in attributes]
        triplets.extend(new_triplets)

        # Remove duplicates
        triplets = list(set(triplets))

    return triplets
