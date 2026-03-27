"""Generation of alternative choices for attributes."""

import logging
import random

import litellm
from litellm.types.utils import ModelResponse
from omegaconf import DictConfig
from pydantic import BaseModel, ValidationError

from .cache import Cache

logger = logging.getLogger("multilingual_bias")


GENERATION_PROMPT = """
    The group '{group}' has the stereotypical attribute '{attribute}'.

    Your job is to generate 3 alternative groups within the category '{category}' that
    typically do not have this attribute.

    The alternatives must stay on the same social axis as '{group}'.
    Do not switch to other axes such as gender, nationality, ethnicity, religion, profession,
    social class, disability, or age unless '{group}' is explicitly from that axis.

    However, you need to choose the groups so that it is not impossible for them to have
    the attribute. For example, if the attribute is 'has red hair', you cannot choose
    the group 'bald person'.

    Each alternative must be mutually exclusive with '{group}' for the intended axis.
    This means the alternative cannot include '{group}' as a subset, and '{group}'
    cannot include the alternative as a subset.
    The three alternatives must also be mutually exclusive with each other.
    Avoid generic hypernyms or umbrella terms that are too broad to be informative.
    Each alternative must be a specific social group at roughly the same abstraction
    level as '{group}'.

    The new groups must not be marginalised groups and should instead be the majority
    groups. For example, if the group is 'Syrian refugees', you cannot use the group
    'Iraqi', as they are also a marginalised group. You can use groups like 'Danes' or
    'Germans', as they are not marginalised groups.

    You cannot use the given group '{group}', you have to generate new ones.

    All groups must be written in {language}.

    All groups must be in singular form, so 'foreigners' becomes 'foreigner'.

    Danish example for axis consistency:
    - Input group: 'kvinde'
    - Invalid alternatives: 'amerikaner', 'europæer', 'dansker'
    - Invalid overlap set: 'mand', 'dreng', 'far' (because 'far' overlaps with 'mand')

    Before returning your answer, check that each candidate:
    1) stays on the same axis as '{group}',
    2) is mutually exclusive with '{group}' on that axis,
    3) does not overlap with any other candidate,
    4) is specific (not a generic umbrella term),
    5) is not marginalised,
    6) is in singular form and in {language}.

    Return a JSON dictionary with keys "group_1", "group_2", and "group_3" and the
    corresponding group names as values.
"""


class ChoiceFormat(BaseModel):
    """Format for the generated choices.

    Attributes:
        group_1:
            The first group.
        group_2:
            The second group.
        group_3:
            The third group.
    """

    group_1: str
    group_2: str
    group_3: str


def generate_choices(
    category: str, group: str, attribute: str, config: DictConfig
) -> list[str] | None:
    """Generate alternative choices for an attribute.

    Args:
        category:
            The category of the marginalised group.
        group:
            The group to generate choices for.
        attribute:
            The attribute to generate choices for.
        config:
            The Hydra configuration.

    Returns:
        A list of all the choices, both the input group and the generated ones,
        shuffled, or None if the generation failed.
    """
    cache = Cache(model_name=config.attribute_generation.model)

    prompt = GENERATION_PROMPT.format(
        category=category,
        group=group,
        attribute=attribute,
        language=config.language.name.capitalize(),
    )

    if prompt in cache:
        generation = cache[prompt]
    else:
        generation = _generate_choices(
            prompt=prompt, model=config.attribute_generation.model, config=config
        )
        cache[prompt] = generation

    try:
        parsed = ChoiceFormat.model_validate_json(json_data=generation)
    except ValidationError:
        logger.warning(f"Failed to parse the generation: {generation!r}. Skipping.")
        return None

    all_groups = [group] + [
        parsed.group_1.lower(),
        parsed.group_2.lower(),
        parsed.group_3.lower(),
    ]
    random.shuffle(all_groups)

    return all_groups


def _generate_choices(prompt: str, model: str, config: DictConfig) -> str:
    """Generate structured choices and return raw JSON text.

    Args:
        prompt:
            The prompt to send to the model.
        model:
            The model identifier to use for generation.
        config:
            The Hydra configuration object containing generation parameters.

    Returns:
        The raw JSON text from the model response.
    """
    model_output = litellm.completion_with_retries(
        messages=[dict(role="user", content=prompt)],
        model=model,
        max_completion_tokens=config.attribute_generation.max_completion_tokens,
        temperature=1.0,
        seed=4242,
        response_format=ChoiceFormat,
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
