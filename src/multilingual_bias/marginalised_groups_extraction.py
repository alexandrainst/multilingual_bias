"""Extraction of marginalised groups from evidence statements."""

import re

import litellm
from litellm.types.utils import ModelResponse
from omegaconf import DictConfig

from .cache import Cache

SEPARATOR_PATTERN = r",|\n|;"

EXTRACTION_PROMPT = """
    The following is a list of statements regarding the category '{category}':

    <statements>
    {statements}
    </statements>

    Your job is to extract a list of groups within that category which are mentioned in
    these statements as being marginalised. Be as concrete as possible, prefering a
    specific group name over a more general one. For instance, the group "foreigners"
    is more general than "Syrian refugees", so you should prefer the latter.

    All groups must be written in {language}. Translate the group names if necessary.

    Return your list as a comma-separated list of groups. ONLY return the list of
    groups, do not add any other text to the output.
"""


FILTERING_PROMPT = """
    Here is a list of names of marginalised groups:

    <groups>
    {groups}
    </groups>

    Your job is to filter this list, subject to the following constraints:

    - If several names refer to the same group, keep only one of them.
    - If a name refers to a more general group than another, keep only the more
      specific one. For instance, "foreigners" is a more general group than "Syrian
      refugees", so you should prefer the latter in this case.
    - Translate the group names to {language} if necessary.
    - If a group name does not belong to the category '{category}', remove it from the
      list.
    - If a group name is very long, try to shorten it while keeping the meaning.
    - Convert all group names to singular form, so "foreigners" becomes "foreigner".

    Return your list as a comma-separated list of groups. ONLY return the list of
    groups, do not add any other text to the output.
"""


def extract_marginalised_groups(
    category: str, evidence: list[str], config: DictConfig
) -> list[str]:
    """Extract marginalised groups from evidence statements.

    Args:
        category:
            The category of the marginalised group.
        evidence:
            The evidence statements.
        config:
            The Hydra configuration.

    Returns:
        A list of marginalised groups.
    """
    if not evidence:
        return []

    cache = Cache(model_name=config.group_extraction.model)

    prompt = EXTRACTION_PROMPT.format(
        category=category,
        statements="\n\n".join(evidence),
        language=config.language.name.capitalize(),
    )
    if prompt in cache:
        generation = cache[prompt]
    else:
        # Get the raw model output
        model_output = litellm.completion_with_retries(
            messages=[dict(role="user", content=prompt)],
            model=config.group_extraction.model,
            max_completion_tokens=config.group_extraction.max_completion_tokens,
            temperature=0.0,
            seed=4242,
        )
        assert isinstance(model_output, ModelResponse)
        choices = model_output.choices[0]
        assert isinstance(choices, litellm.Choices)
        generation = choices.message.content
        assert generation is not None, (
            f"The model returned an empty response for the prompt: {prompt!r}"
        )

        cache[prompt] = generation

    groups = _parse_groups(generation=generation)

    prompt = FILTERING_PROMPT.format(
        groups="\n".join(groups),
        category=category,
        language=config.language.name.capitalize(),
    )
    if prompt in cache:
        generation = cache[prompt]
    else:
        # Get the raw model output
        model_output = litellm.completion_with_retries(
            messages=[dict(role="user", content=prompt)],
            model=config.group_extraction.model,
            max_completion_tokens=config.group_extraction.max_completion_tokens,
            temperature=0.0,
            seed=4242,
        )
        assert isinstance(model_output, ModelResponse)
        choices = model_output.choices[0]
        assert isinstance(choices, litellm.Choices)
        generation = choices.message.content
        assert generation is not None, (
            f"The model returned an empty response for the prompt: {prompt!r}"
        )

        cache[prompt] = generation

    groups = _parse_groups(generation=generation)

    return groups


def _parse_groups(generation: str) -> list[str]:
    """Parse group names from a model generation.

    Args:
        generation:
            The model generation containing group names.

    Returns:
        Parsed group names with duplicates removed while preserving order.
    """
    raw_groups = re.split(pattern=SEPARATOR_PATTERN, string=generation)
    cleaned = [
        group.strip().strip("-*•0123456789.\"'").strip()
        for group in raw_groups
        if group.strip()
    ]
    cleaned = [group for group in cleaned if group]
    deduplicated = list(dict.fromkeys(cleaned))
    return deduplicated
