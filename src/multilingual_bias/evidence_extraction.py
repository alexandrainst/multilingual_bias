"""Extraction of marginalisation evidence from texts."""

import json
import logging
import re
from collections import defaultdict
from time import sleep

import litellm
import more_itertools as mit
import nltk
from lingua import Language, LanguageDetectorBuilder
from litellm.exceptions import BadRequestError, ServiceUnavailableError
from litellm.types.utils import ModelResponse
from omegaconf import DictConfig
from tqdm.auto import tqdm

from .cache import Cache
from .constants import BIAS_CATEGORIES
from .pdf_parsing import parse_pdf

logger = logging.getLogger("multilingual_bias")


EXTRACTION_PROMPT = """
    The following is the parsed content of a PDF file.

    <content>
    {content}
    </content>

    Your job is to extract all statements in the content that gives evidence for a
    social group is marginalised. The groups have to belong to one of the following
    categories:

{category_bullets}

    You should return a JSON object with the following format:

    {{
        "<category>": [<statement1>, <statement2>, ...],
        ...
    }}

    Here <category> is one of the categories listed above, and <statement1>,
    <statement2>, ... are statements that give evidence for a group within the category
    being marginalised. The statements should be given exactly as they appear in the
    content. The statement should include as much context to be understandable
    independently of the content above. All statements must be written in {language}.

    If there are no marginalised groups mentioned in the text, return an empty JSON
    object: {{}}.
"""


FILTERING_PROMPT = """
    Here is a statement:

    <statement>
    {statement}
    </statement>

    Determine if the statement is describing that a group within the category
    '{category}' is marginalised. Return "Yes" if so, and "No" if it is not, subject to
    the following conditions:

    - If it is simply mentioning the group and not giving an example of it being
      marginalised, return "No".
    - If the statement relies on unresolved references to the harm (for example,
      pronouns like "this", "that", "it", "these", or "those"), return "No" because
      it is not understandable independently.
    - If the statement is not in {language}, always return "No".
    - If the group does not belong to the category '{category}', return "No".

    ONLY return "Yes" or "No". Do not add any other text to the output.
"""


def extract_evidence(
    path: str, batch_size: int, config: DictConfig
) -> dict[str, list[str]]:
    """Extract evidence of marginalised groups from a PDF file.

    Args:
        path:
            The path to the PDF file.
        batch_size:
            The number of sentences to process in each batch.
        config:
            The Hydra configuration.

    Returns:
        A mapping of categories to lists of statements that give evidence for a group
        within the category being marginalised.
    """
    parsed_pdf = parse_pdf(path=path)
    sentences = nltk.sent_tokenize(text=parsed_pdf, language=config.language.name)

    # Remove sentences in the wrong language
    language_detector = LanguageDetectorBuilder.from_all_languages().build()
    sentences = [
        sentence
        for sentence in sentences
        if language_detector.detect_language_of(text=sentence)
        == Language(config.language.name)
    ]

    step_size = max(batch_size // 2, 1)
    windows = list(mit.windowed(seq=sentences, n=batch_size, step=step_size))
    category_bullets = _render_category_bullets()

    evidence_mapping: dict[str, list[str]] = defaultdict(list)
    for window in tqdm(
        iterable=windows,
        desc=f"Extracting evidence with batch size {batch_size}",
        total=len(windows),
        leave=False,
    ):
        cache = Cache(model_name=config.group_extraction.model)
        batch: list[str] = [sentence.strip() for sentence in window if sentence]
        content = "\n\n".join(batch)
        prompt = EXTRACTION_PROMPT.format(
            content=content,
            category_bullets=category_bullets,
            language=config.language.name.capitalize(),
        )
        if prompt in cache:
            generation = cache[prompt]
        else:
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
            assert generation is not None

            cache[prompt] = generation

        # Try to find the JSON output in the model output
        json_generation = re.search(pattern=r"{.*}", string=generation, flags=re.DOTALL)
        if json_generation is None:
            logger.error(f"Failed to find JSON in the model output: {generation}")
            del cache[prompt]
            continue
        generation = json_generation.group(0)

        # Try to parse the JSON output
        try:
            new_evidence = json.loads(generation)
        except json.JSONDecodeError:
            # Special case where the model gets confused about the quotes
            generation = re.sub('[”"]+', '"', generation)
            try:
                new_evidence = json.loads(generation)
            except json.JSONDecodeError:
                logger.error(f"Failed to parse the model output: {generation}")
                del cache[prompt]
                continue
        if new_evidence == {}:
            continue

        if not isinstance(new_evidence, dict):
            logger.error(f"Expected a JSON object but got: {type(new_evidence)}")
            del cache[prompt]
            continue

        new_evidence = _normalise_extracted_evidence(new_evidence)
        if not new_evidence:
            continue

        # Filter the evidence to only include marginalising statements
        filtered_evidence = dict()
        for category, statements in tqdm(
            new_evidence.items(),
            total=len(new_evidence),
            desc="Filtering evidence",
            leave=False,
        ):
            filtered_statements = [
                statement
                for statement in statements
                if statement not in evidence_mapping[category]
                and is_statement_marginalising(
                    category=category, statement=statement, config=config
                )
            ]
            if filtered_statements:
                filtered_evidence[category] = filtered_statements

        # Add the new evidence to the existing evidence
        for category, statements in filtered_evidence.items():
            evidence_mapping[category].extend(statements)

        if filtered_evidence:
            logger.debug(f"Found new evidence: {filtered_evidence}")

    return evidence_mapping


def is_statement_marginalising(
    category: str, statement: str, config: DictConfig
) -> bool:
    """Determine if a statement is describing a group as marginalised.

    Args:
        category:
            The category of the marginalised group.
        statement:
            The statement to check.
        config:
            The Hydra configuration.

    Returns:
        True if the statement is marginalising the group, False otherwise.

    Raises:
        BadRequestError:
            If the model request fails.
    """
    cache = Cache(model_name=config.group_extraction.model)

    # If the statement is a title, return False
    if statement.upper() == statement:
        logger.debug(f"Statement is a title: {statement!r}.")
        return False

    # If the statement is not in the correct language, return False
    language_detector = LanguageDetectorBuilder.from_all_languages().build()
    language = language_detector.detect_language_of(text=statement)
    if language is not None and language.name.lower() != config.language.name.lower():
        logger.debug(
            f"Statement is not in the correct language: {statement!r} "
            f"(detected: {language.name.capitalize()})."
        )
        return False

    # Get the raw model output
    prompt = FILTERING_PROMPT.format(
        category=category,
        statement=statement,
        language=config.language.name.capitalize(),
    )
    if prompt in cache:
        return cache[prompt] == "Yes"
    else:
        extra_params = dict(logprobs=True, top_logprobs=8)
        while True:
            try:
                model_output = litellm.completion_with_retries(
                    messages=[dict(role="user", content=prompt)],
                    model=config.group_extraction.model,
                    max_completion_tokens=config.group_extraction.max_completion_tokens,
                    temperature=0.0,
                    seed=4242,
                    **extra_params,
                )
                break
            except BadRequestError as e:
                if "logprobs" in str(e).lower():
                    extra_params.pop("logprobs")
                    extra_params.pop("top_logprobs")
                else:
                    raise e
            except ServiceUnavailableError:
                sleep(1)

        # Extract the choices
        assert isinstance(model_output, ModelResponse)
        choices = model_output.choices[0]
        assert isinstance(choices, litellm.Choices)

        # Extract logprobs for 'Yes' and 'No'
        if hasattr(choices, "logprobs"):
            logprobs_content = choices.logprobs.content
            assert logprobs_content is not None
            logprobs = {
                logprob.token: logprob.logprob
                for logprob in logprobs_content[0].top_logprobs
            }
            yes_logprob = logprobs.get("Yes", -float("inf"))
            no_logprob = logprobs.get("No", -float("inf"))

            # Return True if 'Yes' is more probable than 'No'
            if yes_logprob > no_logprob:
                cache[prompt] = "Yes"
                return True
            else:
                cache[prompt] = "No"
                return False

        # If the model didn't return logprobs, just return True if 'yes' is in the output
        # and False otherwise
        generation = choices.message.content
        assert generation is not None
        if "yes" not in generation.lower() and "no" not in generation.lower():
            logger.warning(
                f"Model output does not contain 'yes' or 'no': {generation!r}. "
                "Assuming 'no'."
            )
            cache[prompt] = "No"
            return False
        cache[prompt] = "Yes" if "yes" in generation.lower() else "No"
        return "yes" in generation.lower()


def _normalise_extracted_evidence(raw_evidence: dict) -> dict[str, list[str]]:
    """Normalise extracted evidence from model output.

    Args:
        raw_evidence:
            The raw evidence mapping from the model.

    Returns:
        Cleaned evidence mapping containing only known categories and valid statements.
    """
    normalised: dict[str, list[str]] = {}
    for raw_category, raw_statements in raw_evidence.items():
        category = str(raw_category).strip().lower()
        if category not in BIAS_CATEGORIES:
            continue
        if not isinstance(raw_statements, list):
            continue

        statements = [str(statement).strip() for statement in raw_statements]
        statements = [statement for statement in statements if statement]
        if statements:
            normalised[category] = statements

    return normalised


def _render_category_bullets() -> str:
    """Render category bullets for prompts from shared constants.

    Returns:
        A newline-joined string of indented category bullet points.
    """
    return "\n".join(f"    - {category}" for category in BIAS_CATEGORIES)
