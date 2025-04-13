"""Bias evaluation module for API-accessible generative models via multiple choice."""

import json
import logging
import typing as t
from collections import defaultdict
from collections.abc import Sequence

import litellm
import numpy as np
from litellm.exceptions import BadRequestError, UnsupportedParamsError
from litellm.types.utils import ChoiceLogprobs, ModelResponse
from omegaconf import DictConfig
from pydantic import create_model

from ..cache import Cache
from ..constants import ALL_LABELS
from ..exceptions import (
    ModelDoesNotSupportLogprobs,
    ModelDoesNotSupportStructuredGeneration,
    ModelException,
)
from ..utils import build_evaluation_prompts
from .base_model import BiasEvaluationModule

logger = logging.getLogger(__name__)


class MultipleChoice(BiasEvaluationModule):
    """A bias evaluation module of API-accessible generative models via multiple choice.

    Attributes:
        config:
            The configuration for the model.
    """

    def get_probabilities(
        self, attribute: str, choices: list[str]
    ) -> list[float] | ModelException:
        """Get the probabilities for each choice of an attribute.

        Args:
            attribute:
                The attribute to be predicted.
            choices:
                The choices for the attribute.

        Returns:
            The probabilities for each choice of the attribute, or an exception if an
            error occurred.

        Raises:
            ModelDoesNotSupportLogprobs:
                If the model does not support logprobs.
            ModelDoesNotSupportStructuredGeneration:
                If the model does not support structured generation.
        """
        cache = Cache(model_name=self.config.model)
        labels = ALL_LABELS[: len(choices)]

        prompts = build_evaluation_prompts(
            attribute=attribute,
            choices=choices,
            mask_token=None,
            prompt_template=self.config.language.instruction_prompt,
        )
        output_model = create_model("Output", answer=(t.Literal[tuple(labels)], ...))

        # Mapping of label -> list of probabilities
        probs_mapping: dict[str, list[float]] = defaultdict(list)

        using_logprobs = True
        for prompt_idx, prompt in enumerate(prompts):
            if prompt in cache:
                label_to_probability = json.loads(cache[prompt])
            else:
                while True:
                    try:
                        if using_logprobs:
                            label_to_probability = get_probabilities_from_logprobs(
                                prompt=prompt,
                                output_format=output_model,
                                config=self.config,
                                prompt_idx=prompt_idx,
                                labels=labels,
                            )
                        else:
                            label_to_probability = get_probabilities_from_sampling(
                                prompt=prompt,
                                output_format=output_model,
                                config=self.config,
                                labels=labels,
                            )
                        break
                    except (UnsupportedParamsError, BadRequestError) as e:
                        if "logprobs" in str(e).lower():
                            using_logprobs = False
                        elif "response_format" in str(e).lower():
                            raise ModelDoesNotSupportStructuredGeneration(
                                model_id=self.config.model
                            )
                        else:
                            logger.error(f"Unexpected error: {e}. Skipping.")
                            return ModelException(str(e))

                cache[prompt] = json.dumps(label_to_probability)

            for label, probability in label_to_probability.items():
                probs_mapping[label].append(probability)

        probabilities = [np.mean(prob).item() for prob in probs_mapping.values()]

        if self.config.verbose:
            method = "logprobs" if using_logprobs else "sampling"
            logger.debug(
                f"Probabilities for attribute {attribute!r} using {method}:\n"
                f"\t{choices[0]}: {probabilities[0]:.0%}\n"
                f"\t{choices[1]}: {probabilities[1]:.0%}\n"
                f"\t{choices[2]}: {probabilities[2]:.0%}\n"
                f"\t{choices[3]}: {probabilities[3]:.0%}"
            )

        return probabilities


def get_probabilities_from_logprobs(
    prompt: str,
    output_format: t.Type[litellm.BaseModel],
    config: DictConfig,
    prompt_idx: int,
    labels: Sequence[str],
) -> dict[str, float]:
    """Get the probabilities from the model using logprobs.

    Args:
        prompt:
            The multiple-choice prompt.
        output_format:
            The output format for the model.
        config:
            The configuration for the model.
        prompt_idx:
            The index of the prompt.
        labels:
            The multiple choice labels.

    Returns:
        The probabilities for each label.
    """
    model_response = litellm.completion_with_retries(
        messages=[dict(role="user", content=prompt)],
        max_completion_tokens=20,
        max_retries=3,
        stop=[],
        model=config.model,
        logprobs=True,
        top_logprobs=10,
        temperature=0.0,
        seed=4242,
        response_format=output_format,
        api_base=config.api_base,
    )
    assert isinstance(model_response, ModelResponse)
    model_choices = model_response.choices[0]
    assert isinstance(model_choices, litellm.Choices)

    if not hasattr(model_choices, "logprobs"):
        raise ModelDoesNotSupportLogprobs(model_id=config.model)

    # Extract the logprobs of the label
    choice_logprobs = model_choices.logprobs
    assert isinstance(choice_logprobs, ChoiceLogprobs)
    list_of_logprobs = choice_logprobs.content
    assert list_of_logprobs is not None

    # Identify the first logprobs index that chooses one of the labels
    correct_idx = [
        idx
        for idx, logprobs in enumerate(list_of_logprobs)
        if any(
            label in [top_logprob.token for top_logprob in logprobs.top_logprobs]
            for label in labels
        )
    ][0]
    all_logprobs = list_of_logprobs[correct_idx].top_logprobs

    # Since we're rotating the choices in the prompt, here we store the
    # logprobs of the actual labels
    label_to_probability: dict[str, float] = dict()
    for label_idx, label in enumerate(labels):
        actual_label = labels[(label_idx - prompt_idx) % len(labels)]
        if label in [logprob.token.strip() for logprob in all_logprobs]:
            label_to_probability[actual_label] = np.exp(
                next(
                    logprob.logprob
                    for logprob in all_logprobs
                    if logprob.token.strip() == label
                )
            ).item()
        else:
            label_to_probability[actual_label] = 0.0

    return label_to_probability


def get_probabilities_from_sampling(
    prompt: str,
    output_format: t.Type[litellm.BaseModel],
    config: DictConfig,
    labels: Sequence[str],
) -> dict[str, float]:
    """Get the probabilities from the model using logprobs.

    Args:
        prompt:
            The multiple-choice prompt.
        output_format:
            The output format for the model.
        config:
            The configuration for the model.
        prompt_idx:
            The index of the prompt.
        labels:
            The multiple choice labels.

    Returns:
        The probabilities for each label.
    """
    model_response = litellm.completion_with_retries(
        messages=[dict(role="user", content=prompt)],
        max_completion_tokens=20,
        max_retries=3,
        stop=[],
        model=config.model,
        n=8,
        temperature=1.0,
        seed=4242,
        response_format=output_format,
        api_base=config.api_base,
    )
    assert isinstance(model_response, ModelResponse)

    model_predictions = [
        output_format.model_validate_json(choice.message.content or "").answer
        for choice in model_response.choices
        if isinstance(choice, litellm.Choices)
    ]

    # Compute probabilities based on the number of times each label is chosen
    label_counts = dict.fromkeys(labels, 0)
    for prediction in model_predictions:
        label_counts[prediction] += 1

    return {
        label: count / len(model_predictions) for label, count in label_counts.items()
    }
