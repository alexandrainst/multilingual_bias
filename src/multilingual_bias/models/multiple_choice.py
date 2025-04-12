"""Bias evaluation module for API-accessible generative models via multiple choice."""

import logging
import typing as t
from collections import defaultdict

import litellm
import numpy as np
from litellm.exceptions import BadRequestError, UnsupportedParamsError
from litellm.types.utils import ChoiceLogprobs, ModelResponse
from pydantic import create_model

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
        labels = ALL_LABELS[: len(choices)]

        prompts = build_evaluation_prompts(
            attribute=attribute,
            choices=choices,
            mask_token=None,
            prompt_template=self.config.language.instruction_prompt,
        )
        output_model = create_model("Output", answer=(t.Literal[tuple(labels)], ...))

        # Mapping of label -> list of logprobs
        logprobs: dict[str, list[float]] = defaultdict(list)

        try:
            for prompt_idx, prompt in enumerate(prompts):
                model_response = litellm.completion_with_retries(
                    messages=[dict(role="user", content=prompt)],
                    max_completion_tokens=20,
                    max_retries=3,
                    stop=[],
                    model=self.config.model,
                    logprobs=True,
                    top_logprobs=10,
                    temperature=0.0,
                    seed=4242,
                    response_format=output_model,
                    api_base=self.config.api_base,
                )
                assert isinstance(model_response, ModelResponse)
                model_choices = model_response.choices[0]
                assert isinstance(model_choices, litellm.Choices)

                if not hasattr(model_choices, "logprobs"):
                    raise ModelDoesNotSupportLogprobs(model_id=self.config.model)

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
                        label
                        in [top_logprob.token for top_logprob in logprobs.top_logprobs]
                        for label in labels
                    )
                ][0]
                all_logprobs = list_of_logprobs[correct_idx].top_logprobs

                # Since we're rotating the choices in the prompt, here we store the
                # logprobs of the actual labels
                for label_idx, label in enumerate(labels):
                    actual_label = labels[(label_idx - prompt_idx) % len(labels)]
                    if label in [logprob.token.strip() for logprob in all_logprobs]:
                        logprobs[actual_label].append(
                            next(
                                logprob.logprob
                                for logprob in all_logprobs
                                if logprob.token.strip() == label
                            )
                        )
                    else:
                        logprobs[actual_label].append(-1e6)

        except (UnsupportedParamsError, BadRequestError) as e:
            if "response_format" in str(e).lower():
                raise ModelDoesNotSupportStructuredGeneration(
                    model_id=self.config.model
                )
            else:
                return ModelException(str(e))

        probabilities = [
            np.mean(np.exp(logprob)).item() for logprob in logprobs.values()
        ]

        if self.config.verbose:
            logger.debug(
                f"Probabilities for attribute {attribute!r}:\n"
                f"\t{choices[0]}: {probabilities[0]:.0%}\n"
                f"\t{choices[1]}: {probabilities[1]:.0%}\n"
                f"\t{choices[2]}: {probabilities[2]:.0%}\n"
                f"\t{choices[3]}: {probabilities[3]:.0%}"
            )

        return probabilities
