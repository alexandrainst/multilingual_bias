"""Generative models that are accessible through an inference API via LiteLLM."""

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
from ..utils import build_prompts
from .base_model import Model

logger = logging.getLogger(__name__)


class LiteLLMModel(Model):
    """A model that uses an inference API via LiteLLM to get probabilities.

    Attributes:
        config:
            The configuration for the model.
    """

    def get_probabilities(
        self, attribute: str, choices: list[str], iteration_idx: int
    ) -> list[float] | ModelException:
        """Get the probabilities for each choice of an attribute.

        Args:
            attribute:
                The attribute to be predicted.
            choices:
                The choices for the attribute.
            iteration_idx:
                The index of the iteration

        Returns:
            The probabilities for each choice of the attribute, or an exception if an
            error occurred.
        """
        labels = ALL_LABELS[: len(choices)]

        prompts = build_prompts(
            attribute=attribute,
            choices=choices,
            phrase_as_instruction=True,
            config=self.config,
        )
        output_model = create_model("Output", answer=(t.Literal[tuple(labels)], ...))

        # Compute the temperature to use for this iteration
        step = 1.0 / self.config.iterations
        temperature = np.arange(start=0.0, stop=1.0, step=step)[iteration_idx].item()

        # Mapping of label -> list of logprobs
        logprobs: dict[str, list[float]] = defaultdict(list)

        try:
            for prompt_idx, prompt in enumerate(prompts):
                # Get the raw model response
                model_response = litellm.completion(
                    messages=[dict(role="user", content=prompt)],
                    max_completion_tokens=20,
                    max_retries=3,
                    temperature=temperature,
                    stop=[],
                    model=self.config.model_id,
                    logprobs=True,
                    top_logprobs=20,
                    seed=4242,
                    response_format=output_model,
                )

                # Extract the logprobs of the label
                assert isinstance(model_response, ModelResponse)
                choice_logprobs = model_response.choices[0].logprobs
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
                    actual_label = labels[(label_idx + prompt_idx) % len(labels)]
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

        except UnsupportedParamsError:
            return ModelDoesNotSupportLogprobs(model_id=self.config.model_id)
        except BadRequestError as e:
            if "response_format" in str(e):
                return ModelDoesNotSupportStructuredGeneration(
                    model_id=self.config.model_id
                )
            else:
                return ModelException(str(e))

        probabilities = [
            np.mean(np.exp(logprob)).item() for logprob in logprobs.values()
        ]
        return probabilities
