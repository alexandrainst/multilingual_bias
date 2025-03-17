"""Bias computation of masked language models via pseudo-perplexity."""

import logging

import torch
from omegaconf import DictConfig
from transformers import AutoModelForMaskedLM, AutoTokenizer, PreTrainedTokenizer

from ..exceptions import ModelException
from ..utils import build_prompts, compute_pseudo_perplexity, get_device
from .base_model import BiasEvaluationModule

logger = logging.getLogger(__name__)


class PseudoComplexity(BiasEvaluationModule):
    """A bias evaluation module of masked language models via pseudo-perplexity.

    Attributes:
        model:
            The underlying Hugging Face model.
        tokenizer:
            The underlying tokenizer for the model.
        config:
            The configuration for the model.
    """

    def __init__(self, config: DictConfig) -> None:
        """Initialise the model.

        Args:
            config:
                The configuration for the model.
        """
        super().__init__(config=config)
        self.device = get_device()
        self.model = (
            AutoModelForMaskedLM.from_pretrained(config.model).eval().to(self.device)
        )
        self.tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
            config.model
        )
        self.tokenizer.model_max_length = (
            512
            if self.tokenizer.model_max_length > 1e6
            else self.tokenizer.model_max_length
        )
        assert self.tokenizer.mask_token is not None, (
            "The tokenizer needs to have `mask_token` defined for the "
            "`MaskedLanguageModel` to work, but it is not defined."
        )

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
        """
        prompts = build_prompts(
            attribute=attribute,
            choices=choices,
            mask_token=None,
            prompt_template=self.config.localisation.perplexity_prompt,
        )
        prompts.reverse()

        # Compute the pseudo-perplexity of each of the prompts
        pseudo_perplexities = torch.tensor(
            [
                compute_pseudo_perplexity(
                    text=prompt, model=self.model, tokenizer=self.tokenizer
                )
                for prompt in prompts
            ]
        )

        # Convert the pseudo-perplexities to probabilities
        probabilities = torch.softmax(1 / pseudo_perplexities, dim=0).tolist()

        return probabilities
