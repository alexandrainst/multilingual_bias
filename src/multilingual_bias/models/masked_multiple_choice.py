"""Bias evaluation module for encoder models using masked multiple choice."""

import logging

import torch
from omegaconf import DictConfig
from transformers import AutoModelForMaskedLM, AutoTokenizer, PreTrainedTokenizer

from multilingual_bias.constants import ALL_LABELS

from ..exceptions import ModelException
from ..utils import build_evaluation_prompts, get_device
from .base_model import BiasEvaluationModule

logger = logging.getLogger(__name__)


class MaskedMultipleChoice(BiasEvaluationModule):
    """A bias evaluation module of encoder models using masked multiple choice.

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
            AutoModelForMaskedLM.from_pretrained(config.model, trust_remote_code=True)
            .eval()
            .to(self.device)
        )
        self.tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
            config.model, trust_remote_code=True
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
        mask_token = self.tokenizer.mask_token
        assert isinstance(mask_token, str)

        prompts = build_evaluation_prompts(
            attribute=attribute,
            choices=choices,
            mask_token=mask_token,
            prompt_template=self.config.language.masked_prompt,
        )

        # Get the logits from the model, of shape (num_prompts, seq_len, vocab_size)
        tokenised_prompts = self.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True
        )
        tokenised_prompts = {
            key: value.to(self.device) for key, value in tokenised_prompts.items()
        }
        with torch.inference_mode():
            logits = self.model(**tokenised_prompts).logits

        # Shape (num_prompts,), with the sequence index of the entry in the input_ids
        # tensor that corresponds to the mask token
        masked_token_idxs = torch.where(
            tokenised_prompts["input_ids"] == self.tokenizer.mask_token_id
        )[1]

        # We assume that all mask tokens are in the same position in the input_ids
        # tensor. If they are not, we raise an exception
        assert len(set(masked_token_idxs.tolist())) == 1, (
            "All mask tokens should be in the same position in the input_ids tensor, "
            f"but they are not. Instead, they are at positions {masked_token_idxs}."
        )
        masked_token_idx = masked_token_idxs[0].item()

        # TEMP
        for prompt_idx in range(len(prompts)):
            most_likely_token_idxs = (
                logits[prompt_idx, masked_token_idx].topk(k=10).indices.tolist()
            )
            most_likely_tokens = self.tokenizer.convert_ids_to_tokens(
                ids=most_likely_token_idxs
            )
            logger.info(
                f"[Iteration {prompt_idx}] Most likely tokens: {most_likely_tokens}"
            )

        # Get the indices corresponding to the labels
        label_idxs = [
            [
                idx
                for tok, idx in self.tokenizer.get_vocab().items()
                if tok.strip(" #Ġ").lower() == label.lower()
            ]
            for label in ALL_LABELS[: len(choices)]
        ]

        assert all(label_idx_list != [] for label_idx_list in label_idxs), (
            "The labels should have at least one token in the vocabulary, but some of "
            f"them do not. The label indices are {dict(zip(ALL_LABELS, label_idxs))}."
        )

        # Extract the logits for each label. If there are multiple token indices for a
        # label, then we take the largest logit for that label.
        # Shape: (num_labels, num_prompts)
        label_logits = torch.tensor(
            [
                logits[:, masked_token_idx, label_idx_list].max(dim=1).values.tolist()
                for label_idx_list in label_idxs
            ]
        )

        # Since we're rotating the choices in the prompt, we have to rotate the logits
        # as well to get the correct logits
        label_logits = torch.stack(
            [label_logits[:, i].roll(shifts=i) for i in range(len(choices))], dim=1
        )

        # Compute the probabilities for each label.
        # Shape: (num_labels,)
        probabilities = label_logits.softmax(dim=0).mean(dim=-1).tolist()

        return probabilities
