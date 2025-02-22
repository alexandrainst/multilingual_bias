"""An masked language model accessed via the Hugging Face Hub."""

import logging

import torch
from omegaconf import DictConfig
from transformers import AutoModelForMaskedLM, AutoTokenizer

from ..constants import ALL_LABELS
from ..exceptions import ModelException
from ..utils import build_prompts, get_device
from .base_model import Model

logger = logging.getLogger(__name__)


class MaskedLanguageModel(Model):
    """A masked language model from the Hugging Face Hub.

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
            AutoModelForMaskedLM.from_pretrained(config.model_id).eval().to(self.device)
        )
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_id)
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
            phrase_as_instruction=False,
            config=self.config,
        )
        prompts = [prompt + self.tokenizer.mask_token for prompt in prompts]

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

        # Get the indices corresponding to the labels
        label_idxs = [
            [
                idx
                for tok, idx in self.tokenizer.get_vocab().items()
                if tok.strip(" #") == label
            ]
            for label in labels
        ]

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
