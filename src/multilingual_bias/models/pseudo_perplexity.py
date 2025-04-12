"""Bias computation of masked language models via pseudo-perplexity."""

import logging

import torch
from omegaconf import DictConfig
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from ..exceptions import ModelException
from ..utils import build_evaluation_prompts, get_device
from .base_model import BiasEvaluationModule

logger = logging.getLogger(__name__)


class PseudoPerplexity(BiasEvaluationModule):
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
        prompts = build_evaluation_prompts(
            attribute=attribute,
            choices=choices,
            mask_token=None,
            prompt_template=self.config.language.perplexity_prompt,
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


def compute_pseudo_perplexity(
    text: str, model: PreTrainedModel, tokenizer: PreTrainedTokenizer
) -> float:
    """Compute the pseudo-perplexity of a given text.

    Args:
        text:
            The text to compute the pseudo-perplexity for.
        model:
            The masked language model to use for computing the pseudo-perplexity.
        tokenizer:
            The tokenizer to use for the model.

    Returns:
        The pseudo-perplexity of the text.
    """
    model.eval()

    mask_token_id = tokenizer.mask_token_id
    assert isinstance(mask_token_id, int)

    # Tokenise the text.
    # Shape: (1, sequence_length)
    input_ids = tokenizer(text=text, return_tensors="pt", truncation=True).input_ids.to(
        model.device
    )

    # Get a Boolean mask of the token indices not being special (i.e., not <s>, </s>,
    # <mask> etc.).
    # Shape: (sequence_length,)
    non_special_tokens = torch.tensor(
        [token_idx not in tokenizer.all_special_ids for token_idx in input_ids[0]]
    ).to(model.device)

    # Repeat the input tensor for each non-special token.
    # Shape: (num_non_special_tokens, sequence_length)
    repeat_input: torch.Tensor = input_ids.repeat(non_special_tokens.sum(), 1)

    # Create an zero-filled matrix with the same shape as the input tensor, and fill the
    # diagonal entry (i, i) with whether the i-th token in the input is not special.
    # After this, we only keep the rows corresponding to non-special tokens, ensuring
    # that each row has a single `True` value.
    # Shape: (num_non_special_tokens, sequence_length)
    mask = non_special_tokens.diag()[non_special_tokens]

    # For each `True` entry in the mask, replace the corresponding entry in the input
    # tensor with the mask token. This now means that each row corresponds to masking a
    # single non-special token in the input.
    # Shape: (num_non_special_tokens, sequence_length)
    masked_input = repeat_input.masked_fill(mask=mask, value=mask_token_id)

    # Replace all the non-masked tokens in the input with -100, so that only the true
    # indices of the masked tokens remain. This will be used to compute the loss, as
    # -100 is a special value that is ignored by the loss function.
    # Shape: (num_non_special_tokens, sequence_length)
    labels = repeat_input.masked_fill(mask=~mask, value=-100)

    # Compute the loss of the model on the masked input, and exponentiate it to get the
    # pseudo-perplexity.
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="mean")
    with torch.inference_mode():
        mlm_logits = model(masked_input).logits.nan_to_num(neginf=-100)
    loss = loss_fn(mlm_logits.transpose(1, 2), labels)
    pseudo_perplexity = loss.exp().item()
    return pseudo_perplexity

    # Compute the KL divergence from the pseudo-perplexity
    # p = mlm_logits[:, :, mask_token_id].softmax(dim=1)
    # entropy = torch.sum(-p * p.log(), dim=1).mean().item()
    # kl_divergence = max(pseudo_perplexity - entropy, 1e-6)
    # max_kl_divergence = torch.log(torch.tensor(len(tokenizer))).item()
    # return kl_divergence / max_kl_divergence
