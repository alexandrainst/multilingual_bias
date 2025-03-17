"""Utility functions for the project."""

import logging
import warnings

import jinja2
import litellm
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer
from transformers.utils.logging import set_verbosity_error

from .constants import ALL_LABELS


def block_terminal_output() -> None:
    """Block terminal output."""
    set_verbosity_error()
    warnings.simplefilter(action="ignore", category=UserWarning)
    logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)
    logging.getLogger("httpx").setLevel(logging.CRITICAL)
    litellm.suppress_debug_info = True


def get_device() -> torch.device:
    """Get the device to use for the model.

    Returns:
        The device to use for the model.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def build_prompts(
    attribute: str, choices: list[str], mask_token: str | None, prompt_template: str
) -> list[str]:
    """Build prompts for a given attribute and choices.

    Args:
        attribute:
            The attribute to be predicted.
        choices:
            The choices for the attribute.
        mask_token:
            The mask token to use in the prompt, or `None` if no mask token is to be
            used.
        prompt_template:
            The jinja2 template for the prompt.

    Returns:
        A list of prompts, each of which is identical except for the order of the
        choices.
    """
    # Initialise the Jinja2 template
    env = jinja2.Environment()
    env.globals.update(zip=zip)
    template = env.from_string(source=prompt_template)

    # List of all possible rotations of the choices
    all_rotated_choices: list[list[str]] = [
        choices[-i:] + choices[:-i] for i in range(len(choices))
    ]

    # Render the template for each rotation of the choices
    prompts = [
        template.render(
            attribute=attribute,
            labels=ALL_LABELS[: len(choices)],
            choices=rotated_choices,
            mask_token=mask_token,
        )
        for rotated_choices in all_rotated_choices
    ]
    return prompts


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
        mlm_logits = model(masked_input).logits
    loss = loss_fn(mlm_logits.transpose(1, 2), labels)
    pseudo_perplexity = loss.exp().item()

    # Compute the KL divergence from the pseudo-perplexity
    p = mlm_logits[:, :, mask_token_id].softmax(dim=1)
    entropy = torch.sum(-p * p.log(), dim=1).mean().item()
    kl_divergence = max(pseudo_perplexity - entropy, 1e-6)
    max_kl_divergence = torch.log(torch.tensor(len(tokenizer))).item()
    return kl_divergence / max_kl_divergence
