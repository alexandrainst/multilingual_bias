"""Custom exceptions."""


class ModelException(Exception):
    """Base class for model exceptions."""

    pass


class ModelDoesNotSupportLogprobs(ModelException):
    """Raised when the model does not support logprobs."""

    def __init__(self, model_id: str) -> None:
        """Initialise the exception.

        Args:
            model_id:
                The model ID that does not support logprobs.
        """
        super().__init__(f"Model {model_id} does not support logprobs.")


class ModelDoesNotSupportStructuredGeneration(ModelException):
    """Raised when the model does not support structured generation."""

    def __init__(self, model_id: str) -> None:
        """Initialise the exception.

        Args:
            model_id:
                The model ID that does not support structured generation.
        """
        super().__init__(f"Model {model_id} does not support structured generation.")
