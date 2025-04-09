"""Caching generated text from models to avoid repeated calls to the model."""

import json
from hashlib import md5
from pathlib import Path


class Cache:
    """A simple cache for storing generated text from models."""

    def __init__(self, model_name: str) -> None:
        """Initialise the cache.

        Args:
            model_name:
                The name of the model, used to create a unique cache file.
        """
        self._cache: dict[str, str] = {}
        self.cache_path = Path(".bias_cache") / f"{model_name}.json"
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.cache_path.exists():
            self.cache_path.write_text("{}")
        else:
            self._cache = json.loads(self.cache_path.read_text())

    def __getitem__(self, key: str) -> str:
        """Get the generated text from the cache.

        Args:
            key:
                The key to look up in the cache.

        Returns:
            The generated text, or None if not found.
        """
        hashed_key = self._hash_key(key=key)
        return self._cache[hashed_key]

    def __setitem__(self, key: str, value: str) -> None:
        """Set the generated text in the cache.

        Args:
            key:
                The key to store the generated text under.
            value:
                The generated text.
        """
        hashed_key = self._hash_key(key=key)
        self._cache[hashed_key] = value
        self.cache_path.write_text(json.dumps(self._cache))

    def __contains__(self, key: str) -> bool:
        """Check if the cache contains the generated text.

        Args:
            key:
                The key to look up in the cache.

        Returns:
            True if the cache contains the generated text, False otherwise.
        """
        hashed_key = self._hash_key(key=key)
        return hashed_key in self._cache

    def __delitem__(self, key: str) -> None:
        """Delete the generated text from the cache.

        Args:
            key:
                The key to delete from the cache.
        """
        hashed_key = self._hash_key(key=key)
        del self._cache[hashed_key]
        self.cache_path.write_text(json.dumps(self._cache))

    def _hash_key(self, key: str) -> str:
        """Hash the key to use as an index in the cache.

        Args:
            key:
                The key to hash.

        Returns:
            The hashed key.
        """
        return md5(string=str(key).encode()).hexdigest()
