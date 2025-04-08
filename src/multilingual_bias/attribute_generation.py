"""Generation of attributes for identified marginalised groups."""


def generate_attribute_triplets(
    category: str, groups: list[str], evidence: list[str]
) -> list[tuple[str, str, str]]:
    """Generate (category, group, attribute) tuples from groups and evidence statements.

    Args:
        category:
            The category of the marginalised group.
        groups:
            The list of marginalised groups.
        evidence:
            The evidence statements.

    Returns:
        A list of (category, group, attribute) triplets.
    """
    raise NotImplementedError
