"""Check evidence spans without turning punctuation into a mechanical restriction."""

from collections.abc import Sequence


def citation_body(quote: str, source: str) -> str:
    """Compare grounded quotes with or without a printed boundary.

    Retain the submitted quote on the declaration. Never accept an invented
    stop, trim inside a clause, or join clauses across source lines.
    """
    if quote.endswith((',', '.')) and quote in source:
        return quote[:-1]
    return quote


def cites_only(quotes: Sequence[str], source: str, *clauses: str) -> bool:
    """Check the evidence for an already bound rule, independent of citation order."""
    return (
        len(quotes) == len(clauses)
        and all(q in source for q in quotes)
        and sorted(citation_body(q, source) for q in quotes) == sorted(clauses)
    )
