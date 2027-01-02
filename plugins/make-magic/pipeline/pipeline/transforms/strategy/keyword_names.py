"""Keep slugs with typed arguments out of the plain keyword alternatives."""

from string import ascii_lowercase
from typing import Annotated, Literal, get_args

from pydantic import Field

NumberedName = Literal['crew', 'fabricate', 'firebending']


def _plain_pattern(*reserved: str) -> str:
    """Match RuleId except for exact reserved words, without lookaround or schema negation.

    Follow a reserved prefix only until the first different character. From
    there any remaining slug characters fit, up to RuleId's 61-character limit.
    A proper prefix may end early. A reserved word must continue.
    """

    def branch(prefix: str) -> str:
        next_letters = sorted({word[len(prefix)] for word in reserved if word.startswith(prefix) and word != prefix})
        other = ''.join(c for c in ascii_lowercase if c not in next_letters)
        if prefix:
            other += '0-9-'
        choices = [f'[{other}][a-z0-9-]{{0,{60 - len(prefix)}}}']
        choices.extend(c + branch(prefix + c) for c in next_letters)
        optional = '?' if prefix and prefix not in reserved else ''
        return '(?:' + '|'.join(choices) + ')' + optional

    return '^' + branch('') + '$'


_NUMBERED = get_args(NumberedName)
NumberedGrantName = Literal[NumberedName, 'toxic']
PlainGrantName = Annotated[str, Field(pattern=_plain_pattern(*get_args(NumberedGrantName)))]
PlainPrintedName = Annotated[str, Field(pattern=_plain_pattern(*_NUMBERED, 'cycling', 'populate', 'companion'))]
