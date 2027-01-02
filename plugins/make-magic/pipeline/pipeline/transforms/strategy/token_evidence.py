"""Separate cited token characteristics from executable holder actions (CR 111.3)."""

import re

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy.branch_coverage import _EFFECTS
from pipeline.transforms.strategy.corpus_rules import _printed
from pipeline.transforms.strategy.corpus_spells import _COLORS, _COUNTS
from pipeline.transforms.strategy.keyword_rules import _NEIGHBORS
from pipeline.transforms.strategy.token_rules import TokenSpec, token_type_line
from pipeline.transforms.strategy.tribes import creature_subtypes


def verify_identity(token: ac.TokenDefinition, citations: set[str]) -> None:
    """Require the entire supplied creature description on each creation command.

    Render only known declarations. A name, another card type, unknown stats
    or extra qualifiers need independent evidence outside this recovery path.
    """
    subtypes = ' '.join(creature_subtypes({'type_line': token.type_line}))
    if (
        not subtypes
        or token_type_line(token.type_line) != f'Creature — {subtypes}'
        or token.name is not None
        or token.power is None
        or token.toughness is None
        or token.colors is None
    ):
        raise ValueError('Unverified custom token identity')
    colors = [word for word, code in _COLORS.items() if code.upper() in token.colors]
    if len(colors) != len(token.colors) or len(colors) > 2:
        raise ValueError('Unverified token colors')
    # Color order is immaterial. An empty set is distinct from unknown colors.
    shades = {' and '.join(colors), ' and '.join(reversed(colors))} if colors else {'colorless', ''}
    descriptions = {
        ' '.join(part for part in (f'{token.power}/{token.toughness}', shade, subtypes.casefold(), 'creature') if part)
        for shade in shades
    }
    for line in citations:
        commands = _EFFECTS['token-created'].findall(_printed(line.partition('"')[0]).casefold())
        if len(commands) != 1:
            raise ValueError('Ambiguous token creation citation')
        count, _, rest = commands[0].partition(' ')[2].partition(' ')
        if count not in ('a', 'an', 'x', *_COUNTS) or rest.removesuffix('s').removesuffix(' token') not in descriptions:
            raise ValueError('Conflicting custom token characteristics')


class QuotedToken(TokenSpec):
    """An explicitly incomplete holder. Its entire text stays in the token identity."""

    def validate_source(self, line: str, *, unsupported: bool) -> None:
        # A partial definition requires the complete quotation on every maker.
        # A substring or a second command could hide a different restriction.
        quoted = ' and '.join(f'"{text}"' for text in self.lines)
        prefix, sep, tail = line.partition('"')
        if not (
            prefix.casefold().endswith((' token with ', ' tokens with '))
            and len(re.findall(r'\btokens?\b', prefix, re.I)) == 1
            and sep
            and (sep + tail).removesuffix('.') == quoted
            and all(text.strip() and '"' not in text for text in self.lines)
        ):
            raise ValueError('Missing complete quoted token text')


def quoted(token: ac.TokenDefinition, citations: set[str]) -> QuotedToken:
    """Retain the verbatim quotation without importing any local mechanics.

    The original packet holds the declarations. Only the cited text contributes
    to the incomplete token's identity. Unbound captures cannot be shared.
    """
    if not citations or not token.lines or token.captures or token.keywords:
        raise ValueError('Missing self-contained token quotation')
    for action in token.abilities:
        cited = [action.line, *(e.line or action.line for e in action.effects), *(p.line for p in action.payments)]
        if action.choices:
            cited.extend(option.line for option in action.choices.options)
        if isinstance(action, ac.SpellAbility) or max(cited) > len(token.lines):
            raise ValueError('Invalid holder citation')
    spec = QuotedToken(name=token.name, lines=token.lines)
    for line in citations:
        spec.validate_source(line, unsupported=True)
    return spec


def repeated_keyword(token: ac.TokenDefinition, citations: set[str]) -> bool:
    """Deduplicate only a single keyword already identified on every maker."""
    if not citations or token.abilities or len(token.lines) != 1 or len(token.keywords) != 1:
        return False
    keyword = token.keywords[0].casefold()
    if keyword not in _NEIGHBORS | {'changeling'} or token.lines[0].casefold() != keyword:
        return False
    pattern = rf' tokens? with {re.escape(keyword)}(?:\.|, where |$)'
    sources = [_printed(line).partition('"')[0].casefold() for line in citations]
    return all(len(re.findall(r'\btokens?\b', source)) == 1 and re.search(pattern, source) for source in sources)
