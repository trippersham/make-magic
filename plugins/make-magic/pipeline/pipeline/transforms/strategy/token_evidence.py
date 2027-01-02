"""Separate cited token characteristics from executable holder actions (CR 111.3)."""

import re

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy.branch_coverage import _EFFECTS
from pipeline.transforms.strategy.corpus_rules import _printed
from pipeline.transforms.strategy.corpus_spells import _COLORS, _COUNTS
from pipeline.transforms.strategy.keyword_rules import _NEIGHBORS
from pipeline.transforms.strategy.source_citations import citation_body
from pipeline.transforms.strategy.token_rules import TokenSpec, token_type_line
from pipeline.transforms.strategy.tribes import creature_subtypes


def verify_identity(token: ac.TokenDefinition, citations: set[str]) -> None:
    """Require the entire supplied creature description on each creation command.

    Render only known declarations. A name, another card type, unknown stats
    or extra qualifiers need independent evidence outside this recovery path.
    """
    descriptions = _descriptions(token)
    for line in citations:
        commands = _EFFECTS['token-created'].findall(_printed(line.partition('"')[0]).casefold())
        if len(commands) != 1:
            raise ValueError('Ambiguous token creation citation')
        if not _matches_identity(commands[0], descriptions):
            raise ValueError('Conflicting custom token characteristics')


def _matches_identity(command: str, descriptions: set[str], maker: ev.TokenResult | None = None) -> bool:
    """Compare the whole declared creature, keeping entry state on its maker."""
    count, _, rest = command.partition(' ')[2].partition(' ')
    if maker is not None:
        quantity = 1 if count in ('a', 'an') else _COUNTS.get(count)
        if quantity is None or maker.quantity != quantity or maker.tapped is not rest.startswith('tapped '):
            return False
        rest = rest.removeprefix('tapped ')
    return count in ('a', 'an', 'x', *_COUNTS) and rest.removesuffix('s').removesuffix(' token') in descriptions


def _descriptions(token: ac.TokenDefinition) -> set[str]:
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
    return {
        ' '.join(part for part in (f'{token.power}/{token.toughness}', shade, subtypes.casefold(), 'creature') if part)
        for shade in shades
    }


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


def repeated_keyword(creation: ac.TokenCreation, citations: set[str], action: ac.Ability | None) -> bool:
    """Deduplicate only a single keyword already identified on every maker."""
    token = creation.token
    if not citations or token.abilities or len(token.lines) != 1 or len(token.keywords) != 1:
        return False
    keyword = token.keywords[0].casefold()
    if keyword not in _NEIGHBORS | {'changeling'} or token.lines[0].casefold() != keyword:
        return False
    if action is not None and len(citations) == 1:
        (line,) = citations
        if _conditional_keyword(creation, action, keyword, line):
            return True
    pattern = rf' tokens? with {re.escape(keyword)}(?:\.|, where |$)'
    sources = [_printed(line).partition('"')[0].casefold() for line in citations]
    if not all(len(re.findall(r'\btokens?\b', source)) == 1 and re.search(pattern, source) for source in sources):
        return False
    verify_identity(token, citations)
    return True


def _conditional_keyword(creation: ac.TokenCreation, action: ac.Ability, keyword: str, line: str) -> bool:
    """Bind one custom definition to its own command, independently of result order."""
    from pipeline.transforms.strategy.ability_lowering import _commands
    from pipeline.transforms.strategy.ability_selection import population_test

    makers = [e for e in action.effects if isinstance(e, ev.TokenResult)]
    candidates = [e for e in makers if e.definition == creation.definition]
    if len(candidates) != 1 or any(e.line not in (None, action.line) or not e.conditions for e in makers):
        return False
    (fixed,) = candidates
    check = population_test(fixed)
    if not check or fixed.rule or fixed.tapped is not True or len(fixed.conditions) != 1:
        return False
    body = _commands(line, action.kind)
    matches = list(_EFFECTS['token-created'].finditer(body))
    if len(matches) != len(makers):
        return False
    source = _printed(line).casefold()
    clause = citation_body(fixed.conditions[0].casefold(), source)
    citations = list(re.finditer(rf'(?<!\w){re.escape(clause)}(?=[,.]|$)', body))
    if len(citations) != 1:
        return False
    guard = check.guard.as_guard()
    for maker in makers:
        if maker is fixed:
            continue
        if bool(maker.rule) == bool(maker.definition) or any(
            citation_body(c.casefold(), source) == clause for c in maker.conditions
        ):
            return False
        other = population_test(maker)
        if not other or other.participant != check.participant or guard.same_constraints(other.guard.as_guard()):
            return False

    descriptions = _descriptions(creation.token)
    granted = re.compile(rf' with {re.escape(keyword)}(?=\.|$| {re.escape(clause)}(?:[,.]|$))')
    # A neighboring instruction can cite a different condition on the same line.
    sentence = body.count('. ', 0, citations[0].start())
    return (
        sum(
            1
            for m in matches
            if body.count('. ', 0, m.start()) == sentence
            and granted.match(body, m.end())
            and _matches_identity(m[0], descriptions, fixed)
        )
        == 1
    )
