"""Corroborate contingent prices and their result links before grouping instructions.

Only the declaration supplies a price or an effect. A printed choice can veto a
claim, including the claim that an unlinked result is independent (CR 118.12).
"""

import re

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy.branch_coverage import _EFFECTS
from pipeline.transforms.strategy.card_rules import payment_bindings
from pipeline.transforms.strategy.corpus_rules import _printed
from pipeline.transforms.strategy.corpus_spells import _COUNTS
from pipeline.transforms.strategy.token_rules import Cost

# A citation must contain the whole offer and its acceptance, outside quoted
# abilities and reminders. A bare "if you do" can follow a nonpayment action.
_OFFER = re.compile(
    r'(?:^|[.,:] | — )(?P<optional>you may )?(?P<price>(?:pay|sacrifice|discard|tap|exile|remove|return) [^".]+)'
    r'\. (?P<condition>if|when) you do, ',
    re.I,
)
_ADDITIONAL = re.compile(r'\bif you paid the additional cost, ', re.I)


def _unquoted(line: str) -> str:
    return '"'.join(_printed(line).split('"')[::2])


def _sacrifice(clause: str, cost: Cost) -> bool:
    """Check the entire selected type and token status, including negative type terms."""
    if clause.startswith('sacrifice two '):
        # The shared verifier checks both the pair and its exact type.
        return cost.sacrifice_token is None
    if cost.sacrifice is None or cost.sacrifice_count not in (None, 1):
        return False
    article, _, noun = clause.removeprefix('sacrifice ').partition(' ')
    if article not in ('a', 'an'):
        return False
    words = noun.split()
    token = True if 'token' in words else False if 'nontoken' in words else None
    if token != cost.sacrifice_token:
        return False
    if token is not None:
        words.remove('token' if token else 'nontoken')
    if words == ['permanent']:
        words = []
    terms = cost.sacrifice.casefold().split()
    if not all(re.fullmatch(r'-?t:[\w-]+', term) for term in terms):
        return False
    return sorted(words) == sorted(term.replace('-t:', 'non-').removeprefix('t:') for term in terms)


def _component(part: str, cost: Cost, name: str) -> str:
    """Adapt one printed requirement to the shared activation price notation."""
    clause = part.casefold()
    if clause.startswith('pay {') and part[4:] == cost.mana:
        return part[4:]
    if clause.startswith('pay '):
        return clause.capitalize()
    if clause.startswith('discard '):
        many = re.fullmatch(r'discard (\w+) cards', clause)
        if clause == 'discard a card' or (many and _COUNTS.get(many[1]) == cost.discard):
            return clause.capitalize()
    if clause.startswith('sacrifice '):
        if cost.sacrifice_self and (
            clause == f'sacrifice {name.casefold()}' or re.fullmatch(r'sacrifice this [\w-]+', clause)
        ):
            return 'Sacrifice this permanent'
        if _sacrifice(clause, cost):
            return clause.capitalize()
    raise ValueError('Unverified contingent payment component or restriction')


def verify_price(ability: ac.Ability, payment: ac.Payment, cost: Cost, line: str, name: str) -> None:
    """Check one complete price. Never join alternatives or reuse a printed offer.

    The shared verifier consumes each field exactly once. Check selectors
    and counts first because the activation checks only establish the
    resource kind for some wordings.
    """
    text = _unquoted(line)
    offers = list(_OFFER.finditer(text))
    if (
        len(ability.payments) != 1
        or len(offers) != 1
        or bool(offers[0]['optional']) != payment.optional
        or payment.sacrifice_guards
        or (ability.source_clause and ability.source_clause != text)
    ):
        raise ValueError('Missing or ambiguous contingent payment citation')
    declared = payment.cost.as_cost()
    parts = [_component(part, declared, name) for part in re.split(r', (?:and )?| and ', offers[0]['price'])]
    if len(set(parts)) != len(parts) or not payment_bindings(', '.join(parts), cost, source_name=name):
        raise ValueError('Incomplete or conflicting contingent payment')


def cites_quantity(effect: ev.CountedResult, text: str, *, third_person: bool = False) -> bool:
    """Check a proposed quantity against its citation. Never infer a missing result."""
    n = effect.quantity
    if isinstance(n, ev.PowerOf):
        return effect.event == 'lifegain' and 'life' in text and 'power' in text
    if not isinstance(n, int):
        return False
    if effect.event == 'scry':
        verb = 'scries' if third_person else 'scry'
        return f'{verb} {n}' in text
    if effect.event in ('draw-a-card', 'mill'):
        word = next((word for word, count in _COUNTS.items() if count == n), str(n))
        phrase = 'a card' if n == 1 else f'{word} cards'
        verb = 'draw' if effect.event == 'draw-a-card' else 'mill'
        if third_person:
            verb += 's'
        return f'{verb} {phrase}' in text
    if effect.event == 'lifegain':
        verb = 'gains' if third_person else 'gain'
        return f'{verb} {n} life' in text
    if effect.event == 'life-loss-drain':
        verb = 'loses' if third_person else 'lose'
        return f'{verb} {n} life' in text
    return False


def _cited(effect: ev.Effect, text: str) -> bool:
    """Disambiguate an independent result from the price and the paying trigger.

    Use the shared coverage checks for printed actions. Counts can distinguish
    repeated instructions of the same kind on opposite sides of a choice.
    """
    text = text.casefold()
    if (
        isinstance(effect, ev.CountedResult)
        and isinstance(effect.quantity, int)
        and effect.event in ('draw-a-card', 'lifegain', 'life-loss-drain')
    ):
        return cites_quantity(effect, text)
    pattern = _EFFECTS.get(getattr(effect, 'event', ''))
    return bool(pattern and pattern.search(text))


def verify_link(ability: ac.Ability, index: int, line: str) -> None:
    """Never let a missing or transposed price reference create a free result."""
    effect = ability.effects[index]
    cast = ability.additional if isinstance(ability, ac.SpellAbility) else None
    text = _unquoted(line)
    marker = _OFFER.search(text)
    if not marker and cast and cast.optional:
        marker = _ADDITIONAL.search(text)
    if not marker:
        if not effect.payment and any(not p.optional for p in ability.payments):
            raise ValueError('Unverified result of a required payment')
        return
    before = text[: marker.start()]
    if isinstance(ability, ac.TriggeredAbility):
        before = before.partition(', ')[2]
    dependent = text[marker.end() :]
    # A reflexive "when" starts a new ability and may own the rest of the
    # paragraph. A second offer also prevents treating later commands as free.
    later = ''
    reflexive = marker.re is _OFFER and marker['condition'].casefold() == 'when'
    if not reflexive and not _OFFER.search(dependent) and not _ADDITIONAL.search(dependent):
        dependent, _, later = dependent.partition('. ')

    earlier = _cited(effect, before)
    independent = earlier or _cited(effect, later)
    if independent and _cited(effect, dependent):
        # Identical declarations can straddle the price. Require both in
        # printed order before treating one as the independent occurrence.
        same = [
            i
            for i, other in enumerate(ability.effects)
            if other.model_copy(update={'payment': effect.payment}) == effect
        ]
        independent = len(same) == 2 and index == (same[0] if earlier else same[1])
    if independent != (effect.payment is None):
        raise ValueError('Result conflicts with the printed payment scope')
