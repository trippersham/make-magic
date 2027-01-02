"""Corroborate contingent prices and their result links before grouping instructions.

Only the declaration supplies a price or an effect. A printed choice can veto a
claim, including the claim that an unlinked result is independent (CR 118.12).
"""

import re
from collections.abc import Iterator

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy.ability_participants import BoundedCount, Object, Operation, Ref
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.branch_coverage import _EFFECTS
from pipeline.transforms.strategy.card_rules import VerifiedPrice, verify_payment
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.corpus_rules import _printed
from pipeline.transforms.strategy.corpus_spells import _COUNTS
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.payment_selectors import cards_match, sacrifice_matches
from pipeline.transforms.strategy.token_rules import Cost

# A citation must contain the whole offer and its acceptance, outside quoted
# abilities and reminders. A bare "if you do" can follow a nonpayment action.
_OFFER = re.compile(
    r'(?:^|[.,:] | — )(?:then )?(?P<optional>you may )?'
    r'(?P<price>(?:pay|sacrifice|discard|tap|exile|remove|return) [^".]+)'
    r'\. (?P<condition>if|when) you do, ',
    re.I,
)
_ADDITIONAL = re.compile(r'\bif you paid the additional cost, ', re.I)


def _unquoted(line: str) -> str:
    return '"'.join(_printed(line).split('"')[::2])


def _offers(effect: ev.Effect, text: str) -> Iterator[str]:
    """Only a cited clause can justify an offer. Never extract it from prose."""
    for clause in effect.conditions:
        quote = clause.casefold().rstrip('.')
        if not re.search(r'\bmay\s+\w', quote) or quote not in text:
            continue
        if (
            isinstance(effect, ev.CountedResult)
            and effect.event == 'draw-a-card'
            and isinstance(effect.quantity, int)
            and 'may draw up to ' in quote
        ):
            continue
        # A known command elsewhere on the line cannot substantiate this one.
        if _cited(effect, text) and not _cited(effect, quote):
            continue
        yield quote


def offer_conditions(effect: ev.Effect, source: str, conditions: tuple[str, ...]) -> tuple[str, ...]:
    """Expose one verified offer independent of its redundant subject and punctuation.

    Keep the original citation on the declaration. Never widen a partial quote
    into a different choice or discard other conditions on the same result.
    """
    from pipeline.transforms.strategy.ability_participants import is_unguarded_you
    from pipeline.transforms.strategy.source_citations import citation_body

    if (
        not isinstance(effect, ev.CountedResult)
        or effect.optional is not True
        or not is_unguarded_you(effect.subject)
        or len(effect.conditions) != 1
        or conditions[-1:] != tuple(effect.conditions)
    ):
        return conditions
    text = _printed(source).casefold()
    quote = effect.conditions[0].casefold()
    command = citation_body(quote, text).removeprefix('you ')
    full = f'you {command}'
    if (
        command.startswith('may ')
        and text.count(command) == 1
        and full in text
        and quote in text
        and not text.partition(full)[2].strip('.')
    ):
        return (*conditions[:-1], full)
    return conditions


def _payment_consequence(effect: ev.Effect, quote: str, text: str) -> bool:
    """With multiple acceptances, corroborate the result in this offer's own sentence."""
    marker = '. if you do, '
    _, found, rest = text.partition(quote + marker)
    return bool(found) and (text.count(marker) == 1 or _cited(effect, rest.partition('.')[0]))


def choice_source(
    ability: ac.Ability, effect: ev.Effect, source: str, offers: dict[str, tuple[ev.Effect, str]]
) -> str | None:
    """Bind an election locally. Its Event need not succeed (CR 118.11-12).

    The optional field links parts of one instruction. Payment links the
    consequence of accepting an offer. Neither link can cross a route.
    """
    choice = effect.optional
    if choice is None and not offers and not effect.payment:
        return None
    text = _printed(source).casefold()
    if choice is True and not any(_offers(effect, text)):
        raise ValueError('Optional result needs its printed offer')
    if isinstance(choice, Operation):
        name = choice.origin
    elif effect.payment and any(e.result_id == effect.payment and e.optional is True for e in ability.effects):
        name = effect.payment
    else:
        # A missing payment must not turn a named, conditional result into
        # an independent command. Keep the older unknown evidence unchanged.
        _, marker, consequence = text.partition('. if you do, ')
        first, _, later = consequence.partition('.')
        # A separately cited later offer can repeat the first reward verbatim.
        later_offer = choice is True and any(quote + marker in later for quote in _offers(effect, text))
        if (
            offers
            and not effect.payment
            and marker
            and (
                any(c.casefold().startswith('if you do') for c in effect.conditions)
                or (not later_offer and _cited(effect, first))
            )
        ):
            # Pregame consequences require a successful move, even if an
            # accepted offer alone would suffice for an ordinary price.
            from pipeline.transforms.strategy.provision_windows import pregame_consequence

            if (
                isinstance(ability, ac.StaticSelection)
                and effect.after
                and effect.after[0].origin in offers
                and pregame_consequence(ability, effect, source)
            ):
                return None
            raise ValueError('Missing link to the accepted offer')
        return None
    prior = offers.get(name)
    if not prior:
        raise RuleViolation(
            'Missing earlier optional result',
            code='optional-supplier',
            expected='A shared choice must cite an earlier optional result on this action.',
            observed=f'supplier={name!r}, available={sorted(offers)}, mode={effect.mode!r}',
        )
    supplier, branch = prior
    if supplier.mode != effect.mode or (supplier.line or ability.line) != (effect.line or ability.line):
        raise ValueError('Optional choice crosses result scope')
    if isinstance(choice, Operation):
        if supplier.payment != effect.payment:
            raise ValueError('Shared choice crosses payment scope')
        # A separate sentence or a second election cannot borrow this one.
        if _cited(effect, text) and not any(
            _cited(effect, quote + text.partition(quote)[2].partition('.')[0].partition(' may ')[0])
            for quote in _offers(supplier, text)
        ):
            raise ValueError('Result outside the cited optional instruction')
    else:
        if choice is not False or supplier.payment or any(r.origin == name for r in effect.after):
            raise ValueError('Payment by choice cannot require its Event to occur')
        if not any(c.casefold().startswith('if you do') for c in effect.conditions) or not any(
            _payment_consequence(effect, quote, text) for quote in _offers(supplier, text)
        ):
            raise ValueError('Expected a printed payment consequence of this offer')
    return branch


def _component(part: str, cost: Cost, name: str, *, allow_other: bool = False) -> str:
    """Adapt one printed requirement to the shared activation price notation."""
    clause = part.casefold()
    if clause.startswith('pay {') and part[4:] == cost.mana:
        return part[4:]
    if name and clause == f'sacrifice {name.casefold()}':
        return 'Sacrifice this permanent'
    if clause.startswith('sacrifice another ') and not allow_other:
        # The static permission consumer has no exclusion guard for the caster.
        raise ValueError('A selected sacrifice must exclude the source')
    if clause.startswith(('pay ', 'discard ', 'sacrifice ')) or (CANONICAL and clause.startswith('tap ')):
        return clause.capitalize()
    raise ValueError('Unverified contingent payment component or restriction')


def offer_bindings(
    price: str, cost: Cost, name: str, guards: tuple[Guard, ...], *, conditions: tuple[str, ...] = ()
) -> VerifiedPrice:
    """Corroborate every component. One chosen-type fact cannot qualify a group."""
    parts = [_component(part, cost, name, allow_other=CANONICAL) for part in re.split(r', (?:and )?| and ', price)]
    if len(set(parts)) != len(parts):
        raise ValueError('Incomplete or conflicting contingent payment')
    # Match the same component citation as an activation, including a
    # lowercase cost inside a sentence. Never turn prose into a new price.
    citations = tuple(c.capitalize() for c in conditions) if CANONICAL else ()
    proof = verify_payment(', '.join(parts), cost, source_name=name, sacrifice_guards=guards, conditions=citations)
    if proof is None:
        raise ValueError(
            'Incomplete or conflicting payment' if CANONICAL else 'Incomplete or conflicting contingent payment'
        )
    return proof


def verify_price(
    ability: ac.Ability, payment: ac.Payment, cost: Cost, line: str, name: str, guards: tuple[Guard, ...]
) -> VerifiedPrice | None:
    """Check one complete price. Never join alternatives or reuse a printed offer.

    Preserve selectors, counts and token status through the same check as an activation.
    """
    text = _unquoted(line)
    offers = list(_OFFER.finditer(text))
    if (
        len(ability.payments) != 1
        or len(offers) != 1
        or bool(offers[0]['optional']) != payment.optional
        or (not CANONICAL and payment.sacrifice_guards)
        or (ability.source_clause and ability.source_clause != text)
    ):
        raise ValueError('Missing or ambiguous contingent payment citation')
    proof = offer_bindings(
        offers[0]['price'], cost, name, guards if CANONICAL else (), conditions=tuple(ability.conditions)
    )
    return proof if CANONICAL else None


def cites_quantity(effect: ev.CountedResult, text: str, *, third_person: bool = False) -> bool:
    """Check a proposed quantity against its citation. Never infer a missing result."""
    n = effect.quantity
    if isinstance(n, BoundedCount):
        if effect.event != 'draw-a-card' or n.kind != 'up-to' or not isinstance(n.amount, int):
            return False
        return any(cards_match(match[1], n.amount, '') for match in re.finditer(r'\bdraws? up to (\w+ cards?)\b', text))
    if ev.is_power(n):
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
        and isinstance(effect.quantity, (int, BoundedCount))
        and effect.event in ('draw-a-card', 'lifegain', 'life-loss-drain')
    ):
        return cites_quantity(effect, text)
    pattern = _EFFECTS.get(getattr(effect, 'event', ''))
    return bool(pattern and pattern.search(text))


def _result_price(ability: ac.Ability, index: int, marker: re.Match[str], source_card: dict | None) -> bool:
    """A mandatory sacrifice can itself be an observable result (CR 118.12).

    Qualify the supplier here. The compiler still has to resolve its exact
    receipt via prerequisite() or resolve_trigger() before emitting a benefit.
    A missing declaration alone is never evidence that a price is free.
    """
    effect = ability.effects[index]
    price = marker['price'].casefold()
    if (
        marker['optional']
        or not price.startswith('sacrifice ')
        or ability.payments
        or effect.payment
        or (effect.line or ability.line) != ability.line
        or _OFFER.search(marker.string, marker.end())
    ):
        return False

    if marker['condition'].casefold() == 'when':
        if price != 'sacrifice it' or not isinstance(ability, ac.TriggeredAbility) or len(ability.triggers) != 1:
            return False
        trigger = ability.triggers[0]
        if not isinstance(trigger, ac.Trigger) or trigger.match.subject != 'self' or trigger.match.actor != 'you':
            return False
        if ability.created_by:
            # The reflexive trigger must cite the whole continuation, including
            # its own antecedent. The creator and result are checked together.
            return bool(
                trigger.match.event == 'permanent-sacrificed'
                and trigger.same_as
                and isinstance(trigger.same_as.origin, str)
                and ability.source_clause == marker.string[marker.start('condition') :]
            )
        # "It" must refer to the entering source. A generic self trigger
        # can cite its single printed type just as it can in graph discovery.
        antecedent = marker.string[: marker.start()].casefold()
        event = trigger.match.event
        if event == 'permanent-enters-battlefield' and source_card and antecedent != 'when this permanent enters':
            from pipeline.transforms.strategy.conditional_edges import _self_entry

            port = trigger.match.as_endpoint()
            event = (_self_entry(port, source_card) or port).event
        entry = {
            'land-enters-battlefield': 'land',
            'creature-enters-battlefield': 'creature',
            'artifact-enters': 'artifact',
            'permanent-enters-battlefield': 'permanent',
        }.get(event)
        return bool(
            entry
            and antecedent == f'when this {entry} enters'
            and len(ability.effects) == 1
            and isinstance(effect, ev.ObjectResult)
            and effect.event == 'permanent-sacrificed'
            and isinstance(effect.subject, Ref)
            and effect.subject.origin == 'self'
            and not effect.subject.via
        )

    # Within one action, a named earlier sacrifice and an ordered prerequisite
    # keep the chosen creature distinct from the object receiving the benefit.
    suppliers = [
        (i, e)
        for i, e in enumerate(ability.effects)
        if isinstance(e, ev.ObjectResult) and e.event == 'permanent-sacrificed'
    ]
    if len(suppliers) != 1:
        return False
    prior, supplier = suppliers[0]
    obj = supplier.subject
    if (
        not isinstance(obj, Object)
        or obj.controller != 'you'
        or obj.zone != 'battlefield'
        or obj.destination
        or supplier.payment
        or (supplier.line or ability.line) != ability.line
        or supplier.mode != effect.mode
        or not sacrifice_matches(
            price.removeprefix('sacrifice '), Cost(sacrifice=obj.fragment, sacrifice_token=obj.token)
        )
    ):
        return False
    return index == prior or (index > prior and len(effect.after) == 1 and effect.after[0].origin == supplier.result_id)


def _controller_offer(ability: ac.Ability, effect: ev.CounterUnlessPaid, text: str) -> None:
    """Check the named price and payer before the counter can supply any consequences."""
    from pipeline.transforms.strategy.ability_selection import single_target

    prices = ability.payments
    subject = effect.subject
    if (
        len(prices) != 1
        or prices[0].id != effect.unless_controller_pays
        or not prices[0].optional
        or prices[0].sacrifice_guards
        or sum(isinstance(e, ev.CounterUnlessPaid) for e in ability.effects) != 1
        or _OFFER.search(text)
        or subject.via
        or prices[0].line != (effect.line or ability.line)
        or any(other.payment == effect.unless_controller_pays for other in ability.effects)
        or not isinstance(ability, ac.Selecting)
        or not isinstance(subject.origin, str)
        or subject.role not in (None, 'subject')
        or single_target([t for t in ability.targets if t.id == subject.origin]) is not True
    ):
        raise ValueError('unless_controller_pays needs one optional price and its single target spell')
    price = prices[0].cost
    if not price.mana or price.events or price.additional or price.loyalty is not None or '{X}' in price.mana:
        raise ValueError('The controller offer requires fixed mana only')
    if not any(
        clause.startswith('Counter target ') and clause.endswith(f' spell unless its controller pays {price.mana}')
        for clause in text.removesuffix('.').split('. ')
    ):
        raise ValueError('Cite the exact mana price offered to the target controller')


def verify_link(
    ability: ac.Ability, index: int, line: str, *, local_index: int | None = None, source_card: dict | None = None
) -> None:
    """Never let a missing or transposed price reference create a free result."""
    effect = ability.effects[index]
    # Payment scope spans the cast, but field guidance addresses the submitted paragraph.
    field = f'effects[{index if local_index is None else local_index}].payment'
    cast = ability.additional if isinstance(ability, ac.SpellAbility) else None
    text = _unquoted(line)
    if isinstance(effect, ev.CounterUnlessPaid):
        _controller_offer(ability, effect, text)
        return
    if (
        CANONICAL
        and isinstance(effect, ev.CounterResult)
        and (not effect.payment or _OFFER.search(text))
        and (
            any(
                'counter target ' in clause and ' spell unless its controller pays ' in clause
                for clause in text.casefold().split('. ')
            )
            or (ability.payments and effect.line and effect.line != ability.line and 'counter' not in text.casefold())
        )
    ):
        raise ValueError('Use unless_controller_pays to link the optional price to the target spell')
    marker = _OFFER.search(text)
    if not marker and cast and cast.optional:
        marker = _ADDITIONAL.search(text)
    if not marker:
        if not effect.payment and any(not p.optional for p in ability.payments):
            raise RuleViolation(
                'Unverified result of a required payment',
                code='required-payment-link',
                expected=f'{field} must identify the required payments[].id.',
                observed=(
                    f'payment={effect.payment!r}, required ids={[p.id for p in ability.payments if not p.optional]}'
                ),
            )
        return
    if marker.re is _OFFER and _result_price(ability, index, marker, source_card):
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
        supply = ''
        if independent:
            expected = f'{field}=null for an independently cited result.'
        elif marker.re is _ADDITIONAL and cast:
            expected = f'{field} must reference additional.id={cast.id!r}.'
        elif (
            not ability.payments
            and not marker['optional']
            and not reflexive
            and marker['price'].casefold().startswith('sacrifice ')
        ):
            expected = (
                f'{field} must link the price unless a single permanent-sacrificed result supplies it. '
                'That result needs subject.kind=object, subject.controller=you, subject.zone=battlefield '
                'and subject.destination=null. A later benefit in the same mode cites its result_id in '
                + ('requires[].succeeded.' if CANONICAL else 'after[0].from.')
            )
            sacrifices = [
                (e.result_id, e.subject.model_dump(by_alias=True, exclude={'guards', 'snapshot'}))
                for e in ability.effects
                if isinstance(e, ev.ObjectResult) and e.event == 'permanent-sacrificed'
            ]
            supply = f', sacrifice (result_id, subject)={sacrifices!r}'
        else:
            ids = [p.id for p in ability.payments]
            offers = [e.result_id for e in ability.effects if e.optional is True and e.result_id]
            expected = f'{field} must link the printed price via payments[].id or the offered result_id.'
            supply = f', declared payment ids={ids}, optional result ids={offers}'
        required = 'requires[].succeeded' if CANONICAL else 'after[].from'
        raise RuleViolation(
            'Result conflicts with the printed payment scope',
            code='printed-payment-scope',
            expected=expected,
            observed=(
                f'event={getattr(effect, "event", None)!r}, payment={effect.payment!r}, '
                f'{required}={[ref.origin for ref in effect.after]}, independent={independent}, '
                f'printed offer={marker.group().strip()!r}{supply}'
            ),
        )
