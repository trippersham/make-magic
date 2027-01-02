"""Conditional consequences of authored actions under CR 701 and 702.6.

Only printed Equip supplies an entire instruction. Other actions can occur
inside any supported instruction. Expand the output once, after admission.
Listening for an action, referring to its result or naming a designation
does not perform that action.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.casting_costs import mana_symbols

if TYPE_CHECKING:
    from pipeline.transforms.strategy.card_rules import Branch, Endpoint
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability, Observation


EVENTS: dict[str, str] = {
    **dict.fromkeys(
        ('mill', 'surveil', 'discover', 'amass-orcs', 'library-shuffled', 'ring-tempts', 'vote', 'mana-doubled'),
        'player',
    ),
    **dict.fromkeys(
        (
            'adapt',
            'became-monstrous',
            'card-cloaked',
            'card-manifested',
            'card-milled',
            'card-played',
            'card-revealed',
            'connive',
            'counters-doubled',
            'creature-fought',
            'creature-goaded',
            'creature-suspected',
            'equipment-unattached',
            'exhaust-activated',
            'explore',
            'permanent-attached',
            'permanent-destroyed',
            'permanent-returned',
            'permanent-exerted',
            'permanent-transformed',
            'power-doubled',
            'regeneration-shield',
            'ring-bearer-chosen',
            'spell-countered',
        ),
        'object',
    ),
}

# Keep the primary action first. A projected result may also be an
# independent printed instruction, so projections never run in reverse.
TERMS: dict[str, tuple[str, ...]] = {
    'Adapt': ('adapt', 'counter-placed'),
    'Amass': ('amass-orcs', 'token-created', 'counter-placed'),
    'Attach': ('permanent-attached',),
    'Attached': ('permanent-attached',),
    'Cloak': ('card-cloaked',),
    'Connive': ('connive', 'draw-a-card', 'discard', 'counter-placed'),
    'Counter': ('spell-countered', 'ability-countered', 'spell-or-ability-countered', 'card-enters-graveyard'),
    'Destroy': ('permanent-destroyed', 'permanent-dies', 'permanent-leaves-battlefield'),
    'Discover': ('discover', 'card-exiled', 'spell-cast'),
    'Double': ('power-doubled', 'counters-doubled', 'counter-placed', 'mana-doubled', 'property:double-damage'),
    'Earthbend': ('became-target', 'counter-placed', 'recursion-from-graveyard', 'permanent-enters-battlefield'),
    'Equip': ('permanent-attached', 'ability-activated'),
    'Exert': ('permanent-exerted',),
    'Exhaust': ('exhaust-activated', 'ability-activated'),
    'Explore': ('explore', 'card-revealed', 'counter-placed', 'card-enters-graveyard'),
    'Fight': ('creature-fought', 'damage-dealt'),
    'Goad': ('creature-goaded',),
    'Manifest': ('card-manifested',),
    'Mill': ('mill', 'card-milled', 'card-enters-graveyard'),
    'Monstrosity': ('became-monstrous', 'counter-placed'),
    'Play': ('card-played', 'land-enters-battlefield', 'spell-cast'),
    'Regenerate': ('regeneration-shield',),
    'Reveal': ('card-revealed',),
    'Search': ('search-library',),
    'Shuffle': ('library-shuffled',),
    'Surveil': ('surveil', 'card-enters-graveyard'),
    'Suspect': ('creature-suspected',),
    'The Ring Tempts You': ('ring-tempts', 'ring-bearer-chosen'),
    'Transform': ('permanent-transformed',),
    'Triple': ('property:triple-damage',),
    'Unattach': ('equipment-unattached',),
    'Vote': ('vote',),
}

KEYWORDS: dict[str, str] = {
    'Equip': 'Include Equip mana, any legendary creature restriction and any conditional cost reduction.'
}


def resolve(term: str, clause: str, line: int) -> dict:
    """CR 702.6a/c. The activation belongs to the Equipment. The selected creature receives it."""
    printed, sep, reduction = clause.partition('. ')
    conditions = ['Activate only as a sorcery.']
    if sep:
        # Keep the printed price before any conditional reduction (CR 602.2b).
        if not re.fullmatch(r'This ability costs \{[1-9][0-9]*\} less to activate if [^{}:.]+\.', reduction):
            raise ValueError('Unsupported Equip cost modifier')
        conditions.append(reduction)
    prefix, _, mana = printed.rpartition(' ')
    restrictions = {'equip': 't:creature', 'equip legendary creature': 't:legendary t:creature'}
    if term != 'Equip' or prefix.casefold() not in restrictions:
        raise ValueError('Expected a supported Equip restriction and mana cost')
    mana_symbols(mana)
    return {
        'line': line,
        'kind': 'activated',
        'cost': {'mana': mana},
        'targets': True,
        'moves_library': False,
        'conditions': conditions,
        'effects': [
            {
                'output': {
                    'event': 'permanent-attached',
                    'subject': 'deck',
                    'actor': 'you',
                    'fragment': restrictions[prefix.casefold()],
                    # CR 301.5c excludes the source even when it is a creature.
                    'guards': [{'condition': 'event.object != event.source'}],
                    'origin': 'battlefield',
                },
                'conditions': ['The target must be legal and the Equipment must not already be attached to it.'],
            }
        ],
    }


# CR 701.46a, 701.37a, 701.50a/d, 701.44a, 701.47a, 701.66a. The counter type
# follows from the action even if the printed line has no reminder text.
_PLUS_ONE = ('adapt', 'became-monstrous', 'connive', 'explore', 'amass-orcs', 'earthbend')


def station_charges(
    graph: CompiledGraph, effect: Ability, pending: Observation, payments: Sequence[Observation]
) -> int | None:
    """CR 702.184a and 608.2h. The tap names the creature, not its power at resolution."""
    from pipeline.transforms.strategy.payment_selection import unit_object

    if len(payments) != 1 or not effect.payment_id:
        return None
    tap = payments[0]
    if tap.event != 'became-tapped' or tap.producer_key is None:
        return None
    for cost in graph.payment_components:
        if cost.payment_id == effect.payment_id and cost.key == tap.producer_key:
            identity = unit_object(cost, tap)
            break
    else:
        return None
    if not identity:
        return None
    current = (pending.resolution or {}).get(identity, {})
    zone = current.get('zone')
    if zone == 'battlefield':
        power = current.get('power')
    elif zone in ('graveyard', 'exile', 'hand', 'library', 'stack'):
        # After departure only the result's last battlefield snapshot can
        # supply this value. Neither a new object nor the tap price can.
        last = pending.objects.get(identity, {})
        power = last.get('power') if last.get('zone', 'battlefield') == 'battlefield' else None
    else:
        return None
    return max(0, power) if type(power) is int else None


def counter_kind(branch: Branch | Ability) -> str | None:
    """Only a derived placement carries this receipt. A sibling on the same line does not."""
    if branch.branch.endswith(tuple(f'-{event}-counter-placed' for event in _PLUS_ONE)):
        return '+1/+1'
    return None


def derive[T: Branch | Ability](source: T, *, condition: str | None = None, **changes: object) -> T:
    """Keep graph evidence immutable and retain the list of conditions on a Branch."""
    from pipeline.transforms.strategy.event_evidence import Ability

    # A new consequence shares the payment ID but cannot pay its cause again.
    if source.payment_component and 'branch' in changes:
        changes['payment_component'] = None
    if isinstance(source, Ability):
        if condition is not None:
            changes['conditions'] = (*source.conditions, condition)
        return replace(source, **changes)
    if condition is not None:
        changes['conditions'] = [*source.conditions, condition]
    return source.model_copy(update=changes)


def discover_limit(text: str) -> int | None:
    """CR 701.57. Only a single printed Discover command can supply a fixed cast limit."""
    from pipeline.transforms.strategy.corpus_rules import _printed

    printed = _printed(text).casefold()
    if '"' in printed or len(re.findall(r'\bdiscovers?\b', printed)) != 1:
        return None
    command = re.search(r'(?:^|[.,:] )discover ([1-9][0-9]*)\.', printed)
    return int(command[1]) if command else None


def expand[T: Branch | Ability](branch: T) -> list[T]:
    """Preserve the paid action, source, trigger and mode across each distinct result.

    Reuse the exact endpoint for the same object. For a new participant
    start with its own facts and the acting player. Do not transfer an
    ordinal, object filter or identity relation across unrelated Events.
    """
    from pipeline.transforms.strategy.card_rules import Endpoint
    from pipeline.transforms.strategy.event_evidence import Ability

    results = [branch]
    root = branch.output
    if not root or (root.event not in EVENTS and root.event != 'ability-countered'):
        return results
    event = root.event
    actor = root.actor
    # Changing the affected object does not change who performs the action.
    linked_player = isinstance(branch, Ability) and branch.player_link is not None

    def add(port: Endpoint, condition: str, *, same: bool = False, quantity: int | None = None) -> None:
        if len(branch.conditions) >= 16:
            # A full receipt has no space for another prerequisite.
            return
        results.append(
            derive(
                branch,
                condition=condition,
                branch=f'{branch.branch}-{event}-{port.event}',
                output=port,
                quantity=quantity,
                relation=branch.relation if same else None,
                from_results=branch.from_results if same or linked_player else (),
            )
        )

    def on_object(name: str, condition: str, *, restrict: str = '', quantity: int | None = None) -> None:
        fragment = root.fragment
        if restrict:
            fragment = f'({fragment}) {restrict}' if fragment else restrict
            if len(fragment) > 400:
                return
        port = root.model_copy(update={'event': name, 'fragment': fragment, 'ordinal': None})
        add(port, condition, same=True, quantity=quantity)

    def library(name: str, condition: str, fragment: str = '') -> None:
        add(Endpoint(event=name, subject='deck', actor=actor, fragment=fragment, origin='library'), condition)

    # Different participants cannot establish predicates on the original
    # object. Keep guarded results on that object only.
    independent = not root.guards and root.snapshot == 'objects'
    if event == 'mill' and independent:  # CR 701.17a/b
        library('card-milled', 'A card must be available to mill.')
        library('card-enters-graveyard', 'A milled card must reach the graveyard from the library.')
    elif event == 'surveil' and independent:  # CR 701.25a/c
        library('card-enters-graveyard', 'The player must choose to put this surveilled card into their graveyard.')
    elif event in ('spell-countered', 'ability-countered') and root.origin == 'stack':  # CR 701.6a
        # Keyword definitions can supply a shared result alongside alternative
        # spell and ability modes. Keep that shared result unique.
        if not branch.keyword_rule:
            on_object('spell-or-ability-countered', 'The selected spell or ability must be countered.')
        if event == 'spell-countered':
            on_object(
                'card-enters-graveyard',
                'The countered spell must be a card that reaches its graveyard.',
                restrict='-t:land',
            )
    elif event == 'permanent-destroyed' and root.origin == 'battlefield':  # CR 701.8a/c
        on_object('permanent-dies', 'Destruction must move this permanent to the graveyard.')
        on_object('permanent-leaves-battlefield', 'Destruction must remove this permanent from the battlefield.')
    elif event == 'permanent-returned' and root.origin == 'battlefield':  # CR 603.6c
        # A departure needs the exact permanent and its original zone, even for a paid return.
        exit_port = root.model_copy(
            update={'event': 'permanent-leaves-battlefield', 'ordinal': None, 'destination': None}
        )
        add(exit_port, 'The returned permanent must leave the battlefield.', same=True, quantity=branch.quantity)
    elif event == 'creature-fought':  # CR 701.14. Each authored participant is a potential victim.
        on_object(
            'damage-dealt',
            'Both creatures must be legal and the other must deal positive damage.',
            restrict='t:creature',
        )
    elif event == 'card-played':  # CR 701.18a/b
        on_object('land-enters-battlefield', 'A legal land play must be available and chosen.', restrict='t:land')
        on_object('spell-cast', 'The player must legally cast this spell and pay its costs.', restrict='-t:land')
    elif event == 'adapt':
        on_object('counter-placed', 'This permanent must have no +1/+1 counters.', quantity=branch.quantity)
    elif event == 'became-monstrous':
        on_object(
            'counter-placed',
            'The permanent must not be monstrous and the amount must be positive.',
            quantity=branch.quantity,
        )
    elif event == 'counters-doubled':  # CR 701.10e
        on_object('counter-placed', 'This permanent must already have counters of the specified kind.')
    elif event == 'connive':
        on_object('counter-placed', 'The controller must discard a nonland card while conniving.')
        if independent:
            add(
                Endpoint(event='draw-a-card', subject='player', actor=actor, fragment=''),
                'The controller must draw while conniving.',
                quantity=branch.quantity,
            )
            add(
                Endpoint(event='discard', subject='deck', actor=actor, fragment='', origin='hand'),
                'The controller must discard from hand while conniving.',
            )
    elif event == 'explore':
        on_object('counter-placed', 'The explorer must remain and no land card may be revealed.', quantity=1)
        if independent:
            library('card-revealed', 'The controller must have a top card to reveal.')
            library(
                'card-enters-graveyard',
                'The controller must choose to put the revealed nonland card into their graveyard.',
                '-t:land',
            )
    elif event == 'amass-orcs' and independent:
        add(
            Endpoint(
                event='token-created',
                subject='created',
                actor=actor,
                fragment='',
                token_type='Creature — Orc Army',
                token_power=0,
                token_toughness=0,
                token_colors=['B'],
            ),
            'The player must control no Army creature.',
            quantity=1,
        )
        add(
            Endpoint(
                event='counter-placed', subject='deck', actor=actor, fragment='t:creature t:army', origin='battlefield'
            ),
            'The player must choose this Army creature.',
            quantity=branch.quantity,
        )
    elif event == 'ring-tempts' and independent:  # CR 701.54a/d
        add(
            Endpoint(
                event='ring-bearer-chosen', subject='deck', actor=actor, fragment='t:creature', origin='battlefield'
            ),
            'The tempted player must choose a creature they control.',
        )
    elif event == 'discover' and independent:  # CR 701.57a/b
        library('card-exiled', 'A card must be available to exile while discovering.')
        if branch.quantity:
            add(
                Endpoint(
                    event='spell-cast',
                    subject='deck',
                    actor=actor,
                    fragment=f'-t:land mv<={branch.quantity}',
                    origin='exile',
                ),
                'Cast the discovered card without paying its mana cost only if the spell also meets the limit.',
            )
    return results
