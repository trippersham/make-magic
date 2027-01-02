"""Expand cited spell options into conditional actions (CR 601.2 and 702).

Only the keyword's own parameters come from the receipt. A special action,
a later cast and a delayed consequence get separate instructions, so a price
cannot migrate to a later choice. The graph does not decide whether to pay.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.casting_costs import SelectedCost, mana_symbols
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tribes import _CREATURE_TYPES_BY_LOWER

if TYPE_CHECKING:
    from pipeline.transforms.strategy.event_evidence import Ability

EVENTS: dict[str, str] = {'counter-removed': 'either' if CANONICAL else 'object'}
COUNTER_KINDS = {'suspend': 'time'}

TERMS: dict[str, tuple[str, ...]] = {
    'Aftermath': ('spell-cast', 'card-exiled'),
    'Affinity': ('property:discount-per-artifact', 'property:discount-per-token', 'ability-granted'),
    'Bestow': ('property:cast-as-aura',),
    'Blitz': ('spell-cast', 'ability-granted', 'permanent-sacrificed', 'permanent-dies', 'draw-a-card'),
    'Compleated': ('counter-placed', 'counter-modified'),
    'Convoke': ('became-tapped', 'spell-cast'),
    'Dash': ('spell-cast', 'ability-granted', 'permanent-returned'),
    'Delve': ('card-exiled', 'spell-cast'),
    'Disturb': ('spell-cast',),
    'Escape': ('spell-cast', 'card-exiled', 'counter-placed', 'permanent-sacrificed', 'ability-granted'),
    'Evoke': ('spell-cast', 'card-exiled', 'permanent-enters-battlefield', 'permanent-sacrificed'),
    'Flashback': ('spell-cast', 'card-exiled', 'permanent-sacrificed', 'life-loss-drain'),
    'Foretell': ('card-exiled', 'spell-cast', 'card-revealed'),
    'Gift': ('draw-a-card', 'ability-granted'),
    'Improvise': ('became-tapped', 'spell-cast', 'ability-granted'),
    'Jump-start': ('discard', 'spell-cast', 'card-exiled'),
    'Kicked': ('counter-placed', 'card-exiled', 'recursion-from-graveyard', 'damage-dealt'),
    'Kicker': ('spell-cast',),
    'Miracle': ('draw-a-card', 'card-revealed', 'spell-cast'),
    'Multikicker': ('spell-cast',),
    'Offspring': ('permanent-enters-battlefield', 'token-created'),
    'Overload': ('spell-cast',),
    'Plot': ('card-exiled', 'spell-cast'),
    'Prototype': ('property:cast-prototyped',),
    'Rebound': ('spell-cast', 'card-exiled', 'upkeep-begins'),
    'Replicate': ('spell-cast', 'became-tapped', 'spell-copied'),
    'Spectacle': ('spell-cast',),
    'Spree': ('land-enters-battlefield', 'token-created', 'permanent-destroyed', 'counter-placed'),
    'Suspend': ('card-exiled', 'counter-placed', 'upkeep-begins', 'counter-removed', 'spell-cast', 'ability-granted'),
    'Undaunted': ('property:discount-per-opponent', 'ability-granted'),
    'Warp': ('spell-cast', 'card-exiled'),
    'Web-slinging': ('spell-cast', 'permanent-returned'),
}

_BARE = {'Aftermath', 'Compleated', 'Convoke', 'Delve', 'Improvise', 'Jump-start', 'Rebound', 'Undaunted'}
KEYWORDS: dict[str, str] = {
    term: 'Name only.' if term in _BARE else 'Include the full mana cost.'
    for term in TERMS
    if term not in {'Spree', 'Kicked'}
}
KEYWORDS.update(
    {
        'Affinity': 'Include for artifacts or for tokens.',
        'Escape': 'Include mana and the full other-card exile price.',
        'Evoke': 'Include mana or the hand exile price.',
        'Flashback': 'Include the entire price, including sacrifice or life. Keep any printed discount.',
        'Gift': 'Gift a card only.',
        'Prototype': 'Include the mana cost and alternate power/toughness.',
        'Replicate': 'Include mana or the complete tap price.',
        'Suspend': 'Include both the number and the price.',
    }
)


def _port(event: str, subject: str = 'self', **fields) -> dict:
    """A cast or zone change keeps the identity of the card with the ability."""
    return {'event': event, 'subject': subject, 'actor': 'you', 'fragment': '', **fields}


def _effect(event: str, **fields) -> dict:
    return {'output': _port(event, **fields)}


def _action(line: int, condition: str, *effects: dict, **fields) -> dict:
    return {'line': line, 'conditions': [condition], 'effects': list(effects), **fields}


def _cast(
    line: int, condition: str, cost: dict | None = None, *, origin: str | None = None, fragment: str = '', **fields
) -> dict:
    """An unspecified zone needs independent permission to cast the spell."""
    return _action(
        line, condition, _effect('spell-cast', origin=origin, fragment=fragment), kind='spell', cost=cost, **fields
    )


def _property(line: int, slug: str, condition: str, cost: dict | None = None) -> dict:
    """Do not match a changed type or mana value against the normal printed face."""
    return _action(line, condition, {'property': slug, 'output': None}, cost=cost)


def _trigger(line: int, trigger: dict, condition: str, effect: dict, **fields) -> dict:
    return _action(line, condition, effect, trigger=trigger, kind='triggered', **fields)


def _mana(price: str) -> dict:
    mana_symbols(price)
    return {'mana': price}


# These forms supplement a mana-only price. Require every component and the
# full object restriction. Never recover just the mana prefix of a bad price.
_COUNTS = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}
_COLORS = {'white': 'w', 'blue': 'u', 'black': 'b', 'red': 'r', 'green': 'g'}


def _price(term: str, suffix: str) -> dict:
    """Validate one complete alternative or additional price."""
    if suffix.startswith(' '):
        return _mana(suffix[1:])
    if (
        term == 'Escape'
        and (m := re.fullmatch(r'—(\S+), Exile (\w+) other cards from your graveyard\.', suffix))
        and (n := _COUNTS.get(m[2], 0)) >= 2
    ):
        return {**_mana(m[1]), 'exile_from_graveyard': '', 'exile_count': n}
    if term == 'Flashback':
        if m := re.fullmatch(r'—(\S+), Pay ([1-9][0-9]*) life\.', suffix):
            return {**_mana(m[1]), 'life': int(m[2])}
        if suffix == '—Sacrifice a creature.':
            return {'sacrifice': 't:creature', 'sacrifice_count': 1} if CANONICAL else {'sacrifice': 't:creature'}
        if (m := re.fullmatch(r'—Sacrifice (\w+) creatures\.', suffix)) and (n := _COUNTS.get(m[1], 0)) >= 2:
            return {'sacrifice': 't:creature', 'sacrifice_count': n}
    if (
        term == 'Evoke'
        and (m := re.fullmatch(r'—Exile a (\w+) card from your hand\.', suffix))
        and (color := _COLORS.get(m[1]))
    ):
        return {'exile_from_hand': f'c:{color}', 'exile_count': 1} if CANONICAL else {'exile_from_hand': f'c:{color}'}
    if term == 'Replicate' and (m := re.fullmatch(r'—Tap an untapped ([A-Za-z]+) you control\.', suffix)):
        subtype = m[1].lower()
        if subtype in _CREATURE_TYPES_BY_LOWER:
            return {'tap_permanent': f't:{subtype}'}
    raise ValueError(f'Unsupported {term} price')


def _graveyard(term: str, suffix: str, line: int) -> list[dict]:
    """CR 702.34, 127, 133, 138 and 146. Only three routes replace leaving the stack."""
    discount = ''
    if term == 'Aftermath':
        price = None
        option = 'Cast only this half and only from your graveyard, paying its normal costs.'
    elif term == 'Jump-start':
        price = {'discard': 1}
        option = 'Cast from your graveyard and discard a card as an additional cost.'
    else:
        if term == 'Flashback':
            suffix, separator, discount = suffix.partition('. This spell costs ')
            if separator and not re.fullmatch(r'\{X\} less to cast this way, where X is [^.]+\.', discount):
                raise ValueError('Unsupported Flashback price reduction')
        price = _price(term, suffix)
        option = f'Cast from your graveyard for the {term.lower()} cost.'
        if term == 'Disturb':
            option += ' Cast it transformed.'
        if discount:
            option += f' This spell costs {discount}'
    fragment = 't:instant or t:sorcery' if term in {'Flashback', 'Jump-start'} else ''
    actions = [_cast(line, option, price, origin='graveyard', fragment=fragment)]
    if term in {'Aftermath', 'Flashback', 'Jump-start'}:
        actions.append(
            _action(
                line,
                f'If cast using {term}, exile it instead of putting it anywhere else as it leaves the stack.',
                _effect('card-exiled', origin='stack', fragment=fragment),
            )
        )
    return actions


def _payment(term: str, line: int) -> dict:
    """CR 702.51, 66 and 126. One optional payment per eligible mana in the total cost."""
    if term == 'Delve':
        return _cast(
            line,
            'Exile a card from your graveyard to pay one generic mana in the total cost.',
            {'exile_from_graveyard': ''},
        )
    creature = term == 'Convoke'
    eligible = 'creature' if creature else 'artifact'
    mana = 'one generic mana or one mana of its color' if creature else 'one generic mana'
    return _cast(
        line,
        f'Tap an untapped {eligible} you control to pay {mana} in the total cost.',
        {'tap_permanent': f't:{eligible}'},
    )


def _exile(term: str, suffix: str, line: int) -> list[dict]:
    """CR 702.62, 88, 143 and 170. Set aside a card, then authorize a later cast."""
    if term == 'Rebound':
        return [
            _action(
                line,
                'If cast from hand, exile this spell instead of putting it into your graveyard as it resolves.',
                _effect('card-exiled', origin='stack'),
            ),
            _trigger(
                line,
                _port('upkeep-begins', 'player'),
                'At your next upkeep, if exiled by rebound, you may cast without paying its mana cost.',
                _effect('spell-cast', origin='exile'),
            ),
        ]
    if term == 'Suspend':
        match = re.fullmatch(r' ([1-9][0-9]*)—(\S+)', suffix)
        if not match:
            raise ValueError('Suspend requires a positive count and a price')
        count = int(match[1])
        return [
            _action(
                line,
                f'If you could begin to cast this card from hand, suspend it with {count} time counters.',
                {**_effect('counter-placed', origin='exile'), 'quantity': count},
                cost={**_mana(match[2]), 'exile_self_from_hand': True},
            ),
            _trigger(
                line,
                _port('upkeep-begins', 'player'),
                'At the beginning of your upkeep, if suspended in exile, remove a time counter.',
                _effect('counter-removed', origin='exile'),
            ),
            _trigger(
                line,
                _port('counter-removed', origin='exile'),
                'When the last time counter is removed while exiled, you may cast without paying its mana cost.',
                _effect('spell-cast', origin='exile'),
            ),
            _action(
                line,
                'If cast using suspend, it has haste until you lose control of the spell or permanent.',
                _effect('ability-granted', fragment='t:creature', granted_keyword='haste'),
            ),
        ]
    price = _price(term, suffix)
    if term == 'Foretell':
        setup = 'During your turn with priority, exile this card from your hand face down.'
        later = 'On a later turn, you may cast this foretold card for its foretell cost.'
        setup_cost, cast_cost = {'mana': '{2}'}, price
    else:
        setup = 'During your main phase with priority and an empty stack, exile this card from hand.'
        later = (
            'On a later turn, during your main phase with an empty stack, you may cast '
            'this plotted card without paying its mana cost.'
        )
        setup_cost, cast_cost = price, None
    actions = [
        _action(line, setup, {'output': None}, cost={**setup_cost, 'exile_self_from_hand': True}),
        _cast(line, later, cast_cost, origin='exile'),
    ]
    if CANONICAL and term == 'Foretell':
        # CR 702.143. This is a conditional disclosure, separate from
        # casting and from putting the card into exile face down.
        actions.append(
            _action(
                line,
                'If still face down in exile when its owner leaves or the game ends, reveal this card.',
                _effect('card-revealed', origin='exile', guards=[{'condition': '!event.face_up'}]),
            )
        )
    return actions


def _permanent(term: str, price: dict, line: int, *, granted: bool = False) -> list[dict]:
    """CR 702.74, 109, 152 and 185. The delayed action does not pay the cast price."""
    paid = f'If its {term.lower()} cost was paid'
    if term == 'Warp':
        return [
            _cast(line, 'Cast from hand for the warp cost.', price, origin='hand'),
            _action(
                line,
                f'{paid}, exile this permanent at the beginning of the next end step.',
                _effect('card-exiled', origin='battlefield'),
                kind='delayed',
            ),
            _cast(
                line,
                'On a later turn, its owner may cast it while it remains exiled by warp, paying normal costs.',
                origin='exile',
            ),
        ]
    cast = _cast(line, f'Cast for its {term.lower()} cost instead of its mana cost.', price)
    if term == 'Evoke':
        return [
            cast,
            _trigger(
                line,
                _port('permanent-enters-battlefield'),
                f'{paid}, sacrifice it on entry.',
                _effect('permanent-sacrificed', origin='battlefield'),
            ),
        ]
    haste = _action(line, f'{paid}, this permanent has haste.', _effect('ability-granted', granted_keyword='haste'))
    end = f'{paid}, at the beginning of the next end step'
    if term == 'Dash':
        return [
            cast,
            haste,
            _action(
                line,
                f"{end}, return it to its owner's hand.",
                _effect('permanent-returned', origin='battlefield'),
                kind='delayed',
            ),
        ]
    return [
        cast,
        haste,
        _action(
            line,
            f'{end}, sacrifice it.',
            _effect(
                'permanent-sacrificed',
                origin='battlefield',
                guards=[{'condition': 'event.object_controller == event.actor'}] if granted else [],
            ),
            kind='delayed',
        ),
        _trigger(
            line,
            _port('permanent-dies', origin='battlefield'),
            f'{paid}, draw when it dies.',
            {**_effect('draw-a-card', subject='player'), 'quantity': 1},
        ),
    ]


def _priced(term: str, price: dict, line: int) -> dict | list[dict]:
    """Keep additional prices distinct from alternative mana costs."""
    if term in {'Blitz', 'Dash', 'Evoke', 'Warp'}:
        return _permanent(term, price, line)
    if term == 'Bestow':  # CR 702.103b
        return _property(
            line,
            'cast-as-aura',
            'Cast as an Aura enchantment targeting a legal creature. '
            'It ceases to be bestowed if its target is illegal on resolution or it becomes unattached.',
            price,
        )
    if term in {'Kicker', 'Multikicker'}:  # CR 702.33
        repeats = 'once' if term == 'Kicker' else 'any number of times'
        return _cast(
            line, f'You may pay this additional cost {repeats} as you cast. Each payment kicks this spell.', price
        )
    if term == 'Overload':  # CR 702.96
        return _cast(
            line, 'Cast for the overload cost. Replace every instance of “target” with “each”.', price, targets=False
        )
    if term == 'Spectacle':  # CR 702.137
        return _cast(line, 'Cast for the spectacle cost only if an opponent lost life this turn.', price)
    if term == 'Web-slinging':  # CR 702.188
        return _cast(
            line,
            "Return a tapped creature you control to its owner's hand and pay the web-slinging price.",
            {**price, 'return_permanent': 't:creature', **({'return_count': 1} if CANONICAL else {})},
        )
    if term == 'Miracle':  # CR 702.94
        return [
            _trigger(
                line,
                _port('draw-a-card', 'player', ordinal=1),
                'You may reveal this card as you draw it if it is the first card you drew this turn.',
                _effect('card-revealed', origin='hand'),
            ),
            _trigger(
                line,
                _port('card-revealed', origin='hand'),
                'When revealed for miracle as the first card drawn this turn, you may cast it for this price.',
                _effect('spell-cast', origin='hand'),
                cost=price,
            ),
        ]
    if term == 'Offspring':  # CR 702.175
        return _trigger(
            line,
            _port('permanent-enters-battlefield'),
            'If you paid the additional offspring price as you cast it, create a 1/1 copy on entry.',
            _effect('token-created', subject='created', token_type='Creature', token_power=1, token_toughness=1),
            cost=price,
        )
    if term == 'Replicate':  # CR 702.56
        return _trigger(
            line,
            _port('spell-cast'),
            'Copy this spell for each time you paid this additional cost as you cast it. You may choose new targets.',
            {
                **_effect(
                    'spell-copied',
                    subject='deck',
                    origin='stack',
                    guards=[{'condition': 'event.object == event.source'}],
                ),
                'relation': 'copy',
            },
            cost=price,
        )
    raise ValueError(f'Unsupported spell price for {term}')


def resolve(term: str, clause: str, line: int) -> dict | list[dict]:
    """Check only parameters of the grounded receipt. Do not infer an ability from a reference."""
    if term not in KEYWORDS or clause[: len(term)].casefold() != term.casefold():
        raise ValueError('Expected a supported standalone spell keyword')
    suffix = clause[len(term) :]
    if term in _BARE and suffix:
        raise ValueError(f'{term} takes no parameter')
    if term in {'Aftermath', 'Jump-start', 'Flashback', 'Disturb', 'Escape'}:
        return _graveyard(term, suffix, line)
    if term in {'Convoke', 'Delve', 'Improvise'}:
        return _payment(term, line)
    if term in {'Foretell', 'Plot', 'Rebound', 'Suspend'}:
        return _exile(term, suffix, line)
    if term == 'Affinity':  # CR 702.41
        unit = {' for artifacts': 'artifact', ' for tokens': 'token'}.get(suffix)
        if not unit:
            raise ValueError('Expected a supported affinity restriction')
        return _property(line, f'discount-per-{unit}', f'This spell costs {{1}} less for each {unit} you control.')
    if term == 'Undaunted':  # CR 702.125
        return _property(
            line, 'discount-per-opponent', 'This spell costs {1} less for each opponent still in the game.'
        )
    if term == 'Compleated':  # CR 702.150
        return _trigger(
            line,
            _port(
                'counter-placed',
                'self',
                fragment='t:planeswalker',
                guards=[{'condition': 'event.counter_kind == "loyalty"'}],
            ),
            'As it enters with loyalty counters, reduce them by two per Phyrexian symbol paid with life.',
            {**_effect('counter-modified'), 'relation': 'modify'},
        )
    if term == 'Gift':  # CR 702.174a/b/e/j
        if suffix != ' a card':
            raise ValueError('Expected Gift a card')
        return _action(
            line,
            'If you chose an opponent as an additional cost, that opponent draws before the other '
            'effects resolve for an instant or sorcery, or on entry for a permanent.',
            {**_effect('draw-a-card', subject='player', actor='opponent'), 'quantity': 1},
            kind='spell',
        )
    if term == 'Prototype':  # CR 702.160
        match = re.fullmatch(r' (\S+) — ([0-9]+/[0-9]+)', suffix)
        if not match:
            raise ValueError('Prototype needs its mana cost and power/toughness')
        return _property(
            line,
            'cast-prototyped',
            f'Cast with the alternate mana cost, its color and {match[2]} '
            'power/toughness, retaining types and abilities.',
            _mana(match[1]),
        )
    return _priced(term, _price(term, suffix), line)


def generic_discount(ability: Ability, permanent: dict | None, *, actor: str, token: bool | None = None) -> int | None:
    """Generic discount for one proposed witness. None as the participant denotes a player."""
    if ability.property_name == 'discount-per-opponent':
        return int(permanent is None and actor == 'opponent')
    if ability.property_name not in {'discount-per-artifact', 'discount-per-token'}:
        raise ValueError('Expected a per-object or per-opponent discount')
    if permanent is None or actor != 'you':
        return 0
    matches = token if ability.property_name == 'discount-per-token' else compile_fragment('t:artifact')(permanent)
    return int(matches) if matches is not None else None


def casting_face(ability: Ability, card: dict) -> dict:
    """Return a local view of the chosen cast for fragment checks (CR 205.1a, 205.4b, 719.3)."""
    if not ability.oracle_id or ability.oracle_id != card.get('oracle_id') or '//' in card['type_line']:
        raise ValueError('Use the single face that supplied this option')
    if ability.property_name == 'cast-as-aura':
        types = card['type_line'].partition(' — ')[0].split()
        keep = [t for t in types if t in {'Legendary', 'Snow', 'World', 'Basic', 'Ongoing'}]
        return {**card, 'type_line': ' '.join([*keep, 'Enchantment — Aura']), 'power': None, 'toughness': None}
    if (
        ability.property_name != 'cast-prototyped'
        or not ability.source_clause
        or not ability.cost
        or not ability.cost.mana
    ):
        raise ValueError('Expected a priced prototype or bestow option')
    power, toughness = ability.source_clause.rpartition(' — ')[2].split('/')
    mana = ability.cost.mana
    value = SelectedCost(base_mana=mana, modes=(), additional=()).total_mana
    colors = [color for color in 'WUBRG' if color in mana]
    return {**card, 'power': power, 'toughness': toughness, 'mana_cost': mana, 'cmc': value, 'colors': colors}
