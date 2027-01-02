"""Expand standalone keywords into ordinary conditional instructions.

Keep printed parameters on the receipt. Only the selected face supplies a copy
template or the other side of a numeric comparison. Conditions describe choices
and timing that a deck cannot establish.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.casting_costs import mana_symbols
from pipeline.transforms.strategy.corpus_actions import derive
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_events import StatChangeResult
    from pipeline.transforms.strategy.card_rules import Branch
    from pipeline.transforms.strategy.event_evidence import Ability


_ATTACK = 'creature-attacks'
_ENTRY = 'creature-enters-battlefield'
_ENTER = 'permanent-enters-battlefield'
_CAST = 'spell-cast'
_COUNTER = 'counter-placed'
_COPY = 'creature-copied'
_TOKEN = 'token-created'
_BOOST = 'power-toughness-changed'
_RETURN = 'recursion-from-graveyard'
_EXILE = 'card-exiled'
_LOSS = 'life-loss-drain'
_ACTIVATED = 'ability-activated'

EVENTS: dict[str, str] = {
    'creature-becomes-blocked': 'object',
    'creature-evolved': 'object',
    'creature-exploited': 'object',
    'became-target': 'either' if CANONICAL else 'object',
    _BOOST: 'object',
    'spell-or-ability-countered': 'object',
    'ability-countered': 'object',
    'upkeep-begins': 'player',
    'would-draw': 'player',
    'citys-blessing': 'player',
}

TERMS: dict[str, tuple[str, ...]] = {
    'Afflict': ('creature-becomes-blocked', _LOSS),
    'Ascend': ('citys-blessing',),
    'Backup': (_ENTRY, _COUNTER),
    'Battle Cry': (_ATTACK, _BOOST),
    'Cascade': (_CAST, _EXILE),
    'Cumulative Upkeep': ('upkeep-begins', _COUNTER, 'permanent-sacrificed', 'mana-produced'),
    'Dredge': ('would-draw', 'mill', 'card-enters-graveyard', _RETURN),
    'Eternalize': (_ACTIVATED, _EXILE, _COPY, _TOKEN),
    'Evolve': (_ENTRY, _COUNTER, 'creature-evolved'),
    'Exalted': (_ATTACK, _BOOST),
    'Exploit': (_ENTRY, 'permanent-sacrificed', 'creature-exploited'),
    'Extort': (_CAST, _LOSS, 'lifegain'),
    'Gravestorm': (_CAST, 'spell-copied'),
    'Hideaway': (_ENTER, _EXILE),
    'Living Weapon': (_ENTER, _TOKEN),
    'Melee': (_ATTACK, _BOOST),
    'Mentor': (_ATTACK, _COUNTER),
    'Mobilize': (_ATTACK, _TOKEN),
    'Myriad': (_ATTACK, _COPY, _TOKEN),
    'Persist': ('permanent-dies', _RETURN, _COUNTER),
    'Prowess': (_CAST, _BOOST),
    'Scavenge': (_ACTIVATED, _EXILE, _COUNTER, 'ability-granted'),
    'Station': (_ACTIVATED, 'became-tapped', _COUNTER),
    'Storm': (_CAST, 'spell-copied'),
    'Sunburst': (_ENTER, _COUNTER),
    'Toxic': ('combat-damage-dealt', 'poisoned'),
    'Undying': ('permanent-dies', _RETURN, _COUNTER),
    'Unearth': (_ACTIVATED, _RETURN, 'ability-granted', _EXILE),
    'Ward': ('became-target', 'spell-or-ability-countered', 'spell-countered', 'ability-countered'),
}

_NUMBERED = {'Afflict', 'Backup', 'Dredge', 'Hideaway', 'Mobilize', 'Toxic'}
_PRICED = {'Eternalize', 'Scavenge', 'Unearth'}
KEYWORDS: dict[str, str] = {
    term: 'Include the printed positive number.'
    if term in _NUMBERED
    else 'Include the complete mana cost.'
    if term in _PRICED
    else 'No parameter.'
    for term in TERMS
}
KEYWORDS['Ward'] = 'Include all mana symbols or the entire em dash cost, including its period.'
KEYWORDS['Cumulative Upkeep'] = 'Include the mana cost or the complete Add cost after the em dash.'

COUNTER_KINDS = {
    'backup': '+1/+1',
    'cumulative-upkeep': 'age',
    'evolve': '+1/+1',
    'mentor': '+1/+1',
    'persist': '-1/-1',
    'scavenge': '+1/+1',
    'station': 'charge',
    'undying': '+1/+1',
}


def _port(event: str, subject: str = 'self', fragment: str = '', actor: str = 'you', **facts) -> dict:
    return dict(event=event, subject=subject, fragment=fragment, actor=actor, **facts)


def _result(output: dict, *conditions: str, **fields) -> dict:
    return dict(output=output, conditions=list(conditions), **fields)


def _when(trigger: dict, *effects: dict, **fields) -> dict:
    return {'kind': 'triggered', 'targets': False, 'trigger': trigger, 'effects': list(effects), **fields}


def _creature(event: str, *, other: bool = False, actor: str = 'either') -> dict:
    """An independent selection can exclude the source even when their types coincide."""
    guards = [{'condition': 'event.object != event.source'}] if other else []
    return _port(event, 'deck', 't:creature', actor, guards=guards)


def _token(types: str, **fields) -> dict:
    return _port(_TOKEN, 'created', token_type=types, **fields)


_WARD_PRICE = re.compile(
    r'—(?:Pay [1-9][0-9]* life|Discard a card|Get (?P<poison>two|three|four|five|six|seven|eight|nine|ten) '
    r'poison counters|Sacrifice (?:two|three|four|five|six|seven|eight|nine|ten) nonland permanents)\.'
)


def ward_poison(ward: Ability) -> int | None:
    """Read a count from the admitted Ward parameter, never from the decline condition."""
    from pipeline.transforms.strategy.corpus_spells import _COUNTS

    if ward.keyword_rule != 'ward' or not ward.source_clause:
        return None
    match = _WARD_PRICE.fullmatch(ward.source_clause[len('Ward') :])
    return _COUNTS.get(match['poison']) if match else None


def _price(term: str, suffix: str) -> str:
    """Accept only complete prices. A Ward payment belongs to the opposing controller."""
    if suffix.startswith(' '):
        mana = suffix[1:]
        if any(symbol in ('X', 'Y', 'Z') for symbol in mana_symbols(mana)):
            raise ValueError('Variable keyword prices need their defining clause')
        return mana
    if term == 'Cumulative Upkeep' and re.fullmatch(r'—Add \{[WUBRGC]\}\.', suffix):
        return suffix[1:]
    if term == 'Ward' and _WARD_PRICE.fullmatch(suffix):
        return suffix[1:]
    raise ValueError(f'Unsupported {term} price')


def _numbered(term: str, n: int) -> dict:
    """CR 702.130, 165, 75, 181, 52 and 164. A replacement consumes a proposed draw."""
    if term == 'Afflict':
        return _when(
            _port('creature-becomes-blocked'),
            _result(_port(_LOSS, 'player', actor='opponent'), 'The defending player loses life.', quantity=n),
        )
    if term == 'Backup':
        return _when(
            _port(_ENTRY),
            _result(
                _creature(_COUNTER),
                'Put +1/+1 counters on the target. Only another creature gains the later printed non-backup '
                'abilities until end of turn.',
                quantity=n,
            ),
            targets=True,
        )
    if term == 'Hideaway':
        return _when(
            _port(_ENTER),
            _result(
                _port(_EXILE, 'deck', origin='library', guards=[{'condition': 'event.object != event.source'}]),
                f'Look at the top {n} cards. Exile one face down and put the rest on the bottom in random order.',
                'The controller of this permanent may look at the exiled card.',
            ),
        )
    if term == 'Mobilize':
        return _when(
            _port(_ATTACK),
            _result(
                _token('Creature — Warrior', token_power=1, token_toughness=1, token_colors=['R']),
                'The tokens enter attacking. Sacrifice them at the beginning of the next end step.',
                quantity=n,
                tapped=True,
            ),
        )
    if term == 'Dredge':
        return {
            'trigger': _port('would-draw', 'player'),
            'conditions': [
                f'With this card in your graveyard and at least {n} cards in your library, '
                f'you may replace the draw by milling {n} cards and returning this card.'
            ],
            'effects': [
                _result(_port('mill', 'player'), quantity=n),
                _result(_return('hand'), f'You must mill all {n} cards this way.'),
            ],
        }
    # Toxic contributes to the damage result. It is not a triggered ability (CR 120.3g).
    return {
        'trigger': _port('combat-damage-dealt'),
        'conditions': [
            f'This creature deals combat damage to a player. Give that player poison counters '
            f'equal to its total toxic value, including {n} from this ability.'
        ],
        'effects': [_result(_port('poisoned', 'player', actor='opponent'))],
    }


def _return(destination: str = 'battlefield') -> dict:
    return _port(_RETURN, origin='graveyard', destination=destination)


def _activate(term: str, price: str) -> dict:
    """CR 702.84, 97, 129 and 184. Scavenge and Eternalize exile the payer."""
    cost: dict = {'mana': price} if price else {'tap_permanent': 't:creature'}
    conditions = ['Activate only as a sorcery.']
    if term == 'Station':
        if CANONICAL:
            cost['tap_count'] = 1
        conditions.append('Tap another untapped creature you control.')
        effects = [
            _result(_port(_COUNTER), "Put charge counters equal to the tapped creature's power on this permanent.")
        ]
    else:
        conditions.append('Activate this card from your graveyard.')
        if term == 'Unearth':
            effects = [
                _result(_return()),
                _result(_port('ability-granted', granted_keyword='haste'), 'The returned permanent gains haste.'),
                _result(
                    _port(_EXILE, origin='battlefield'),
                    'Exile it at the next end step or instead of any other move off the battlefield.',
                ),
            ]
        else:
            cost['exile_self_from_graveyard'] = True
            if term == 'Eternalize':
                effects = [
                    _result(_port(_COPY, origin='exile')),
                    _result(
                        _token('Creature — Zombie', token_colors=['B'], token_power=4, token_toughness=4),
                        'Copy the exiled card without its mana cost. Add Zombie to its types.',
                        quantity=1,
                    ),
                ]
            else:
                effects = [
                    _result(
                        _creature(_COUNTER, other=True),
                        "Put +1/+1 counters equal to the exiled card's power on target creature.",
                    )
                ]
    effects.append(_result(_port(_ACTIVATED, origin='battlefield' if term == 'Station' else 'graveyard')))
    return {
        'kind': 'activated',
        'targets': term == 'Scavenge',
        'moves_library': False,
        'cost': cost,
        'conditions': conditions,
        'effects': effects,
    }


def _upkeep(price: str) -> dict:
    """CR 702.24. The age counter is unconditional. The price scales with the total."""
    effects = [_result(_port(_COUNTER), 'Put an age counter on this permanent.', quantity=1)]
    fee = f'{price.rstrip(".")} for each age counter on this permanent'
    if price.startswith('Add '):
        effects.append(
            _result(
                _port('mana-produced'),
                f'Pay the entire upkeep cost. {fee}.',
                symbol=price.removeprefix('Add {').removesuffix('}.'),
                mode='pay',
            )
        )
    effects.append(
        _result(_port('permanent-sacrificed'), f'Sacrifice only if you decline the full cost of {fee}.', mode='decline')
    )
    return _when(
        _port('upkeep-begins', 'player'),
        *effects,
        kind='upkeep-payment',
        conditions=['At the beginning of your upkeep, if this permanent is on the battlefield.'],
    )


def _attack(term: str) -> dict:
    """CR 702.83, 91, 116, 121 and 134. An attacker can be the holder or a separate participant."""
    attack = _port(_ATTACK)
    if term == 'Exalted':
        return _when(
            _port(_ATTACK, 'any'),
            _result(
                _creature(_BOOST, actor='you'),
                'If it attacks alone, that attacker gets +1/+1 until end of turn.',
                relation='same',
            ),
        )
    if term == 'Battle Cry':
        recipient = _creature(_BOOST, other=True)
        recipient['guards'].append({'condition': 'event.attacking'})
        return _when(attack, _result(recipient, 'Each other attacking creature gets +1/+0 until end of turn.'))
    if term == 'Melee':
        return _when(
            attack,
            _result(
                _port(_BOOST),
                'It gets +1/+1 until end of turn for each opponent you attacked with a creature this combat.',
            ),
        )
    if term == 'Mentor':
        return _when(
            attack,
            _result(
                _creature(_COUNTER, other=True),
                'Target an attacking creature with lower power. Check again at resolution. Put a +1/+1 counter on it.',
                quantity=1,
            ),
            targets=True,
        )
    return _when(
        attack,
        _result(_port(_COPY)),
        _result(_token('Creature'), tapped=True),
        conditions=[
            'For each opponent except the defending player, you may create a copy attacking that opponent '
            'or a planeswalker they control. Exile the tokens at end of combat.'
        ],
    )


def prowess_change() -> StatChangeResult:
    """CR 702.108a. Each trigger supplies one fixed change to its own holder."""
    from pipeline.transforms.strategy import ability_events as ev

    return ev.StatChangeResult.model_validate(
        {
            'event': _BOOST,
            'subject': {'from': 'self', 'role': None, 'via': None},
            'delta': {'power': 1, 'toughness': 1, 'per': None},
            'requires': [{'kind': 'duration', 'clause': 'until end of turn', 'until': 'end-of-turn'}],
            'conditions': [],
            'guards': [],
            'line': None,
            'result_id': None,
            'mode': None,
            'payment': None,
            'optional': False,
            **ev.legacy_dependency_fields(),
        }
    )


def _cast(term: str) -> dict:
    """CR 702.40, 69, 85, 101 and 108. A spell copy is distinct from another cast."""
    if term == 'Prowess':
        return _when(
            _port(_CAST, 'other', '-t:creature'), _result(_port(_BOOST), 'This creature gets +1/+1 until end of turn.')
        )
    if term == 'Extort':
        return _when(
            _port(_CAST, 'other'),
            _result(_port(_LOSS, 'player', actor='opponent'), 'Each opponent loses 1 life.', quantity=1),
            _result(_port('lifegain', 'player'), 'Gain life equal to the total life lost this way.'),
            cost={'mana': '{W/B}'},
            conditions=['You may pay {W/B} once for this trigger. Both results require payment.'],
        )
    if term == 'Cascade':
        return _when(
            _port(_CAST),
            _result(
                _port(_EXILE, 'deck', origin='library', guards=[{'condition': 'event.object != event.source'}]),
                'Exile from the top through the first nonland of lower mana value. '
                'Put uncast cards on the bottom in random order.',
            ),
            _result(
                _port(_CAST, 'deck', '-t:land', origin='exile', guards=[{'condition': 'event.object != event.source'}]),
                'You may cast that nonland without paying its mana cost only if the resulting spell '
                'also has lower mana value.',
                relation='independent',
            ),
        )
    count = 'spell cast before this one' if term == 'Storm' else 'permanent put into a graveyard from the battlefield'
    return _when(
        _port(_CAST),
        _result(
            _port('spell-copied', 'deck', origin='stack', guards=[{'condition': 'event.object == event.source'}]),
            f'Copy this spell for each {count} this turn. You may choose new targets for each copy.',
            relation='copy',
        ),
    )


def _permanent(term: str) -> dict:
    """CR 702.44, 79, 92, 93, 100, 110 and 131."""
    if term in ('Persist', 'Undying'):
        kind = COUNTER_KINDS[term.lower()]
        return _when(
            _port('permanent-dies', origin='battlefield', token=False),
            _result(_return(), relation='same'),
            _result(_port(_COUNTER), relation='same', quantity=1),
            conditions=[f"If it had no {kind} counters, return it under its owner's control with a {kind} counter."],
        )
    if term == 'Living Weapon':
        return _when(
            _port(_ENTER),
            _result(
                _token('Creature — Phyrexian Germ', token_colors=['B'], token_power=0, token_toughness=0),
                'Attach this Equipment to the new Germ.',
                quantity=1,
            ),
        )
    if term == 'Evolve':
        return _when(
            _port(_ENTRY, 'other'),
            _result(_port(_COUNTER), quantity=1),
            _result(_port('creature-evolved'), 'A +1/+1 counter was placed by this ability.'),
            conditions=['The entrant has greater power or greater toughness at entry and again at resolution.'],
        )
    if term == 'Exploit':
        return _when(
            _port(_ENTRY),
            _result(_creature('permanent-sacrificed', actor='you')),
            _result(_port('creature-exploited'), 'You sacrificed a creature as this trigger resolved.'),
            conditions=['You may sacrifice a creature you control, including this creature.'],
        )
    if term == 'Sunburst':
        return {
            'trigger': _port(_ENTER, origin='stack'),
            'effects': [_result(_port(_COUNTER), relation='same')],
            'conditions': [
                'As this spell resolves, it enters with one counter per distinct color of mana '
                'spent to cast it. At least one color is required. Ignore type-changing effects.'
            ],
        }
    return {
        'effects': [_result(_port('citys-blessing', 'player'))],
        'conditions': [
            "If you control ten or more permanents and lack the city's blessing, gain it for the rest of the game."
        ],
    }


def resolve(term: str, clause: str, line: int) -> dict:
    """Validate the full cited parameter before selecting a reviewed instruction family."""
    if term not in KEYWORDS or clause[: len(term)].casefold() != term.casefold():
        raise ValueError('Expected a supported standalone keyword')
    suffix = clause[len(term) :]
    if term in _NUMBERED:
        if not re.fullmatch(r' [1-9][0-9]*', suffix):
            raise ValueError(f'{term} requires a positive integer')
        body = _numbered(term, int(suffix))
    elif term in _PRICED:
        body = _activate(term, _price(term, suffix))
    elif term == 'Cumulative Upkeep':
        body = _upkeep(_price(term, suffix))
    elif term == 'Ward':
        # CR 702.21a. Actor on the targeting Event is the targeting controller.
        fee = _price(term, suffix)
        body = _when(
            _port('became-target', actor='opponent'),
            _result(
                _port('spell-or-ability-countered', 'deck', actor='opponent', origin='stack'),
                'Counter the spell or ability targeting this permanent.',
            ),
            _result(
                _port('spell-countered', 'deck', '-t:land', 'opponent', origin='stack'),
                'If a spell targets this permanent, counter that spell.',
                mode='spell',
            ),
            _result(
                _port('ability-countered', 'deck', actor='opponent', origin='stack'),
                'If an ability targets this permanent, counter that ability.',
                mode='ability',
            ),
            conditions=[f'Only if the opponent declines the ward cost of {fee}'],
        )
    elif suffix:
        raise ValueError(f'{term} takes no parameter')
    elif term == 'Station':
        body = _activate(term, '')
    elif term in ('Battle Cry', 'Exalted', 'Melee', 'Mentor', 'Myriad'):
        body = _attack(term)
    elif term in ('Cascade', 'Extort', 'Storm', 'Gravestorm', 'Prowess'):
        body = _cast(term)
    else:
        body = _permanent(term)
    return {'line': line, **body}


def counter_kind(branch: Branch | Ability, card: dict) -> str | None:
    """A reminder is optional. Sunburst uses printed creature status (CR 702.44a)."""
    if branch.keyword_rule == 'sunburst':
        creature = compile_fragment('t:creature')(card)
        if creature is None:
            return None
        return '+1/+1' if creature else 'charge'
    return COUNTER_KINDS.get(branch.keyword_rule or '')


def _number(value: object) -> int | None:
    """Use only a fixed printed value. A star or variable needs more evidence."""
    if isinstance(value, str) and re.fullmatch(r'-?[0-9]+', value):
        return int(value)
    if type(value) is int or (isinstance(value, float) and value.is_integer()):
        return int(value)
    return None


# The permanent performing these actions is the particular token just made.
# A second permanent with the same characteristics can never substitute.
TOKEN_RESULTS = {
    'living-weapon': ('permanent-attached', 'The Equipment and its new Germ must still be present and able to attach.'),
    'mobilize': ('permanent-sacrificed', 'At the next end step, sacrifice only surviving Warriors made this way.'),
    'myriad': ('card-exiled', 'At end of combat, exile only surviving copies made this way.'),
}


def bind_holder[T: Branch | Ability](branch: T, card: dict) -> T:
    """Bind after face selection. Keep the cached instruction independent of deck facts."""
    from pipeline.transforms.strategy.bindings import Guard

    name, out = branch.keyword_rule, branch.output
    if not out:
        return branch
    if name == 'ascend':
        spell = compile_fragment('t:instant or t:sorcery')(card)
        if spell is None:
            return branch
        timing = (
            'Check as this spell resolves.'
            if spell
            else 'Check continuously while this permanent is on the battlefield.'
        )
        return derive(branch, kind='spell' if spell else None, condition=timing)
    if name in ('eternalize', 'myriad') and out.event == _TOKEN:
        types = card.get('type_line')
        if not types or '//' in types:
            return branch
        if name == 'eternalize':
            if 'Zombie' not in types.split():
                types += (' ' if '—' in types else ' — ') + 'Zombie'
            result = out.model_copy(update={'token_type': types})
        else:
            result = out.model_copy(
                update={
                    'token_type': types,
                    'token_power': _number(card.get('power')),
                    'token_toughness': _number(card.get('toughness')),
                    'token_colors': card.get('colors'),
                }
            )
        return derive(branch, output=result)
    if name == 'scavenge' and out.event == _COUNTER:
        power = _number(card.get('power'))
        if power is not None and power > 0:
            return derive(branch, quantity=power)
    if name == 'evolve' and branch.trigger:
        power, toughness = _number(card.get('power')), _number(card.get('toughness'))
        trigger = branch.trigger
        if power is None or toughness is None:
            guard = Guard(condition='event.greater_power_or_toughness')
            trigger = trigger.model_copy(update={'guards': [*trigger.guards, guard]})
        else:
            trigger = trigger.model_copy(update={'fragment': f'pow>{power} or tou>{toughness}'})
        return derive(branch, trigger=trigger)
    if name == 'mentor':
        power = _number(card.get('power'))
        restriction = f'pow<{power}' if power is not None else None
    elif name == 'cascade' and out.event == _CAST:
        value = _number(card.get('cmc'))
        restriction = f'mv<{value}' if value is not None and '{X}' not in (card.get('mana_cost') or '') else None
    else:
        return branch
    if restriction:
        out = out.model_copy(update={'fragment': f'{out.fragment} {restriction}'})
    else:
        # Unknown relative thresholds cannot establish a positive path.
        guard = Guard(condition='event.lower_power' if name == 'mentor' else 'event.lower_mana_value')
        out = out.model_copy(update={'guards': [*out.guards, guard]})
    return derive(branch, output=out)
