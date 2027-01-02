"""Source-bound static keywords and eligibility checks under CR 702 and 720.

Only a cited standalone clause can introduce a property. A grant belongs to a
separate recipient and uses an ordinary ability-granted endpoint. Queries here
evaluate one restriction at a time, without predicting an action or a game state.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.bindings import Guard, conjunction
from pipeline.transforms.strategy.casting_costs import mana_symbols
from pipeline.transforms.strategy.fragments import _LAND_TYPES, _number, compile_fragment
from pipeline.transforms.strategy.tribes import _CREATURE_TYPES_BY_LOWER

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import ConditionalGraph
    from pipeline.transforms.strategy.event_evidence import Ability


# The clause of a fixed keyword is its name. Costs, qualities and names below
# must be cited in full. Text about another object's abilities is never a receipt.
_FIXED = (
    'Assist',
    'Banding',
    'Changeling',
    'Choose a Background',
    'Daybound',
    'Devoid',
    'Fear',
    'Fuse',
    'Hexproof',
    'Infect',
    'Intimidate',
    'Nightbound',
    'Partner',
    'Shadow',
    'Shroud',
    'Skulk',
    'Split Second',
    'Umbra Armor',
)
KEYWORDS: dict[str, str] = {
    **dict.fromkeys(_FIXED, 'Standalone holder only. Use ability-granted for grants.'),
    'Enchant': 'Include the entire object or player restriction. This alone never attaches an Aura.',
    'Assist': 'Name only. Another player can pay generic mana on this cast. Omit the reminder amount.',
    'Fuse': 'Cite Fuse on each printed half. Declare each spell separately with its own targets.',
    'Hexproof': (
        'Cite the exact standalone Hexproof keyword only. Hexproof from a quality is unsupported. '
        'Use ability-granted for grants.'
    ),
    'Landwalk': 'Cite the actual land subtype plus walk, such as Swampwalk.',
    'Morph': 'Include the full face-up mana cost. The face-down spell costs {3}.',
    'Partner with': 'Include the exact counterpart name. The receipt also supplies its optional entry search.',
    'Protection': 'Include all stated qualities, including any second from clause.',
    'To solve': 'Cite the full condition after the dash, including the heading and final period.',
}
EVENTS: dict[str, str] = {'case-solved': 'object'}
COUNTER_KINDS = {'infect': '-1/-1'}
TERMS: dict[str, tuple[str, ...]] = {
    term: ('property:' + term.lower().replace(' ', '-'),) for term in KEYWORDS if term != 'To solve'
}
TERMS.update(
    {
        'Enchanted': ('ability-granted',),
        'Equipped': ('ability-granted',),
        'Partner with': (
            'property:partner-with',
            'permanent-enters-battlefield',
            'search-library',
            'card-revealed',
            'library-shuffled',
        ),
        'Daybound': ('property:daybound', 'permanent-transformed'),
        'Nightbound': ('property:nightbound', 'permanent-transformed'),
        'Infect': ('property:infect', 'damage-dealt', 'combat-damage-dealt', 'poisoned', 'counter-placed'),
        'To solve': ('case-solved',),
        'Solved': ('case-solved', 'permanent-sacrificed', 'ability-granted'),
    }
)
for _term in ('Banding', 'Fear', 'Hexproof', 'Intimidate', 'Landwalk', 'Protection', 'Shadow', 'Shroud', 'Umbra Armor'):
    TERMS[_term] += ('ability-granted',)


# CR 702.5a. A creature card in a graveyard is a different participant
# from a creature on the battlefield. A player has no card characteristics.
CONTROLLED_OBJECTS = {
    'creature you control': Guard(fragment='t:creature', condition='event.actor == "you"'),
    'basic land you control': Guard(fragment='t:basic t:land', condition='event.actor == "you"'),
    'artifact you control': Guard(fragment='t:artifact', condition='event.actor == "you"'),
}
_ENCHANT = {
    **CONTROLLED_OBJECTS,
    'creature': Guard(fragment='t:creature'),
    'creature or vehicle': Guard(fragment='t:creature or t:vehicle'),
    'creature with another aura attached to it': Guard(fragment='t:creature', condition='event.another_aura'),
    'creature card in a graveyard': Guard(
        fragment='t:creature', condition='event.origin == "graveyard" && !event.token'
    ),
    'player': None,
}
_COLORS = {'white': 'c:w', 'blue': 'c:u', 'black': 'c:b', 'red': 'c:r', 'green': 'c:g'}
_QUALITIES = {
    **_COLORS,
    'creatures': 't:creature',
    'artifacts': 't:artifact',
    'each color': ' or '.join(_COLORS.values()),
}
_WALKS = {land + 'walk': f't:land t:{land}' for land in _LAND_TYPES}


def _protection(qualities: str) -> str:
    """CR 702.16b-h. Either of two qualities can exclude the source."""
    parts = qualities.split(' and from ')
    if len(parts) > 2 or not all(p in _QUALITIES for p in parts):
        raise ValueError('Unsupported protection quality')
    return ' or '.join(_QUALITIES[p] for p in parts)


def _property(line: int, term: str) -> dict:
    """Keep a property separate from Events, even on a keyword with a second ability."""
    return {'line': line, 'effects': [{'property': term.lower().replace(' ', '-'), 'output': None}]}


def _partner(line: int, name: str) -> list[dict]:
    """CR 702.124j. Only commander pairing requires reciprocal abilities."""
    if not re.fullmatch(r"[A-Z][\w'\u2019\-]*(?:,? [\w'\u2019\-]+)*", name):
        raise ValueError('Expected the printed partner name')
    selection = {
        'subject': 'deck',
        'origin': 'library',
        'actor': 'either',
        'fragment': '',
        'guards': [{'condition': f'event.object_name == {json.dumps(name, ensure_ascii=False)}'}],
    }
    return [
        _property(line, 'Partner with'),
        {
            'line': line,
            'kind': 'triggered',
            'targets': True,
            'trigger': {'event': 'permanent-enters-battlefield', 'subject': 'self', 'actor': 'you', 'fragment': ''},
            'conditions': [
                f'Target player may search their library for {name}, reveal it, put it into their hand, then shuffle.'
            ],
            'effects': [
                {'output': {**selection, 'event': 'search-library', 'destination': 'hand'}},
                {'output': {**selection, 'event': 'card-revealed'}, 'conditions': ['The named card is found.']},
                {'output': {'event': 'library-shuffled', 'subject': 'player', 'actor': 'either', 'fragment': ''}},
            ],
        },
    ]


def _infect(line: int) -> list[dict]:
    """CR 702.90b-c. Damage changes its result without triggering a new ability.

    A damage-dealt subject is the victim. Bind the dealer independently and
    keep the player side or the creature identity on the corresponding result.
    Combat damage uses the attacking or blocking creature as its subject.
    """
    dealer = [{'condition': 'event.dealer == event.listener'}]
    results = [_property(line, 'Infect')]
    for actor in ('you', 'opponent'):
        player = {'subject': 'player', 'actor': actor, 'fragment': ''}
        results.append(
            {
                'line': line,
                'trigger': {**player, 'event': 'damage-dealt', 'guards': dealer},
                'conditions': ['Give the damaged player that many poison counters instead of losing life.'],
                'effects': [{'output': {**player, 'event': 'poisoned'}}],
            }
        )
    results.append(
        {
            'line': line,
            'trigger': {
                'event': 'combat-damage-dealt',
                'subject': 'self',
                'actor': 'you',
                'fragment': 't:creature',
                'guards': [{'condition': 'event.victim_type == "player"'}],
            },
            'conditions': [
                'This creature deals combat damage to an opponent. Give that player that many poison counters.'
            ],
            'effects': [{'output': {'event': 'poisoned', 'subject': 'player', 'actor': 'opponent', 'fragment': ''}}],
        }
    )
    results.append(
        {
            'line': line,
            'trigger': {
                'event': 'damage-dealt',
                'subject': 'any',
                'actor': 'either',
                'fragment': 't:creature',
                'guards': dealer,
            },
            'conditions': ['Place that many -1/-1 counters on the damaged creature instead of marking damage.'],
            'effects': [
                {
                    'output': {
                        'event': 'counter-placed',
                        'subject': 'deck',
                        'actor': 'either',
                        'fragment': 't:creature',
                    },
                    'relation': 'same',
                }
            ],
        }
    )
    return results


def _transform(line: int, term: str) -> list[dict]:
    """CR 702.145. Changing the selected face in place is distinct from entering transformed."""
    face, time = ('front', 'night') if term == 'Daybound' else ('back', 'day')
    return [
        _property(line, term),
        {
            'line': line,
            'conditions': [f'This double-faced permanent is {face} face up and it is {time}.'],
            'effects': [
                {'output': {'event': 'permanent-transformed', 'subject': 'self', 'actor': 'you', 'fragment': ''}}
            ],
        },
    ]


def resolve(term: str, clause: str, line: int) -> dict | list[dict]:
    """Check the entire parameter of a grounded receipt before expanding it."""
    text = clause.casefold()
    if term in _FIXED and text == term.casefold():
        if term == 'Infect':
            return _infect(line)
        if term in ('Daybound', 'Nightbound'):
            return _transform(line, term)
        return _property(line, term)
    if term == 'Enchant' and text.startswith('enchant ') and text.removeprefix('enchant ') in _ENCHANT:
        return _property(line, term)
    if term == 'Landwalk' and text in _WALKS:
        return _property(line, term)
    if term == 'Protection' and text.startswith('protection from '):
        _protection(text.removeprefix('protection from '))
        return _property(line, term)
    if term == 'Partner with' and text.startswith('partner with '):
        return _partner(line, clause[len('partner with ') :])
    if term == 'Morph' and text.startswith('morph '):
        # CR 702.37a/e. Turning up is a special action. Neither a cast nor
        # the turn-up price is a payment shared by the two permissions.
        mana = clause[len('morph ') :]
        mana_symbols(mana)
        return {
            **_property(line, term),
            'conditions': [
                'Cast this card face down as a 2/2 creature for {3} from a zone allowing play.',
                f'With priority, pay {mana} to turn this face-down permanent you control face up.',
            ],
        }
    if term == 'To solve' and re.fullmatch(r'to solve — [^\s.][^.]*\.', text):
        # CR 720.3a. Preserve the printed condition verbatim. It gates the end-step
        # trigger regardless of which resources or actions the Case asks about.
        return {
            'line': line,
            'kind': 'triggered',
            'targets': False,
            'conditions': ['At the beginning of your end step.', 'This Case is unsolved.', clause.partition(' — ')[2]],
            'effects': [{'output': {'event': 'case-solved', 'actor': 'you', 'subject': 'self', 'fragment': 't:case'}}],
        }
    raise ValueError(f'Unsupported standalone keyword clause for {term}')


def effective_characteristics(card: dict, properties: Iterable[Ability]) -> dict:
    """Project the specified holder's characteristic definitions for local fragment queries.

    CR 702.73a adds creature subtypes even to a kindred noncreature. CR
    702.114a removes colors without changing color identity or mana cost.
    Keep the source immutable so these facts cannot leak into other faces.
    """
    # A token and its maker share a printed position and Oracle identity.
    # Only the printed card has that identity on its own characteristic view.
    oracle_id = card.get('oracle_id')
    names = {a.property_name for a in properties if not oracle_id or (not a.holder and a.oracle_id == oracle_id)}
    effective = card.copy()
    if 'devoid' in names:
        effective['colors'] = []
    if 'changeling' in names and (types := card.get('type_line')):
        subtypes = ' '.join(_CREATURE_TYPES_BY_LOWER.values())
        effective['type_line'] = types + (' ' if '—' in types else ' — ') + subtypes
    return effective


def _clause(ability: Ability) -> str:
    """Use the cited member of the list, including when another member has the same keyword."""
    if not ability.source_clause:
        raise ValueError('A parameterized property needs the cited keyword clause')
    return ability.source_clause.casefold()


def property_fragment(ability: Ability) -> str:
    """Select the defending land, excluded source, or eligible blocker for this restriction."""
    if ability.property_name == 'landwalk':
        return _WALKS[_clause(ability)]
    if ability.property_name == 'protection':
        return _protection(_clause(ability).removeprefix('protection from '))
    if ability.property_name == 'fear':
        return 't:creature (t:artifact or c:b)'
    raise ValueError('No single characteristic filter for this property')


def blocker_eligible(
    ability: Ability,
    attacker: dict,
    blocker: dict,
    *,
    shadow: bool | None = None,
) -> bool | None:
    """Check one attacker's evasion restriction, leaving other blocking rules independent.

    The caller supplies the blocker's shadow status. A printed keyword tag
    cannot establish the abilities of an effective creature.
    """
    creature = compile_fragment('t:creature')(blocker)
    if ability.property_name == 'shadow':
        allowed = shadow
    elif ability.property_name == 'skulk':
        power = _number(attacker.get('power'), 'power')
        other = _number(blocker.get('power'), 'power')
        allowed = None if power is None or other is None else other <= power
    elif ability.property_name == 'intimidate':
        # CR 702.13b. An artifact can block even with no known colors.
        options = [compile_fragment('t:artifact')(blocker)]
        for color in _COLORS.values():
            matches = compile_fragment(color)
            options.append(conjunction((matches(attacker), matches(blocker))))
        allowed = True if True in options else None if None in options else False
    elif ability.property_name == 'fear':
        return compile_fragment(property_fragment(ability))(blocker)
    else:
        raise ValueError('Expected an evasion ability with a blocker restriction')
    return conjunction((creature, allowed))


def enchant_guard(ability: Ability) -> Guard | None:
    """Return the cited restriction shared by the Aura spell and its attachment. None denotes a player."""
    if ability.property_name != 'enchant':
        raise ValueError('Expected an enchant property')
    return _ENCHANT[_clause(ability).removeprefix('enchant ')]


def enchant_eligible(
    ability: Ability,
    recipient: dict | None,
    *,
    actor: str | None = None,
    origin: str = 'battlefield',
    token: bool | None = None,
    another_aura: bool | None = None,
) -> bool | None:
    """Check a proposed recipient (None denotes a player) against this enchant restriction alone."""
    guard = enchant_guard(ability)
    if guard is None or recipient is None:
        return guard is None and recipient is None
    facts = {'object': 'recipient', 'actor': actor, 'origin': origin, 'token': token, 'another_aura': another_aura}
    if origin != guard.requirements.get('origin', 'battlefield'):
        return False
    return guard.check(facts, {'recipient': recipient})


def can_pair(graph: ConditionalGraph, cards: list[dict], first: int, second: int) -> bool:
    """CR 702.124h-k. Test only the pairing permission of two distinct printed positions."""
    if first == second or not all(compile_fragment('t:legendary')(cards[i]) for i in (first, second)):
        return False

    def printed(name: str, position: int) -> list[Ability]:
        return [a for a in graph.with_property(name, position=position) if not a.holder]

    if printed('partner', first) and printed('partner', second):
        return True
    for source, other in ((first, second), (second, first)):
        if printed('choose-a-background', source) and compile_fragment('t:background t:enchantment')(cards[other]):
            return True
    return all(
        any(
            _clause(a).removeprefix('partner with ') == cards[other]['name'].casefold()
            for a in printed('partner-with', source)
        )
        for source, other in ((first, second), (second, first))
    )


def commander_pair(graph: ConditionalGraph, cards: list[dict], first: int, second: int) -> bool | None:
    """CR 903.5. Check a proposed pair on a complete one-row-per-card Commander roster.

    Positions, including repeated basics, identify copies. Only the two designated
    commanders can contribute colors. Singleton and format bans are separate checks.
    """
    from pipeline.contracts.targets import target_for_format
    from pipeline.transforms.strategy.cel_predicates import compare_values, covers, population_size

    pair = (str(first), str(second))
    roster = tuple(str(i) for i in range(len(cards)))
    if not set(pair).issubset(roster):
        return None
    roles = [row.get('role') for row in cards]
    designated = [str(i) for i, role in enumerate(roles) if role == 'commander']
    colors: list[list[str]] = []
    for row in cards:
        identity = row.get('color_identity')
        if not isinstance(identity, list) or any(c not in ('W', 'U', 'B', 'R', 'G') for c in identity):
            break
        colors.append(identity)
    return conjunction(
        (
            can_pair(graph, cards, first, second),
            compare_values('eq', population_size(roster), target_for_format('Commander')),
            covers(pair, designated),
            covers(designated, pair) if all(role in ('main', 'commander') for role in roles) else None,
            covers((*colors[first], *colors[second]), (c for row in colors for c in row))
            if len(colors) == len(cards)
            else None,
        )
    )


def landwalk_prohibits(ability: Ability, blocker: dict, defender: str | None, lands: Iterable[dict]) -> bool | None:
    """CR 702.14. Test a proposed blocker against the supplied land pool.

    The qualifying land and its controller must be the same witness.
    An absent controller cannot establish that the defender controls it.
    """
    from pipeline.transforms.strategy.cel_predicates import compare_values, disjunction

    if ability.property_name != 'landwalk':
        raise ValueError('Expected a landwalk property')
    matches = compile_fragment(property_fragment(ability))
    active = disjunction(
        conjunction((matches(land), compare_values('eq', land.get('object_controller'), defender))) for land in lands
    )
    return conjunction((compile_fragment('t:creature')(blocker), active))
