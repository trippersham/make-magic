"""Independent, synthetic single-action examples for the November 2026 Comprehensive Rules.

The source is what the author supplies. Each observation describes a separate listener
and the exact deck positions that may reach it from that instruction. Empty means forbidden.
None denotes a player or a newly created token. Native actions have no printed instruction.
"""

from dataclasses import dataclass

from pipeline.transforms.strategy.tests.test_conditional_edges import end
from pipeline.transforms.strategy.tests.test_instructions import action

SOURCE, SCOUT, FOREST, TOOL, SPELL, OBSERVER = range(6)
CREATURE = 'creature-enters-battlefield'
LAND = 'land-enters-battlefield'
LEAVE = 'permanent-leaves-battlefield'
DIES = 'permanent-dies'
GRAVE = 'card-enters-graveyard'
CAST = 'spell-cast'
COUNTER = 'counter-placed'
DRAW = 'draw-a-card'
PLAY = 'card-played'
SEARCH = 'search-library'
SHUFFLE = 'library-shuffled'
REVEAL = 'card-revealed'
DESTROY = 'permanent-destroyed'
SHIELD = 'regeneration-shield'
GENERAL = 'spell-or-ability-countered'


@dataclass(frozen=True)
class Observation:
    port: dict
    positions: tuple[int | None, ...]
    prerequisite: str = ''
    conditional: bool = False


def obj(event, *positions, fragment='', actor='you', origin=None, requires='', conditional=False):
    zone = {'origin': origin} if origin else {}
    return Observation(end(event, 'any', fragment, actor, **zone), positions, requires, conditional)


def player(event, *, actor='you', requires=''):
    return Observation(end(event, 'player', actor=actor), (None,), requires)


def forbid(event, subject='any', **fields):
    return Observation(end(event, subject, actor='either', **fields), ())


@dataclass(frozen=True)
class Case:
    name: str
    rule: str
    text: str
    instruction: dict
    observations: tuple[Observation, ...]
    type_line: str = 'Sorcery'
    # For a printed or keyword listener, verify its input and output on the same branch.
    incoming: dict | None = None
    result: str | None = None
    # For keyword triggers compare the admitted participants, not the query spelling.
    suppliers: tuple[int, ...] = ()


def effect(event, subject='deck', fragment='', *, actor='you', origin=None, gate='', quantity=None, **fields):
    """Only explicit facts enter the receipt. The observations never populate it."""
    if origin:
        fields['origin'] = origin
    receipt = action(end(event, subject, fragment, actor, **fields), kind='spell')
    if gate:
        receipt['conditions'] = [gate]
    if quantity:
        receipt['effects'][0]['quantity'] = quantity
    return receipt


def keyword(name, clause):
    return {'line': 1, 'keyword': {'name': name, 'clause': clause}}


def paid(output, cost, **fields):
    return action(output, kind='activated', cost=cost, targets=False, moves_library=False, **fields)


def clue(investigate):
    return {
        'line': 1,
        'kind': 'spell',
        'effects': [
            {
                'output': end('token-created', 'created', token_type='Artifact — Clue'),
                'rule': 'clue',
                'quantity': 1,
                'relation': 'independent',
                'investigate': investigate,
            }
        ],
    }


def exhaust():
    receipt = paid(end('exhaust-activated', 'self'), {'mana': '{2}'}, conditions=['Activate only once.'])
    receipt['effects'].append({'output': end('lifegain', 'player')})
    return receipt


def fight():
    return {
        'line': 1,
        'kind': 'spell',
        'effects': [
            {'output': end('creature-fought', 'deck', 't:scout', 'you')},
            {'output': end('creature-fought', 'deck', 't:warrior', 'opponent')},
        ],
    }


def listener(event, subject):
    return action(end('lifegain', 'player'), trigger=end(event, subject), kind='triggered', targets=False)


# The other creature in this deck is the observer, a Warrior. Positions always refer
# to the participant of the Event, even when the producer is a spell or another player.
CASES = (
    Case(
        'ability-countered',
        '701.6a, 405.4',
        'Counter target activated ability of a Scout you control.',
        effect('ability-countered', fragment='t:scout', origin='stack'),
        (obj('ability-countered', SCOUT), obj(GENERAL, SCOUT), forbid('spell-countered'), forbid(GRAVE)),
    ),
    Case(
        'spell-countered',
        '701.6a',
        'Counter target instant spell you control.',
        effect('spell-countered', fragment='t:instant', origin='stack'),
        (
            obj('spell-countered', SPELL, origin='stack'),
            obj(GENERAL, SPELL),
            obj(GRAVE, SPELL, origin='stack'),
            forbid('ability-countered'),
            forbid(DIES),
            forbid(LEAVE),
        ),
    ),
    Case(
        GENERAL,
        '701.6a, 614.6',
        'Counter target spell or ability you control. If a spell is countered this way, exile it instead.',
        {
            'line': 1,
            'kind': 'spell',
            'effects': [
                {'output': end(GENERAL, 'deck', origin='stack')},
                {
                    'output': end('card-exiled', 'deck', '-t:land', origin='stack'),
                    'conditions': ['If a spell is countered this way.'],
                },
            ],
        },
        (
            obj(GENERAL, SPELL, fragment='t:instant'),
            forbid(GRAVE),
            forbid('spell-countered'),
            obj('card-exiled', SPELL, fragment='t:instant', requires='If a spell is countered this way.'),
        ),
    ),
    Case(
        DESTROY,
        '701.8, 700.4, 603.6c',
        "Destroy target Scout you control. It can't be regenerated.",
        effect(DESTROY, fragment='t:scout', origin='battlefield'),
        (
            obj(DESTROY, SCOUT),
            obj(DIES, SCOUT, origin='battlefield', conditional=True),
            obj(LEAVE, SCOUT, origin='battlefield', conditional=True),
            obj(GRAVE, SCOUT, origin='battlefield'),
            forbid(DIES, origin='stack'),
            forbid(SHIELD),
            forbid('permanent-sacrificed'),
            forbid('counter-removed'),
        ),
    ),
    Case(
        'sacrifice-is-not-destruction',
        '701.21a, 701.8b',
        'Sacrifice a Scout.',
        effect('permanent-sacrificed', fragment='t:scout', origin='battlefield'),
        (
            obj('permanent-sacrificed', SCOUT),
            obj(DIES, SCOUT),
            obj(LEAVE, SCOUT),
            forbid(DESTROY),
            forbid('creature-exploited'),
            forbid(SHIELD),
        ),
    ),
    Case(
        'exile-is-not-destruction',
        '701.13a, 700.4',
        'Exile target Scout you control.',
        effect('card-exiled', fragment='t:scout', origin='battlefield'),
        (obj('card-exiled', SCOUT), obj(LEAVE, SCOUT), forbid(DESTROY), forbid(DIES), forbid(GRAVE)),
    ),
    Case(
        SHIELD,
        '701.19a,c',
        'Regenerate target Scout you control.',
        effect(SHIELD, fragment='t:scout', origin='battlefield'),
        (obj(SHIELD, SCOUT), forbid('became-tapped'), forbid(DESTROY), forbid(LEAVE), forbid(DIES)),
    ),
    Case(
        'permanent-returned',
        '603.6c, 400.7',
        "Return a Scout you control to its owner's hand: You gain 1 life.",
        paid(end('lifegain', 'player'), {'return_permanent': 't:scout'}),
        (
            obj('permanent-returned', SCOUT),
            obj(LEAVE, SCOUT),
            player('lifegain'),
            forbid(DIES),
            forbid('recursion-from-graveyard'),
            forbid(CREATURE),
        ),
        'Artifact',
    ),
    Case(
        'permanent-transformed',
        '701.27a-c',
        'Transform target Scout you control.',
        effect('permanent-transformed', fragment='t:scout', gate='It must be able to transform.'),
        (obj('permanent-transformed', SCOUT), forbid(LEAVE), forbid(CREATURE), forbid('card-manifested')),
    ),
    Case(
        PLAY,
        '701.18a,b, 305.1, 701.5a',
        'You may play a Forest or Scout card from exile this turn.',
        effect(PLAY, fragment='(t:forest or t:scout)', origin='exile', gate='You may play it this turn.'),
        (
            obj(PLAY, SCOUT, FOREST, origin='exile'),
            obj(CAST, SCOUT, origin='exile', conditional=True),
            obj(LAND, FOREST, origin='exile', conditional=True),
            obj('spell-on-stack', SCOUT),
            forbid(CAST, fragment='t:land'),
            forbid(LAND, fragment='t:creature'),
            forbid(PLAY, origin='hand'),
        ),
    ),
    Case(
        'place-land',
        '305.4, 701.18a',
        'Put a Forest card from your hand onto the battlefield.',
        effect(LAND, fragment='t:forest', origin='hand'),
        (obj(LAND, FOREST, origin='hand'), forbid(PLAY), forbid(CAST), forbid(SEARCH)),
    ),
    Case(
        'play-nonpermanent',
        '701.18b, 701.5a',
        'You may play an instant card from your graveyard this turn.',
        effect(PLAY, fragment='t:instant', origin='graveyard', gate='Pay its costs this turn.'),
        (obj(PLAY, SPELL), obj(CAST, SPELL, origin='graveyard'), forbid(LAND), forbid(CREATURE)),
    ),
    Case(
        SEARCH,
        '701.23a,b,e, 121.5',
        'Search your library for a Forest card and put it into your hand.',
        effect(SEARCH, fragment='t:forest', origin='library', destination='hand'),
        (
            obj(SEARCH, FOREST, origin='library'),
            forbid(SEARCH, origin='hand'),
            forbid(SEARCH, fragment='t:scout'),
            forbid(SHUFFLE, 'player'),
            forbid(REVEAL),
            forbid(DRAW, 'player'),
            forbid(PLAY),
            forbid(LAND),
        ),
    ),
    Case(
        'typecycling',
        '702.29e,f',
        'Forestcycling {2}',
        {'line': 1, 'keyword': {'name': 'cycling', 'mana': '{2}', 'land_type': 'forest'}},
        (
            obj('card-cycled', SOURCE),
            obj('discard', SOURCE),
            obj(SEARCH, FOREST, origin='library'),
            obj(REVEAL, FOREST),
            player(SHUFFLE),
            forbid(DRAW, 'player'),
            forbid(LAND),
            forbid(PLAY),
        ),
        'Creature',
    ),
    Case(
        REVEAL,
        '701.20a,b',
        'Reveal a Scout card from your hand.',
        effect(REVEAL, fragment='t:scout', origin='hand'),
        (
            obj(REVEAL, SCOUT, origin='hand'),
            forbid(REVEAL, origin='library'),
            forbid(SEARCH),
            forbid('discard'),
            forbid(CAST),
            forbid(PLAY),
        ),
    ),
    Case(
        SHUFFLE,
        '701.24a,e',
        'Shuffle your library.',
        effect(SHUFFLE, 'player'),
        (player(SHUFFLE), forbid(SEARCH), forbid(REVEAL), forbid(DRAW, 'player')),
    ),
    Case(
        'card-cycled',
        '702.29a,c,d',
        'Cycling {2}',
        {'line': 1, 'keyword': {'name': 'cycling', 'mana': '{2}'}},
        (obj('card-cycled', SOURCE), obj('discard', SOURCE), player(DRAW), forbid(SEARCH)),
        'Creature',
    ),
    Case(
        'ordinary-discard',
        '701.9a, 702.29c',
        'Discard a Scout card.',
        effect('discard', fragment='t:scout', origin='hand'),
        (obj('discard', SCOUT), forbid('card-cycled'), forbid(DRAW, 'player')),
    ),
    Case(
        'mill',
        '701.17a-c',
        'Mill two cards.',
        effect('mill', 'player', quantity=2),
        (
            player('mill'),
            obj(GRAVE, SCOUT, fragment='t:scout', origin='library'),
            forbid('surveil', 'player'),
            forbid('discard'),
            forbid(DRAW, 'player'),
        ),
    ),
    Case(
        'card-milled',
        '701.17a,c',
        'Mill a card.',
        effect('mill', 'player', quantity=1),
        (
            obj('card-milled', SCOUT, fragment='t:scout', origin='library'),
            obj('card-milled', FOREST, fragment='t:forest'),
            forbid('card-milled', origin='hand'),
            forbid(DIES),
        ),
    ),
    Case(
        'surveil',
        '701.25a,c',
        'Surveil 2.',
        effect('surveil', 'player', quantity=2),
        (
            player('surveil'),
            obj(GRAVE, SCOUT, fragment='t:scout', origin='library'),
            forbid('card-milled'),
            forbid('mill', 'player'),
            forbid(REVEAL),
            forbid(DRAW, 'player'),
        ),
    ),
    Case(
        'discover',
        '701.57a-c',
        'Discover 2.',
        effect('discover', 'player', quantity=2),
        (
            player('discover'),
            obj('card-exiled', SCOUT, fragment='t:scout', origin='library'),
            obj(CAST, SCOUT, fragment='t:scout', origin='exile'),
            forbid(CAST, fragment='t:instant'),
            forbid(CAST, fragment='t:land'),
            forbid(DRAW, 'player'),
            forbid(SEARCH),
        ),
    ),
    Case(
        'card-cloaked',
        '701.58a',
        'Cloak a Forest card from your hand.',
        effect('card-cloaked', fragment='t:forest', origin='hand'),
        (
            obj('card-cloaked', FOREST),
            forbid(CREATURE, fragment='t:forest'),
            obj(CREATURE, FOREST, fragment='t:creature pow=2 tou=2'),
            forbid(LAND),
            forbid('card-manifested'),
            forbid(CAST),
            forbid('token-created'),
        ),
    ),
    Case(
        'card-manifested',
        '701.40a',
        'Manifest an Equipment card from your hand.',
        effect('card-manifested', fragment='t:equipment', origin='hand'),
        (
            obj('card-manifested', TOOL),
            forbid(CREATURE, fragment='t:equipment'),
            obj(CREATURE, TOOL, fragment='t:creature pow=2 tou=2'),
            forbid('artifact-enters'),
            forbid('card-cloaked'),
            forbid(CAST),
            forbid('token-created'),
        ),
    ),
    Case(
        'adapt',
        '701.46a',
        '{2}: Adapt 2.',
        {
            'line': 1,
            'kind': 'activated',
            'targets': False,
            'moves_library': False,
            'cost': {'mana': '{2}'},
            'conditions': ['This creature has no +1/+1 counters.'],
            'effects': [{'output': end('adapt', 'self'), 'quantity': 2}],
        },
        (obj('adapt', SOURCE), obj(COUNTER, SOURCE), forbid('creature-evolved'), forbid('became-monstrous')),
        'Creature',
    ),
    Case(
        'became-monstrous',
        '701.37a,b',
        '{3}: Monstrosity 3.',
        {
            'line': 1,
            'kind': 'activated',
            'targets': False,
            'moves_library': False,
            'cost': {'mana': '{3}'},
            'conditions': ['This creature is not monstrous.'],
            'effects': [{'output': end('became-monstrous', 'self'), 'quantity': 3}],
        },
        (obj('became-monstrous', SOURCE), obj(COUNTER, SOURCE), forbid('adapt'), forbid('creature-evolved')),
        'Creature',
    ),
    Case(
        'counter-removed',
        '122.1, 122.2',
        'Remove a charge counter from this artifact: You gain 1 life.',
        paid(end('lifegain', 'player'), {'remove_counter': 'charge'}),
        (obj('counter-removed', SOURCE), player('lifegain'), forbid(COUNTER), forbid('counters-doubled')),
        'Artifact',
    ),
    Case(
        'counters-doubled',
        '701.10e',
        'Double the number of charge counters on target Equipment you control.',
        effect('counters-doubled', fragment='t:equipment', gate='It has charge counters.'),
        (
            obj('counters-doubled', TOOL),
            obj(COUNTER, TOOL),
            forbid('counter-removed'),
            forbid('creature-evolved'),
            forbid('power-doubled'),
        ),
    ),
    Case(
        'power-doubled',
        '701.10a-c',
        'Double the power of target Scout you control until end of turn.',
        effect('power-doubled', fragment='t:scout'),
        (obj('power-doubled', SCOUT), obj('power-toughness-changed', SCOUT), forbid(COUNTER)),
    ),
    Case(
        'power-toughness-changed',
        '613.4c, 702.108a',
        'Prowess',
        keyword('prowess', 'Prowess'),
        (obj('power-toughness-changed', SOURCE), forbid('power-doubled'), forbid(COUNTER)),
        'Creature',
        incoming={'event': CAST, 'actor': 'you'},
        result='power-toughness-changed',
        suppliers=(TOOL, SPELL),
    ),
    Case(
        'mana-doubled',
        '701.10f, 106.3, 106.12',
        'Double the amount of green mana in your mana pool.',
        effect('mana-doubled', 'player', gate='You have green mana in your mana pool.'),
        (player('mana-doubled'), obj('mana-produced', SOURCE), forbid('became-tapped'), forbid('ability-activated')),
    ),
    Case(
        'amass-orcs',
        '701.47a-c',
        'Amass Orcs 2.',
        effect('amass-orcs', 'player', quantity=2),
        (
            player('amass-orcs'),
            obj('token-created', None, fragment='t:orc t:army', conditional=True),
            obj(CREATURE, None, fragment='t:army'),
            obj(COUNTER, None, fragment='t:army'),
            forbid(COUNTER, fragment='t:scout'),
            forbid('creature-evolved'),
        ),
    ),
    Case(
        'explore',
        '701.44a, 121.5',
        'Target Scout you control explores.',
        effect('explore', fragment='t:scout'),
        (
            obj('explore', SCOUT),
            obj(COUNTER, SCOUT),
            obj(REVEAL, FOREST, fragment='t:forest', origin='library'),
            forbid(DRAW, 'player'),
            forbid('mill', 'player'),
            forbid('card-milled'),
            forbid(SEARCH),
        ),
    ),
    Case(
        'connive',
        '701.50a,d,e',
        'Target Scout you control connives 2.',
        effect('connive', fragment='t:scout', quantity=2),
        (
            obj('connive', SCOUT),
            player(DRAW),
            obj('discard', SPELL, fragment='t:instant'),
            obj(COUNTER, SCOUT),
            forbid('card-cycled'),
            forbid('creature-evolved'),
        ),
    ),
    Case(
        'creature-evolved',
        '702.100a,b',
        'Evolve',
        keyword('evolve', 'Evolve'),
        (obj('creature-evolved', SOURCE), obj(COUNTER, SOURCE), forbid('adapt'), forbid('became-monstrous')),
        'Creature',
        incoming={'event': CREATURE, 'actor': 'you'},
        result='creature-evolved',
        suppliers=(SCOUT, OBSERVER),
    ),
    Case(
        'creature-exploited',
        '702.110a,b',
        'Exploit',
        keyword('exploit', 'Exploit'),
        (obj('creature-exploited', SOURCE), obj('permanent-sacrificed', SCOUT, fragment='t:scout'), forbid(DESTROY)),
        'Creature',
        incoming=end(CREATURE, 'self'),
        result='creature-exploited',
        suppliers=(SOURCE,),
    ),
    Case(
        'ordinary-counter',
        '702.100b, 701.46a',
        'Put a +1/+1 counter on target Scout you control.',
        effect(COUNTER, fragment='t:scout'),
        (obj(COUNTER, SCOUT), forbid('creature-evolved'), forbid('adapt'), forbid('counters-doubled')),
    ),
    Case(
        'creature-fought',
        '701.14a-d',
        'Target Scout you control fights target Warrior an opponent controls.',
        fight(),
        (
            obj('creature-fought', SCOUT),
            obj('creature-fought', OBSERVER, actor='opponent'),
            obj('damage-dealt', SCOUT),
            obj('damage-dealt', OBSERVER, actor='opponent'),
            forbid('combat-damage-dealt'),
            forbid('creature-attacks'),
            forbid(DIES),
        ),
    ),
    Case(
        'creature-goaded',
        '701.15a,b',
        'Goad target Scout an opponent controls.',
        effect('creature-goaded', fragment='t:scout', actor='opponent'),
        (obj('creature-goaded', SCOUT, actor='opponent'), forbid('creature-attacks'), forbid('creature-suspected')),
    ),
    Case(
        'creature-suspected',
        '701.60a-d',
        'Suspect target Scout you control.',
        effect('creature-suspected', fragment='t:scout', gate='It is not already suspected.'),
        (obj('creature-suspected', SCOUT), forbid('creature-attacks'), forbid('creature-goaded')),
    ),
    Case(
        'permanent-exerted',
        '701.43a-d',
        'You may exert this creature as it attacks.',
        action(end('permanent-exerted', 'self'), conditions=['Choose the optional cost as it attacks.']),
        (obj('permanent-exerted', SOURCE), forbid('became-tapped'), forbid('untap')),
        'Creature',
    ),
    Case(
        'permanent-attached',
        '701.3a,b',
        'Attach target Equipment you control to target Scout you control.',
        effect(
            'permanent-attached',
            fragment='t:scout',
            guards=[
                {'slot': 'attachment', 'fragment': 't:equipment', 'condition': 'event.attachment_controller == "you"'}
            ],
        ),
        (obj('permanent-attached', SCOUT), forbid('permanent-attached', fragment='t:equipment'), forbid(CREATURE)),
    ),
    Case(
        'equipment-unattached',
        '701.3d',
        'Unattach an Equipment you control: You gain 1 life.',
        paid(end('lifegain', 'player'), {'unattach': 't:equipment'}),
        (obj('equipment-unattached', TOOL), player('lifegain'), forbid('permanent-attached'), forbid(LEAVE)),
        'Artifact',
    ),
    Case(
        'exhaust-activated',
        '702.177a',
        'Exhaust — {2}: You gain 1 life.',
        exhaust(),
        (
            obj('exhaust-activated', SOURCE),
            obj('ability-activated', SOURCE),
            player('lifegain'),
            forbid('became-tapped'),
        ),
        'Artifact',
    ),
    Case(
        'plain-activation',
        '702.177a',
        '{2}: You gain 1 life.',
        paid(end('lifegain', 'player'), {'mana': '{2}'}),
        (obj('ability-activated', SOURCE), player('lifegain'), forbid('exhaust-activated')),
        'Artifact',
    ),
    Case(
        'investigate',
        '701.16a, 111.10f',
        'Investigate.',
        clue(True),
        (player('investigate'), obj('token-created', None, fragment='t:clue'), forbid(DRAW, 'player')),
    ),
    Case(
        'direct-clue',
        '701.16a, 111.10f',
        'Create a Clue token.',
        clue(False),
        (obj('token-created', None, fragment='t:clue'), forbid('investigate', 'player'), forbid(DRAW, 'player')),
    ),
    Case(
        'ring-tempts',
        '701.54a,d',
        'The Ring tempts you.',
        effect('ring-tempts', 'player'),
        (player('ring-tempts'), forbid('creature-attacks'), forbid(DRAW, 'player')),
    ),
    Case(
        'ring-bearer-chosen',
        '701.54a,b',
        'The Ring tempts you.',
        effect('ring-tempts', 'player'),
        (
            obj('ring-bearer-chosen', SCOUT, OBSERVER, fragment='t:creature'),
            forbid('ring-bearer-chosen', fragment='t:land'),
            forbid('token-created'),
        ),
    ),
    Case(
        'vote',
        '701.38a',
        'Starting with you, each player votes for dawn or dusk.',
        effect('vote', 'player', actor='either'),
        (player('vote'), player('vote', actor='opponent'), forbid('citys-blessing', 'player')),
    ),
    Case(
        'citys-blessing',
        '702.131b,c',
        'Ascend',
        keyword('ascend', 'Ascend'),
        (player('citys-blessing'), forbid('monarch', 'player'), forbid('token-created')),
        'Enchantment',
    ),
    Case(
        'case-solved',
        '720.3a-c',
        'To solve — You control three or more creatures.',
        keyword('to-solve', 'To solve — You control three or more creatures.'),
        (obj('case-solved', SOURCE), forbid('permanent-transformed'), forbid(LEAVE)),
        'Enchantment — Case',
    ),
    Case(
        'search-no-match',
        '701.23b,e,f',
        'Search your library for a Dragon card, put it into your hand, then shuffle.',
        {
            'line': 1,
            'kind': 'spell',
            'effects': [
                {'output': end(SEARCH, 'deck', 't:dragon', origin='library', destination='hand')},
                {'output': end(SHUFFLE, 'player')},
            ],
        },
        (player(SHUFFLE), forbid(SEARCH), forbid(REVEAL), forbid(DRAW, 'player'), forbid(PLAY)),
    ),
    Case(
        'search-and-reveal',
        '701.23a,e, 701.24b',
        'Search your library for a Forest card, reveal it, put it into your hand, then shuffle.',
        {
            'line': 1,
            'kind': 'spell',
            'effects': [
                {'output': end(SEARCH, 'deck', 't:forest', origin='library', destination='hand')},
                {'output': end(REVEAL, 'deck', 't:forest', origin='library')},
                {'output': end(SHUFFLE, 'player')},
            ],
        },
        (obj(SEARCH, FOREST), obj(REVEAL, FOREST), player(SHUFFLE), forbid(DRAW, 'player'), forbid(LAND)),
    ),
    Case(
        'graveyard-to-hand',
        '400.7, 603.6c',
        'Return target Scout card from your graveyard to your hand.',
        effect('recursion-from-graveyard', fragment='t:scout', origin='graveyard', destination='hand'),
        (obj('recursion-from-graveyard', SCOUT), forbid('permanent-returned'), forbid(LEAVE), forbid(CREATURE)),
    ),
    # External observations are inputs. A normal attack, cast or entry must not
    # establish one. Check the incoming side even in a deck with no supplier.
    Case(
        'upkeep-begins',
        '503.1a, 603.2b',
        'At the beginning of your upkeep, you gain 1 life.',
        listener('upkeep-begins', 'player'),
        (player('lifegain'), forbid('upkeep-begins', 'player')),
        'Enchantment',
        incoming=end('upkeep-begins', 'player'),
        result='lifegain',
    ),
    Case(
        'creature-becomes-blocked',
        '509.1h, 509.3c',
        'Whenever this creature becomes blocked, you gain 1 life.',
        listener('creature-becomes-blocked', 'self'),
        (player('lifegain'), forbid('creature-becomes-blocked')),
        'Creature',
        incoming=end('creature-becomes-blocked', 'self'),
        result='lifegain',
    ),
    Case(
        'became-target',
        '702.21a, 115.1a,c, 701.6a, 405.4',
        'Ward {2}',
        keyword('ward', 'Ward {2}'),
        (
            obj(GENERAL, SPELL, fragment='t:instant', actor='opponent', origin='stack'),
            obj('spell-countered', SPELL, fragment='t:instant', actor='opponent', origin='stack'),
            obj(GRAVE, SPELL, fragment='t:instant', actor='opponent', origin='stack'),
            obj('ability-countered', SCOUT, fragment='t:scout', actor='opponent', origin='stack'),
            forbid('became-target'),
            forbid('spell-countered', fragment='t:land'),
            forbid(GRAVE, fragment='t:land'),
            forbid(DIES),
        ),
        'Creature',
        incoming=end('became-target', 'self', actor='opponent'),
        suppliers=(SOURCE,),
        result=GENERAL,
    ),
    Case(
        'would-draw',
        '702.52a,b, 614.6',
        'Dredge 2',
        keyword('dredge', 'Dredge 2'),
        (
            player('mill'),
            obj('recursion-from-graveyard', SOURCE, origin='graveyard'),
            forbid(DRAW, 'player'),
            forbid('would-draw', 'player'),
            forbid(CREATURE),
        ),
        'Creature',
        incoming=end('would-draw', 'player'),
        result='mill',
    ),
)
