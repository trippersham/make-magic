"""Independent proof obligations for the November inventory, exercised through production consumers."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from pipeline.transforms.strategy.instructions import Instruction, Instructions
from pipeline.transforms.strategy.query import CardView, compile_query
from pipeline.transforms.strategy.tests.test_conditional_edges import card, end
from pipeline.transforms.strategy.tests.test_instructions import Author, action, read

DATA = Path(__file__).resolve().parents[1] / 'data'
MODULE = 'pipeline.transforms.strategy.mechanic_inventory'


def test_cli_reports_exact_source_names_and_limits():
    """Detect lost, duplicate or relabelled rows, including non-ASCII headings."""
    result = subprocess.run([sys.executable, '-m', MODULE], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    source = json.loads((DATA / 'rule_sources.json').read_bytes())
    assert report['edition'] == source['edition'] == '2026-11-06'
    assert report['version'] == 1
    rows = report['entries']
    assert len(rows) == 22 + 71 + 195
    assert {r['rule']: r['name'] for r in rows} == source['headings']
    assert all(r['limit'].strip() for r in rows)
    assert len({r['limit'] for r in rows}) == len(rows)
    for term in ('702.29', 'cyCLing'):
        proc = subprocess.run([sys.executable, '-m', MODULE, term], check=True, capture_output=True, text=True)
        [row] = json.loads(proc.stdout)['entries']
        assert row['name'] == 'Cycling' and row['disposition'] == 'partial'
        assert 'discard' in row['limit'].lower()
    assert subprocess.run([sys.executable, '-m', MODULE, '702.1'], capture_output=True).returncode != 0


@pytest.mark.parametrize(
    'fault',
    [
        'version',
        'edition',
        'omission',
        'duplicate',
        'rename',
        'empty-limit',
        'unknown-event',
        'fake-property',
        'borrowed-rule',
        'unsupported-with-route',
        'downgrade',
        'overstate-partial',
        'missing-definition',
        'wrong-clause',
        'stale-rule',
        'unlisted-rule',
        'stale-source',
    ],
)
def test_invalid_inventory_cannot_report_coverage(tmp_path, fault):
    from pipeline.transforms.strategy.mechanic_inventory import load_inventory
    from pipeline.transforms.strategy.token_rules import verification

    for filename in ('rule_sources', 'keyword_rules', 'token_rules', 'mechanic_inventory'):
        shutil.copy(DATA / f'{filename}.json', tmp_path)
    path = tmp_path / 'mechanic_inventory.json'
    report = json.loads(path.read_bytes())
    entries = report['entries']
    rows = {row['name']: row for row in entries}
    if fault == 'version':
        report['version'] = 2
    elif fault == 'edition':
        report['edition'] = '2026-01-01'
    elif fault == 'omission':
        entries.remove(rows['Mutagen'])
    elif fault == 'duplicate':
        entries.append(rows['Search'])
    elif fault == 'rename':
        rows['Menace']['name'] = 'Ward'
    elif fault == 'empty-limit':
        rows['Clash']['limit'] = '   '
    elif fault == 'unknown-event':
        rows['Scry']['via'] = ['scry-library']
    elif fault == 'fake-property':
        rows['Flying']['via'] = ['keyword:lifelink']
    elif fault == 'borrowed-rule':
        rows['Gold']['via'] = ['token_rules.treasure']
    elif fault == 'unsupported-with-route':
        rows['Transmute']['via'] = ['discard']
    elif fault == 'downgrade':
        rows['Crew'].update(disposition='unsupported', via=[])
    elif fault == 'overstate-partial':
        rows['Cursed Role']['disposition'] = 'expansion'
    elif fault in ('missing-definition', 'wrong-clause'):
        catalog = tmp_path / 'token_rules.json'
        rules = json.loads(catalog.read_bytes())
        if fault == 'missing-definition':
            del rules['incubator']
        else:
            sources = json.loads((tmp_path / 'rule_sources.json').read_bytes())
            rule = rules['cursed-role']
            rule.pop('verification')
            rule['clauses'] = ['111.10m']
            rule['verification'] = verification('cursed-role', rule, sources)
        catalog.write_text(json.dumps(rules))
    else:
        sources = json.loads((tmp_path / 'rule_sources.json').read_bytes())
        if fault == 'stale-source':
            sources['clauses']['702.122a'] = '0' * 64
            (tmp_path / 'rule_sources.json').write_text(json.dumps(sources))
        else:
            catalog = tmp_path / 'keyword_rules.json'
            rules = json.loads(catalog.read_bytes())
            if fault == 'stale-rule':
                rules['firebending']['effect']['symbol'] = 'U'
            else:
                rule = {'clauses': ['702.15a'], 'instruction': rules['crew']['instruction']}
                rules['lifelink'] = {**rule, 'verification': verification('lifelink', rule, sources)}
            catalog.write_text(json.dumps(rules))
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        load_inventory(tmp_path)


# Each positive disposition must have a behavior below. These examples supply
# the author's facts, independently of both the inventory and the source catalog.
DRAW = end('draw-a-card', 'player')
TAP = action(DRAW, kind='activated', cost={'tap': True})
LAND = end('land-enters-battlefield', 'deck', 't:basic t:land', origin='library')
EVENTS = [
    ('Activate', 'ability-activated', 'Artifact', '{T}: Draw a card.', TAP, 't:artifact'),
    ('Cast', 'spell-cast', 'Instant', '', None, 't:instant'),
    (
        'Create',
        'token-created',
        'Sorcery',
        'Create a 1/1 Servo artifact creature token.',
        action(end('token-created', 'created', token_type='Artifact Creature — Servo')),
        't:servo',
    ),
    (
        'Discard',
        'discard',
        'Artifact',
        'Discard a card: Draw a card.',
        action(DRAW, kind='activated', cost={'discard': True}),
        't:creature',
    ),
    (
        'Exile',
        'card-exiled',
        'Sorcery',
        'Exile target creature you control.',
        action(end('card-exiled', 'deck', 't:creature', origin='battlefield')),
        't:creature',
    ),
    (
        'Sacrifice',
        'permanent-sacrificed',
        'Artifact',
        'Sacrifice this artifact: Draw a card.',
        action(DRAW, kind='activated', cost={'sacrifice_self': True}),
        't:artifact',
    ),
    ('Scry', 'scry', 'Instant', 'Scry 2.', action(end('scry', 'player')), ''),
    ('Tap and Untap', 'became-tapped', 'Artifact', '{T}: Draw a card.', TAP, 't:artifact'),
    (
        'Tap and Untap',
        'untap',
        'Instant',
        'Untap target creature you control.',
        action(end('untap', 'deck', 't:creature')),
        't:creature',
    ),
    ('Proliferate', 'proliferate', 'Sorcery', 'Proliferate.', action(end('proliferate', 'player')), ''),
]
PARTIAL = [
    (
        'Destroy',
        'permanent-dies',
        'Sorcery',
        'Destroy target creature you control.',
        action(end('permanent-dies', 'deck', 't:creature', origin='battlefield')),
        't:creature',
    ),
    ('Play', 'land-enters-battlefield', 'Land — Desert', '', None, 't:desert'),
    (
        'Search',
        'land-enters-battlefield',
        'Sorcery',
        'Search your library for a basic land card and put it onto the battlefield.',
        action(LAND),
        't:land',
    ),
    (
        'Search',
        'search-library',
        'Creature',
        'Basic landcycling {1}',
        {'line': 1, 'keyword': {'name': 'cycling', 'mana': '{1}', 'land_type': 'basic land'}},
        't:land',
    ),
    (
        'Equip',
        'ability-activated',
        'Artifact — Equipment',
        'Equip {2}',
        action(end('ability-activated', 'self'), kind='activated', cost={'mana': '{2}'}),
        't:equipment',
    ),
    (
        'Cumulative Upkeep',
        'mana-produced',
        'Enchantment',
        'Cumulative upkeep—Add {R}.',
        {
            'line': 1,
            'kind': 'upkeep-payment',
            'conditions': ['If upkeep is paid'],
            'effects': [{'output': end('mana-produced', 'self'), 'symbol': 'R'}],
        },
        't:enchantment',
    ),
]
CHARACTERISTICS = (
    'Deathtouch',
    'Defender',
    'Double Strike',
    'First Strike',
    'Flying',
    'Haste',
    'Indestructible',
    'Lifelink',
    'Menace',
    'Reach',
    'Trample',
    'Vigilance',
)
# outcome, tap, sacrifice, symbol, restriction on spells
TOKENS = {
    'Treasure': ('mana-produced', True, True, 'any-color', ''),
    'Gold': ('mana-produced', False, True, 'any-color', ''),
    'Powerstone': ('mana-produced', True, False, 'C', 't:artifact'),
    'Vibranium': ('mana-produced', True, False, 'C', 't:artifact'),
    'Food': ('lifegain', True, True, None, ''),
    'Clue': ('draw-a-card', False, True, None, ''),
}
KEYWORDS = {
    'Firebending': ('keyword_rules.firebending', 'Firebending 2', 2),
    'Crew': ('keyword_rules.crew', 'Crew 3', 3),
    'Fabricate': ('token_rules.fabricate', 'Fabricate 2', 2),
    'Populate': ('token_rules.populate', 'Populate.', None),
}


@pytest.fixture(scope='module')
def inventory():
    from pipeline.transforms.strategy.mechanic_inventory import load_inventory

    return {row.name: row for row in load_inventory().entries}


def test_only_exercised_routes_claim_support(inventory):
    """A plausible but unrelated slug, tag, clause or definition is insufficient."""
    claims = {name: (row.disposition, row.via) for name, row in inventory.items() if row.disposition != 'unsupported'}
    expected = {}
    for status, examples in [('event', EVENTS), ('partial', PARTIAL)]:
        for name, event, *_ in examples:
            expected[name] = status, (*expected.get(name, ('', ()))[1], event)
    for name in CHARACTERISTICS:
        expected[name] = 'characteristic', (f"keyword:'{name.lower()}'",)
    for name in TOKENS.keys() | OTHER_TOKENS.keys():
        expected[name] = 'expansion', (f'token_rules.{name.lower()}',)
    for name in PARTIAL_TOKENS:
        expected[name] = 'partial', ('token_rules.' + name.lower().replace(' ', '-'),)
    for name, (via, _, _) in KEYWORDS.items():
        expected[name] = 'expansion', (via,)
    expected['Cycling'] = 'partial', ('keyword_rules.cycling',)
    expected['Investigate'] = 'partial', ('token_rules.clue',)
    expected['Meld'] = 'partial', ('card-exiled', 'permanent-enters-battlefield')
    expected['Spree'] = 'partial', ('casting.spree',)
    # test_wc_exchange exercises both transfers, denial, and missing evidence.
    expected['Exchange'] = 'partial', ('provision.exchange-control',)
    from pipeline.transforms.strategy.corpus_rules import routes

    # test_wc_eligibility verifies the canonical Foretell disclosure independently,
    # including missing face status and withdrawal of its exile source.
    # Family fixtures exercise the new routes through the public reader. Tie each
    # declaration to the cited heading independently of the inventory file.
    facts = json.loads((DATA / 'mechanic_grounding.json').read_bytes())['rules']
    source = json.loads((DATA / 'rule_sources.json').read_bytes())
    additions = {}
    assert len(routes()) == 131
    for term, ports in routes().items():
        clauses = facts[term]['cr'].split()
        assert set(clauses) <= source['clauses'].keys()
        heading = source['headings'][clauses[0][:-1]]
        if heading not in expected:
            additions.setdefault(heading, []).extend(ports)
    for heading, ports in additions.items():
        expected[heading] = 'partial', tuple(dict.fromkeys(ports))
    assert claims == expected


@pytest.mark.parametrize('name,event,types,text,receipt,fragment', EVENTS + PARTIAL)
def test_event_has_a_compatible_listener_and_needs_a_source(tmp_path, name, event, types, text, receipt, fragment):
    """The listener can only hear the right actor. Remove the supplier and the witness disappears."""
    origin = {'Search': 'library', 'Play': 'hand', 'Discard': 'hand', 'Sacrifice': 'battlefield'}.get(name)
    trigger = end(event, 'any' if fragment else 'player', fragment, origin=origin)
    author = Author(
        Source=[receipt] if receipt else [],
        Match=[action(DRAW, trigger=trigger)],
        Miss=[action(DRAW, trigger={**trigger, 'actor': 'opponent'})],
    )
    cards = [
        card('Source', types, text),
        card('Match', 'Enchantment', 'Whenever you do so, draw a card.'),
        card('Miss', 'Enchantment', 'Whenever an opponent does so, draw a card.'),
        card('Body', 'Creature'),
        card('Basic', 'Basic Land — Plains'),
    ]
    graph = read(tmp_path, cards, author)
    assert not graph.incomplete
    [path] = [p for p in graph.paths if p.event == event and p.source.card == 'Source']
    assert path.target.card == 'Match'
    if name == 'Cumulative Upkeep':
        assert path.source.is_mana_ability is False
    if name == 'Equip':
        assert path.source.cost and path.source.cost.mana == '{2}'
    assert not read(tmp_path, cards[1:], author).paths


@pytest.mark.parametrize('name', (*CHARACTERISTICS, 'Flash'))
def test_printed_keyword_membership_is_not_an_effect(name, inventory):
    # Flash remains searchable by tag independently of the timing rule on its property.
    [query] = ("keyword:'flash'",) if name == 'Flash' else inventory[name].via
    match = compile_query(query)
    assert match(CardView.from_card({'keywords': [name.upper()]}))
    assert not match(CardView.from_card({'keywords': [], 'oracle_text': f'Creatures have {name}.'}))
    # Check that the keyword can sit next to an actual expansion without
    # supplying another effect or a second activation of its own.
    result = Instruction.model_validate({'line': 1, 'keyword': {'name': 'firebending', 'value': 1}})
    [branch] = result.expand(1, [f'{name}, firebending 1'])
    assert branch.keyword_rule == 'firebending'
    ignored = Instructions(instructions=[], ignored=[1], unsupported=[]).compile([name])
    assert not ignored.branches and not ignored.unsupported


def test_flash_inventory_identifies_the_timing_permission_on_the_spell(inventory, monkeypatch):
    from pipeline.transforms.strategy.regulations import resolve
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
    from pipeline.transforms.strategy.tests.test_wc_flash import printed
    from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    row = inventory['Flash']
    assert (row.disposition, row.via) == ('partial', ('property:flash',))
    graph = deck(printed())
    (prop,) = graph.traverse().with_property(row.via[0].removeprefix('property:'))
    action = cast(origin='hand', subject=prop.object_id)
    (rule,) = graph.discover_regulations(action, source=prop)
    assert rule.edge.source_id == prop.source_id
    assert resolve(graph, action, [], ordinary=True, timing=False) is True
    assert resolve(graph, action, [], ordinary=False, timing=False) is False


@pytest.mark.parametrize('name', TOKENS)
def test_predefined_token_activation_needs_the_referenced_holder(tmp_path, name):
    event, tap, sacrifice, symbol, restriction = TOKENS[name]
    line = f'Artifact — {name}'
    maker = action(end('token-created', 'created', token_type=line))
    maker['effects'][0]['rule'] = name.lower()
    trigger = end(event, 'any', f't:{name.lower()}') if symbol else end(event, 'player')
    cards = [
        card('Source', 'Sorcery', 'Investigate.' if name == 'Clue' else f'Create a {name} token.'),
        card('Similar', line),
        card('Listener', 'Enchantment', 'Whenever you do so, you may pay {1}.'),
    ]
    author = Author(Source=[maker], Listener=[action(None, trigger=trigger)])
    graph = read(tmp_path, cards, author)
    [token] = graph.tokens
    [path] = [p for p in graph.paths if p.event == event]
    assert path.source.holder == token.maker
    cost = path.source.cost
    assert cost and (cost.tap, cost.sacrifice_self) == (tap, sacrifice)
    if symbol:
        [route] = token.mana
        assert route.ability.symbol == symbol and route.ability.spell_filter == restriction
        assert route.ability.permits_generic('cast', {'type_line': 'Instant'}) is (not restriction)
        assert route.ability.permits_generic('cast', {'type_line': 'Artifact'})
        assert ('indestructible' in token.keywords) == (name == 'Vibranium')
    else:
        assert cost.mana == '{2}' and path.source.quantity == (3 if name == 'Food' else 1)
    assert not read(tmp_path, cards[1:], author).paths


@pytest.mark.parametrize('name', KEYWORDS)
def test_keyword_requires_a_matching_printed_receipt_and_detects_omissions(name):
    _, line, value = KEYWORDS[name]
    receipt = Instruction.model_validate({'line': 1, 'keyword': {'name': name.lower(), 'value': value}})
    with pytest.raises(ValueError):
        receipt.expand(1, [f'Other creatures have {line}'])
    gap = Instructions(instructions=[], ignored=[1], unsupported=[]).compile([line])
    assert gap.unsupported == [1] and not gap.branches
    branches = receipt.expand(1, [line])
    assert branches and all(b.keyword_rule == name.lower() for b in branches)
    if name == 'Crew':
        activation, grant = branches
        assert activation.cost and activation.cost.crew_power == 3
        assert grant.output and grant.output.granted_type == 'Creature'
    elif name == 'Firebending':
        [mana] = branches
        assert mana.trigger and mana.trigger.event == 'creature-attacks'
        assert mana.production and mana.production.symbol == 'R' and mana.quantity == 2
    elif name == 'Fabricate':
        counters, tokens = branches
        assert counters.quantity == tokens.quantity == 2
        assert counters.output and counters.output.event == 'counter-placed'
        assert tokens.output and tokens.output.token_type == 'Artifact Creature — Servo'
    else:
        [selection] = branches
        assert selection.rule == 'populate' and selection.output is None


def test_meld_requires_both_exiles_and_the_linked_pair(monkeypatch):
    """A matching name permits exile. Only the genuine pair supplies the combined face."""
    from dataclasses import replace

    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.meld_rules import Exile, MeldFacts, Pair, resolve_meld
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, OBJ, RESULT, packet, ref, watcher
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
    from pipeline.transforms.strategy.tests.test_trigger_links import record
    from pipeline.transforms.strategy.token_rules import Cost

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    condition = 'If you both own and control Wing and a creature named Tail'
    command = 'meld them into Glider.'
    parts = [
        {'id': 'left', 'name': 'Wing', 'component': 'meld_part'},
        {'id': 'right', 'name': 'Tail', 'component': 'meld_part'},
        {'id': 'back', 'name': 'Glider', 'component': 'meld_result'},
    ]
    source = card('Wing', 'Creature', f'{{T}}: {condition}, exile them, then {command}', id='left')
    partner = card('Tail', 'Creature', id='right')
    face = card('Glider', 'Artifact Creature — Construct', id='back')
    catalog = [source, partner, face]
    for row in catalog:
        row.update(layout='meld', all_parts=parts)

    eligible = dict(OBJ, zone='battlefield', controller='you', snapshot='resolution', fragment='t:creature !"Tail"')
    meld = {
        'kind': 'meld',
        'clause': command,
        'condition': 'resolution',
        'source_exile': ref('left', 'action'),
        'partner_exile': ref('right', 'action'),
    }
    ability = dict(
        ACT,
        cost=Cost(tap=True).model_dump(),
        conditions=[condition],
        targets=[named('partner', eligible=eligible)],
        effects=[
            dict(RESULT, event='card-exiled', subject=ref('self'), result_id='left', optional=False),
            dict(RESULT, event='card-exiled', subject=ref('partner'), result_id='right', optional=False),
            dict(RESULT, provision=meld),
        ],
    )
    listener = watcher('creature-enters-battlefield', fragment='t:construct', token=False, origin='exile')
    _, exiled = watcher('card-exiled', origin='battlefield')
    exile_listener = card('Observer', 'Enchantment', 'Whenever a card is exiled from the battlefield, draw a card.')
    graph = deck((source, packet(ability)), (partner, packet()), listener, (exile_listener, exiled))
    assert not graph.gaps
    (bound,) = graph.provisions
    left, right = graph.select(Selector(0, 'card-exiled'))

    def member(i):
        return Member(
            f'card-{i}',
            'object',
            i,
            controller='alice',
            owner='alice',
            zone='battlefield',
            token=False,
            resolution=graph.cards[i],
        )

    def exile(edge, obj):
        after = replace(obj, identity=f'exiled-{obj.position}', zone='exile', controller=None, resolution=None)
        return Exile(edge, 'activation', obj.identity, after, True)

    pair = Pair(member(0), member(1))
    second = exile(right, pair.partner)
    facts = MeldFacts(
        actor='alice',
        action='activation',
        step=None,
        step_player=None,
        trigger=None,
        resolution=pair,
        source_exile=exile(left, pair.source),
        partner_exile=second,
    )
    records = {'Glider': record(face, packet())}
    result = resolve_meld(graph, bound, facts, catalog=catalog, records=records)
    assert result.possible is True and result.exiles == (True, True)
    entry = Selector(0, 'permanent-enters-battlefield')
    (joined,) = result.graph.select(entry)
    assert joined.quantity == 1 and result.graph.dependencies(joined) == (left, right)
    paths = result.graph.traverse().paths
    assert {p.position for p in paths if p.target.card == 'Observer'} == {0, 1}
    (path,) = [p for p in paths if p.source == joined]
    assert path.subject == 'Glider' and path.target.card == 'Listener'

    impostor = dict(partner, oracle_id='different-card')
    failed = replace(facts, partner_exile=replace(second, succeeded=False))
    for evidence, rows, positions in [(facts, [source, impostor, face], {0, 1}), (failed, catalog, {0})]:
        rejected = resolve_meld(graph, bound, evidence, catalog=rows, records=records)
        assert rejected.possible is False and not rejected.graph.select(entry)
        remaining = rejected.graph.traverse().paths
        assert {p.position for p in remaining if p.target.card == 'Observer'} == positions


def test_spree_needs_each_selected_price_and_a_nonempty_selection():
    from pipeline.transforms.strategy.casting_costs import CastingCost, ModeCost
    from pipeline.transforms.strategy.token_rules import Cost

    prices = CastingCost(
        kind='spree',
        line=1,
        modes=(
            ModeCost(mode='first', line=2, cost=Cost(mana='{1}')),
            ModeCost(mode='second', line=3, cost=Cost(mana='{3}')),
        ),
    )
    assert prices.select('{1}{G}', ['first', 'second']).total_mana == 6
    assert prices.select('{1}{G}', ['first']).total_mana == 3
    for modes in ([], ['first', 'first']):
        with pytest.raises(ValueError):
            prices.select('{1}{G}', modes)


# A token may have a verified type without a complete ability. Check those
# limits at the real holder so an imported noun cannot stand in for a result.
OTHER_TOKENS = {
    'Walker': 'Creature — Zombie',
    'Shard': 'Enchantment — Shard',
    'Blood': 'Artifact — Blood',
    'Lander': 'Artifact — Lander',
    'Mutagen': 'Artifact — Mutagen',
    'Heartwood': 'Artifact — Heartwood',
}
PARTIAL_TOKENS = {
    'Incubator': 'Artifact — Incubator',
    'Map': 'Artifact — Map',
    'Junk': 'Artifact — Junk',
    **{
        f'{name} Role': 'Enchantment — Aura Role'
        for name in (
            'Cursed',
            'Monster',
            'Royal',
            'Sorcerer',
            'Virtuous',
            'Wicked',
            'Young Hero',
        )
    },
}


@pytest.mark.parametrize('name,line', (OTHER_TOKENS | PARTIAL_TOKENS).items())
def test_static_holders_and_partial_effects(tmp_path, name, line):
    key = name.lower().replace(' ', '-')
    make = action(end('token-created', 'created', token_type=line))
    make['effects'][0]['rule'] = key
    cards = [card('Maker', 'Sorcery', f'Create a {name} token.')]
    graph = read(tmp_path, cards, Author(Maker=[make]))
    [holder] = graph.token_cards
    [token] = graph.tokens
    assert holder.card_id == token.card_id
    assert holder.carries(f'type:{line.split()[-1]}') and not holder.carries('type:Instant')
    # The carrier query is a substring test. The fragment must exclude
    # even a Lander from the set of lands.
    assert holder.matches('t:land') is False
    assert bool(holder.unsupported) == (name in PARTIAL_TOKENS)
    assert graph.incomplete == ((0,) if name in PARTIAL_TOKENS else ())
    effects = [a for a in graph.abilities if a.holder == token.maker and a.output]
    events = [a.output.event for a in effects if a.output]
    if name.endswith(' Role'):
        assert holder.name == name.removesuffix(' Role') and holder.matches('t:enchantment t:aura')
        assert holder.carries('keyword:enchant') and not effects
    elif name == 'Walker':
        assert holder.name == 'Walker' and holder.matches('t:zombie c:b pow=2 tou=2')
        assert not effects
    elif name == 'Heartwood':
        assert holder.matches('t:artifact c:g c:r')
        assert {a.production.symbol for a in effects if a.production} == {'G', 'R'}
        assert events.count('became-tapped') == 1
    elif name in ('Incubator', 'Map'):
        [source] = [a for a in graph.abilities if a.holder == token.maker and a.activation]
        assert source.activation and source.activation.event == 'ability-activated'
        assert source.payment_id and source.cost and source.cost.mana == ('{2}' if name == 'Incubator' else '{1}')
        assert 'ability-activated' not in events and 'draw-a-card' not in events
        assert holder.matches('t:artifact -t:creature')
    elif name == 'Shard':
        assert events == ['permanent-sacrificed', 'scry', 'draw-a-card']
    elif name == 'Blood':
        assert sorted(events) == ['became-tapped', 'discard', 'draw-a-card', 'permanent-sacrificed']
    else:
        event = {'Junk': 'card-exiled', 'Lander': 'land-enters-battlefield', 'Mutagen': 'counter-placed'}[name]
        [outcome] = [a for a in effects if a.output and a.output.event == event]
        assert outcome.output and outcome.cost and outcome.cost.tap and outcome.cost.sacrifice_self
        if name == 'Mutagen':
            assert outcome.output.fragment == 't:creature' and outcome.counter_kind == '+1/+1'
        else:
            assert outcome.output.origin == 'library'
            if name == 'Lander':
                assert outcome.tapped is True and set(outcome.output.fragment.split()) == {'t:basic', 't:land'}
    if effects:
        assert len({a.payment_id for a in effects}) == 1 and effects[0].payment_id is not None
