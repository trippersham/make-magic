"""Exercise typed actions through CardRecord and the ordinary conditional graph."""

import pytest

from pipeline.transforms.strategy import machine_vocab
from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import card_input, fingerprint
from pipeline.transforms.strategy.conditional_edges import conditional_graph
from pipeline.transforms.strategy.instructions import CardRecord
from pipeline.transforms.strategy.tests.test_conditional_edges import card
from pipeline.transforms.strategy.token_rules import Cost

EMPTY = {'abilities': [], 'keywords': [], 'tokens': [], 'ignored': [], 'unsupported': []}
BASE = {'line': 1, 'occurrence': 1, 'source_clause': None, 'id': None, 'conditions': [], 'requires': []}
ACTION = dict(BASE, payments=[], choices=None, moves_library=None)
SPELL = dict(ACTION, kind='spell', targets=[], additional=None)
ACT = dict(ACTION, moves_library=False, kind='activated', sacrifice_guards=[], targets=[])
TRIGGER = dict(ACTION, kind='triggered', targets=[], created_by=None, missing_trigger=None)
RESULT = {
    'line': None,
    'conditions': [],
    'requires': [],
    'guards': [],
    'after': [],
    'optional': None,
    'check': [],
    'payment': None,
    'mode': None,
    'result_id': None,
}
SLOT = {'minimum': 1, 'maximum': 1, 'distinct_from': [], 'mode': None}
OBJ = {
    'kind': 'object',
    'fragment': '',
    'controller': None,
    'token': None,
    'zone': None,
    'destination': None,
    'guards': [],
    'snapshot': 'objects',
}
TOKEN = dict(OBJ, token=True)
CREATURE = dict(SLOT, **OBJ, id='body') | {'fragment': 't:creature', 'zone': 'battlefield', 'controller': 'either'}
SPIRIT = {
    'name': None,
    'type_line': 'Creature — Spirit',
    'colors': [],
    'power': 1,
    'toughness': 1,
    'keywords': [],
    'lines': [],
    'abilities': [],
    'captures': [],
}


def ref(name, role=None, via=None):
    return {'from': name, 'role': role, 'via': via}


def trigger(event, **fields):
    port = {
        'event': event,
        'actor': 'you',
        'subject': 'any',
        'fragment': '',
        'guards': [],
        'snapshot': 'objects',
        'origin': None,
        'ordinal': None,
        'token': None,
    }
    return {'match': {**port, **fields}, 'role': None, 'same_as': None}


DRAW = dict(RESULT, event='draw-a-card', subject=ref('you'), quantity=1)
MAKE = dict(
    RESULT,
    event='token-created',
    subject=TOKEN,
    definition='spirit',
    quantity=2,
    rule=None,
    tapped=None,
    result_id='group',
)
HASTE = dict(
    RESULT,
    event='ability-granted',
    subject=ref('group'),
    granted_keyword='haste',
    grant_amount=None,
    granted_ability=None,
    inherit=None,
    until='end-of-turn',
)


def packet(*abilities, **kw):
    return Extraction.model_validate(dict(EMPTY, abilities=list(abilities), **kw))


def archived_packet(*abilities, **kw):
    """Project hand-authored legacy fixtures through the production migrations."""
    from pipeline.transforms.strategy.graph_builder import CANONICAL

    if not CANONICAL:
        return packet(*abilities, **kw)
    from pipeline.transforms.strategy.tests.test_wc_action_permissions import migrate

    return Extraction.model_validate(migrate(dict(EMPTY, abilities=list(abilities), **kw)))


def live_reply(document: Extraction) -> str:
    """Present historical mechanics to a fresh author using the current wire contract."""
    import json

    from pipeline.transforms.strategy.ability_migration import migrate_targets

    return json.dumps(migrate_targets(document.model_dump(mode='json', by_alias=True)))


def graph(*pairs):
    cards = []
    records = {}
    for source, doc in pairs:
        cards.append(source)
        data = card_input(source)
        record = CardRecord(
            oracle_id=data['oracle_id'],
            fingerprint=fingerprint(data),
            source_name=data['name'],
            lines=data['lines'],
            extraction_version=machine_vocab.EXTRACTION_VERSION,
            model_id='offline',
            extraction=doc,
        )
        records[data['oracle_id']] = CardRecord.model_validate_json(record.model_dump_json(by_alias=True))
    return conditional_graph(cards, records, set(load_assets().events))


def watcher(event, **params):
    return card('Listener', 'Enchantment', 'Whenever this happens, draw a card.'), archived_packet(
        dict(TRIGGER, triggers=[trigger(event, **params)], effects=[DRAW])
    )


def test_conditional_sibling_survives_bad_copy_but_not_bad_shared_trigger():
    source = card(
        'Maker',
        'Creature',
        'Whenever a land enters under your control, create two Spirits. '
        'If you control six or more lands, create a copy instead.',
    )
    entry = trigger('land-enters-battlefield')
    low = 'if you control fewer than six lands'
    bad = dict(MAKE, result_id=None, rule='unknown-copy', definition=None)

    def doc(route):
        return packet(
            dict(TRIGGER, triggers=[route], effects=[dict(MAKE, conditions=[low]), bad]),
            tokens=[{'definition': 'spirit', 'token': SPIRIT}],
        )

    forest = card('Forest', 'Basic Land — Forest'), packet()
    result = graph((source, doc(entry)), forest)
    assert result.incomplete == (0,)
    assert [
        (p.source.card, p.target.quantity, p.target.conditions) for p in result.paths if p.target.card == 'Maker'
    ] == [('Forest', 2, (low,))]
    assert not graph((source, doc(trigger('land-enters-battlefield', subject='deck'))), forest).tokens


def test_channel_price_and_named_creation_survive_partial_coverage():
    source = card(
        'Channel land',
        'Land',
        'Channel — {3}{R}, Discard this card: Create two Spirits. They gain haste until end of turn.',
    )

    def doc(price):
        return packet(
            dict(ACT, cost=price.model_dump(), effects=[MAKE, HASTE]),
            tokens=[{'definition': 'spirit', 'token': SPIRIT}],
            unsupported=[{'line': 1, 'reason': 'Quantity restriction retained in source'}],
        )

    second = (
        card('Other', 'Land', 'Create two Spirits.'),
        packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': SPIRIT}]),
    )
    price = Cost(mana='{3}{R}', discard=1)
    result = graph((source, doc(price)), second, watcher('ability-granted', granted_keyword=None, grant_amount=None))
    pay, make, grant = [a for a in result.abilities if a.line and a.position == 0]
    assert pay.output and pay.output.subject == 'self' and pay.output.event == 'discard'
    assert (
        grant.from_results == (make.branch,)
        and grant.cost == price
        and grant.payment_id == make.payment_id == pay.payment_id
    )
    assert grant.output and grant.output.token
    assert [p.participant for p in result.paths if p.event == 'ability-granted'] == [('token', make.key)]
    broken = graph(
        (source, doc(Cost(mana='{3}{R}'))), second, watcher('ability-granted', granted_keyword=None, grant_amount=None)
    )
    assert not any(a.line and a.position == 0 for a in broken.abilities)


def test_target_to_exile_to_entry_needs_the_same_legal_card_without_an_exile_listener():
    source = card('Source', 'Instant', "Exile target creature. Return it to the battlefield under its owner's control.")
    exile = dict(RESULT, event='card-exiled', subject=ref('body'), result_id='gone')
    entry = dict(RESULT, event='creature-enters-battlefield', subject=ref('gone'), tapped=False)

    def hits(first):
        doc = packet(dict(SPELL, targets=[CREATURE], effects=[first, entry]))
        shroud = dict(
            BASE, keyword={'name': 'shroud', 'clause': 'Shroud', 'value': None, 'mana': None, 'land_type': None}
        )
        result = graph(
            (source, doc),
            (card('Body', 'Creature'), packet()),
            (card('Hidden', 'Creature', 'Shroud'), packet(keywords=[shroud])),
            (card('Rock', 'Artifact'), packet()),
            watcher('creature-enters-battlefield', origin='exile'),
        )
        assert any(a.output and a.output.event == 'became-target' for a in result.abilities)
        return [p.subject for p in result.paths if p.target.card == 'Listener']

    assert hits(exile) == ['Body']
    assert hits(dict(exile, subject=ref('missing'))) == []
    assert hits(exile) == ['Body']


def test_different_payment_lines_share_one_cast_and_search_receipt():
    source = card(
        'Harrow',
        'Instant',
        'As an additional cost to cast this spell, sacrifice a land.\n'
        'Search your library for up to two basic land cards, put them onto the battlefield, then shuffle.',
    )
    price = {
        'id': 'sac',
        'line': 1,
        'cost': Cost(sacrifice='t:land', sacrifice_count=1).model_dump(),
        'optional': False,
        'sacrifice_guards': [],
    }
    search = dict(
        RESULT,
        event='search-library',
        subject=ref('you'),
        library_owner=ref('you'),
        maximum=2,
        found=dict(OBJ, zone='library', destination='battlefield', fragment='t:basic t:land'),
        result_id='search',
    )
    entry = dict(RESULT, event='land-enters-battlefield', subject=ref('search', 'found'), tapped=None)

    def run(payment):
        doc = packet(
            dict(
                SPELL,
                line=2,
                additional=payment,
                effects=[search, entry, dict(RESULT, event='library-shuffled', subject=ref('you'))],
            )
        )
        return graph(
            (source, doc),
            (card('Field', 'Basic Land'), packet()),
            (card('Other', 'Land'), packet()),
            watcher('land-enters-battlefield', origin='library'),
        )

    result = run(price)
    assert [p.subject for p in result.paths if p.target.card == 'Listener'] == ['Field']
    paid = [a for a in result.abilities if a.position == 0 and a.line]
    assert len(paid) == 4 and len({a.payment_id for a in paid}) == 1 and paid[0].payment_id
    assert not any(a.position == 0 and a.line for a in run(None).abilities)
    wrong = dict(price, cost=Cost(sacrifice='t:land', sacrifice_count=2).model_dump())
    assert not any(a.position == 0 and a.line for a in run(wrong).abilities)


def test_local_trigger_check_and_alternatives():
    source = card(
        'Host',
        'Creature',
        'Whenever a land enters or is played, put a +1/+1 counter on target creature. '
        'If that land is a Desert, it gains haste.',
    )
    test = {
        'participant': ref('trigger'),
        'guard': {'fragment': 't:desert', 'condition': None, 'slot': 'object', 'snapshot': 'objects'},
    }
    put = dict(RESULT, event='counter-placed', subject=ref('body'), counter_kind='+1/+1', quantity=1, placer=None)
    doc = packet(
        dict(
            TRIGGER,
            triggers=[trigger('land-enters-battlefield'), trigger('card-played', fragment='t:land')],
            targets=[CREATURE],
            effects=[put, dict(HASTE, subject=ref('body'), check=[test])],
        )
    )
    result = graph(
        (source, doc), (card('Forest', 'Basic Land — Forest'), packet()), (card('Dune', 'Land — Desert'), packet())
    )
    hits = {(p.subject, p.target.output.event) for p in result.paths if p.target.output and p.target.card == 'Host'}
    assert ('Dune', 'ability-granted') in hits and ('Forest', 'ability-granted') not in hits
    assert ('Forest', 'counter-placed') in hits
    assert {a.trigger.event for a in result.abilities if a.trigger} == {'card-played', 'land-enters-battlefield'}


def test_directed_damage_uses_both_selections():
    source = card(
        'Rebuke',
        'Sorcery',
        'Target creature you control deals damage equal to its power to target creature an opponent controls.',
    )
    targets = [dict(CREATURE, id='one', controller='you'), dict(CREATURE, id='two', controller='opponent')]

    def hit(dealer, victim):
        effect = dict(
            RESULT,
            event='damage-dealt',
            source=ref(dealer),
            recipient=ref(victim),
            amount={'from': ref(dealer), 'property': 'power'},
        )
        doc = packet(dict(SPELL, targets=targets, effects=[effect]))
        result = graph(
            (source, doc),
            (card('Cat', 'Creature'), packet()),
            (card('Dog', 'Creature'), packet()),
            watcher('damage-dealt', actor='opponent', amount=None),
        )
        return {(p.linked.card, p.subject) for p in result.paths if p.linked and p.target.card == 'Listener'}

    assert hit('one', 'two') == {('Cat', 'Dog'), ('Dog', 'Cat')}
    assert not hit('two', 'one')


def test_response_veto_even_with_valid_sibling():
    text = 'Counter target spell that targets a permanent you control.'
    slot = dict(SLOT, id='spell', kind='spell', zone='stack', controller=None, fragment='', guards=[])
    counter = dict(RESULT, event='spell-countered', subject=ref('spell'), unrestricted=True)
    rule = {
        'operation': 'counter',
        'kind': 'spell',
        'controlled': '',
        'protects_you': False,
        'single_only': False,
        'clause': text,
    }
    response = dict(RESULT, action=ref('spell'), response=rule, replacement=None)
    raw = compile_abilities(
        packet(dict(SPELL, targets=[slot], effects=[response, counter])), [text], source_name='Shield'
    )
    assert raw.diagnostics
    assert [bool(b.response) for b in raw.compile([text], source_name='Shield').branches] == [True]


def test_created_object_filter_must_hold_on_that_definition():
    text = 'Create two 1/1 colorless Spirit creature tokens. They gain haste until end of turn.'

    def run(**fields):
        creation = dict(MAKE, subject=dict(TOKEN, **fields))
        raw = compile_abilities(
            packet(dict(SPELL, effects=[creation, HASTE]), tokens=[{'definition': 'spirit', 'token': SPIRIT}]),
            [text],
            source_name='Vigil',
        )
        return raw.compile().branches

    for key in ('zone', 'destination'):
        maker, grant = run(fragment='t:creature t:spirit', **{key: 'battlefield'})
        assert maker.output and maker.output.fragment == 't:creature t:spirit'
        assert grant.from_results == (maker.branch,)
        assert not run(fragment='t:dragon', **{key: 'battlefield'})
        assert not run(fragment='t:spirit', **{key: 'hand'})


def test_destination_of_selected_card_does_not_change_targeting_and_missing_return_stays_a_gap():
    text = "Exile target creature, then return that card to the battlefield under its owner's control."
    exile = dict(RESULT, event='card-exiled', subject=ref('body'), result_id='exiled')

    def compile_move(event, destination='exile'):
        move: dict = dict(RESULT, event=event, subject=ref('exiled', 'subject'), after=[ref('exiled')])
        if event == 'permanent-enters-battlefield':
            move['tapped'] = None
        return compile_abilities(
            packet(dict(SPELL, targets=[dict(CREATURE, destination=destination)], effects=[exile, move])),
            [text],
            source_name='Rescue',
        )

    bad = compile_move('card-moved-from-exile')
    assert bad.diagnostics
    assert [b.output.event for b in bad.compile().branches if b.output] == ['became-target', 'card-exiled']
    good = compile_move('permanent-enters-battlefield')
    assert not good.diagnostics
    select, exiled, restore = good.compile().branches
    assert select.output and select.output.origin == 'battlefield' and not select.output.destination
    assert restore.from_results == (exiled.branch,) and restore.output and restore.output.origin == 'exile'
    assert any(g.condition == 'event.object_owner == event.actor' for g in restore.output.guards)
    wrong = compile_move('permanent-enters-battlefield', 'hand')
    assert [b.output.event for b in wrong.compile().branches if b.output] == ['became-target']


def test_two_roles_survive_structured_store_replay(tmp_path):
    from pipeline.transforms.strategy.ability_lowering import DealerEndpoint
    from pipeline.transforms.strategy.card_extraction import materialize_card_edges

    source = card('Host', 'Instant', 'Target creature deals 1 damage to another target creature.')
    values = [dict(CREATURE, id='one'), dict(CREATURE, id='two')]
    damage = dict(RESULT, event='damage-dealt', source=ref('one'), recipient=ref('two'), amount=1)
    doc = packet(dict(SPELL, targets=values, effects=[damage]))

    class Saved:
        def generate(self, prompt, *, schema):
            return live_reply(doc)

    for _ in range(2):
        record = materialize_card_edges([source], backend=Saved(), model_id='offline', store_dir=tmp_path)['Host']
        dealer, victim, result = record.extraction.branches
        assert isinstance(result.output, DealerEndpoint)
        assert result.output.dealer_from == (dealer.branch,)
        assert result.from_results == (victim.branch,)


@pytest.mark.parametrize('builder', ['reader', 'direct'])
def test_named_token_cannot_supply_a_dealer_or_abort_the_next_card(tmp_path, monkeypatch, builder):
    import json

    from pipeline.transforms.strategy.card_extraction import materialize_card_edges

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    text = 'Create two 1/1 white Spirit creature tokens. They each deal 1 damage to each opponent.'
    cards = [card('Spirits', 'Sorcery', text), card('Study', 'Sorcery', 'Draw a card.')]
    hit = dict(RESULT, event='damage-dealt', source=ref('group'), recipient=ref('opponent'), amount=1)
    maker = packet(
        dict(SPELL, effects=[MAKE, hit]), tokens=[{'definition': 'spirit', 'token': dict(SPIRIT, colors=['W'])}]
    )
    replies = {'Spirits': live_reply(maker), 'Study': live_reply(packet(dict(SPELL, effects=[DRAW])))}

    class Saved:
        def generate(self, prompt, *, schema):
            return replies.pop(json.loads(prompt.splitlines()[-1])['name'])

    for _ in range(2):
        records = materialize_card_edges(cards, backend=Saved(), model_id='offline', store_dir=tmp_path)
        result = conditional_graph(cards, records, set(load_assets().events))
        assert result.incomplete == (0,)
        assert [(a.position, a.output.event) for a in result.abilities if a.output] == [
            (0, 'token-created'),
            (1, 'draw-a-card'),
        ]


@pytest.mark.parametrize('earthbend', [False, True])
def test_named_result_without_a_selection_fragment_reports_the_dependent_effect(earthbend):
    from pipeline.transforms.strategy.direct_graph import compile_card

    first = dict(RESULT, event='untap', subject=ref('body'), result_id='ready')
    if earthbend:
        second = dict(RESULT, rule='earthbend', participant=ref('ready'), quantity=2)
        text = 'Untap target creature. Earthbend 2.'
        reason = 'Earthbend selects a land you control'
    else:
        second = dict(RESULT, event='damage-dealt', source=ref('ready'), recipient=ref('opponent'), amount=1)
        text = 'Untap target creature. It deals 1 damage to each opponent.'
        reason = 'Unsupported restriction on the dealer role'
    doc = packet(dict(SPELL, targets=[CREATURE], effects=[first, second]))
    raw = compile_abilities(doc, [text], source_name='Ready')
    assert [(d.line, d.reason) for d in raw.diagnostics] == [(1, f'Effect 2: {reason}')]
    assert [b.output.event for b in raw.compile().branches if b.output] == ['became-target', 'untap']
    report = compile_card(doc, [text], card('Ready', 'Sorcery', text), 0)
    (issue,) = report.diagnostics
    assert issue.code == ('invalid-effect' if earthbend else 'dealer-restriction')
    assert (issue.line, issue.pointer, issue.reason) == (1, '/abilities/0/effects/1', f'Effect 2: {reason}')
    assert [a.output.event for a in report.abilities if a.output] == ['became-target', 'untap']


def test_earthbend_expands_the_single_declared_land_once():
    source = card('Earth', 'Artifact', '{T}: Earthbend 2.')
    land = dict(CREATURE, fragment='t:land', controller='you')
    effect = dict(RESULT, rule='earthbend', participant=ref('body'), quantity=2)

    def run(slot):
        doc = packet(dict(ACT, targets=[slot], effects=[effect], cost=Cost(tap=True).model_dump()))
        return graph((source, doc), (card('Field', 'Land'), packet()), watcher('land-enters-battlefield'))

    result = run(land)
    assert [a.output.event for a in result.abilities if a.position == 0 and a.output].count('became-target') == 1
    assert {(p.subject, p.producer.origin) for p in result.paths if p.source.line} == {
        ('Field', 'exile'),
        ('Field', 'graveyard'),
    }
    assert not any(
        a.output and a.output.event == 'counter-placed' for a in run(dict(land, controller='opponent')).abilities
    )


def test_optional_cast_payment_only_qualifies_the_dependent_result():
    lines = [
        'As an additional cost to cast this spell, you may pay 2 life.',
        'Draw a card. If you paid the additional cost, draw two cards.',
    ]

    def run(life):
        payment = {
            'id': 'choice',
            'line': 1,
            'cost': Cost(life=life).model_dump(),
            'optional': True,
            'sacrifice_guards': [],
        }
        doc = packet(dict(SPELL, line=2, additional=payment, effects=[DRAW, dict(DRAW, payment='choice', quantity=2)]))
        return compile_abilities(doc, lines, source_name='Scroll')

    result = run(2)
    assert not result.diagnostics
    price, free, conditional = result.compile().branches
    assert price.payment and price.payment == conditional.payment and price.action == free.action == conditional.action
    assert free.payment is None and free.cost is None
    assert conditional.cost == Cost(life=2)
    broken = run(3)
    assert broken.diagnostics
    assert [b.quantity for b in broken.compile().branches] == [1]


def test_unlinked_mandatory_payment_cannot_turn_into_a_free_result():
    price = {'id': 'price', 'line': 1, 'cost': Cost(life=2).model_dump(), 'optional': False, 'sacrifice_guards': []}
    action = dict(TRIGGER, triggers=[trigger('creature-attacks', subject='self')], payments=[price], effects=[DRAW])
    text = 'Whenever this creature attacks, pay 2 life. If you do, draw a card.'
    raw = compile_abilities(packet(action), [text], source_name='Tax')
    assert raw.diagnostics and not raw.instructions


@pytest.mark.parametrize('builder', ['reader', 'direct'])
def test_token_actions_are_local_and_not_owned_by_the_maker(monkeypatch, builder):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    ability = dict(ACT, cost=Cost(tap=True).model_dump(), effects=[DRAW])
    token = dict(SPIRIT, lines=['{T}: Draw a card.'], abilities=[ability])
    doc = packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': token}])
    source = card('Maker', 'Sorcery', 'Create two Spirit creature tokens with "{T}: Draw a card."')
    result = graph((source, doc), watcher('draw-a-card', subject='player'))
    assert len(result.tokens) == 1
    (path,) = [p for p in result.paths if p.source.position == 0]
    assert path.source.holder == result.tokens[0].maker and path.source.cost == Cost(tap=True)
    (declaration,) = doc.tokens[0].token.abilities
    assert path.source.declaration == declaration
    assert path.source.printed_result == declaration.effects[0]


def test_alternative_earlier_results_remain_distinct_on_the_next_action():
    lines = ['Exile a creature card or land card from your graveyard.', 'You may play a card exiled this way.']

    def exile(name):
        return dict(
            RESULT, event='card-exiled', subject=dict(OBJ, fragment='t:' + name, zone='graveyard'), result_id=name
        )

    play = dict(
        RESULT,
        event='card-played',
        actor='you',
        subject=ref(['creature', 'land']),
        attribute=None,
        additional_plays=None,
        until=None,
        from_top=None,
    )
    doc = packet(
        dict(SPELL, effects=[exile('creature'), exile('land')]),
        dict(ACTION, kind='static', line=2, modifies=None, effects=[play]),
    )
    result = graph(
        (card('Supply', 'Artifact', '\n'.join(lines)), doc),
        (card('Cat', 'Creature'), packet()),
        (card('Hill', 'Land'), packet()),
        (card('Rock', 'Artifact'), packet()),
        watcher('card-played', origin='exile'),
    )
    assert {p.subject for p in result.paths if p.source.line} == {'Cat', 'Hill'}
    assert all(len(p.source.from_results) == 2 for p in result.paths if p.source.line)


def test_crossed_mode_must_not_inherit_selection_or_kill_its_supplier():
    lines = ['Choose one —', '• Exile target creature.', '• Return a creature to the battlefield.']
    modes = {
        'minimum': 1,
        'maximum': 1,
        'repeatable': False,
        'options': [{'id': 'exile', 'line': 2, 'cost': None}, {'id': 'restore', 'line': 3, 'cost': None}],
    }
    exile = dict(RESULT, event='card-exiled', result_id='gone', subject=ref('body'), mode='exile', line=2)
    entry = dict(RESULT, event='creature-enters-battlefield', subject=ref('gone'), mode='restore', line=3, tapped=None)
    doc = packet(dict(SPELL, targets=[dict(CREATURE, mode='exile')], choices=modes, effects=[exile, entry]))
    raw = compile_abilities(doc, lines, source_name='Choice')
    assert raw.unsupported == [3]
    assert [(b.output.event, b.mode) for b in raw.compile().branches if b.output] == [
        ('became-target', 'exile'),
        ('card-exiled', 'exile'),
    ]


def test_full_aura_pairs_enchant_and_one_conditional_grant():
    clause = 'As long as this Aura entered this turn'
    lines = [
        'Flash',
        'Enchant creature you control',
        clause + ', enchanted creature has hexproof.',
        'Enchanted creature gets +1/+1.',
    ]
    prior = {
        'window': 'this-turn',
        'clause': clause,
        'endpoint': {
            'event': 'permanent-enters-battlefield',
            'subject': 'self',
            'actor': 'either',
            'origin': None,
            'token': None,
            'fragment': '',
        },
    }
    keyword = dict(
        BASE, line=2, keyword={'name': 'enchant', 'clause': lines[1], 'value': None, 'mana': None, 'land_type': None}
    )
    target = ref('self', via='enchanted')
    grant = dict(HASTE, subject=target, granted_keyword='hexproof', until='while-source-applies')
    bonus = dict(RESULT, event='power-toughness-changed', subject=target)
    doc = packet(
        dict(ACTION, kind='static', line=3, modifies=None, requires=[prior], effects=[grant]),
        dict(ACTION, kind='static', line=4, modifies=None, effects=[bonus]),
        keywords=[keyword],
        ignored=[1],
    )
    result = graph((card('Aura', 'Enchantment — Aura', '\n'.join(lines)), doc))
    assert any(a.property_name == 'enchant' for a in result.abilities)
    assert [(a.output.event, len(a.requires)) for a in result.abilities if a.output] == [
        ('ability-granted', 1),
        ('power-toughness-changed', 0),
    ]


def test_any_target_is_one_slot_on_the_created_holder_with_two_eligible_roles():
    text = 'When this token enters, it deals 2 damage to any target.'
    target = dict(
        SLOT,
        id='who',
        one_of={
            'permanent': dict(OBJ, zone='battlefield', fragment='t:creature'),
            'player': {'kind': 'player', 'player': 'either', 'guards': []},
        },
    )
    damage = dict(RESULT, event='damage-dealt', source=ref('self'), recipient=ref('who'), amount=2)
    use = dict(TRIGGER, targets=[target], effects=[damage], triggers=[trigger('artifact-enters', subject='self')])
    token = dict(SPIRIT, lines=[text], type_line='Artifact', abilities=[use], power=None, toughness=None)
    doc = packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': token}])
    source = card('Maker', 'Sorcery', f'Create two artifacts with "{text}"')
    result = graph((source, doc))
    assert len(result.tokens) == 1 and not result.incomplete
    # The v16 catalog key must keep resolving after a reader upgrade.
    assert result.tokens[0].card_id == 'token-59b2c67f50285551d5d7cd0518c72435184048c0f8c499f02d58b6c638a461cd'
    effects = [a for a in result.abilities if a.holder and a.output and a.output.event == 'damage-dealt']
    assert {a.output.subject for a in effects if a.output} == {'player', 'deck'}
    assert len({a.action_id for a in effects}) == 1 and all(a.single_target for a in effects)


def test_draw_after_a_land_allowance_does_not_supply_a_land_play():
    lines = ['You may play an additional land this turn.', 'Draw a card.']
    allowance = dict(
        RESULT,
        event='card-played',
        subject=dict(OBJ, fragment='t:land'),
        actor='you',
        attribute='play-additional-land',
        additional_plays=1,
        until='end-of-turn',
        from_top=None,
    )
    raw = compile_abilities(packet(dict(SPELL, effects=[allowance, dict(DRAW, line=2)])), lines, source_name='Explore')
    assert [(b.line, b.output.event) for b in raw.compile().branches if b.output] == [(2, 'draw-a-card')]
    assert not raw.diagnostics and not raw.unsupported
    from pipeline.transforms.strategy.ability_permissions import PermissionBranch

    permitted = raw.compile().branches[0]
    assert isinstance(permitted, PermissionBranch)
    assert permitted.permission == raw.declaration.abilities[0].effects[0]
    broken = compile_abilities(raw.declaration, ['Front | ' + lines[0], 'Back | ' + lines[1]], source_name='Split')
    assert not broken.instructions


def test_populate_keeps_the_selection_and_sacrifice_on_its_own_mode():
    lines = ['{T}, Sacrifice a creature: Choose one —', '• Populate.', '• Draw a card.']
    pop = dict(MAKE, rule='populate', definition=None, result_id=None, quantity=None, line=2, mode='copy')
    modes = {
        'minimum': 1,
        'maximum': 1,
        'repeatable': False,
        'options': [{'id': 'copy', 'line': 2, 'cost': None}, {'id': 'draw', 'line': 3, 'cost': None}],
    }
    action = dict(
        ACT,
        cost=Cost(tap=True, sacrifice='t:creature').model_dump(),
        choices=modes,
        effects=[pop, dict(DRAW, mode='draw', line=3)],
    )
    other = (
        card('Supplier', 'Sorcery', 'Create two Spirits.'),
        packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': SPIRIT}]),
    )
    source = card('Populate', 'Artifact', '\n'.join(lines))
    result = graph((source, packet(action)), other)
    assert len(result.tokens) == 2
    original, copy = result.tokens
    assert copy.original == original.maker
    assert any(
        a.mode == 'copy' and a.cost and a.cost.tap and a.cost.sacrifice == 't:creature' for a in result.abilities
    )
    assert len(graph((source, packet(dict(action, cost=Cost(tap=True).model_dump()))), other).tokens) == 1


@pytest.mark.parametrize('builder', ['reader', 'direct'])
def test_invalid_grant_reference_preserves_the_independent_activation(monkeypatch, builder):
    from pipeline.transforms.strategy.direct_graph import compile_card

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    lines = ['{T}: Draw a card.', 'Equipped creature has "{T}: Add one mana of any color."']
    source = card('Mantle', 'Artifact — Equipment', '\n'.join(lines))
    use = dict(ACT, id='draw', cost=Cost(tap=True).model_dump(), effects=[DRAW])
    grant = dict(
        HASTE,
        subject=ref('self', via='equipped'),
        granted_keyword=None,
        granted_ability='draw',
        until='while-source-applies',
    )
    issuer = dict(ACTION, line=2, kind='static', modifies=None, effects=[grant])
    doc = packet(use, issuer)
    result = graph((source, doc))
    tap, draw = result.abilities
    assert tap.output and tap.output.event == 'became-tapped'
    assert draw.output and draw.output.event == 'draw-a-card'
    assert tap.payment_id == draw.payment_id and draw.payment_id
    if builder == 'direct':
        (issue,) = compile_card(doc, lines, source, 0).diagnostics
        assert (issue.line, issue.code, issue.pointer) == (2, 'grant-reference', '/abilities/1/effects/0')
    else:
        assert compile_abilities(doc, lines, source_name='Mantle').unsupported == [2]

    # A quoted draw cannot become an intrinsic activation when the grant fails.
    quoted = dict(use, occurrence=2, source_clause=lines[0])
    text = f'Equipped creature has "{lines[0]}"\n{lines[1]}'
    assert not graph((dict(source, oracle_text=text), packet(quoted, issuer))).abilities


@pytest.mark.parametrize('builder', ['reader', 'direct'])
def test_unsupported_source_occurrence_cannot_duplicate_a_draw(monkeypatch, builder):
    from pipeline.transforms.strategy.direct_graph import compile_card

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    source = card('Study', 'Sorcery', 'Draw a card.')
    action = dict(SPELL, effects=[DRAW])
    doc = packet(action, dict(action, occurrence=2))
    result = graph((source, doc))
    (draw,) = result.abilities
    assert draw.output and draw.output.event == 'draw-a-card' and draw.source_id.occurrence == 1
    assert result.incomplete == (0,)
    if builder == 'direct':
        (issue,) = compile_card(doc, ['Draw a card.'], source, 0).diagnostics
        assert (issue.code, issue.pointer) == ('ability-occurrence', '/abilities/1/occurrence')
    assert not graph((source, packet(dict(action, occurrence=2)))).abilities


def test_granted_mana_needs_the_quoted_activation_price():
    source = card('Mantle', 'Artifact — Equipment', 'Equipped creature has "{T}: Add one mana of any color."')
    grant = dict(
        HASTE,
        subject=ref('self', via='equipped'),
        granted_keyword=None,
        granted_ability='produce',
        until='while-source-applies',
    )
    production = dict(
        RESULT, event='mana-produced', subject=ref('self'), symbol='any-color', spell_filter=None, quantity=1
    )

    def run(cost):
        doc = packet(
            dict(ACTION, kind='static', modifies=None, effects=[grant]),
            dict(ACT, id='produce', occurrence=2, cost=cost.model_dump(), effects=[production]),
        )
        return graph((source, doc))

    (valid,) = run(Cost(tap=True)).abilities
    assert valid.output and valid.output.event == 'ability-granted' and valid.mana and valid.mana.cost.tap
    assert not run(Cost(life=2)).abilities


def test_constant_schedule_can_name_the_player_without_a_spurious_event_trigger():
    text = "At the beginning of each player's draw step, that player draws an additional card."
    action = dict(
        TRIGGER, triggers=[{'step': 'draw-step', 'player': 'either'}], effects=[dict(DRAW, subject=ref('trigger'))]
    )
    raw = compile_abilities(packet(action), [text], source_name='Rites')
    (draw,) = raw.compile().branches
    assert draw.output and draw.output.actor == 'either' and draw.trigger is None
    assert draw.conditions == ["At the beginning of each player's draw step"]


def test_keyword_omission_retains_unrelated_tap_without_creating_a_cycling_action():
    doc = packet(dict(ACT, cost=Cost(tap=True).model_dump(), effects=[DRAW]), ignored=[2])
    raw = compile_abilities(doc, ['{T}: Draw a card.', 'Cycling {2}'], source_name='Tapper')
    assert raw.unsupported == [2] and not raw.ignored
    assert [b.output.event for b in raw.compile().branches if b.output] == ['became-tapped', 'draw-a-card']


def test_cross_face_reference_is_not_an_in_face_selection():
    exile = dict(RESULT, event='card-exiled', subject=dict(OBJ, zone='hand'), result_id='gone')
    restore = dict(RESULT, event='permanent-enters-battlefield', subject=ref('gone'), tapped=False)
    doc = packet(dict(SPELL, effects=[exile]), dict(SPELL, line=2, effects=[restore]))
    result = compile_abilities(doc, ['First | Exile a card.', 'Second | Return it.'], source_name='Split')
    assert result.unsupported == [2]
    assert [b.output.event for b in result.compile().branches if b.output] == ['card-exiled']


def test_missing_effect_restriction_cannot_poison_an_independent_draw_or_become_a_free_grant():
    lines = ['Draw a card. Gain 2 life.']
    invalid = dict(RESULT, event='lifegain', subject=ref('you'), quantity=2, after=[ref('missing')])
    doc = packet(dict(SPELL, effects=[invalid, DRAW]))
    result = compile_abilities(doc, lines, source_name='Read')
    assert result.diagnostics and result.declaration == doc
    assert [b.output.event for b in result.compile().branches if b.output] == ['draw-a-card']


def test_shared_cast_header_is_not_paid_twice_across_separate_spell_paragraphs():
    lines = ['As an additional cost to cast this spell, sacrifice a land.', 'Draw a card.', 'You gain 2 life.']
    price = {
        'id': 'sac',
        'line': 1,
        'cost': Cost(sacrifice='t:land').model_dump(),
        'optional': False,
        'sacrifice_guards': [],
    }
    life = dict(RESULT, event='lifegain', subject=ref('you'), quantity=2)
    first = dict(SPELL, line=2, additional=price, effects=[DRAW])
    second = dict(SPELL, line=3, effects=[life])
    result = compile_abilities(packet(first, second), lines, source_name='Shared')
    assert not result.diagnostics
    pay, draw, gain = result.compile().branches
    assert pay.payment == draw.payment == gain.payment and pay.payment is not None
    assert pay.action == draw.action == gain.action and (pay.line, draw.line, gain.line) == (1, 2, 3)
    assert not compile_abilities(packet(dict(first, additional=None), second), lines, source_name='Shared').instructions


def test_unrelated_price_and_ambiguous_token_id_cannot_bypass_dependencies():
    first = dict(SPELL, effects=[MAKE, HASTE, DRAW])
    doc = packet(first, tokens=[{'definition': 'spirit', 'token': SPIRIT}, {'definition': 'spirit', 'token': SPIRIT}])
    raw = compile_abilities(doc, ['Create two Spirits, they gain haste. Draw a card.'], source_name='Source')
    assert raw.diagnostics
    assert [b.output.event for b in raw.compile().branches if b.output] == ['draw-a-card']


def test_selected_token_remains_the_same_token_at_a_follow_up_grant():
    source = card('Bless', 'Instant', 'Target Spirit token gains haste until end of turn.')
    slot = dict(CREATURE, fragment='t:spirit', token=True)
    doc = packet(dict(SPELL, targets=[slot], effects=[dict(HASTE, subject=ref('body'))]))
    maker = (
        card('Maker', 'Sorcery', 'Create two Spirits.'),
        packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': SPIRIT}]),
    )
    listen = watcher('ability-granted', granted_keyword=None, grant_amount=None)
    result = graph((source, doc), maker, (card('Spirit', 'Creature — Spirit'), packet()), listen)
    assert [p.participant for p in result.paths if p.event == 'ability-granted'] == [('token', result.tokens[0].maker)]


def test_uncited_contingent_mana_withholds_only_the_paid_result():
    text = 'At the beginning of your end step, draw a card. You may pay {2}. If you do, gain 1 life.'

    def run(symbol):
        price = {
            'line': 1,
            'id': 'price',
            'cost': Cost(mana=symbol).model_dump(),
            'optional': True,
            'sacrifice_guards': [],
        }
        gain = dict(RESULT, event='lifegain', subject=ref('you'), quantity=1, payment='price')
        doc = packet(
            dict(TRIGGER, triggers=[{'step': 'end-step', 'player': 'you'}], payments=[price], effects=[DRAW, gain])
        )
        return compile_abilities(doc, [text], source_name='Host')

    free, paid = run('{2}').compile().branches
    assert not free.cost and paid.cost and paid.cost.mana == '{2}'
    assert free.action == paid.action
    broken = run('{5}')
    assert broken.diagnostics and [b.output.event for b in broken.compile().branches if b.output] == ['draw-a-card']


def test_damage_result_has_no_ambiguous_subject_role():
    source = (
        'Target creature you control deals 1 damage to target creature an opponent controls. '
        'Exile the damaged creature.'
    )
    slots = [dict(CREATURE, id='dealer', controller='you'), dict(CREATURE, id='victim', controller='opponent')]
    hit = dict(RESULT, event='damage-dealt', source=ref('dealer'), recipient=ref('victim'), amount=1, result_id='hit')

    def run(role):
        exile = dict(RESULT, event='card-exiled', subject=ref('hit', role))
        return compile_abilities(packet(dict(SPELL, targets=slots, effects=[hit, exile])), [source], source_name='Bolt')

    legal = run('recipient')
    assert not legal.diagnostics
    *_, damage, follow = legal.compile().branches
    assert follow.from_results == (damage.branch,)
    for role in (None, 'source'):
        bad = run(role)
        assert bad.diagnostics and all(not b.output or b.output.event != 'card-exiled' for b in bad.compile().branches)


def test_nominal_one_exile_cannot_license_counted_exile():
    text = 'Exile a card from your graveyard: Draw a card.'

    def run(n):
        cost = Cost(exile_from_graveyard='', exile_count=n)
        return compile_abilities(
            packet(dict(ACT, cost=cost.model_dump(), effects=[DRAW])), [text], source_name='Source'
        )

    single = run(1)
    assert not single.diagnostics
    assert [b.output.event for b in single.compile().branches if b.output] == ['card-exiled', 'draw-a-card']
    assert not run(2).compile().branches


def test_battlefield_search_requires_entry_on_the_found_role():
    line = 'Search your library for a basic land card and put it onto the battlefield.'
    found = dict(OBJ, zone='library', fragment='t:basic t:land', destination='battlefield')
    search = dict(
        RESULT,
        event='search-library',
        subject=ref('you'),
        library_owner=None,
        maximum=1,
        found=found,
        result_id='picked',
    )

    def run(role):
        effects = [search]
        if role:
            effects.append(dict(RESULT, event='land-enters-battlefield', subject=ref('picked', role), tapped=False))
        return compile_abilities(packet(dict(SPELL, effects=effects, moves_library=True)), [line], source_name='Source')

    good = run('found')
    assert not good.diagnostics
    first, second = good.compile().branches
    assert first.output and first.output.fragment == 't:basic t:land' and second.from_results == (first.branch,)
    for role in ('subject', None):
        partial = run(role)
        assert partial.diagnostics
        assert [b.output.event for b in partial.compile().branches if b.output] == ['search-library']


def test_unsupported_selector_is_local_to_its_consumer():
    other = 'Whenever an emblem enters, draw a card.'
    bad = dict(TRIGGER, triggers=[trigger('permanent-enters-battlefield', fragment='t:emblem')], effects=[DRAW])
    first = 'Whenever a creature dies, draw a card.'
    supported = dict(TRIGGER, triggers=[trigger('permanent-dies', fragment='t:creature')], effects=[DRAW], line=1)
    doc = packet(supported, dict(bad, line=2))
    compiled = compile_abilities(doc, [first, other], source_name='Study')
    assert [r.line for r in compiled.diagnostics] == [2]
    assert [b.line for b in compiled.compile().branches] == [1]


def test_next_main_phase_is_one_delayed_action_with_an_admitted_creator():
    phase = 'At the beginning of your next main phase'
    clause = phase + ', add {C}.'
    source = card('Delay', 'Instant', 'Counter target spell. ' + clause)
    slot = dict(SLOT, id='target', kind='spell', controller='either', zone='stack', fragment='', guards=[])
    counter = dict(RESULT, event='spell-countered', subject=ref('target'), unrestricted=True, result_id='counter')
    spell = dict(SPELL, id='initial', targets=[slot], effects=[counter])
    mana = dict(RESULT, event='mana-produced', subject=ref('self'), symbol='C', quantity=1, spell_filter=None)
    steps = [{'step': s, 'player': 'you'} for s in ('precombat-main', 'postcombat-main')]
    delayed = dict(
        TRIGGER,
        triggers=steps,
        occurrence=2,
        created_by=ref('initial'),
        conditions=[phase],
        source_clause=clause,
        effects=[mana],
    )

    def run(first=spell, **edit):
        doc = packet(first, dict(delayed, **edit))
        return [a for a in graph((source, doc)).abilities if a.production]

    (later,) = run()
    assert later.kind == 'delayed' and later.occurrence == 2 and later.source_clause == clause
    assert later.production and later.production.symbol == 'C' and later.is_mana_ability is False
    assert later.conditions == (phase,) and not later.payment_id
    assert not run(created_by=ref('missing'))
    assert not run(dict(spell, effects=[dict(counter, subject=ref('missing'))]))
    assert not run(source_clause=clause.replace('{C}', '{R}'))
    assert not run(effects=[dict(mana, symbol='B')])
    assert not run(triggers=[{'step': 'end-step', 'player': 'you'}])
    assert not run(triggers=[dict(t, player='opponent') for t in steps])
    assert not run(created_by=None)


def test_scheduled_mana_checks_its_own_citation_without_a_creator():
    text = 'At the beginning of your first main phase, add {B}.'
    mana = dict(RESULT, event='mana-produced', subject=ref('self'), symbol='B', quantity=1, spell_filter=None)

    def run(step):
        action = dict(TRIGGER, triggers=[{'step': step, 'player': 'you'}], source_clause=text, effects=[mana])
        return compile_abilities(packet(action), [text], source_name='Source')

    (branch,) = run('precombat-main').compile().branches
    assert branch.kind == 'triggered' and branch.production and not branch.is_mana_ability
    assert branch.conditions == ['At the beginning of your first main phase']
    assert not run('postcombat-main').compile().branches


def test_upkeep_price_matches_complete_shared_keyword_before_mode_expansion():
    body = 'Cumulative upkeep—Add {G}.'

    def run(clause, line=body + ' (Pay for each age counter.)'):
        kw = dict(
            BASE,
            keyword={'name': 'cumulative-upkeep', 'clause': clause, 'value': None, 'mana': None, 'land_type': None},
        )
        return graph((card('Source', 'Enchantment', line), packet(keywords=[kw])))

    for clause in ('Add {G}.', body):
        known = [a for a in run(clause).abilities if a.keyword_rule == 'cumulative-upkeep']
        assert {a.mode for a in known} == {None, 'pay', 'decline'} and len(known) == 3
        (pay,) = [a for a in known if a.production]
        assert pay.production and pay.production.symbol == 'G' and pay.kind == 'upkeep-payment'
        assert pay.mode == 'pay' and pay.is_mana_ability is False and pay.source_clause == body
    for result in (run('Add {U}.'), run('{G}.'), run('Add {G}.', 'Cumulative upkeep—Pay 1 life. (Add {G}.)')):
        assert result.incomplete and not any(a.production for a in result.abilities)


def test_unless_keeps_decline_off_the_optional_sacrifice_payment():
    condition = 'unless you sacrifice an artifact'
    text = 'At the beginning of your upkeep, sacrifice this creature ' + condition + '.'
    price = {
        'id': 'payment',
        'line': 1,
        'cost': Cost(sacrifice='t:artifact', sacrifice_count=1).model_dump(),
        'optional': True,
        'sacrifice_guards': [],
    }
    decline = dict(RESULT, event='permanent-sacrificed', subject=ref('self'), conditions=[condition])

    def run(result=decline, **edit):
        action = dict(
            TRIGGER,
            triggers=[trigger('upkeep-begins', subject='player')],
            payments=[dict(price, **edit)],
            effects=[result],
        )
        return compile_abilities(packet(action), [text], source_name='Source')

    raw = run()
    assert not raw.diagnostics
    paid, unpaid = raw.compile().branches
    assert paid.action == unpaid.action and paid.payment and not unpaid.payment and not unpaid.cost
    assert paid.output and paid.output.fragment == 't:artifact' and paid.output.subject == 'deck'
    assert paid.cost and paid.cost.sacrifice == 't:artifact' and condition not in paid.conditions
    assert unpaid.output and unpaid.output.subject == 'self' and condition in unpaid.conditions
    assert not run(dict(decline, conditions=[])).compile().branches
    for bad in (
        run(cost=Cost(sacrifice='t:land').model_dump()),
        run(line=2),
        run(optional=False),
        run(dict(decline, conditions=[])),
        run(dict(decline, payment='payment')),
    ):
        assert bad.diagnostics and not any(b.cost for b in bad.compile().branches)


def test_unavailable_paid_result_preserves_only_the_verified_trigger():
    predicate = "if it isn't a mana ability"
    text = f'Whenever you activate an ability, {predicate}, you may pay {{2}}. If you do, copy that ability.'
    source = card('Echo', 'Artifact', text)
    missing = dict(RESULT, unavailable='Copying this ability unavailable', payment='fee')
    price = {'id': 'fee', 'line': 1, 'cost': Cost(mana='{2}').model_dump(), 'optional': True, 'sacrifice_guards': []}
    mana = dict(RESULT, event='mana-produced', subject=ref('self'), symbol='R', quantity=1, spell_filter=None)

    def activate(name, effect, action):
        return card(name, 'Artifact', '{T}: ' + action), packet(
            dict(ACT, moves_library=False, cost=Cost(tap=True).model_dump(), effects=[effect])
        )

    def run(pmt, conditions, guard=None):
        guards = (
            []
            if guard is None
            else [
                {
                    'fragment': '',
                    'slot': 'object',
                    'snapshot': 'objects',
                    'condition': 'event.mana_ability' if guard else '!event.mana_ability',
                }
            ]
        )
        doc = packet(
            dict(
                TRIGGER,
                triggers=[trigger('ability-activated', guards=guards)],
                payments=[pmt],
                conditions=conditions,
                effects=[missing],
            )
        )
        result = graph((source, doc), activate('Red', mana, 'Add {R}.'), activate('Read', DRAW, 'Draw a card.'))
        assert 0 in result.incomplete
        return [p for p in result.paths if p.target.card == 'Echo']

    paths = run(price, [predicate])
    assert {p.source.card for p in paths} == {'Read'}
    assert all(not p.target.output and p.target.cost and p.target.cost.mana == '{2}' for p in paths)
    assert not run(dict(price, cost=Cost(mana='{3}').model_dump()), [predicate])
    assert not run(price, [])
    assert {p.source.card for p in run(price, [], False)} == {'Read'}
    assert not run(price, [predicate], True)
    assert not run(dict(price, cost=Cost(mana='{2}', sacrifice='t:artifact').model_dump()), [predicate])


def test_scheduled_mana_requires_the_declared_player():
    mana = dict(RESULT, event='mana-produced', subject=ref('self'), symbol='U', quantity=1, spell_filter=None)

    def run(owner, player):
        line = f'At the beginning of {owner} end step, add {{U}}.'
        action = dict(TRIGGER, triggers=[{'step': 'end-step', 'player': player}], effects=[mana])
        return compile_abilities(packet(action), [line], source_name='Source').compile().branches

    assert run("each opponent's", 'opponent')
    assert not run("each opponent's", 'you')
    assert run("each player's", 'either')
    assert not run("each player's", 'opponent')


def test_counter_placer_must_be_the_intrinsic_actor_or_have_its_own_evidence():
    line = 'Whenever a creature dies, put a charge counter on this artifact.'

    def try_placer(who):
        result = dict(
            RESULT, event='counter-placed', subject=ref('self'), quantity=1, counter_kind='charge', placer=who
        )
        doc = packet(dict(TRIGGER, triggers=[trigger('permanent-dies', fragment='t:creature')], effects=[result]))
        return compile_abilities(doc, [line], source_name='Study')

    player = {'kind': 'player', 'player': 'you', 'guards': []}
    for who in (player, ref('you'), None):
        raw = try_placer(who)
        assert not raw.diagnostics
        [out] = raw.compile().branches
        assert out.output and out.output.event == 'counter-placed'
    for who in (ref('trigger'), dict(player, player='opponent'), dict(player, player='either')):
        raw = try_placer(who)
        assert raw.diagnostics and not raw.compile().branches
