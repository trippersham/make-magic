"""A paid entry supplies exactly one template and its own delayed recipient."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.entrant_copy import Payment, evaluate, tap_activation
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    HASTE,
    MAKE,
    RESULT,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

ENTRY = 'permanent-enters-battlefield'
WHEN = 'at the beginning of the next end step'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def copyist():
    condition = 'if Mirror is in the command zone or on the battlefield'
    offer = 'you may pay {2}.'
    delay = f'Exile it {WHEN}.'
    text = (
        f'Whenever another nontoken Scout you control enters, {condition}, {offer} '
        f"If you do, create a token that's a copy of that Scout. The token gains haste. {delay}"
    )
    payment = {
        'id': 'price',
        'line': 1,
        'optional': True,
        'sacrifice_guards': [],
        'cost': {'mana': '{2}', 'events': [], 'loyalty': None, 'additional': None, 'crew_power': None},
    }
    token = dict(
        MAKE,
        rule='copy',
        definition=None,
        subject=ref('trigger'),
        quantity=1,
        payment='price',
        conditions=['If you do'],
        result_id='replica',
        optional=False,
    )
    grant = dict(
        HASTE, subject=ref('replica'), payment='price', after=[ref('replica', 'action')], until=None, optional=False
    )
    parent = dict(
        TRIGGER,
        id='offer',
        moves_library=False,
        conditions=[offer],
        requires=[
            {'kind': 'source-presence', 'clause': condition, 'condition': 'source_zone in ["battlefield", "command"]'}
        ],
        payments=[payment],
        triggers=[trigger(ENTRY, subject='other', fragment='t:scout', token=False)],
        effects=[token, grant],
    )
    exile = dict(RESULT, event='card-exiled', subject=ref('replica'), optional=False)
    child = dict(
        TRIGGER,
        occurrence=2,
        moves_library=False,
        source_clause=delay,
        conditions=['If you do', WHEN],
        created_by=ref('offer', 'action'),
        triggers=[{'player': 'either', 'step': 'end-step'}],
        effects=[exile],
    )
    return card('Mirror', 'Legendary Creature — Scout', text), packet(parent, child)


def edges(graph):
    (maker,) = graph.select(Selector(0, 'token-created', line=1))
    (grant,) = graph.select(Selector(0, 'ability-granted', line=1))
    (exile,) = graph.select(Selector(0, 'card-exiled', line=1))
    assert graph.dependency_roles(grant)['subject'] == (maker,)
    assert graph.dependency_roles(exile)['subject'] == (maker,)
    assert exile.created_by == maker.key
    assert grant.payment_id == maker.payment_id and maker.payment_id is not None
    return maker, grant, exile


def test_creation_owns_both_results_across_the_delayed_action():
    graph = deck(copyist())
    assert not graph.gaps
    maker, grant, exile = edges(graph)
    assert maker.cost and grant.output
    assert maker.cost.mana == '{2}' and maker.quantity == 1
    assert grant.output.granted_keyword == 'haste'
    assert exile.kind == 'delayed' and exile.action_id != maker.action_id


@pytest.mark.parametrize('zone', ['command', 'battlefield'])
def test_same_holder_controls_the_offer_only_until_resolution(zone):
    graph = deck(copyist())
    maker, grant, exile = edges(graph)

    source = Member('first', 'object', position=0, zone=zone, owner='a', controller='a')
    entrant = Observation(
        ENTRY,
        {'object': 'body', 'actor': 'you', 'token': False},
        {'body': {'type_line': 'Kindred Enchantment — Scout'}},
    )
    paid = Payment(maker.key, 'use', 'body', 'a', '{2}', 'first')
    template = Member('body', 'object', controller='b', zone='battlefield', resolution={'type_line': 'Artifact'})

    def check(
        start=source,
        end: Member | None = source,
        entry=entrant,
        price: Payment | None = paid,
        original=template,
        token='new',
    ):
        return evaluate(
            graph,
            maker,
            entry,
            source=start,
            current=end,
            occurrence='use',
            payment=price,
            template=original,
            token=token,
        )

    good = check()
    assert check(price=replace(paid, units=('C', 'W'))).possible is True
    assert check(price=replace(paid, units=('C',))).possible is False
    assert check(price=replace(paid, units=('C', None))).possible is None
    assert check(price=replace(paid, units=('C', 'W'), occurrence='foreign')).possible is False
    assert good.triggered is True and good.available is True and good.created
    assert good.created.objects['new']['type_line'] == 'Artifact'
    assert good.created.producer_key == maker.key and good.grant is grant and good.delayed is exile
    assert check(start=replace(source, zone='hand')).triggered is False
    assert check(start=replace(source, owner=None, controller=None)).triggered is None
    assert check(end=replace(source, controller='b')).possible is True
    assert check(original=replace(template, resolution=None)).possible is None
    assert check(start=replace(source, position=1)).triggered is False
    assert check(end=replace(source, identity='another')).available is False
    assert check(end=replace(source, zone='battlefield' if zone == 'command' else 'command')).available is False
    assert check(end=None).triggered is True and check(end=None).available is None
    for change, want in [
        ({'token': True}, False),
        ({'token': None}, None),
        ({'actor': 'opponent'}, False),
        ({'actor': None}, None),
        ({'object': 'first'}, False),
    ]:
        assert check(entry=replace(entrant, facts=entrant.facts | change)).triggered is want
    assert check(entry=replace(entrant, objects={'body': {'type_line': 'Creature — Druid'}})).triggered is False
    assert check(price=None).available is True and check(price=None).possible is None
    for change, want in [
        ({'occurrence': 'other'}, False),
        ({'occurrence': None}, None),
        ({'entrant': 'other'}, False),
        ({'actor': 'b'}, False),
        ({'maker': grant.key}, False),
        ({'mana': '{1}'}, False),
        ({'paid': False}, False),
    ]:
        result = check(price=replace(paid, **change))
        assert result.possible is want and result.created is None and result.grant is None and result.delayed is None
    assert check(original=replace(template, identity='rival')).possible is False
    assert check(token='body').possible is False
    assert check().possible is True


def test_two_entrants_cannot_share_a_payment_or_cleanup():
    graph = deck(copyist())
    maker, grant, exile = edges(graph)

    source = Member('leader', 'object', position=0, zone='command', owner='a')
    paid = Payment(maker.key, 'two', 'b', 'a', '{2}', 'leader')

    def copy(body, occurrence, *, price=paid, last_known=True):
        entry = Observation(
            ENTRY, {'object': body, 'actor': 'you', 'token': False}, {body: {'type_line': 'Creature — Scout'}}
        )
        template = Member(body, 'object', zone='battlefield', resolution={'type_line': 'Creature — Elf', 'power': 3})
        return evaluate(
            graph,
            maker,
            entry,
            source=source,
            current=source,
            occurrence=occurrence,
            payment=price,
            template=template,
            last_known=last_known,
            token='copy-' + body,
        )

    assert copy('a', 'one').available is True and copy('a', 'one').possible is False
    assert copy('a', 'two').possible is False
    assert copy('b', 'two', price=replace(paid, source='other')).possible is False
    result = copy('b', 'two')
    assert result.created and result.created.trigger
    assert result.created.objects == {'copy-b': {'type_line': 'Creature — Elf', 'power': 3}}
    assert result.created.trigger.facts['object'] == 'b' and result.last_known
    assert result.grant is grant and result.delayed is exile
    survivor = Member('copy-b', 'object', zone='battlefield', token=True, controller='new-controller')

    def cleanup(member=survivor, step: int | None = 1, key=maker.key, use='two'):
        return result.exile(member, beginning=step, producer=key, occurrence=use)

    assert cleanup() is True
    created = result.created
    assert graph.bind_pending(maker, created)[0] is True
    assert graph.bind_pending(maker, replace(created, facts=created.facts | {'object_controller': 'other'}))[0] is False
    assert graph.bind_pending(maker, replace(created, use=replace(created.use, payment=None)))[0] is None
    assert graph.bind_pending(maker, replace(created, objects={'copy-b': {'type_line': 'Creature — Imp'}}))[0] is False
    for outcome in (grant, exile):
        assert outcome.output
        observation = replace(
            created,
            event=outcome.output.event,
            producer_key=outcome.key,
            action=outcome.source_id,
            facts=created.facts | {'origin': 'battlefield', 'actor': 'opponent' if outcome is exile else 'you'},
            survivor=survivor,
            beginning=1,
        )
        assert graph.bind_pending(outcome, observation)[0] is True
        assert graph.bind_pending(outcome, replace(observation, facts=observation.facts | {'object': 'b'}))[0] is False
        if outcome is exile:
            assert graph.bind_pending(outcome, replace(observation, beginning=0))[0] is False
    for mismatch in ('b', 'copy-a', 'other'):
        assert cleanup(replace(survivor, identity=mismatch)) is False
    assert cleanup(replace(survivor, zone='exile')) is False
    assert cleanup(replace(survivor, identity=None)) is None
    assert cleanup(key=grant.key) is False and cleanup(use='one') is False
    assert cleanup(step=0) is False and cleanup(step=2) is False and cleanup(step=None) is None
    assert cleanup() is True


def test_unbound_proposals_cannot_bypass_the_paid_trigger():
    graph = deck(copyist())
    for edge in edges(graph):
        assert edge.output
        candidate = Observation(
            edge.output.event, {'object': 'fake', 'origin': edge.output.origin, 'actor': 'you', 'token': True}, {}
        )
        assert graph.bind_pending(edge, candidate)[0] is None


def test_tap_selection_uses_the_actual_price_and_keeps_paid_taps_on_target_loss():
    from pipeline.transforms.strategy.tests.test_payment_components import activation
    from pipeline.transforms.strategy.token_rules import Cost

    loss = dict(RESULT, event='life-loss-drain', subject=ref('chosen'), quantity=3, optional=False)
    row = activation(Cost(tap_permanent='t:scout', tap_count=3), loss)
    row['targets'] = [
        {
            'id': 'chosen',
            'eligible': {'kind': 'player', 'player': 'either', 'guards': []},
            'count': {'kind': 'exact', 'amount': 1},
            'distinct_from': [],
            'mode': None,
            'group_by': None,
            'targeting': True,
        }
    ]
    graph = deck(
        (
            card('Patrol', 'Creature — Scout', 'Tap three untapped Scouts you control: Target player loses 3 life.'),
            packet(row),
        )
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'life-loss-drain'))
    (price,) = graph.payment_components
    source = Member('s', 'object', zone='battlefield', controller='a', position=0)

    def tap(who, typ):
        return Observation(
            'became-tapped',
            {
                'object': who,
                'tapped': False,
                'actor': 'you',
                'object_controller': 'you',
                'origin': 'battlefield',
                'token': who == 't',
            },
            {who: {'type_line': typ}},
            producer_key=price.key,
        )

    taps = (tap('s', 'Creature — Scout'), tap('t', 'Creature — Scout'), tap('k', 'Kindred Artifact — Scout'))

    def activate(pay=taps, holder=source, legal: bool | None = True, player='b'):
        return tap_activation(graph, edge, source=holder, taps=pay, target=Member(player, 'player'), legal=legal)

    assert activate().recipient == 'b' and activate().quantity == 3
    assert activate(player='a').recipient == 'a'
    assert activate(legal=False).paid is True and activate(legal=False).recipient is None
    assert activate(legal=None).possible is None
    assert activate(taps[:2]).paid is False and activate(taps[:2] + taps[:1]).paid is False
    assert activate(holder=replace(source, zone='command')).paid is False
    for change, want in [
        ({'tapped': True}, False),
        ({'tapped': None}, None),
        ({'object_controller': 'opponent'}, False),
    ]:
        assert activate((*taps[:2], replace(taps[2], facts=taps[2].facts | change))).paid is want
    assert activate((*taps[:2], tap('d', 'Creature — Druid'))).paid is False
    assert activate().paid is True


def test_lost_reference_cannot_bind_a_sibling_or_borrow_another_source():
    source, doc = copyist()
    rows = doc.model_dump(by_alias=True, mode='json')['abilities']
    wrong = dict(rows[1], created_by=ref('decoy', 'action'))
    graph = deck((source, packet(rows[0], wrong)))
    assert not graph.select(Selector(0, 'card-exiled'))
    assert len(graph.select(Selector(0, 'token-created'))) == 1
    missing = dict(
        rows[0],
        requires=[],
        conditions=['if Mirror is in the command zone or on the battlefield', *rows[0]['conditions']],
    )
    graph = deck((source, packet(missing, rows[1])))
    assert not graph.select(Selector(0, 'token-created'))
    changed = dict(rows[0], effects=[dict(rows[0]['effects'][0], subject=ref('self')), rows[0]['effects'][1]])
    graph = deck((source, packet(changed, rows[1])))
    assert not graph.select(Selector(0, 'token-created'))
    without_grant = dict(rows[0], effects=rows[0]['effects'][:1])
    graph = deck((source, packet(without_grant, rows[1])))
    assert not graph.select(Selector(0, 'ability-granted'))
    assert len(graph.select(Selector(0, 'token-created'))) == 1
    assert len(graph.select(Selector(0, 'card-exiled'))) == 1
    edges(deck(copyist()))


def test_entrant_supplies_only_copiable_values_and_its_own_payment():
    graph = deck(copyist())
    maker, grant, exile = edges(graph)
    source = Member('leader', 'object', position=0, zone='battlefield', controller='a')
    price = Payment(maker.key, 'single', 'w', 'a', '{2}', 'leader')
    entry = Observation(
        ENTRY, {'object': 'w', 'token': False, 'actor': 'you'}, {'w': {'type_line': 'Creature — Scout'}}
    )

    def propose(snapshot, current=source, trigger=entry):
        return evaluate(
            graph,
            maker,
            trigger,
            source=source,
            current=current,
            occurrence='single',
            payment=price,
            template=Member('w', 'object', zone='battlefield', resolution=snapshot),
            token='new',
        )

    values = {'type_line': 'Artifact Creature — Scout', 'keywords': ['flying'], 'power': 3}
    proof = propose(values | {'tapped': True, 'counters': 2, 'controller': 'b'})
    assert proof.created and proof.created.objects['new'] == values
    assert proof.grant is grant and proof.delayed is exile
    assert propose({'tapped': True}).possible is None
    assert propose(values, current=replace(source, position=1)).available is False
    assert propose(values, trigger=replace(entry, facts=entry.facts | {'object_controller': 'b'})).triggered is False
    assert propose(values).possible is True


def test_native_entry_paths_keep_an_unrelated_permanent_out_of_the_offer():
    from pipeline.transforms.strategy.graph_observation import observe

    graph = deck(
        copyist(),
        (card('Map', 'Kindred Enchantment — Scout'), packet()),
        (card('Rider', 'Creature — Knight'), packet()),
    )
    assert not graph.gaps
    maker, _, _ = edges(graph)
    for position, status in ((1, 'supported'), (2, 'incompatible'), (1, 'supported')):
        result = observe(graph, Selector(position, ENTRY), Selector(0, 'token-created', line=1), participant=position)
        assert result.status == status
        (path,) = result.witnesses + result.excluded
        assert path.target is maker and path.participant == ('printed', position)


@pytest.mark.parametrize(
    ('condition', 'command'),
    [
        ('source_zone == "command" || source_zone == "battlefield"', True),
        ('source_zone == "battlefield"', False),
    ],
)
def test_source_presence_uses_its_own_cited_zone_program_at_both_checks(condition, command):
    from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts

    source, doc = copyist()
    rows = doc.model_dump(mode='json', by_alias=True)['abilities']
    rule = rows[0]['requires'][0]
    rule['condition'] = condition
    graph = deck((source, packet(*rows)))
    maker, grant, _ = edges(graph)
    for edge in (maker, grant):
        facts = RestrictionFacts(
            edge.source_id,
            edge.object_id,
            zone_at_trigger='command',
            zone_at_resolution='command',
            source_remained=True,
        )
        assert graph.check_restrictions(edge, facts).possible is command
        valid = replace(facts, zone_at_trigger='battlefield', zone_at_resolution='battlefield')
        assert graph.check_restrictions(edge, valid).possible is True
        assert graph.check_restrictions(edge, replace(valid, zone_at_resolution='command')).possible is False
        assert graph.check_restrictions(edge, replace(valid, source_remained=False)).possible is False
        for absent in (None, 0, 1):
            unresolved = graph.check_restrictions(edge, replace(valid, source_remained=absent))
            assert unresolved.at_trigger is True and unresolved.possible is None
        still = graph.check_restrictions(edge, replace(valid, zone_at_resolution='graveyard'))
        assert still.at_trigger is True and still.possible is False
        assert graph.check_restrictions(edge, replace(valid, zone_at_resolution=None)).possible is None
    rule['clause'] = 'if another card exists'
    assert not deck((source, packet(*rows))).select(Selector(0, 'token-created'))


@pytest.mark.parametrize(
    ('citation', 'condition'),
    [
        ('If you do', 'source_zone in ["battlefield", "command"]'),
        ('If you do', 'source_zone == "hand"'),
        ('if', 'source_zone == "hand"'),
        ('if Mirror is in the command zone', 'source_zone == "command"'),
        ('Mirror is in the command zone or on the battlefield', 'source_zone == "battlefield"'),
    ],
)
def test_source_presence_needs_the_whole_intervening_clause(citation, condition):
    source, doc = copyist()
    rows = doc.model_dump(mode='json', by_alias=True)['abilities']
    rule = rows[0]['requires'][0]
    rule.update(clause=citation, condition=condition)
    graph = deck((source, packet(*rows)))
    assert graph.gaps
    for event in ('token-created', 'ability-granted', 'card-exiled'):
        assert not graph.select(Selector(0, event))
    edges(deck((source, doc)))


def test_source_presence_cannot_borrow_a_later_condition_on_the_same_line():
    source, doc = copyist()
    source['oracle_text'] = 'Eminence — ' + source['oracle_text']
    edges(deck((source, doc)))
    moved = source['oracle_text'].replace('enters, if', 'enters, draw a card, then, if')
    graph = deck((dict(source, oracle_text=moved), doc))
    assert graph.gaps and not graph.select(Selector(0, 'token-created'))
    edges(deck((source, doc)))


@pytest.mark.parametrize('invalid', ['source_zone == "dream"', 'event.zone == "battlefield"', 'true'])
def test_source_presence_uses_a_closed_domain(invalid):
    from pydantic import ValidationError

    _, doc = copyist()
    rows = doc.model_dump(mode='json', by_alias=True)['abilities']
    rows[0]['requires'][0]['condition'] = invalid
    with pytest.raises(ValidationError):
        packet(*rows)


@pytest.mark.parametrize('conflict', ['objects', 'resolution', 'entry'])
def test_paid_copy_requires_a_fresh_identity_and_the_paid_entry(conflict):
    graph = deck(copyist())
    maker, grant, exile = edges(graph)
    source = Member('leader', 'object', position=0, zone='command', owner='a')
    body = {'type_line': 'Kindred Enchantment — Scout'}
    entry = Observation(
        ENTRY, {'object': 'w', 'actor': 'you', 'token': False, 'occurrence': 'first'}, {'w': body, 'other': body}
    )

    def use(event):
        return evaluate(
            graph,
            maker,
            event,
            source=source,
            current=source,
            occurrence='first',
            payment=Payment(maker.key, 'first', 'w', 'a', '{2}', 'leader'),
            template=Member('w', 'object', zone='battlefield', resolution=body),
            token='new',
        )

    good = use(entry)
    assert good.created and good.grant is grant and good.delayed is exile
    assert graph.bind_pending(maker, good.created)[0] is True
    assert use(replace(entry, facts=entry.facts | {'occurrence': None})).possible is None
    if conflict == 'entry':
        changed = replace(entry, facts=entry.facts | {'occurrence': 'second'})
    elif conflict == 'resolution':
        changed = replace(entry, resolution={'new': body})
    else:
        changed = replace(entry, objects=entry.objects | {'new': body})
    failed = use(changed)
    assert failed.triggered is True and failed.available is True
    assert failed.possible is False
    assert failed.created is failed.grant is failed.delayed is None
    crossed = replace(good.created, trigger=changed, use=replace(good.created.use, entry=changed))
    assert graph.bind_pending(maker, crossed)[0] is False
    assert graph.replace_pending(maker, crossed, []).observed is None
    assert graph.bind_pending(maker, good.created)[0] is True


@pytest.mark.parametrize('conflict', ['cause', 'action', 'source', 'activation', 'partial', 'missing', 'malformed'])
def test_each_tap_belongs_to_one_activation_even_with_distinct_event_ids(conflict):
    from pipeline.transforms.strategy.tests.test_ability_compiler import SLOT
    from pipeline.transforms.strategy.tests.test_payment_components import activation
    from pipeline.transforms.strategy.token_rules import Cost

    loss = dict(RESULT, event='life-loss-drain', subject=ref('chosen'), quantity=2, optional=False)
    row = activation(Cost(tap_permanent='t:scout', tap_count=3), loss)
    row['targets'] = [dict(SLOT, kind='player', id='chosen', player='either', guards=[])]
    patrol = card('Patrol', 'Artifact', 'Tap three untapped Scouts you control: Target player loses 2 life.')
    graph = deck(copyist(), (patrol, packet(row)))
    assert not graph.gaps
    (loss_edge,) = graph.select(Selector(1, 'life-loss-drain'))
    (price,) = graph.payment_components
    maker, _, _ = edges(graph)
    source = Member('patrol', 'object', zone='battlefield', controller='a', position=1)

    def tap(who):
        return Observation(
            'became-tapped',
            {
                'object': who,
                'actor': 'you',
                'object_controller': 'you',
                'origin': 'battlefield',
                'tapped': False,
                'token': False,
                'source': '1',
                'activation_id': 'use',
                'occurrence': 'event-' + who,
            },
            {who: {'type_line': 'Creature — Scout'}},
            producer_key=price.key,
            cause=price.source_id,
            action=price.source_id,
        )

    first, second, last = map(tap, 'xyz')

    def pay(item):
        return tap_activation(
            graph, loss_edge, source=source, taps=(first, second, item), target=Member('b', 'player'), legal=True
        )

    assert pay(last).quantity == 2
    changed = {
        'cause': replace(last, cause=maker.source_id),
        'action': replace(last, action=maker.source_id),
        'source': replace(last, facts=last.facts | {'source': '0'}),
        'activation': replace(last, facts=last.facts | {'activation_id': 'another'}),
        'partial': replace(last, facts={k: v for k, v in last.facts.items() if k != 'activation_id'}),
        'missing': replace(last, producer_key=None),
        'malformed': replace(last, cause=price.source_id._replace(occurrence=True)),
    }[conflict]
    failed = pay(changed)
    expected = None if conflict in ('partial', 'missing') else False
    assert failed.paid is expected and failed.possible is expected
    assert failed.recipient is None and failed.quantity is None
    assert pay(last).paid is True and pay(last).recipient == 'b'


@pytest.fixture
def paid_copy():
    graph = deck(copyist())
    maker, _, _ = edges(graph)
    source = Member('leader', 'object', position=0, zone='command', owner='a')
    body = {'type_line': 'Creature — Scout'}
    entry = Observation(ENTRY, {'object': 'w', 'actor': 'you', 'token': False}, {'w': body})
    paid = Payment(maker.key, 'offer', 'w', 'a', '{2}', 'leader')
    result = evaluate(
        graph,
        maker,
        entry,
        source=source,
        current=source,
        occurrence='offer',
        payment=paid,
        template=Member('w', 'object', zone='battlefield', resolution=body),
        token='new',
    )
    survivor = Member('new', 'object', zone='battlefield', token=True)
    return graph, result, survivor


def test_copy_results_keep_the_paid_trigger_separate_from_each_child_occurrence(paid_copy):
    graph, result, survivor = paid_copy
    maker, grant, exile = edges(graph)
    created = result.created
    assert created and created.use.payment
    other = replace(created.use, occurrence='other', payment=replace(created.use.payment, occurrence='other'))
    for edge in (maker, grant, exile):
        assert edge.output
        child = replace(
            created,
            event=edge.output.event,
            producer_key=edge.key,
            action=edge.source_id,
            facts=created.facts | {'occurrence': edge.output.event, 'origin': 'battlefield'},
            survivor=survivor,
            beginning=1,
        )
        assert graph.bind_pending(edge, child)[0] is True
        assert graph.bind_pending(edge, replace(child, use=other))[0] is False
        missing = replace(child, facts=child.facts | {'trigger_occurrence': None})
        assert graph.bind_pending(edge, missing)[0] is None
        assert graph.bind_pending(edge, child)[0] is True

    def cleanup(proof):
        return proof.exile(survivor, beginning=1, producer=maker.key, occurrence='offer')

    assert cleanup(result) is True
    assert cleanup(replace(result, created=replace(created, use=other))) is False
    crossed = replace(created, facts=created.facts | {'trigger_occurrence': 'other'})
    assert cleanup(replace(result, created=crossed)) is False
    assert cleanup(replace(result, created=replace(created, use=replace(created.use, token='other')))) is False
    assert cleanup(result) is True


@pytest.mark.parametrize(
    ('change', 'expected'),
    [
        ('crossed payment', False),
        ('declined', False),
        ('missing payment', None),
        ('other trigger', False),
        ('other source', False),
        ('missing source', None),
        ('other template', False),
        ('foreign maker', False),
    ],
)
def test_direct_exile_rechecks_the_paid_creation(paid_copy, change, expected):
    graph, result, survivor = paid_copy
    maker, _, _ = edges(graph)
    created = result.created
    assert created and created.use.payment and created.use.template
    use = created.use

    def check(observation, want):
        receipt = replace(result, created=observation)
        assert graph.bind_pending(maker, observation)[0] is want
        assert receipt.exile(survivor, beginning=1, producer=maker.key, occurrence='offer') is want

    check(created, True)
    changed = {
        'crossed payment': replace(use, payment=replace(use.payment, occurrence='other')),
        'declined': replace(use, payment=replace(use.payment, paid=False)),
        'missing payment': replace(use, payment=None),
        'other trigger': replace(use, entry=replace(use.entry, facts=use.entry.facts | {'occurrence': 'other'})),
        'other source': replace(use, current=replace(use.source, identity='other')),
        'missing source': replace(use, current=None),
        'other template': replace(use, template=replace(use.template, identity='other')),
        'foreign maker': replace(use, maker=edges(deck(copyist()))[0]),
    }[change]
    check(replace(created, use=changed), expected)
    check(created, True)


def test_direct_exile_rechecks_the_original_entry_after_a_change(paid_copy):
    graph, result, survivor = paid_copy
    maker, _, _ = edges(graph)
    created = result.created
    assert created and created.trigger
    created.facts['occurrence'] = 'creation'
    for occurrence, expected in [('offer', True), ('other', False), (None, None), ('offer', True)]:
        created.trigger.facts['occurrence'] = occurrence
        assert graph.bind_pending(maker, created)[0] is expected
        assert result.exile(survivor, beginning=1, producer=maker.key, occurrence='offer') is expected


def test_unknown_payment_cannot_hide_a_different_survivor(paid_copy):
    graph, result, survivor = paid_copy
    maker, _, _ = edges(graph)
    created = result.created
    assert created
    missing = replace(created, use=replace(created.use, payment=None))
    for token, expected in [('new', None), ('other', False), ('new', None)]:
        changed = replace(missing, facts=missing.facts | {'object': token})
        receipt = replace(result, created=changed)
        assert receipt.exile(survivor, beginning=1, producer=maker.key, occurrence='offer') is expected


def test_anonymous_payment_supports_one_token_without_attributing_a_template(paid_copy):
    graph, result, _ = paid_copy
    use = result.created.use
    unnamed = replace(use.payment, entrant=None)

    def candidates(receipt):
        for who in ('w', 'second'):
            entry = replace(use.entry, facts={**use.entry.facts, 'object': who}, objects={who: use.entry.objects['w']})
            yield evaluate(
                graph,
                use.maker,
                entry,
                source=use.source,
                current=use.current,
                occurrence=use.occurrence,
                payment=receipt,
                token=use.token,
                template=replace(use.template, identity=who),
            )

    one, two = candidates(unnamed)
    assert {one.supported_token, two.supported_token} == {'new'}
    for proof in (one, two):
        assert proof.possible is None
        assert proof.created is proof.grant is proof.delayed is None
    for bad in (
        None,
        replace(unnamed, paid=False),
        replace(unnamed, paid=None),
        replace(unnamed, occurrence='other'),
        replace(unnamed, source='other'),
        replace(unnamed, entrant='elsewhere'),
        replace(unnamed, mana='{1}'),
    ):
        assert all(proof.supported_token is None for proof in candidates(bad))
    named, other = candidates(use.payment)
    assert named.created and named.supported_token == 'new'
    assert other.possible is False and other.supported_token is None
