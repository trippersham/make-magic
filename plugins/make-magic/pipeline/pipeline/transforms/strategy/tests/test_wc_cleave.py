"""A cited alternative price changes one search without duplicating the spell."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.casting_costs import SelectedCost
from pipeline.transforms.strategy.cleave_rules import Cleave
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.regulations import Cast
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    OBJ,
    RESULT,
    SPELL,
    card,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def study(
    quality='basic land', fragment='t:basic t:land', price='{1}{B}{B}{G}', name='seek'
) -> tuple[dict, Extraction]:
    clause = f'Cleave {price}'
    text = f'{clause}\nSearch your library for a [{quality}] card, [reveal it,] put it into your hand, then shuffle.'
    source = card('Study', 'Sorcery', text, mana_cost='{G}') | {'cmc': 1}
    keyword = dict(BASE, keyword=KeywordUse(name='cleave', clause=clause).model_dump())
    you = {'kind': 'player', 'player': 'you', 'guards': []}
    owner = {
        'slot': 'object',
        'fragment': '',
        'snapshot': 'resolution',
        'condition': 'candidate.owner == "you"',
    }
    found = dict(OBJ, zone='library', token=False, snapshot='resolution', fragment=fragment, guards=[owner])
    search = dict(
        RESULT,
        event='search-library',
        subject=you,
        library_owner=you,
        found=found,
        result_id=name,
        maximum=1,
        conditions=[f'[{quality}]'],
        optional=False,
    )
    reveal = dict(
        RESULT,
        event='card-revealed',
        subject=ref(name, 'found'),
        conditions=['[reveal it,]'],
        optional=False,
        from_top=None,
    )
    move = dict(RESULT, event='card-put-into-hand', subject=ref(name, 'found'), optional=False)
    shuffle = dict(RESULT, event='library-shuffled', subject=you, optional=False)
    spell = dict(SPELL, line=2, moves_library=True, effects=[search, reveal, move, shuffle])
    return source, packet(spell, keywords=[keyword])


def proposal(subject='0'):
    return Cast(
        kind='cast',
        subject=subject,
        actor='Ada',
        origin='hand',
        origin_player='Ada',
        mana_value=1,
        permanent_spell=False,
    )


def test_one_cited_price_and_one_native_cast_preserve_independent_events():
    graph = deck(study(), watcher('library-shuffled', subject='player'))
    (search,) = graph.select(Selector(0, 'search-library', line=2))
    (reveal,) = graph.select(Selector(0, 'card-revealed', optional=False))
    (move,) = graph.select(Selector(0, 'card-put-into-hand'))
    (shuffle,) = graph.select(Selector(0, 'library-shuffled'))
    assert graph.dependencies(move) == graph.dependencies(reveal) == (search,)
    assert not graph.dependencies(shuffle)
    assert observe(graph, Selector(0, 'library-shuffled'), Selector(1, 'draw-a-card'), participant='you').witnesses
    assert len([e for e, p in graph.supplies if e.position == 0 and p.event == 'spell-cast']) == 1
    assert not graph.gaps
    (edge,) = graph.traverse().with_property('cleave', position=0)
    assert edge.keyword_rule == 'cleave' and edge.line == 1 and edge.source_clause == 'Cleave {1}{B}{B}{G}'
    assert edge.payment_id and not edge.output and not graph.select(Selector(0, 'draw-a-card'))
    (rule,) = graph.discover_regulations(source=edge)
    assert isinstance(rule, Cleave)
    assert graph.discover_regulations(proposal()) == (rule,) and rule.edge is edge
    assert not graph.discover_regulations(proposal('1'))
    assert rule.price(elected=False).base_mana == '{G}'
    assert rule.price(elected=True).base_mana == '{1}{B}{B}{G}'
    assert rule.price(elected=True, increase=1).base_mana == '{2}{B}{B}{G}'
    assert rule.price(elected=True, reduction=5).base_mana == '{B}{B}{G}'
    assert graph.cards[0]['mana_cost'] == '{G}' and graph.cards[0]['cmc'] == 1


def member(kind, identity='L'):
    return Member(identity, 'object', owner='Ada', zone='library', token=False, resolution={'type_line': kind})


LAND = member('Basic Land — Forest')
OTHER = member('Creature', 'C')


def check(graph, rule, card, *, elected: bool | None = False, spent=None, **changes):
    chosen = (card,) if card else ()
    ids = (card.identity,) if card else ()
    mana = changes.pop('mana', '{1}{B}{B}{G}' if elected else '{G}')
    price = SelectedCost(base_mana=mana, modes=(), additional=())
    args = {
        'identity': 'cast',
        'elected': elected,
        'ordinary': True,
        'controller': 'Ada',
        'selected': chosen,
        'payment': (price, CastPaymentTotal('cast', '0', 'Ada', spent if spent is not None else 4 if elected else 1)),
        'revealed': () if elected else ids,
        'moved': ids,
    }
    action = changes.pop('action', None) or proposal()
    return rule.check(graph, action, **(args | changes))


def test_both_deletions_need_one_election_and_the_same_cast():
    graph = deck(study(), study())
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    assert check(graph, rule, OTHER, elected=True, spent=5, increase=1, mana='{2}{B}{B}{G}') is True
    assert check(graph, rule, OTHER, elected=True, revealed=('C',)) is False
    assert check(graph, rule, OTHER, elected=True, waived=True) is False
    assert check(graph, rule, OTHER, elected=False, spent=4, increase=3, mana='{3}{G}', revealed=()) is False
    assert check(graph, rule, OTHER, elected=True, spent=1) is False
    assert check(graph, rule, OTHER, elected=True, ordinary=False) is False
    assert check(graph, rule, OTHER, elected=True, payment=None) is None
    assert check(graph, rule, OTHER, elected=None, spent=4, revealed=()) is None
    for wrong in [('second', '0', 'Ada'), ('cast', '1', 'Ada'), ('cast', '0', 'Bob')]:
        assert (
            check(graph, rule, OTHER, elected=True, payment=(rule.price(elected=True), CastPaymentTotal(*wrong, 4)))
            is False
        )
    missing = replace(graph, abilities=tuple(e for e in graph.abilities if e is not rule.edge))
    assert not missing.discover_regulations(proposal()) and missing.discover_regulations(proposal('1'))
    assert check(missing, rule, OTHER, elected=True) is None
    assert check(graph, rule, OTHER, elected=True) is True


def test_declining_a_quality_find_keeps_search_but_a_find_requires_reveal():
    graph = deck(study())
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    assert check(graph, rule, LAND) is True
    assert check(graph, rule, member('Land — Forest')) is False
    assert check(graph, rule, LAND, revealed=()) is False
    assert check(graph, rule, LAND, moved=('different',)) is False
    assert check(graph, rule, LAND, revealed=('different',)) is False
    assert check(graph, rule, replace(LAND, resolution=None)) is None
    assert check(graph, rule, None, pool=CandidatePool((LAND,), complete=True)) is True
    assert check(graph, rule, None, elected=True, pool=CandidatePool((OTHER,))) is False
    assert check(graph, rule, None, elected=True, pool=CandidatePool(())) is None
    assert check(graph, rule, None, elected=True, pool=CandidatePool((), complete=True)) is True
    assert check(graph, rule, OTHER, elected=True, pool=CandidatePool((LAND,), complete=True)) is False
    for elected in (True, False):
        assert check(graph, rule, LAND, elected=elected, selected=(LAND, OTHER)) is False
        assert check(graph, rule, replace(LAND, owner='Bob'), elected=elected) is False
        assert check(graph, rule, replace(LAND, zone='hand'), elected=elected) is False
        assert check(graph, rule, replace(LAND, token=True), elected=elected) is False
        assert check(graph, rule, replace(LAND, owner=None), elected=elected) is None
    assert check(graph, rule, LAND) is True


def test_different_filter_price_and_result_name():
    graph = deck(study('creature', 't:creature', '{2}{U}', 'different'))
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    assert check(graph, rule, OTHER) is True
    assert check(graph, rule, LAND) is False
    assert check(graph, rule, LAND, elected=True, spent=3, mana='{2}{U}') is True


@pytest.mark.parametrize('change', ['partial', 'swap', 'optional', 'unrestricted', 'wrong-holder', 'extra'])
def test_incomplete_or_crossed_deletions_cannot_license_a_price(change):
    source, doc = study()
    wire = doc.model_dump(by_alias=True)
    search, reveal, _, _ = wire['abilities'][0]['effects']
    if change == 'partial':
        reveal['conditions'].clear()
    elif change == 'swap':
        search['conditions'][0], reveal['conditions'][0] = reveal['conditions'][0], search['conditions'][0]
    elif change == 'optional':
        reveal['optional'] = True
    elif change == 'unrestricted':
        search['found']['fragment'] = ''
    elif change == 'wrong-holder':
        source['oracle_text'] = source['oracle_text'].replace('\n', '\n//\n')
        wire['abilities'][0]['line'] = 3
        wire['ignored'].append(2)
    else:
        source['oracle_text'] += ' [Other.]'
    graph = deck((source, Extraction.model_validate(wire)))
    assert graph.gaps and not graph.discover_regulations(proposal())
    (keyword,) = graph.traverse().with_property('cleave')
    assert keyword.keyword_rule == 'cleave' and keyword.payment_id is None
    assert graph.select(Selector(0, 'library-shuffled'))
    assert deck(study()).discover_regulations(proposal())


def test_receipts_do_not_override_actual_pool_holder_or_selected_price():
    graph = deck(study())
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    assert check(graph, rule, OTHER, elected=True, mana='{1}{R}{R}{G}') is False
    assert check(graph, rule, LAND, elected=False, waived=True, mana='{0}', spent=0) is True
    assert check(graph, rule, LAND, elected=True, timing=False) is False
    assert check(graph, rule, LAND, elected=True, timing=None) is None
    assert check(graph, rule, LAND, elected=True, identity='') is None
    assert check(graph, rule, replace(LAND, owner='Bob'), controller='Bob') is True
    assert check(graph, rule, LAND, controller='Bob') is False
    assert check(graph, rule, LAND, pool=CandidatePool((replace(LAND, owner='Bob'),), complete=True)) is False
    assert check(graph, rule, LAND, pool=CandidatePool((replace(LAND, resolution=OTHER.resolution),))) is False
    assert check(graph, rule, OTHER, elected=True, pool=CandidatePool((OTHER,), complete=True)) is True
    assert check(graph, replace(rule, mana='{0}'), LAND, mana='{0}', spent=0) is None
    for edge in (rule.search, rule.reveal, rule.move):
        missing = replace(graph, abilities=tuple(e for e in graph.abilities if e is not edge))
        assert check(missing, rule, LAND) is None
    assert check(deck(study()), rule, LAND) is None
    assert check(graph, rule, LAND) is True


def test_an_unbracketed_quality_survives_a_different_cleave_election():
    source, doc = study('artifact', 't:artifact', '{2}{U}', 'pick')
    source['oracle_text'] = source['oracle_text'].replace('[artifact]', 'artifact')
    doc.abilities[0].effects[0].conditions.clear()
    graph = deck((source, doc))
    assert not graph.gaps
    (rule,) = graph.discover_regulations(proposal())
    stone = member('Artifact')
    assert check(graph, rule, stone, elected=True, mana='{2}{U}', spent=3) is True
    assert check(graph, rule, LAND, elected=True, mana='{2}{U}', spent=3) is False
    assert check(graph, rule, None, elected=True, mana='{2}{U}', spent=3, pool=CandidatePool((stone,))) is True
    assert check(graph, rule, stone, revealed=()) is False


def test_an_additional_cost_survives_selection_but_needs_its_own_evidence():
    from pipeline.transforms.strategy.token_rules import Cost

    source, doc = study()
    source['oracle_text'] = source['oracle_text'].replace(
        '\n', '\nAs an additional cost to cast this spell, sacrifice a land.\n'
    )
    extra = Cost(sacrifice='t:land')
    wire = doc.model_dump(by_alias=True)
    spell = wire['abilities'][0]
    spell['line'] = 3
    spell['additional'] = {
        'id': 'price',
        'line': 2,
        'cost': extra.model_dump(),
        'optional': False,
        'sacrifice_guards': [],
    }
    graph = deck((source, Extraction.model_validate(wire)))
    assert not graph.gaps
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    assert rule.price(elected=False).additional == rule.price(elected=True).additional == (extra,)
    assert check(graph, rule, OTHER, elected=True) is False
    paid = rule.price(elected=True), CastPaymentTotal('cast', '0', 'Ada', 4)
    assert check(graph, rule, OTHER, elected=True, payment=paid) is None
    from pipeline.transforms.strategy.event_evidence import Observation

    (component,) = graph.payment_components
    assert component.output
    facts = {'object': 'forest', 'object_controller': 'you', 'actor': 'you', 'cast_id': 'cast', 'caster': 'Ada'}
    offer = Observation(component.output.event, facts, {'forest': {'type_line': 'Land'}}, producer_key=component.key)
    assert check(graph, rule, OTHER, elected=True, payment=paid, extras=(offer,)) is True
    wrong = replace(offer, facts=dict(facts, cast_id='other'))
    assert check(graph, rule, OTHER, elected=True, payment=paid, extras=(wrong,)) is False
    assert check(graph, rule, OTHER, elected=True, payment=paid, extras=(offer, offer)) is False


def test_no_find_still_reaches_the_search_listener_without_loosening_the_object_port():
    from pipeline.transforms.strategy.event_evidence import Observation

    graph = deck(study(), watcher('search-library', subject='player', destination=None))
    (search,) = graph.select(Selector(0, 'search-library'))
    interaction = observe(graph, Selector(0, 'search-library'), Selector(1, 'draw-a-card'), participant='you')
    assert interaction.status == 'supported' and len(interaction.witnesses) == 1
    assert LAND.resolution is not None
    for owner, expected in [('you', True), ('opponent', False), (None, None), ('you', True)]:
        facts = {'actor': 'you', 'object': 'L', 'origin': 'library', 'object_owner': owner, 'token': False}
        pending = Observation('search-library', facts, {}, resolution={'L': LAND.resolution})
        assert graph.bind_pending(search, pending)[0] is expected


@pytest.mark.parametrize('waived', [False, True])
def test_spending_ban_uses_the_receipt_on_this_cast_including_zero(waived):
    from pipeline.transforms.strategy.tests.test_wc_cast_routes import RULE
    from pipeline.transforms.strategy.tests.test_wc_regulate_routes import issuer, source

    ban = issuer('Limit', "Players can't spend mana to cast spells.", dict(RULE, eligibility=None))
    graph = deck(study(), ban)
    action = proposal()
    (rule,) = [r for r in graph.discover_regulations(action) if isinstance(r, Cleave)]
    (restriction,) = graph.regulations_for(action)
    price = rule.price(elected=False, waived=waived)
    receipt = CastPaymentTotal('cast', '0', 'Ada', 0 if waived else 1)

    def attempt(active, payment):
        decision = restriction.bind(graph, action, source(restriction, active=active))
        return check(graph, rule, LAND, action=action, decisions=[decision], waived=waived, payment=payment)

    assert attempt(False, (price, receipt)) is True
    assert attempt(True, None) is None
    assert attempt(True, (price, replace(receipt, mana_spent=None))) is None
    assert attempt(True, (price, replace(receipt, caster='Bob'))) is False
    assert attempt(True, (price, receipt)) is waived
    assert attempt(False, (price, receipt)) is True


def test_relative_labels_do_not_identify_the_caster_or_library_owner():
    graph = deck(study())
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    for label in ('opponent', 'player', 'either', 'you'):
        assert check(graph, rule, replace(LAND, owner=label), controller=label) is None
        action = proposal().model_copy(update={'actor': label, 'origin_player': label})
        payment = rule.price(elected=False), CastPaymentTotal('cast', '0', label, 1)
        assert check(graph, rule, LAND, action=action, payment=payment) is None
    assert check(graph, rule, LAND, action=proposal().model_copy(update={'origin_player': 'Bob'})) is False
    assert check(graph, rule, LAND, action=proposal().model_copy(update={'origin_player': None})) is None
    assert check(graph, rule, LAND) is True


def test_compiled_brackets_survive_removed_display_text_without_becoming_transferable():
    graph = deck(study(), study())
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    assert check(graph, rule, OTHER, elected=True) is True
    stripped = replace(graph, abilities=tuple(replace(e, conditions=()) for e in graph.abilities))
    (clean,) = stripped.discover_regulations(proposal())
    assert isinstance(clean, Cleave)
    assert check(stripped, clean, OTHER, elected=True) is True
    assert check(stripped, clean, OTHER, elected=False) is False
    assert check(stripped, clean, LAND, elected=True, revealed=(LAND.identity,)) is False
    assert clean.edge.bracketed == (clean.search.key, clean.reveal.key)
    # A matching branch name on the other copy cannot supply this permission.
    foreign = tuple((1, line, branch) for _, line, branch in clean.edge.bracketed)
    changed = replace(
        stripped,
        abilities=tuple(replace(e, bracketed=foreign) if e is clean.edge else e for e in stripped.abilities),
    )
    assert not changed.discover_regulations(proposal())


def test_display_text_cannot_introduce_an_extra_cleave_omission():
    source, doc = study()
    source['oracle_text'] = source['oracle_text'].replace('[basic land]', 'basic land')
    doc.abilities[0].effects[0].conditions.clear()
    graph = deck((source, doc))
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    changed = replace(
        graph,
        abilities=tuple(replace(e, conditions=('[basic land]',)) if e is rule.search else e for e in graph.abilities),
    )
    (display,) = changed.discover_regulations(proposal())
    assert isinstance(display, Cleave)
    assert check(changed, display, OTHER, elected=True) is False
    assert check(changed, display, LAND, elected=True) is True
