"""Chapter grants need an admitted supplier. A later chapter owns its own evidence."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import participant_assignments as pa
from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, RESULT, card, packet, ref
from pipeline.transforms.strategy.tests.test_chapter_and_face import chapter
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_direct_tokens import direct
from pipeline.transforms.strategy.tests.test_population_quantities import SIZE, member, slot


@pytest.fixture(autouse=True)
def direct_builder(monkeypatch):
    direct(monkeypatch)


def crossing(graph, edge, before, after, holder=None):
    facts = RestrictionFacts(edge.source_id, holder or edge.object_id, lore_before=before, lore_after=after)
    return graph.check_restrictions(edge, facts).at_trigger


@pytest.mark.parametrize('citation', ['issuer', 'grant', 'both'])
def test_use_before_issuer_still_requires_the_exact_chapter(citation):
    source, issuer, use, _ = chapter()
    issuer['conditions'] = [] if citation == 'grant' else ['II']
    issuer['effects'][0].update(conditions=[] if citation == 'issuer' else ['II'], optional=False)
    use['conditions'] = []
    result = deck((source, packet(use, issuer)))
    assert not result.gaps
    (grant,) = result.select(Selector(0, 'ability-granted'))
    (pay,) = result.select(Selector(0, 'became-tapped'))
    (mana,) = result.select(Selector(0, 'mana-produced'))
    assert pay.payment_id == mana.payment_id != grant.action_id
    for edge in pay, mana:
        assert edge.granted_by == grant.key and result.requires(edge) == (grant,)
        assert edge.occurrence == 2 and edge.source_clause == use['source_clause']
    assert crossing(result, grant, 1, 2) is True
    assert crossing(result, grant, 2, 3) is False
    assert crossing(result, grant, 0, 2, 'other') is False
    assert crossing(result, grant, None, 2) is None


@pytest.mark.parametrize('fault', ['conflict', 'missing', 'optional', 'different holder', 'different supplier'])
def test_a_quotation_is_not_authority_to_act(fault):
    source, issuer, use, _ = chapter()
    grant = issuer['effects'][0]
    if fault == 'conflict':
        grant['conditions'] = ['III']
    elif fault == 'missing':
        issuer['conditions'] = []
    elif fault == 'optional':
        use['effects'][0]['optional'] = True
    elif fault == 'different holder':
        grant['subject'] = ref('self', via='equipped')
    else:
        grant['granted_ability'] = 'other'
    graph = deck((source, packet(issuer, use)))
    assert graph.gaps and not graph.select(Selector(0, kind='activated'))


def spirit(snapshot):
    source, issuer, use, tokens = chapter(token=True)
    ability = tokens[0]['token']['abilities'][0]
    group = slot('t:creature')
    group['eligible']['snapshot'] = snapshot
    ability['targets'] = [group]
    ability['effects'][0].update(
        optional=False,
        conditions=['for each creature you control'],
        delta={'power': 1, 'toughness': 1, 'per': SIZE},
    )
    return source, issuer, use, tokens


@pytest.mark.parametrize('snapshot', ['objects', 'resolution'])
def test_continuous_token_quantity_requires_holder_and_current_population(snapshot):
    source, issuer, use, tokens = spirit(snapshot)
    graph = deck((source, packet(issuer, use, tokens=tokens)), (card('Ally', 'Creature'), packet()))
    assert not graph.gaps
    (maker,) = graph.select(Selector(0, 'token-created'))
    (child,) = graph.select(Selector(0, 'power-toughness-changed', holder=maker.key))
    assert maker.quantity == 1 and child.object_id != maker.object_id
    assert graph.population_value(child).amount is None
    holder = member(child.object_id, 'Creature — Spirit')
    ally = replace(member('ally', 'Creature'), position=1)

    def count(*members, complete=True):
        facts = pa.Population(child, 'team', 'a', 'resolution', pa.CandidatePool(members, complete))
        return graph.population_value(child, facts, actor='a')

    assert count(ally).amount is None
    assert count(holder, ally, complete=False).amount is None
    assert count(holder, replace(ally, resolution=None)).amount is None
    assert count(holder, replace(ally, controller='b')).members == (child.object_id,)
    assert count(holder, replace(ally, resolution={'type_line': 'Land'})).amount == (
        None if snapshot == 'objects' else 1
    )
    with pytest.raises(ValueError):
        count(replace(holder, controller='b'), ally)
    with pytest.raises(ValueError):
        count(replace(holder, token=False), ally)
    proof = count(holder, ally)
    assert proof.members == (child.object_id, 'ally')
    assert (proof.amount, proof.power, proof.toughness) == (2, 2, 2)


@pytest.mark.parametrize('fault', ['quantity', 'not token', 'stat', 'type', 'controller', 'optional', 'missing count'])
def test_a_scale_citation_cannot_supply_missing_or_conflicting_token_evidence(fault):
    source, issuer, use, tokens = spirit('resolution')
    ability = tokens[0]['token']['abilities'][0]
    change = ability['effects'][0]
    create = use['effects'][0]
    if fault == 'quantity':
        create['quantity'] = None
    elif fault == 'not token':
        create['subject']['token'] = False
    elif fault == 'stat':
        change['delta']['power'] = 2
    elif fault == 'type':
        ability['targets'][0]['eligible']['fragment'] = 't:land'
    elif fault == 'controller':
        ability['targets'][0]['eligible']['controller'] = None
    elif fault == 'optional':
        change['optional'] = True
    else:
        change['delta']['per'] = None
    result = deck((source, packet(issuer, use, tokens=tokens)))
    assert result.gaps and not result.select(Selector(0, 'power-toughness-changed'))


def search_chapter():
    _, issuer, _, _ = chapter()
    source = card(
        'Archive',
        'Enchantment — Saga',
        'III — Search your library for an artifact card with mana cost {0} or {1}, '
        'put it onto the battlefield, then shuffle.',
    )
    find = dict(
        RESULT,
        event='search-library',
        subject=ref('you'),
        library_owner=ref('you'),
        found=dict(
            OBJ, fragment='t:artifact (mana={0} or mana={1})', zone='library', token=False, snapshot='resolution'
        ),
        maximum=1,
        result_id='find',
    )
    enter = dict(
        RESULT, event='artifact-enters', tapped=None, subject=ref('find', 'found'), after=[ref('find', 'action')]
    )
    shuffle = dict(RESULT, event='library-shuffled', subject=ref('you'))
    issuer.update(conditions=['III'], moves_library=True, effects=[find, enter, shuffle])
    return source, issuer


def test_later_chapter_requires_its_own_crossing_and_resolution_cost():
    source, issuer = search_chapter()
    graph = deck((source, packet(issuer)))
    assert not graph.gaps
    (find,) = graph.select(Selector(0, 'search-library'))
    (enter,) = graph.select(Selector(0, 'artifact-enters'))
    (shuffle,) = graph.select(Selector(0, 'library-shuffled'))
    assert graph.dependency_roles(enter)['subject'] == (find,)
    for edge in find, enter, shuffle:
        assert crossing(graph, edge, 0, 2) is False
        assert crossing(graph, edge, 3, 4) is False
        assert crossing(graph, edge, 2, 3, 'other') is False
        assert crossing(graph, edge, 2, None) is None
        assert crossing(graph, edge, 2, 3) is True

    def check(cost, kind='Artifact', *, current=True):
        present = {'r': {'type_line': kind, 'mana_cost': cost}}
        obs = Observation(
            'search-library',
            {'actor': 'you', 'object': 'r', 'source': find.object_id, 'origin': 'library', 'token': False},
            {'r': {'type_line': 'Artifact', 'mana_cost': '{1}'}},
            resolution=present if current else None,
        )
        assert find.output
        return obs.check(find.output, holder=find.object_id, producer=True)

    assert check('{1}') is True
    assert check('') is False
    assert check('{0}') is True
    assert check('{W}') is False
    assert check('{1}', 'Land') is False
    assert check(None) is None
    assert check('{1}', current=False) is None
    assert check('{1}') is True


def test_repeating_the_modifier_cannot_turn_an_unbound_population_into_a_constant():
    source, issuer, use, tokens = spirit('resolution')
    token = tokens[0]['token']
    ability = token['abilities'][0]
    change = ability['effects'][0]
    change['conditions'] = token['lines']
    change['delta']['per'] = None
    del ability['targets']
    result = deck((source, packet(issuer, use, tokens=tokens)))
    assert result.gaps and not result.select(Selector(0, 'power-toughness-changed'))


@pytest.mark.parametrize('fault', ['wrong numeral', 'wrong holder', 'wrong counter'])
def test_bad_search_chapter_cannot_disable_an_independent_grant(fault):
    source, issuer, use, _ = chapter()
    search_source, search = search_chapter()
    source['oracle_text'] += '\n' + search_source['oracle_text']
    search['line'] = 2

    def build():
        graph = deck((source, packet(use, search, issuer)))
        (grant,) = graph.select(Selector(0, 'ability-granted'))
        (mana,) = graph.select(Selector(0, 'mana-produced'))
        assert graph.requires(mana) == (grant,)
        assert crossing(graph, grant, 1, 2) is True
        return graph

    good = build()
    assert not good.gaps
    (find,) = good.select(Selector(0, 'search-library'))
    assert crossing(good, find, 1, 2) is False
    if fault == 'wrong numeral':
        search['conditions'] = ['II']
    elif fault == 'wrong holder':
        search['triggers'][0]['match']['subject'] = 'other'
    else:
        search['triggers'][0]['match']['guards'][0]['condition'] = 'event.counter_kind == "charge"'
    bad = build()
    assert bad.gaps and not bad.select(Selector(0, 'search-library'))
    _, search = search_chapter()
    search['line'] = 2
    restored = build()
    (find,) = restored.select(Selector(0, 'search-library'))
    assert not restored.gaps and crossing(restored, find, 2, 3) is True


@pytest.mark.parametrize('conditions', [[], ['III']])
@pytest.mark.parametrize('extra', ['', ' && event.counter_count >= 4'])
def test_chapter_crossing_keeps_the_authored_actor_and_predicate(conditions, extra):
    source, issuer = search_chapter()
    issuer['conditions'] = conditions
    placement = issuer['triggers'][0]['match']
    placement['actor'] = 'you'
    placement['guards'][0]['condition'] = '"lore" == event.counter_kind' + extra
    graph = deck((source, packet(issuer)))
    assert not graph.gaps
    (find,) = graph.select(Selector(0, 'search-library'))
    assert crossing(graph, find, 2, 3) is True
    assert crossing(graph, find, 3, 4) is False
    assert crossing(graph, find, 2, None) is None

    def placed(**changes):
        assert find.trigger
        facts = {'actor': 'you', 'object': find.object_id, 'counter_kind': 'lore', 'counter_count': 4}
        return Observation('counter-placed', facts | changes, {}).check(find.trigger, holder=find.object_id)

    assert placed() is True
    assert placed(actor='opponent') is False
    assert placed(counter_kind='charge') is False
    assert placed(object='other') is False
    assert placed(counter_count=3) is (not extra)
    assert placed(counter_count=None) is (None if extra else True)
    assert placed() is True


@pytest.mark.parametrize('conditions', [[], ['III']])
@pytest.mark.parametrize(
    'fault', ['conflict', 'result', 'wrong holder', 'placer', 'optional lore', 'unrelated guard', 'two kinds']
)
def test_chapter_requires_unambiguous_lore_even_without_a_repeated_numeral(conditions, fault):
    source, issuer = search_chapter()
    issuer['conditions'] = conditions
    placement = issuer['triggers'][0]['match']
    if fault == 'conflict':
        issuer['conditions'] = [*conditions, 'II']
    elif fault == 'result':
        issuer['effects'][0]['conditions'] = ['II']
    elif fault == 'placer':
        issuer['triggers'][0]['role'] = 'placer'
    elif fault == 'two kinds':
        guard = placement['guards'][0]
        placement['guards'].append(dict(guard, condition='event.counter_kind == "charge"'))
    elif fault == 'wrong holder':
        placement['subject'] = 'other'
    elif fault == 'optional lore':
        placement['guards'][0]['condition'] = 'event.counter_kind == "lore" || event.counter_count >= 4'
    else:
        placement['guards'][0]['condition'] = 'event.counter_count >= 4'
    graph = deck((source, packet(issuer)))
    assert graph.gaps and not graph.select(Selector(0, 'search-library'))


def test_occurrence_number_is_an_additional_constraint_not_a_chapter_crossing():
    source, issuer = search_chapter()
    issuer['conditions'] = []
    issuer['triggers'][0]['match']['ordinal'] = 3
    graph = deck((source, packet(issuer)))
    assert not graph.gaps
    (find,) = graph.select(Selector(0, 'search-library'))
    assert find.trigger
    facts = {'actor': 'you', 'object': find.object_id, 'counter_kind': 'lore'}
    for ordinal, expected in [(3, True), (2, False), (None, None), (3, True)]:
        placed = Observation('counter-placed', dict(facts, ordinal=ordinal), {})
        assert placed.check(find.trigger, holder=find.object_id) is expected
    assert crossing(graph, find, 3, 4) is False
    assert crossing(graph, find, 0, 4) is True


@pytest.mark.parametrize('conditions', [[], ['III']])
def test_chapter_symbol_supplies_lore_when_the_holder_placement_omits_the_redundant_kind(conditions):
    """The symbol supplies both the kind and the threshold, even on an abbreviated source."""
    source, issuer = search_chapter()
    issuer['conditions'] = conditions
    placement = issuer['triggers'][0]['match']
    guards = placement['guards']
    for supplied in (guards, [], guards):
        placement['guards'] = supplied
        graph = deck((source, packet(issuer)))
        assert not graph.gaps
        (find,) = graph.select(Selector(0, 'search-library'))
        assert find.trigger
        for kind, expected in [('lore', True), ('charge', False), (None, None), ('lore', True)]:
            facts = {'actor': 'you', 'object': find.object_id, 'counter_kind': kind}
            counter = Observation('counter-placed', facts, {})
            assert counter.check(find.trigger, holder=find.object_id) is expected
        assert crossing(graph, find, 2, 3) is True
        assert crossing(graph, find, 3, 4) is False
        assert crossing(graph, find, None, 3) is None
