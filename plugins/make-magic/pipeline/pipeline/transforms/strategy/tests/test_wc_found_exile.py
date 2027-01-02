"""A card found at resolution can supply only its own immediate exile."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import immediate_exile
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.provision_regulation import CastRule
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_immediate_exile import issuer, route, use


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def draft(*, explicit=False, cited=True):
    """Vary the evidence independently of the typed selection and price."""
    owner, doc = issuer()
    data = doc.model_dump(mode='json', by_alias=True)
    find, exile, _, offer, hand = data['abilities'][0]['effects']
    find['found'].update(snapshot='resolution', controller='you')
    if not explicit:
        exile['after'] = []
    if cited:
        exile['conditions'] = ['exile it face down,']
        offer['conditions'] = ['if its mana value is 3 or less.', 'If this spell was bargained,']
        hand['conditions'] = ['if it was not cast this way']
        hand['subject'] = ref('away', 'subject')
    return owner, data


@pytest.mark.parametrize(('explicit', 'cited'), [(False, False), (False, True), (True, True)])
def test_resolution_find_supplies_both_the_card_and_the_required_operation(explicit, cited):
    owner, data = draft(explicit=explicit, cited=cited)
    doc = Extraction.model_validate(data)
    graph = deck((owner, doc))
    assert not graph.gaps
    (grant,) = graph.regulations
    search, exile, shuffle, hand = [
        graph.select(Selector(0, event))[0]
        for event in ('search-library', 'card-exiled', 'library-shuffled', 'card-moved-from-exile')
    ]
    assert graph.dependency_roles(exile) == {'subject': (search,), 'after': (search,)}
    assert graph.requires(exile) == (search,)
    assert graph.requires(hand) == graph.requires(grant.edge) == (exile,)
    assert not graph.dependencies(shuffle) and not graph.dependencies(search)
    assert search.output and search.output.snapshot == 'resolution' and not search.output.destination
    assert exile.output and exile.output.origin == 'library'
    assert exile.printed_result and bool(exile.printed_result.after) is explicit
    assert doc.model_dump(mode='json', by_alias=True) == data
    for index, edge in [(1, exile), (3, grant.edge), (4, hand)]:
        assert edge.conditions == tuple(data['abilities'][0]['effects'][index]['conditions'])


def test_cited_conditions_remain_executable_on_the_same_private_card():
    owner, data = draft()
    rule = data['abilities'][0]['effects'][3]['provision']
    rule['eligibility'] += ' && permanent_spell'

    def build(kind, value):
        subject = dict(card('Candidate', kind, mana_cost=f'{{{value}}}'), cmc=value)
        return deck((owner, Extraction.model_validate(data)), (subject, packet()))

    for kind, value, eligible in [('Creature', 3, True), ('Creature', 4, False), ('Instant', 3, False)]:
        graph = build(kind, value)
        assert not graph.gaps
        window, member, price = route(graph, value, kind == 'Creature')
        decision = window.decision
        assert member.exiled and member.exiled.observed and member.exiled.observed.facts['face_down'] is True
        result = use(graph, window, member, price)
        assert (result.cast is price.receipt) is eligible
        assert (immediate_exile.fallback(graph, decision, member, result) is None) is eligible
        for changed in [replace(member, bargained=False), replace(member, viewer='another')]:
            refused = use(graph, window, changed, price)
            assert refused.possible is False
            returned = immediate_exile.fallback(graph, decision, changed, refused)
            assert returned and returned.facts['object'] == 'k' and returned.facts['destination'] == 'hand'
        for changed in [replace(member, found=None), replace(member, nonempty=False), replace(member, exiled=None)]:
            missing = use(graph, window, changed, price)
            assert not missing.cast and not immediate_exile.fallback(graph, decision, changed, missing)


@pytest.mark.parametrize('wrong', [False, True])
def test_a_subject_without_the_same_success_dependency_cannot_supply_the_consumer(wrong):
    graph = deck(issuer(), (dict(card('Candidate', 'Creature', mana_cost='{3}'), cmc=3), packet()))
    (move,) = graph.select(Selector(0, 'card-exiled'))
    (shuffle,) = graph.select(Selector(0, 'library-shuffled'))
    broken = replace(move, after=(shuffle.branch,) if wrong else ())
    view = replace(graph, abilities=tuple(broken if edge is move else edge for edge in graph.abilities))
    window, member, price = route(view)
    assert member.exiled is None
    assert use(view, window, member, price).possible is None
    assert route(graph)[1].exiled is not None


def test_another_search_with_the_same_graph_key_cannot_supply_the_offer():
    owner, data = draft()
    graph = deck((owner, Extraction.model_validate(data)), (dict(card('Body', 'Creature'), cmc=3), packet()))
    (search,) = graph.select(Selector(0, 'search-library'))
    effects = data['abilities'][0]['effects']
    effects[0]['result_id'] = 'other'
    effects[1]['subject'] = ref('other', 'found')
    (other,) = deck((owner, Extraction.model_validate(data))).select(Selector(0, 'search-library'))
    assert search.key == other.key and search.source_id == other.source_id
    view = replace(graph, abilities=tuple(other if edge is search else edge for edge in graph.abilities))
    assert route(view)[1].exiled is None
    assert route(graph)[1].exiled is not None


@pytest.mark.parametrize(
    'change',
    [
        'wrong search',
        'ambiguous',
        'duplicate',
        'late',
        'alternative',
        'wrong role',
        'other snapshot',
        'optional',
        'extra movement',
        'missing offer success',
        'missing fallback success',
    ],
)
def test_implicit_search_requires_an_unambiguous_resolution_route(change):
    owner, data = draft()
    effects = data['abilities'][0]['effects']
    find, exile, _, grant, hand = effects
    if change == 'wrong search':
        effects.insert(1, dict(find, result_id='other'))
        exile['after'] = [ref('other', 'action')]
    elif change == 'ambiguous':
        effects.insert(1, dict(find, result_id='other'))
    elif change == 'duplicate':
        effects.insert(1, find)
    elif change == 'late':
        effects[0], effects[1] = exile, find
    elif change == 'alternative':
        exile['subject'] = ref(['find', 'other'], 'found')
    elif change == 'wrong role':
        exile['subject'] = ref('find', 'subject')
    elif change == 'other snapshot':
        find['found']['snapshot'] = 'objects'
    elif change == 'optional':
        find['optional'] = True
    elif change == 'extra movement':
        effects.insert(2, dict(exile, result_id='other'))
    elif change == 'missing offer success':
        grant['after'] = []
    else:
        hand['after'] = []
    graph = deck((owner, Extraction.model_validate(data)))
    assert graph.gaps and not graph.regulations


@pytest.mark.parametrize('index', [0, 1, 3, 4])
def test_a_real_independent_condition_cannot_hide_among_route_citations(index):
    owner, data = draft()
    condition = 'if you control an artifact'
    data['abilities'][0]['effects'][index]['conditions'].append(condition)
    owner['oracle_text'] += f' Draw a card {condition}.'
    graph = deck((owner, Extraction.model_validate(data)))
    assert graph.gaps and not graph.regulations


@pytest.mark.parametrize('extra', ['shared condition', 'second exile', 'repeated quote', 'different instruction'])
def test_an_explicit_search_dependency_does_not_disambiguate_other_evidence(extra):
    owner, data = draft(explicit=True)
    action = data['abilities'][0]
    effects = action['effects']
    if extra == 'shared condition':
        action['conditions'] = ['If this spell was bargained']
    elif extra == 'second exile':
        effects.insert(2, dict(effects[1], result_id='second'))
    elif extra == 'repeated quote':
        owner['oracle_text'] += ' Search your library for a card, exile it face down, then shuffle.'
    else:
        owner['oracle_text'] = owner['oracle_text'].replace('if it was not cast', 'if it was cast')
        owner['oracle_text'] += ' Draw a card if it was not cast this way.'
    graph = deck((owner, Extraction.model_validate(data)))
    assert graph.gaps and not graph.regulations


def test_a_found_card_still_has_to_pass_its_own_guard():
    owner, data = draft()
    found = data['abilities'][0]['effects'][0]['found']
    found['guards'] = [{'fragment': 't:instant', 'condition': None, 'snapshot': 'resolution', 'slot': 'object'}]
    for kind, eligible in [('Creature', False), ('Instant', True)]:
        subject = dict(card('Candidate', kind, mana_cost='{3}'), cmc=3)
        graph = deck((owner, Extraction.model_validate(data)), (subject, packet()))
        assert not graph.gaps
        window, member, price = route(graph, 3, kind == 'Creature')
        assert (member.exiled is not None) is eligible
        assert (use(graph, window, member, price).cast is price.receipt) is eligible


@pytest.mark.parametrize(('snapshot', 'explicit'), [('objects', True), ('resolution', True), ('resolution', False)])
def test_search_uses_the_declared_snapshot_when_eligibility_changes(snapshot, explicit):
    owner, data = draft(explicit=explicit, cited=False)
    owner['oracle_text'] = owner['oracle_text'].replace('for a card', 'for a creature card')
    data['abilities'][0]['effects'][0]['found'].update(snapshot=snapshot, fragment='t:creature')
    graph = deck((owner, Extraction.model_validate(data)))
    (search,) = graph.select(Selector(0, 'search-library'))
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    assert graph.requires(exile) == (search,)
    facts = {'object': 'k', 'actor': 'you', 'object_owner': 'you', 'origin': 'library', 'token': False}
    creature, instant = {'k': {'type_line': 'Creature'}}, {'k': {'type_line': 'Instant'}}
    for old, current, eligible in [(creature, instant, 'objects'), (instant, creature, 'resolution')]:
        pending = Observation('search-library', facts, old, current)
        assert graph.bind_pending(search, pending)[0] is (snapshot == eligible)


@pytest.mark.parametrize(
    ('citation', 'covered'),
    [
        ('if the spell has mana value 3 or less.', True),
        ('if you control an artifact and its mana value is 3 or less.', False),
        ('if you control a creature with mana value 3 or less.', False),
        ('if an opponent controls a creature with mana value 3 or less.', False),
    ],
)
def test_the_cast_clause_owns_only_conditions_on_the_offered_spell(citation, covered):
    owner, data = draft()
    grant = data['abilities'][0]['effects'][3]
    rule = grant['provision']
    original = grant['conditions'][0]
    owner['oracle_text'] = owner['oracle_text'].replace(original, citation)
    rule['clause'] = rule['clause'].replace(original, citation)
    grant['conditions'][0] = citation
    rule['eligibility'] = 'mana_value <= 3 && controller == actor && permanent_spell'
    graph = deck((owner, Extraction.model_validate(data)))
    if not covered:
        assert graph.gaps and not graph.regulations
        return
    assert not graph.gaps
    (offer,) = graph.regulations
    assert offer.edge.conditions == tuple(grant['conditions'])
    assert isinstance(offer.rule, CastRule)
    assert offer.rule.eligibility == rule['eligibility']


@pytest.mark.parametrize('index', [1, 3, 4])
def test_a_prefix_of_a_longer_condition_cannot_substitute_for_the_whole_restriction(index):
    owner, data = draft()
    effect = data['abilities'][0]['effects'][index]
    quote = effect['conditions'][0].rstrip(',.')
    effect['conditions'][0] = quote
    longer = quote + ' and you control an artifact'
    owner['oracle_text'] = owner['oracle_text'].replace(quote, longer)
    if index == 3:
        provision = effect['provision']
        provision['clause'] = provision['clause'].replace(quote, longer)
    graph = deck((owner, Extraction.model_validate(data)))
    assert graph.gaps and not graph.regulations


@pytest.mark.parametrize(
    'weaken',
    ['visibility', 'payment', 'no limit', 'disjunction', 'false citation', 'foreign citation'],
)
def test_route_citations_cannot_replace_or_contradict_their_checks(weaken):
    owner, data = draft(explicit=True)
    _, exile, _, grant, hand = data['abilities'][0]['effects']
    rule = grant['provision']
    binding = rule['consequence']['binding']
    if weaken == 'visibility':
        binding['face_down'] = False
    elif weaken == 'payment':
        binding['payment'] = None
    elif weaken == 'no limit':
        rule['eligibility'] = 'actor == controller'
    elif weaken == 'disjunction':
        rule['eligibility'] = 'actor == controller || mana_value <= 3'
    elif weaken == 'false citation':
        hand['conditions'] = ["if it wasn't cast this way"]
    else:
        exile['conditions'] = ['If this spell was bargained']
    graph = deck((owner, Extraction.model_validate(data)))
    assert graph.gaps and not graph.regulations


def test_author_controls_the_comparison_and_the_consumer_exposes_a_wrong_bound():
    """A cited operand is structural. The independent boundary catches a wrong number."""
    owner, data = draft()
    rule = data['abilities'][0]['effects'][3]['provision']
    subject = dict(card('Candidate', 'Creature', mana_cost='{4}'), cmc=4)
    for comparison, eligible in [('<= 3', False), ('< 4', False), ('<= 4', True), ('<= 3', False)]:
        rule['eligibility'] = f'actor == controller && mana_value {comparison}'
        graph = deck((owner, Extraction.model_validate(data)), (subject, packet()))
        assert not graph.gaps
        window, member, price = route(graph, 4, True)
        assert (use(graph, window, member, price).cast is price.receipt) is eligible


@pytest.mark.parametrize(
    'front,back,eligible,castable',
    [('Land', 'Creature', False, False), ('Creature', 'Land', True, False), ('Creature', 'Instant', True, True)],
)
def test_creature_search_checks_the_library_face_before_offering_the_back(front, back, eligible, castable):
    owner, data = draft(explicit=True, cited=False)
    owner['oracle_text'] = owner['oracle_text'].replace('for a card', 'for a creature card')
    data['abilities'][0]['effects'][0]['found']['fragment'] = 't:creature'
    faces = [
        {'name': name, 'type_line': kind, 'oracle_text': '', 'cmc': 0 if kind == 'Land' else 2}
        for name, kind in [('Front', front), ('Back', back)]
    ]
    subject = card('Front // Back', f'{front} // {back}', layout='modal_dfc', card_faces=faces, selected_face='Back')
    graph = deck((owner, Extraction.model_validate(data)), (subject, packet()))
    assert not graph.gaps
    window, member, price = route(graph, faces[1]['cmc'], back != 'Instant')
    assert immediate_exile.search(graph, window.decision, member.found, nonempty=True) is eligible
    assert bool(member.exiled and member.exiled.observed) is eligible
    assert (use(graph, window, member, price).cast is price.receipt) is castable
