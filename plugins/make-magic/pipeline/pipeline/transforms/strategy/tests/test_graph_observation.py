"""Check the public pre-join evidence through admission and the ordinary deck consumer."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import replay_card_edges
from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.graph_observation import (
    Gap,
    Selector,
    check_absence,
    compile_graph,
    inspect_card,
    observe,
)
from pipeline.transforms.strategy.tests.branch_fixtures import branches as branch_fixture
from pipeline.transforms.strategy.tests.test_conditional_edges import Recorded, branch, hydrate
from pipeline.transforms.strategy.tests.test_corpus_properties import keyword
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end
from pipeline.transforms.strategy.tests.test_return_payment import COST, PAYMENTS, PRICE

ENTRY = 'permanent-enters-battlefield'
DRAW = 'draw-a-card'


def compile_fixture(tmp_path, cards, **answers):
    records = replay_card_edges(cards, backend=Author(**answers), model_id='fixture', store_dir=tmp_path)
    return compile_graph(cards, records, set(load_assets().events))


def test_no_listener_preserves_payment_activation_selection_and_native(tmp_path):
    cards = [
        card('Source', 'Artifact', '{T}, Sacrifice a creature: Draw a card.'),
        card('Link', 'Enchantment — Aura', 'Enchant creature'),
    ]
    paid = action(end(DRAW, 'player'), kind='activated', cost={'tap': True, 'sacrifice': 't:creature'})
    deck = compile_fixture(tmp_path, cards, Source=[paid], Link=[keyword('enchant', 'Enchant creature')])
    assert not deck.traverse().paths
    assert {(a.position, p.event) for a, p in deck.secondary} == {
        (0, 'ability-activated'),
        (1, 'became-target'),
        (1, 'permanent-attached'),
    }
    assert {p.event for a, p in deck.native if a.position == 0} == {'artifact-enters', ENTRY, 'spell-cast'}
    tap, sacrifice = deck.payments
    assert tap.output and tap.output.event == 'became-tapped'
    assert sacrifice.output and sacrifice.output.fragment == 't:creature'
    (draw,) = (a for a in deck.abilities if a.output and a.output.event == DRAW)
    assert draw.action_id == tap.payment_id == sacrifice.payment_id == draw.payment_id
    assert draw.cost and draw.cost.tap and draw.cost.sacrifice == 't:creature'
    assert draw not in deck.payments


def test_token_grant_keeps_holder_and_external_source_without_a_listener(tmp_path):
    cards = [
        card('Mine', 'Land', 'Create a Vibranium token.'),
        card('Gift', 'Creature', 'Tokens you control have "{T}: Add {G}."'),
    ]
    author = Recorded(
        Mine=[
            branch('create', None, end('token-created', 'created', token_type='Artifact — Vibranium'), rule='vibranium')
        ],
        Gift=[
            branch(
                'give', None, end('ability-granted', 'deck', token=True), mana={'symbol': 'G', 'cost': {'tap': True}}
            )
        ],
    )
    records = hydrate(tmp_path, cards, author)
    deck = compile_graph(cards, records, set(load_assets().events))
    (token,) = deck.tokens
    (definition,) = deck.token_cards
    assert definition.card_id == token.card_id
    (grant,) = (a for a in deck.abilities if a.output and a.output.event == 'ability-granted')
    assert not grant.holder
    ports = [(a, p.event) for a, p in deck.supplies if a.granted_by == grant.key]
    assert {event for a, event in ports} == {'ability-activated', 'became-tapped', 'mana-produced'}
    assert all(a.holder == token.maker and a.cost and a.cost.tap for a, event in ports)
    assert not deck.traverse().paths
    assert not compile_graph(cards[:1], records, set(load_assets().events)).tokens[0].mana[1:]


def test_single_card_identity_and_gaps_are_face_scoped(tmp_path):
    source = card('Front // Back', 'Creature // Land', 'Draw a card.\n//\nOther text.', selected_face='Front')
    records = replay_card_edges(
        [source], backend=Author(**{source['name']: [action(end(DRAW, 'player'))]}), model_id='face', store_dir=tmp_path
    )
    record = records[source['oracle_id']]
    events = set(load_assets().events)
    front = inspect_card(source, record, events)
    assert not front.incomplete
    assert front.sources[0].fingerprint == record.fingerprint
    assert front.sources[0].lines == (1,)
    assert front.select(Selector(0, DRAW, face='Front', oracle_id=record.oracle_id))
    back = inspect_card(dict(source, selected_face='Back'), record, events)
    assert not back.select(Selector(0, DRAW))
    assert back.gaps[0].lines == (3,)
    assert back.sources[0].face == 'Back'
    for rec in (None, record.model_copy(update={'fingerprint': 'stale'})):
        missing = inspect_card(source, rec, events)
        assert missing.incomplete == (0,) and not missing.abilities


def return_fixture(tmp_path, prior: str | None = 'gone', order=('Source', 'Body', 'Rock'), sibling=False):
    cards = {
        'Source': card('Source', 'Creature', 'Exile a creature.\nReturn that card to the battlefield.'),
        'Body': card('Body', 'Creature', 'When this creature enters, draw a card.'),
        'Rock': card('Rock', 'Artifact', 'When this artifact enters, draw a card.'),
    }
    exile = action(end('card-exiled', 'deck', 't:creature', 'either', origin='battlefield'), kind='spell')
    exile['effects'][0]['result_id'] = prior or 'gone'
    enter = action(end(ENTRY, 'deck', actor='either', origin='exile'), line=2, kind='spell')
    if prior:
        enter['effects'][0]['relation'] = {'from': [prior]}
    if sibling:
        enter['effects'].append({'output': enter['effects'][0]['output']})
    draw = action(end(DRAW, 'player'), trigger=end(ENTRY, 'self'), kind='triggered')
    deck = compile_fixture(tmp_path, [cards[n] for n in order], Source=[exile, enter], Body=[draw], Rock=[draw])
    query = Selector(order.index('Source'), ENTRY, line=2)

    def check(name):
        pos = order.index(name)
        return observe(deck, query, Selector(pos, DRAW, trigger_subject='self'), participant=pos)

    return deck, query, check


@pytest.mark.parametrize('prior,order', [('gone', ('Source', 'Body', 'Rock')), ('renamed', ('Rock', 'Body', 'Source'))])
def test_dependency_and_exact_join_survive_renaming_and_deck_order(tmp_path, prior, order):
    deck, query, check = return_fixture(tmp_path, prior, order)
    (result,) = deck.select(query)
    (supplier,) = deck.dependencies(result)
    assert supplier and supplier.output and supplier.output.event == 'card-exiled'
    graph = deck.traverse()
    assert graph == identify_engines({'cards': list(deck.cards)}, store_dir=tmp_path).conditional
    assert graph.abilities is deck.abilities
    hit = check('Body')
    assert hit.status == 'supported'
    (witness,) = hit.witnesses
    assert witness.source is result and witness.producer is result.output
    assert witness in graph.paths
    miss = check('Rock')
    assert miss.status == 'incompatible'
    assert miss.excluded and all(p.source is result for p in miss.excluded)
    assert (
        observe(deck, query, Selector(order.index('Rock'), 'discard'), participant=order.index('Rock')).status
        == 'missing'
    )
    assert observe(deck, query, Selector(order.index('Rock'), DRAW), participant=99).status == 'missing'


def test_unlinked_or_permissive_sibling_defeats_exclusion(tmp_path):
    for name, prior, sibling in [('deleted', None, False), ('permissive', 'gone', True)]:
        deck, query, check = return_fixture(tmp_path / name, prior, sibling=sibling)
        assert any(not deck.dependencies(a) for a in deck.select(query))
        assert check('Rock').status == 'supported'


def test_bounded_absence_requires_an_independent_result_and_complete_line(tmp_path):
    source = card('Sweep', 'Sorcery', 'Destroy all creatures.')
    destroy = action(
        end('permanent-destroyed', 'deck', 't:creature', 'either', origin='battlefield'), kind='spell', targets=False
    )
    deck = compile_fixture(tmp_path, [source], Sweep=[destroy])
    question = Selector(0, 'became-target', line=1)
    required = Selector(0, 'permanent-destroyed', line=1)
    assert check_absence(deck, question, required=(required,)).status == 'absence'
    assert check_absence(deck, question, required=()).status == 'missing'
    assert check_absence(deck, question, required=(replace(required, event=DRAW),)).status == 'missing'
    assert check_absence(deck, required, required=(required,)).status == 'supported'


def test_player_enchant_does_not_offer_a_permanent_attachment(tmp_path):
    deck = compile_fixture(
        tmp_path,
        [card('Curse', 'Enchantment — Aura', 'Enchant player')],
        Curse=[keyword('enchant', 'Enchant player')],
    )
    assert deck.traverse().with_property('enchant')
    assert not deck.secondary
    assert not deck.incomplete


def test_payment_role_uses_the_price_and_survives_result_reordering(tmp_path):
    paid = action(end(DRAW, 'player'), kind='activated', cost={'tap': True})
    deck = compile_fixture(tmp_path, [card('Tool', 'Artifact', '{T}: Draw a card.')], Tool=[paid])
    (payment,) = deck.payments
    assert payment.output and payment.output.event == 'became-tapped'
    assert replace(deck, abilities=deck.abilities[::-1]).payments == (payment,)


def test_absence_cannot_be_borrowed_from_another_action(tmp_path):
    draw = action(end(DRAW, 'player'), kind='spell', targets=False)
    deck = compile_fixture(tmp_path, [card('Cast', 'Sorcery', 'Draw a card.')], Cast=[draw])
    anchor = Selector(0, DRAW, line=1)
    for query in [
        Selector(0, 'became-target', line=1, clause='another'),
        Selector(0, 'became-target', line=1, action=(0, 2)),
    ]:
        assert check_absence(deck, query, required=(anchor,)).status == 'missing'


def test_crew_supply_exists_before_a_listener_and_keeps_the_grant(tmp_path):
    cart = card('Cart', 'Artifact — Vehicle', 'Crew 2', power='4')
    crew = {'line': 1, 'keyword': {'name': 'crew', 'value': 2}}
    alone = compile_fixture(tmp_path / 'alone', [cart], Cart=[crew])
    assert any(p.event == 'creature-attacks' for _, p in alone.supplies)
    watch = card('Watch', 'Artifact', 'Whenever a creature attacks, draw a card.')
    draw = action(end(DRAW, 'player'), trigger=end('creature-attacks', 'any'))
    deck = compile_fixture(tmp_path / 'deck', [cart, watch], Cart=[crew], Watch=[draw])
    (source,) = (a for a, p in deck.supplies if p.event == 'creature-attacks')
    (path,) = deck.traverse().paths
    assert path.source is source and path.support and path.support.cost and path.support.cost.crew_power == 2


def test_a_departure_derived_from_returning_a_payment_is_still_paid(tmp_path):
    pay = action(end(DRAW, 'player'), kind='activated', cost=COST)
    deck = compile_fixture(tmp_path, [card('Tool', 'Artifact', f'{PRICE}: Draw a card.')], Tool=[pay])
    assert {a.output.event for a in deck.payments if a.output} == {*PAYMENTS, 'permanent-leaves-battlefield'}
    (leaving,) = (a for a in deck.payments if a.output and a.output.event == 'permanent-leaves-battlefield')
    cause = deck.derived_from(leaving)
    assert cause and cause.output and cause.output.event == 'permanent-returned'
    assert cause.payment_id == leaving.payment_id and cause in deck.payments


@pytest.mark.parametrize(
    ('role', 'expected'), [('opponent', 'supported'), ('you', 'incompatible'), ('invented', 'missing')]
)
def test_player_search_port_uses_bound_actor_even_without_a_continuation(tmp_path, role, expected):
    search = action(end('search-library', 'deck', 't:land', 'either', origin='library'), kind='spell')
    draw = action(end(DRAW, 'player'), trigger=end('search-library', 'player', actor='opponent'))
    deck = compile_fixture(
        tmp_path,
        [
            card('Seek', 'Sorcery', 'Target player searches their library for a land card.'),
            card('Watch', 'Artifact', 'Whenever an opponent searches their library, draw a card.'),
        ],
        Seek=[search],
        Watch=[draw],
    )
    source = Selector(0, 'search-library', subject='player')
    assert observe(deck, source, Selector(1, DRAW), participant=role).status == expected


def test_unknown_alternate_grant_cannot_certify_an_exclusion(tmp_path):
    cards = [
        card('Land', 'Land — Forest'),
        card('Watch', 'Artifact', 'Whenever a Desert enters, draw a card.'),
        card('Grant', 'Enchantment', 'Lands with mana value one are Deserts.'),
    ]
    cards[0].pop('cmc')
    draw = action(end(DRAW, 'player'), trigger=end('land-enters-battlefield', 'any', 't:desert'))
    grant = action(end('type-granted', 'deck', 't:land mv=1', granted_type='Desert'))
    deck = compile_fixture(tmp_path, cards, Watch=[draw], Grant=[grant])
    answer = observe(deck, Selector(0, 'land-enters-battlefield'), Selector(1, DRAW), participant=0)
    assert answer.status == 'unknown' and answer.unresolved


def test_payment_projection_does_not_depend_on_branch_order_or_names(tmp_path):
    tool = card('Tool', 'Artifact', '{T}: Tap target creature.')
    paid = action(end('became-tapped', 'deck', 't:creature'), kind='activated', cost={'tap': True})
    record = replay_card_edges([tool], backend=Author(Tool=[paid]), model_id='fixture', store_dir=tmp_path)['Tool']
    branches = branch_fixture(record.extraction).branches
    branches[:] = [b.model_copy(update={'branch': f'local-{i}'}) for i, b in enumerate(reversed(branches))]
    snapshot = inspect_card(tool, record, set(load_assets().events))
    (payment,) = snapshot.payments
    assert payment.output and payment.output.subject == 'self'
    assert any(a.output and a.output.subject == 'deck' and a not in snapshot.payments for a in snapshot.abilities)


def test_unknown_or_unlabelled_targeting_cannot_close_a_line(tmp_path):
    tool = card('Tool', 'Artifact', 'Draw a card.')
    deck = compile_fixture(tmp_path, [tool], Tool=[action(end(DRAW, 'player'))])
    answer = check_absence(deck, Selector(0, 'became-target', line=1), required=(Selector(0, DRAW, line=1),))
    assert answer.status == 'unknown'


@pytest.mark.parametrize(
    'change', [{'event': 'invented'}, {'actor': 'invented'}, {'subject': 'invented'}, {'origin': 'invented'}]
)
def test_an_unverified_selector_cannot_prove_absence(tmp_path, change):
    deck, anchor, _ = return_fixture(tmp_path)
    query = Selector(0, DRAW, line=2)
    assert check_absence(deck, query, required=(anchor,)).status == 'absence'
    assert check_absence(deck, replace(query, **change), required=(anchor,)).status == 'missing'


def test_absence_must_cover_cited_suppliers_but_not_independent_lines(tmp_path):
    deck, anchor, _ = return_fixture(tmp_path)
    query = Selector(0, DRAW, line=2)
    gap = Gap(0, 'unsupported', (1,))
    partial = replace(deck, gaps=(gap,))
    assert check_absence(partial, query, required=(anchor,)).status == 'unknown'
    independent, _, _ = return_fixture(tmp_path / 'independent', prior=None)
    assert check_absence(replace(independent, gaps=(gap,)), query, required=(anchor,)).status == 'absence'
    uncited = replace(deck, sources=())
    assert check_absence(uncited, query, required=(anchor,)).status == 'missing'
