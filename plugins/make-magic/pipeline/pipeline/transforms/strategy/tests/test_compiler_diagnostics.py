"""Diagnostic locations must resolve on the exact author document, even for grouped declarations."""

from pipeline.transforms.strategy import direct_graph
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, SPELL, packet


def test_duplicate_results_retain_both_locations():
    doc = packet(
        dict(SPELL, effects=[dict(DRAW, result_id='seen')]), dict(SPELL, line=2, effects=[dict(DRAW, result_id='seen')])
    )
    lines = ['Draw a card.', 'Draw a card.']
    item = {'name': 'Observations', 'type_line': 'Sorcery', 'lines': lines}
    result = direct_graph.compile_card(doc, lines, item, 0)
    problems = [d for d in result.diagnostics if d.code == 'duplicate-result']
    assert [(d.line, d.pointer) for d in problems] == [(1, '/abilities/0/effects/0'), (2, '/abilities/1/effects/0')]
    assert all('seen' in d.observed and 'unique' in d.expected for d in problems)
    assert result.gaps == {1, 2}


def test_report_preserves_coverage_and_distinguishes_author_claims():
    lines = ['Scry 2, then draw a card.', 'Draw a card.', 'Another instruction.']
    item = {'name': 'Study', 'type_line': 'Sorcery', 'lines': lines}
    doc = packet(dict(SPELL, effects=[DRAW]), unsupported=[{'line': 3, 'reason': 'unsupported by author'}])
    report = direct_graph.compile_card(doc, lines, item, 0)
    assert (report.abilities, report.gaps) == direct_graph.build_card(doc, lines, item, 0)
    assert report.gaps == {1, 2, 3}
    by_line = {d.line: d for d in report.diagnostics}
    assert set(by_line) == report.gaps
    assert 'scry' in by_line[1].expected and 'draw-a-card' in by_line[1].observed
    assert by_line[2].code == 'uncovered-line'
    assert by_line[3].source == 'author' and by_line[3].pointer == '/unsupported/0'
    assert not any(d.source == 'compiler' and d.line == 3 for d in report.diagnostics)


def test_qualification_keeps_error_and_effect_location(monkeypatch):
    from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation

    lines = ['Draw a card.']
    item = {'name': 'Study', 'type_line': 'Sorcery', 'lines': lines}
    doc = packet(dict(SPELL, effects=[DRAW]))
    baseline = direct_graph.compile_card(doc, lines, item, 0)
    assert baseline.abilities and not baseline.diagnostics and not baseline.gaps

    def fail(edge, result):
        raise RuleViolation(
            'Invalid participant', code='wrong-actor', expected='the chosen actor', observed='other actor'
        )

    monkeypatch.setattr(direct_graph, 'qualify_library', fail)
    report = direct_graph.compile_card(doc, lines, item, 0)
    assert report.gaps == {1} and not report.abilities
    (issue,) = report.diagnostics
    assert issue.pointer == '/abilities/0/effects/0'
    assert issue.code == 'wrong-actor' and issue.reason == 'Invalid participant'
    assert issue.observed == 'other actor'


def test_grouped_paragraphs_keep_original_coordinates():
    lines = ['As an additional cost to cast this spell, sacrifice a creature.', 'Draw a card.', 'Draw a card.']
    from pipeline.transforms.strategy.token_rules import Cost

    price = {
        'id': 'price',
        'line': 1,
        'cost': Cost(sacrifice='t:creature').model_dump(),
        'sacrifice_guards': [],
        'optional': False,
    }
    doc = packet(
        dict(SPELL, line=2, additional=price, effects=[dict(DRAW, result_id='a')]),
        dict(SPELL, line=3, effects=[dict(DRAW, result_id='a')]),
    )
    report = direct_graph.compile_card(doc, lines, {'name': 'Study', 'type_line': 'Sorcery', 'lines': lines}, 0)
    assert [(d.line, d.pointer) for d in report.diagnostics if d.code == 'duplicate-result'] == [
        (2, '/abilities/0/effects/0'),
        (3, '/abilities/1/effects/0'),
    ]


def test_unavailable_effect_text_is_not_a_compiler_verdict():
    from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT

    lines = ['Draw a card.']
    doc = packet(dict(SPELL, effects=[dict(RESULT, unavailable='Duplicate result name')]))
    report = direct_graph.compile_card(doc, lines, {'name': 'Study', 'type_line': 'Sorcery', 'lines': lines}, 0)
    assert report.gaps == {1}
    (issue,) = report.diagnostics
    assert issue.source == 'author'
    assert issue.pointer == '/abilities/0/effects/0'


def test_death_copy_reports_missing_binding_even_with_correct_counts(monkeypatch):
    from pipeline.transforms.strategy.tests.test_death_copy import declaration

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    text, offered, token = declaration('Bird', 'Clue')
    action: dict = offered
    item = {'name': 'Keeper', 'type_line': 'Creature — Bird', 'lines': [text]}

    def compile_offer():
        doc = packet(action, tokens=[{'definition': 'meal', 'token': token}])
        return direct_graph.compile_card(doc, [text], item, 0)

    assert not compile_offer().gaps
    action['triggers'][0]['match']['guards'] = []
    (issue,) = compile_offer().diagnostics
    assert issue.code == 'death-copy-scope'
    assert 'dealer' in issue.expected and 'guards=[]' in issue.observed


def test_granted_activation_reports_unavailable_issuer_and_dependent(monkeypatch):
    from pipeline.transforms.strategy.tests.test_chapter_and_face import chapter

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source, issuer, use, tokens = chapter()
    lines = [source['oracle_text']]
    assert not direct_graph.compile_card(packet(issuer, use, tokens=tokens), lines, source, 0).gaps
    issuer['conditions'].pop(0)  # Explanatory prose cannot supply the missing printed numeral.
    report = direct_graph.compile_card(packet(issuer, use, tokens=tokens), lines, source, 0)
    by_code = {d.code: d for d in report.diagnostics}
    assert by_code['chapter-grant'].pointer == '/abilities/1'
    assert 'condition count=1' in by_code['chapter-grant'].observed
    assert by_code['grant-reference'].pointer == '/abilities/0/effects/0'
    assert "'use'" in by_code['grant-reference'].observed


def test_stat_duration_distinguishes_printed_pair_from_another_amount(monkeypatch):
    from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, CREATURE, RESULT, ref
    from pipeline.transforms.strategy.tests.test_restrictions import END
    from pipeline.transforms.strategy.token_rules import Cost

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    lines = ['{T}: Target creature gets +2/+1 until end of turn.']
    item = {'name': 'Bell', 'type_line': 'Artifact', 'lines': lines}

    def compile_change(power):
        effect = dict(
            RESULT,
            event='power-toughness-changed',
            subject=ref('body'),
            delta={'power': power, 'toughness': 1, 'per': None},
            requires=[END],
        )
        doc = packet(dict(ACT, cost=Cost(tap=True).model_dump(), targets=[CREATURE], effects=[effect]))
        return direct_graph.compile_card(doc, lines, item, 0)

    assert not compile_change(2).gaps
    bad = compile_change(3)
    assert bad.gaps == {1}
    (issue,) = bad.diagnostics
    assert issue.code == 'stat-duration'
    assert '+3/+1' in issue.observed and 'printed' in issue.expected
    assert issue.pointer == '/abilities/0/effects/0'


def test_activation_citation_does_not_ask_for_an_unrelated_price():
    """A copied trigger and its issuer can share a printed line."""
    text = '{T}: Draw a card. When you do, draw a card.'
    source = {'lines': [text], 'name': 'Study', 'type_line': 'Artifact'}
    doc = packet(dict(SPELL, effects=[DRAW]))
    report = direct_graph.compile_card(doc, [text], source, 0)
    (issue,) = report.diagnostics
    assert (issue.code, issue.pointer) == ('activation-header', '/abilities/0')
    assert 'source_clause' in issue.expected and 'spell' in issue.observed


def test_offer_diagnostic_names_the_missing_action_dependency():
    from pipeline.transforms.strategy.tests.test_wc_immediate_exile import issuer

    source, doc = issuer()
    doc.abilities[0].effects[1].after.clear()
    report = direct_graph.compile_card(doc, source['oracle_text'].splitlines(), source, 0)
    reasons = [d for d in report.diagnostics if d.code == 'offer-exile']
    assert reasons and any(d.pointer == '/abilities/0/effects/1' for d in reasons)
    for d in reasons:
        assert 'after' in d.expected and 'found' in d.expected
        assert 'away' in d.observed and 'find' in d.observed


def test_granted_activation_requires_an_admitted_supplier():
    from pipeline.transforms.strategy.tests.test_chapter_and_face import chapter

    source, issuer, use, tokens = chapter()
    # Order alone is immaterial. A failed issuer must still withhold its quoted use.
    incomplete = dict(issuer, missing_trigger='Unrepresented trigger alternative')
    doc = packet(use, incomplete, tokens=tokens)
    report = direct_graph.compile_card(doc, [source['oracle_text']], source, 0)
    assert {(d.code, d.pointer) for d in report.diagnostics} == {
        ('missing-trigger-scope', '/abilities/1'),
        ('chapter-supplier', '/abilities/0'),
    }
    issue = next(d for d in report.diagnostics if d.code == 'chapter-supplier')
    assert 'admitted' in issue.expected and 'use' in issue.observed
    restored = packet(use, issuer, tokens=tokens)
    assert not direct_graph.compile_card(restored, [source['oracle_text']], source, 0).gaps
    fixed = packet(issuer, use, tokens=tokens)
    assert not direct_graph.compile_card(fixed, [source['oracle_text']], source, 0).gaps
