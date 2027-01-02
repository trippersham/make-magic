"""Opt-in whole-card studies. All evidence and outputs live outside the package."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

from tools.verify_mechanics import study_object
from tools.whole_card_grading import calibrate, verify_replays
from tools.whole_card_inventory import inventory, question_index, record, sealed
from tools.whole_card_requests import (
    approved_author,
    approved_pair,
    check_candidate,
    cohorts,
    freeze,
    prepare,
    read_plan,
)


def _checkpoint(path: Path, value: dict, *, resume: bool) -> None:
    """Only initialization may create a trust anchor. A report cannot adopt a new one."""
    if resume:
        if not path.is_file():
            raise ValueError(f'Missing study checkpoint {path.name}')
        if study_object(path.read_bytes()) != value:
            raise ValueError(f'{path.name} changed. Use a separate workspace')
    else:
        record(path, value)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--workspace', required=True, type=Path)
    parser.add_argument(
        '--evidence',
        required=True,
        type=Path,
        help='External study directory. Set MAKE_MAGIC_PAIRED_SHA256 to the independently reviewed paired.json digest.',
    )
    stages = parser.add_subparsers(dest='stage', required=True)
    stages.add_parser('inventory')
    stages.add_parser('migration', allow_abbrev=False).add_argument('--all', action='store_true', required=True)
    stages.add_parser('references', allow_abbrev=False).add_argument('--all', action='store_true', required=True)
    stages.add_parser('behavior', allow_abbrev=False).add_argument('--all', action='store_true', required=True)
    scope = stages.add_parser('calibrate', allow_abbrev=False).add_mutually_exclusive_group(required=True)
    scope.add_argument('--baseline', action='store_true')
    scope.add_argument('--case')
    scope.add_argument('--all', action='store_true')
    stages.add_parser('prepare', allow_abbrev=False).add_argument('--dry-run', required=True, action='store_true')
    for command in ('register', 'receipts', 'judge', 'reconcile'):
        stages.add_parser(command, allow_abbrev=False).add_argument(
            '--cohort', choices=['development', 'pressure', 'gold'], required=True
        )
    planned = stages.add_parser('paired', allow_abbrev=False)
    planned.add_argument('--live', action='store_true', required=True)
    planned.add_argument('--cohort', choices=['pressure', 'gold'], required=True)
    planned.add_argument('--limit', type=int, choices=range(1, 5), required=True)
    capture = stages.add_parser('capture', allow_abbrev=False)
    capture.add_argument('--live', action='store_true', required=True)
    capture.add_argument('--cohort', choices=['development'], required=True)
    capture.add_argument('--limit', type=int, required=True, choices=range(1, 5))
    audit = stages.add_parser('admissions', allow_abbrev=False)
    audit.add_argument('--arm', choices=['candidate', 'baseline'], required=True)
    contract = stages.add_parser('contract', allow_abbrev=False)
    mode = contract.add_mutually_exclusive_group(required=True)
    mode.add_argument('--wheel', action='store_true')
    mode.add_argument('--provider', action='store_true')
    contract.add_argument('--live', action='store_true')
    contract.add_argument('--arm', choices=['baseline', 'candidate'], default='candidate')
    for live in (planned, capture, contract):
        live.add_argument('--resume-quota', action='store_true', help='Retry the paused request after quota resets')
    stages.add_parser('qualify', allow_abbrev=False)
    args = parser.parse_args(argv)
    if args.stage == 'paired':
        args.stage = 'capture'
    if args.stage == 'contract' and args.resume_quota and not args.provider:
        parser.error('--resume-quota requires a live provider probe')
    if args.stage == 'contract' and args.live != args.provider:
        parser.error('only a provider probe requires --live')
    root, work = args.evidence, args.workspace
    if args.stage == 'migration':
        from tools.whole_card_migration import replay_archive

        print(json.dumps(replay_archive(root, work)))
        return
    raw = (root / 'campaign.json').read_bytes()
    study = study_object(raw)
    panel = inventory(root)
    if study['version'] != 'campaign-v1' or panel.digest != study['inventory']:
        raise ValueError('campaign version or inventory digest mismatch')
    index = question_index(panel, root, study['questions'], tuple(study['ids']))
    resume = args.stage in ('capture', 'admissions') or (work / 'requests.json').exists() or (work / 'started').exists()
    _checkpoint(work / 'campaign.json', {'sha256': sha256(raw).hexdigest()}, resume=resume)
    if args.stage in (
        'contract',
        'prepare',
        'capture',
        'admissions',
        'register',
        'receipts',
        'judge',
        'reconcile',
        'qualify',
    ):
        # The immutable study seals the selected producer independently of its transport bundle.
        paired = approved_pair(root, work)
        if paired['study']['sha256'] != sha256(raw).hexdigest():
            raise ValueError('Missing approved delivery and control pins')
        _checkpoint(work / 'paired.json', paired, resume=resume)
        original, protocol, card = approved_author(root, paired, panel.inputs)
        plan = cohorts(root, paired, panel.inputs)
        control_probe = args.stage == 'contract' and args.arm == 'baseline'
        if control_probe and (not plan or not resume):
            raise ValueError('Prepare a registered pair before verifying the baseline installation')
        # Before dispatch, prepare can finish publishing the exact frozen plan.
        # record and store_bytes compare every existing byte before reuse.
        preparing = args.stage == 'prepare' and not any((work / f).exists() for f in ('started', 'capture.db'))
        if resume and not preparing:
            _, candidate = read_plan(work, panel.inputs, protocol, control=original)
            if args.stage in ('contract', 'prepare') and not control_probe and candidate != freeze(panel.inputs):
                raise ValueError('Wrong candidate installation')
        else:
            candidate = freeze(panel.inputs)
            check_candidate(original, candidate)
        if plan:
            plan.candidate.check(candidate, 'candidate')
            if getattr(args, 'cohort', None) == 'development' and args.stage != 'register':
                raise ValueError('Use the registered pressure or gold cohort')
        elif getattr(args, 'cohort', 'development') != 'development' or args.stage in ('reconcile', 'qualify'):
            raise ValueError('Missing cohort registration')
        if card['oracle_id'] in {v['oracle_id'] for v in panel.inputs.values()}:
            raise ValueError('contract probe overlaps the study')
        if plan and args.stage in ('contract', 'qualify'):
            from tools.whole_card_trials import trial

            result = trial(root, work, paired, panel, protocol, original, candidate, card, args)
            print(json.dumps(result))
            return
        if args.stage == 'capture' or (
            args.stage == 'contract'
            and args.provider
            and ((work / 'started').exists() or (work / 'probe.json').exists())
        ):
            from tools.whole_card_dispatch import require_probe

            require_probe(work, protocol, candidate)
        if args.stage in ('register', 'receipts', 'judge', 'capture', 'reconcile'):
            from tools.whole_card_judgment import register
            from tools.whole_card_references import references

            if plan and args.stage == 'register' and args.cohort != 'development':
                raise ValueError('Register both scheduled cohorts before either dispatch')
            review_pin = os.getenv('MAKE_MAGIC_REFERENCES_SHA256', '')
            rubric_pin = os.getenv('MAKE_MAGIC_RUBRIC_SHA256', '')
            if not review_pin or not rubric_pin or not resume:
                raise ValueError('Prepare the plan and supply independent reference and rubric pins')
            checked_references = references(root, panel, index, {'path': 'references.json', 'sha256': review_pin})
            if plan:
                plan.check_reviews(checked_references)
            elif checked_references['held']:
                raise ValueError('Remaining reference holds')
            book = register(root, work, index, pin=rubric_pin, references=review_pin, create=args.stage == 'register')

            if args.stage == 'register':
                result = {
                    'rubric': rubric_pin,
                    'questions': len(index),
                    'checks': {'extraction': len(book.extraction.checks), 'graph': len(book.graph.checks)},
                }
            elif args.stage in ('receipts', 'judge', 'reconcile'):
                from tools.whole_card_judgment import deliveries, judge_campaign

                ledger = deliveries(root, work, panel, protocol)
                if plan and args.cohort == 'pressure':
                    ledger = {
                        name: {k: v for k, v in group.items() if k in plan.pressure} for name, group in ledger.items()
                    }
                if args.stage == 'reconcile':
                    from tools.whole_card_trials import reconcile

                    assert plan
                    result = reconcile(work, plan, ledger, args.cohort)
                elif args.stage == 'receipts':
                    result = ledger
                else:
                    verdict_pin = os.getenv('MAKE_MAGIC_JUDGMENTS_SHA256', '')
                    if not verdict_pin:
                        raise ValueError('Supply an independently reviewed judgments pin')
                    verdict = sealed(
                        work,
                        {'path': f'judgments-{args.cohort}.json' if plan else 'judgments.json', 'sha256': verdict_pin},
                    )
                    selected = plan.pressure if plan and args.cohort == 'pressure' else list(panel.inputs)
                    scored = judge_campaign(
                        panel,
                        book,
                        ledger,
                        registration=rubric_pin,
                        judgments=verdict,
                        work=work,
                        subjects=selected,
                        held=plan.held if plan else None,
                    )
                    result = {'rubric': rubric_pin, 'judgments': verdict_pin, 'scores': scored}
                    if plan:
                        result['reference_holds'] = {k: v for k, v in plan.held.items() if k in selected}
                    record(work / (f'judged-{args.cohort}.json' if plan else 'judged.json'), result)
            else:
                from tools.whole_card_contract import check_contract
                from tools.whole_card_dispatch import audit_probe, execute

                if plan:
                    from tools.whole_card_trials import verify_installation

                    verify_installation(work, candidate)
                    stamp = {}
                else:
                    stamp = check_contract(wheel=False)
                if not plan and study_object((work / 'contract.json').read_bytes()) != {**stamp, 'wheel': True}:
                    raise ValueError('Wrong contract for delivery')
                from tools.codex_receipt import identify_cli

                if study_object((work / 'provider' / 'cli.json').read_bytes()) != identify_cli():
                    raise ValueError('Provider installation changed after trial')
                checked = audit_probe(work, card, protocol)
                if checked != study_object((work / 'probe.json').read_bytes()):
                    raise ValueError('Unverified provider trial')
                result = execute(
                    work,
                    panel.inputs,
                    original,
                    protocol,
                    limit=args.limit,
                    evidence=root,
                    cohort=args.cohort,
                    resume_quota=args.resume_quota,
                )
        elif args.stage == 'contract':
            from tools.whole_card_contract import check_contract

            stamp = check_contract(wheel=args.wheel)
            if args.wheel:
                result = stamp
                record(work / 'contract.json', result)
            else:
                from tools.whole_card_dispatch import probe

                record_path = work / 'contract.json'
                if not record_path.is_file() or study_object(record_path.read_bytes()) != {**stamp, 'wheel': True}:
                    raise ValueError('verify the installed wheel before the live contract')
                result = probe(work, card, protocol, resume_quota=args.resume_quota)
                record(work / 'probe.json', result)
        elif args.stage == 'prepare':
            result = prepare(work, panel.inputs, original, protocol)
        else:
            from tools.whole_card_dispatch import report

            if plan:
                from tools.whole_card_trials import verify_installation

                if args.arm == 'baseline':
                    verify_installation(work / 'baseline', original)
                else:
                    verify_installation(work, candidate)
            result = report(work, panel.inputs, protocol, arm=args.arm, evidence=root)
    elif args.stage == 'references':
        from tools.whole_card_references import references

        digest = os.getenv('MAKE_MAGIC_REFERENCES_SHA256')
        if not digest:
            raise ValueError('Expected independent review pin in MAKE_MAGIC_REFERENCES_SHA256')
        result = references(root, panel, index, {'path': 'references.json', 'sha256': digest})
        record(work / 'references.json', result)
    elif args.stage == 'inventory':
        result = {
            'subjects': len(panel.inputs),
            'certified': len(panel.certified),
            'held': len(panel.held),
            'overlap': list(panel.overlap),
            'linked': panel.linked,
            'evidence_records': len(index),
        }
        record(work / 'inventory.json', result)
    elif args.stage == 'behavior':
        from tools.whole_card_behavior import replay
        from tools.whole_card_calibration import current, production_digest

        proof = (root / 'behavior.json').read_bytes()
        pin = sha256(proof).hexdigest()
        if pin != os.getenv('MAKE_MAGIC_BEHAVIOR_SHA256'):
            raise ValueError('Expected independent behavior pin in MAKE_MAGIC_BEHAVIOR_SHA256')
        manifest = study_object(proof)
        if sealed(root, manifest['study']) != study:
            raise ValueError('Behavior replay belongs to another study')
        code = production_digest()
        controls = current(root, study, panel, None)
        # Original inventories without an overlay remain reproducible. A reviewed
        # campaign may never fall back to the smaller initial cohort.
        review_pin = os.getenv('MAKE_MAGIC_REFERENCES_SHA256')
        if not review_pin and any((folder / 'references.json').exists() for folder in (root, work)):
            raise ValueError('Expected independent reference pin for reviewed replay')
        frames = replay(
            root,
            panel,
            catalogs=manifest['catalogs'],
            linked_document=manifest['linked_document'],
            face_supplements=manifest.get('face_supplements'),
            review={'path': 'references.json', 'sha256': review_pin} if review_pin else None,
        )
        if code != production_digest():
            raise ValueError('Graph implementation changed during replay')
        result = {
            'production': code,
            'evidence': pin,
            'controls': controls,
            **({'review': frames.review_digest} if frames.review_digest else {}),
            'certified': len(frames.certified),
            'held': len(frames.held),
            'questions': len(index),
        }
        record(work / 'behavior-operational.json', frames.report())
        record(work / 'behavior.json', result)
    elif args.stage == 'calibrate' and not args.baseline:
        from tools.whole_card_calibration import current

        result = current(root, study, panel, args.case)
        record(work / f'calibration-current-{args.case or "all"}.json', result)
    elif args.stage == 'calibrate':
        controls = sealed(root, study['baseline'])
        replays = verify_replays(study['probes'], controls['replays'])
        result = calibrate(study['expected'], controls['controls'])
        context = {'purpose': 'calibration', 'campaign': sha256(raw).hexdigest()}
        statuses = {
            row['id']: {key: row[key] for key in ('original', 'diagnostics', 'reason')} for row in controls['controls']
        }
        restored = sorted(row['id'] for row in controls['controls'] if row['restored'])
        record(work / 'probes.json', {**context, 'version': 'probes-v1', 'replays': replays})
        record(
            work / 'operational.json',
            {**context, 'version': 'operational-v1', 'controls': statuses, 'provider_calls': 0},
        )
        record(
            work / 'continuity.json',
            {**context, 'version': 'continuity-v1', 'restored': restored, 'blocked': result['blocked']},
        )
        record(work / 'calibration.json', result)
    else:
        parser.error('unknown stage')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
