"""Opt-in whole-card studies. All evidence and outputs live outside the package."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from tools.verify_mechanics import study_object
from tools.whole_card_grading import calibrate, verify_replays
from tools.whole_card_inventory import inventory, question_index, record, sealed
from tools.whole_card_requests import Protocol, load_bundle, prepare, verify_control


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--workspace', required=True, type=Path)
    parser.add_argument('--evidence', required=True, type=Path)
    stages = parser.add_subparsers(dest='stage', required=True)
    stages.add_parser('inventory')
    stages.add_parser('calibrate', allow_abbrev=False).add_argument('--baseline', required=True, action='store_true')
    stages.add_parser('prepare', allow_abbrev=False).add_argument('--dry-run', required=True, action='store_true')
    capture = stages.add_parser('capture', allow_abbrev=False)
    capture.add_argument('--live', action='store_true', required=True)
    capture.add_argument('--cohort', choices=['development'], required=True)
    capture.add_argument('--limit', type=int)
    audit = stages.add_parser('admissions', allow_abbrev=False)
    audit.add_argument('--arm', choices=['candidate', 'baseline'], required=True)
    contract = stages.add_parser('contract', allow_abbrev=False)
    mode = contract.add_mutually_exclusive_group(required=True)
    mode.add_argument('--wheel', action='store_true')
    mode.add_argument('--provider', action='store_true')
    contract.add_argument('--live', action='store_true')
    args = parser.parse_args(argv)
    if args.stage == 'contract' and args.live != args.provider:
        parser.error('only a provider probe requires --live')
    root, work = args.evidence, args.workspace
    raw = (root / 'campaign.json').read_bytes()
    study = study_object(raw)
    panel = inventory(root)
    if study['version'] != 'campaign-v1' or panel.digest != study['inventory']:
        raise ValueError('campaign version or inventory digest mismatch')
    index = question_index(panel, root, study['questions'], tuple(study['ids']))
    record(work / 'campaign.json', {'sha256': sha256(raw).hexdigest()})
    if args.stage in ('contract', 'prepare', 'capture', 'admissions'):
        # The immutable study seals the selected producer independently of its transport bundle.
        paired = study_object((root / 'paired.json').read_bytes())
        if sealed(root, paired['study']) != study or 'delivery' not in paired or 'control' not in paired:
            raise ValueError('Missing approved delivery and control pins')
        record(work / 'paired.json', paired)
        config = sealed(root, paired['delivery'])
        pins = sealed(root, paired['control'])
        if pins['inventory'] != panel.digest:
            raise ValueError('Control panel changed')
        anchor = config['baseline']
        original = load_bundle(root / anchor['path'], anchor['sha256'])
        verify_control(original, panel.inputs, pins)
        protocol = Protocol.model_validate(config['protocol'])
        card = sealed(root, config['probe'])
        if card['oracle_id'] in {v['oracle_id'] for v in panel.inputs.values()}:
            raise ValueError('contract probe overlaps the study')
        if args.stage == 'contract':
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
                result = probe(work, card, Protocol.model_validate(config['protocol']))
                record(work / 'probe.json', result)
        else:
            if args.stage == 'prepare':
                result = prepare(work, panel.inputs, original, protocol)
            elif args.stage == 'capture':
                from tools.whole_card_contract import check_contract
                from tools.whole_card_dispatch import audit_probe, execute

                stamp = check_contract(wheel=False)
                if study_object((work / 'contract.json').read_bytes()) != {**stamp, 'wheel': True}:
                    raise ValueError('Wrong contract for delivery')
                from tools.codex_receipt import identify_cli

                if study_object((work / 'provider' / 'cli.json').read_bytes()) != identify_cli():
                    raise ValueError('Provider installation changed after trial')
                checked = audit_probe(work, card, protocol)
                if checked != study_object((work / 'probe.json').read_bytes()):
                    raise ValueError('Unverified provider trial')
                result = execute(work, panel.inputs, original, protocol, limit=args.limit)
            else:
                from tools.whole_card_dispatch import report

                result = report(work, panel.inputs, protocol, arm=args.arm)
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
    elif args.stage == 'calibrate':
        controls = sealed(root, study['baseline'])
        replays = verify_replays(study['probes'], controls['replays'])
        result = calibrate(study['expected'], controls['controls'])
        context = {'purpose': 'calibration', 'campaign': sha256(raw).hexdigest()}
        statuses = {
            row['id']: {key: row[key] for key in ('original', 'diagnostics', 'reason')} for row in controls['controls']
        }
        restored = sorted(row['id'] for row in controls['controls'] if row['restored'])
        record(work / 'semantic.json', {**context, 'version': 'semantic-v1', 'replays': replays})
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
