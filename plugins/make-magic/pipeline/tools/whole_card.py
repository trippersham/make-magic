"""Opt-in whole-card studies. All evidence and outputs live outside the package."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from tools.verify_mechanics import study_object
from tools.whole_card_grading import calibrate, verify_replays
from tools.whole_card_inventory import inventory, question_index, require_storage, sealed


def record(path: Path, data: dict) -> None:
    """Resume an identical checkpoint. Never overwrite an earlier study."""
    raw = json.dumps(data, ensure_ascii=False, indent=2).encode() + b'\n'
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f'{path.name} changed. Use a separate workspace')
        return
    require_storage(path.parent, len(raw))
    with path.open('xb') as stream:
        stream.write(raw)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--workspace', required=True, type=Path)
    parser.add_argument('--evidence', required=True, type=Path)
    stages = parser.add_subparsers(dest='stage', required=True)
    stages.add_parser('inventory')
    stages.add_parser('calibrate', allow_abbrev=False).add_argument('--baseline', required=True, action='store_true')
    args = parser.parse_args(argv)
    root, work = args.evidence, args.workspace
    raw = (root / 'campaign.json').read_bytes()
    study = study_object(raw)
    panel = inventory(root)
    if study['version'] != 'campaign-v1' or panel.digest != study['inventory']:
        raise ValueError('campaign version or inventory digest mismatch')
    index = question_index(panel, root, study['questions'], tuple(study['ids']))
    record(work / 'campaign.json', {'sha256': sha256(raw).hexdigest()})
    if args.stage == 'inventory':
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
