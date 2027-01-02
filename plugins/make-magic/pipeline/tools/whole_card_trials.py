"""Pair qualification at the actual provider boundary, with no author or scoring fallback."""

import argparse
import os
from hashlib import sha256
from pathlib import Path

from pipeline.transforms.strategy import machine_vocab
from tools import whole_card_dispatch as dispatch
from tools.verify_mechanics import study_object
from tools.whole_card_calibration import production_digest
from tools.whole_card_inventory import Panel, record, sealed
from tools.whole_card_requests import Bundle, Cohorts, Protocol, freeze, schedule


def verify_installation(folder: Path, bundle: Bundle) -> None:
    """Require the graph actually imported at dispatch to be the one tested."""
    stamp = study_object((folder / 'contract.json').read_bytes())
    if stamp['production'] != production_digest() or bundle.contract != machine_vocab.author_contract():
        raise ValueError('Wrong installed graph or author')


def _wire(card: dict, config: Protocol) -> bytes:
    bundle = freeze({'smoke': card})
    if 'smoke' not in bundle.prompts:
        raise ValueError('The qualification probe needs an authored source')
    return next(schedule({'smoke': card}, bundle, bundle, config))[2]


def trial(
    root: Path,
    work: Path,
    pair: dict,
    panel: Panel,
    config: Protocol,
    base: Bundle,
    candidate: Bundle,
    card: dict,
    args: argparse.Namespace,
) -> dict:
    """Validate independently reviewed wheel stamps and disjoint frozen inputs on both arms."""
    from tools.codex_receipt import identify_cli
    from tools.whole_card_inventory import question_index
    from tools.whole_card_judgment import register

    pins = sealed(root, pair['trials'])
    excluded = set(pins['excluded'])
    if not excluded.issuperset({panel.linked, *(x['oracle_id'] for x in panel.inputs.values())}):
        raise ValueError('Incomplete probe exclusion set')
    sources = {'baseline': pins['baseline']['card'], 'candidate': card}
    ids = {c['oracle_id'] for c in sources.values()}
    if len(ids) != 2 or ids & excluded:
        raise ValueError('Probe overlaps study or other arm')
    if args.stage == 'qualify' or args.provider:
        study = sealed(root, pair['study'])
        index = question_index(panel, root, study['questions'], tuple(study['ids']))
        register(
            root,
            work,
            index,
            pin=os.environ['MAKE_MAGIC_RUBRIC_SHA256'],
            references=os.environ['MAKE_MAGIC_REFERENCES_SHA256'],
            create=False,
        )
    if args.stage == 'qualify':
        from tools.mechanical_capture import Capture

        for arm, folder, bundle in [('baseline', work / 'baseline', base), ('candidate', work, candidate)]:
            dispatch.require_probe(folder, config, bundle)
            # Each wheel generated its own source-only prompt. Reconstruct the exact
            # request here without invoking one arm's compiler on the other arm's reply.
            provider = folder / 'provider'
            prompt = study_object((folder / 'probe-input.json').read_bytes())['prompt']
            wire = b'\0'.join((config.model_dump_json().encode(), bundle.schema_text.encode(), prompt.encode()))
            report = study_object((folder / 'probe.json').read_bytes())
            if (
                not report.get('receipt')
                or sha256(wire).hexdigest() != pins[arm]['wire']
                or report['prompt'] != sha256(prompt.encode()).hexdigest()
                or study_object((folder / 'contract.json').read_bytes()) != pins[arm]['stamp']
                or study_object((provider / 'cli.json').read_bytes()) != pins['cli']
            ):
                raise ValueError('Provider probe changed after validation')
            Capture(provider / 'capture.db').audit(
                [('provider', 'smoke', wire)],
                settings=(config.model, config.effort),
                reserved=dispatch.other_sessions(work, provider, strict=True),
            )
        stamp = dispatch.qualification(work)
        record(work / 'qualification.json', stamp)
        return {'qualification': sha256((work / 'qualification.json').read_bytes()).hexdigest()}
    arm = args.arm
    folder, bundle = (work / 'baseline', base) if arm == 'baseline' else (work, candidate)
    card = sources[arm]
    if bundle != freeze(panel.inputs) or sha256(_wire(card, config)).hexdigest() != pins[arm]['wire']:
        raise ValueError('The installation does not reproduce the reviewed requests')
    # Each stamp is independently obtained from the actual build, including
    # comparison of the source and installed prompt. Never rebuild a historical
    # package using the other arm's checkout.
    stamp = pins[arm]['stamp']
    if (
        stamp['wheel'] is not True
        or stamp['production'] != production_digest()
        or (stamp['contract'], stamp['extraction'], stamp['derivation'])
        != (bundle.contract, bundle.extraction, bundle.derivation)
    ):
        raise ValueError('Wrong wheel for this study arm')
    if args.wheel:
        folder.mkdir(exist_ok=True)
        record(folder / 'contract.json', stamp)
        record(folder / 'probe-input.json', {'prompt': freeze({'smoke': card}).prompts['smoke']})
        return stamp
    if study_object((folder / 'contract.json').read_bytes()) != stamp:
        raise ValueError('Run the wheel proof before the live probe')
    if (work / 'started').exists():
        raise ValueError('Qualification is closed after dispatch')
    if pins['cli'] != identify_cli():
        raise ValueError('Wrong provider executable')
    if (folder / 'probe.json').exists():
        dispatch.require_probe(folder, config, bundle)
        report = dispatch.audit_probe(folder, card, config, campaign=work)
    else:
        report = dispatch.probe(folder, card, config, campaign=work, resume_quota=args.resume_quota)
    record(folder / 'probe.json', report)
    return report


def reconcile(work: Path, plan: Cohorts, ledger: dict[str, dict[str, str]], cohort: str) -> dict:
    """Classify first attempts without consuming unstarted slots or issuing a grade."""
    from tools.mechanical_capture import Capture

    subjects = plan.pressure if cohort == 'pressure' else plan.gold
    # Native sources are part of the reference roster but have no inference slot.
    native = set(study_object((work / 'requests.json').read_bytes())['native'])
    capture = Capture(work / 'capture.db')
    rows = []
    for arm, receipts in sorted(ledger.items()):
        for key in subjects:
            if key in native:
                continue
            attempts = capture.history(arm, key)
            last = attempts[-1] if attempts else None
            rows.append(
                {
                    'arm': arm,
                    'key': key,
                    'reference_held': key in plan.held,
                    'attempts': len(attempts),
                    'transport': last.status if last else 'untouched',
                    'receipt': receipts.get(key),
                    'tokens': last.tokens if last else None,
                }
            )
    return {
        'cohort': cohort,
        'native': [key for key in subjects if key in native],
        'rows': rows,
        'delivered': sum(bool(r['receipt']) for r in rows),
        'remaining': sum(not r['receipt'] for r in rows),
    }
