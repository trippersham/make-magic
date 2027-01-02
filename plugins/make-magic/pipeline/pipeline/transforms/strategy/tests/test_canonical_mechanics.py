"""Exercise the direct graph in the ordinary offline gate, even under the compatibility author."""

import os
import subprocess
import sys
from pathlib import Path

from pipeline.transforms.strategy.graph_builder import CANONICAL

if not CANONICAL:

    def test_shared_mechanics_in_the_direct_graph():
        here = Path(__file__).parent
        suites = (
            'adventure',
            'combat_designations',
            'radiation',
            'resolution_choices',
            'ring_bearer',
            'rule_departures',
            'wc_emblem_holders',
            'wc_meld_departure',
            'wc_return_and_reconfigure',
            'wc_ward_payment',
            'bound_copies',
            'wc_copy_links',
            'entry_copy_transfer',
            'token_responses',
            'crew_payments',
            'station_payment_power',
            'chapter_result_evidence',
            'life_exchange',
            'wc_prevention_removal',
            'cast_trigger_order',
            'wc_energy_payment',
            'wc_payment_surface',
            'wc_return_continuity',
            'wc_immediate_cast',
            'wc_payment_ban',
        )
        env = dict(os.environ, MAKE_MAGIC_GRAPH_BUILDER='direct', MAKE_MAGIC_AUTHOR_CONTRACT='canonical')
        env['PYTHONPATH'] = os.pathsep.join(sys.path)
        subprocess.run(
            [
                sys.executable,
                '-B',
                '-m',
                'pytest',
                '-q',
                '-p',
                'no:cacheprovider',
                '--tb=short',
                *(str(here / f'test_{module}.py') for module in suites),
            ],
            env=env,
            check=True,
            timeout=120,
        )
