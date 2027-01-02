"""Authenticate captured instruction prompts while exercising the current reader."""

import json
from difflib import restore
from hashlib import sha256
from pathlib import Path

from pipeline.transforms.strategy.card_extraction import card_input, extraction_prompt

# One ndiff stores the two public prefixes through "Card data:\n", including the
# rule catalog and Events. Both v7 panels share the same prefix. Keep these bytes
# independent of edits to the production template and its generated vocabulary.
_DELTA = json.loads((Path(__file__).parent / 'fixtures/semantic/prompt-prefixes-v6-v7.json').read_bytes())
_V6 = ''.join(restore(_DELTA, 1)).encode()
_V7 = ''.join(restore(_DELTA, 2)).encode()


def verify_instruction_prompt(prompt: str, source: dict, *, v7: str, v6: str | None = None) -> None:
    """Require the current instruction request and bind its exact card bytes to each historical digest."""
    card = prompt.rsplit('\n', 1)[-1].encode()
    assert sha256(_V7 + card).hexdigest() == v7, 'v7 prompt mismatch'
    if v6 is not None:
        assert sha256(_V6 + card).hexdigest() == v6, 'v6 prompt mismatch'
    assert prompt == extraction_prompt(card_input(source)), 'Expected the current instruction prompt'


_V8 = ''.join(
    restore(json.loads((Path(__file__).parent / 'fixtures/semantic/prompt-prefixes-v7-v8.json').read_bytes()), 2)
).encode()


def verify_v8_prompt(prompt: str, row: dict) -> None:
    """Authenticate the old author's input independently of the live vocabulary."""
    card = prompt.rsplit('\n', 1)[-1].encode()
    assert sha256(_V8 + card).hexdigest() == row['prompt_sha256']
    assert prompt == extraction_prompt(card_input(row['card']))
