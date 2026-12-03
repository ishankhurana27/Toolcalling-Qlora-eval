"""`python -m tle.bfcl_entry <bfcl args>`: BFCL's own CLI with this project's extra model keys.

Identical to `python -m bfcl_eval`, except that `tle.bfcl_plugin.register()` runs first.
"""

from __future__ import annotations

from tle.bfcl import bfcl

bfcl()  # sets BFCL_PROJECT_ROOT, imports bfcl_eval, registers the extra keys

from bfcl_eval.__main__ import cli  # noqa: E402

if __name__ == "__main__":
    cli()
