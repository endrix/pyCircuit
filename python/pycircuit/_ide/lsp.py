"""``pycircuit-lsp-server``: MLIR's language server for pyCircuit IR, from this
installation's toolchain, with the region/block tree the MLIR viewer draws."""

from __future__ import annotations

import os
import sys

from ..packaged_toolchain import tool_executable


def main() -> int:
    server = tool_executable("pycircuit-lsp-server")
    if server is None:
        sys.stderr.write(
            "pycircuit-lsp-server is not in this installation's toolchain\n"
        )
        return 1
    os.execv(server, [str(server), *sys.argv[1:]])
    return 1
