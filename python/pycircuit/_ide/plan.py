"""``pycircuit-ide plan``: the graph document a diagram of one module is drawn
from, printed on stdout (see :mod:`pycircuit._ide.graph`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

#: The message for an installation without the ``ide`` extra.
NEEDS_LIBCST = (
    "pycircuit's editor support needs libcst: pip install 'pycircuit-hisi[ide]'"
)


def plan_command(
    *,
    file: str,
    workflow: str | None = None,
    hierarchy: bool = False,
    hierarchy_budget: int = 500,
    best_effort: bool = False,
    source_root: str | None = None,
    package_prefix: str | None = None,
    output: str | None = None,
) -> int:
    from .graph import (
        document,
        failure_document,
        pick_module,
        syntax_errors,
    )
    from .graph import (
        hierarchy as hierarchy_document,
    )
    from .model import load

    source = Path(file).resolve()
    model = load(source, source_root, package_prefix)
    errors = syntax_errors(model)
    try:
        if errors:
            raise LookupError(errors[0]["message"], [])
        module = pick_module(model, workflow)
    except LookupError as error:
        message, candidates = error.args[0], error.args[1]
        if not best_effort or candidates:
            hint = f" (candidates: {', '.join(candidates)})" if candidates else ""
            sys.stderr.write(f"pycircuit-ide plan: {message}{hint}\n")
            return 1
        errors = errors or [
            {"message": message, "severity": "error", "file": str(source)}
        ]
        _write(failure_document(workflow or source.stem, source, errors), output)
        return 0
    doc = (
        hierarchy_document(module, hierarchy_budget) if hierarchy else document(module)
    )
    _write(doc, output)
    return 0


def _write(doc: dict[str, Any], output: str | None) -> None:
    text = json.dumps(doc, indent=2 if sys.stdout.isatty() else None)
    if output:
        Path(output).write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pycircuit-ide", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser(
        "plan", help="Print the graph document an editor draws a source file from"
    )
    plan.add_argument("file", help="The Python source to draw")
    plan.add_argument("--format", choices=("graph",), default="graph")
    plan.add_argument(
        "--workflow",
        "--module",
        dest="workflow",
        help="Module to draw (default: the file's top)",
    )
    plan.add_argument(
        "--hierarchy",
        action="store_true",
        help="Also export every nested instance graph",
    )
    plan.add_argument("--hierarchy-budget", type=int, default=500, metavar="N")
    plan.add_argument(
        "--best-effort",
        action="store_true",
        help="For a source that cannot be drawn print a partial document saying why",
    )
    plan.add_argument("--source-root", help="Source root (default: the file's folder)")
    plan.add_argument(
        "--package-prefix",
        help="Dotted package prefix (default: inferred from the sources' imports)",
    )
    plan.add_argument("-o", dest="output", help="Write the document here")
    args = parser.parse_args(argv)
    try:
        return plan_command(
            file=args.file,
            workflow=args.workflow,
            hierarchy=args.hierarchy,
            hierarchy_budget=args.hierarchy_budget,
            best_effort=args.best_effort,
            source_root=args.source_root,
            package_prefix=args.package_prefix,
            output=args.output,
        )
    except ModuleNotFoundError as error:
        if error.name != "libcst":
            raise
        sys.stderr.write(NEEDS_LIBCST + "\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
