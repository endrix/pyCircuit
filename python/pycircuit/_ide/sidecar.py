"""``pycircuit-sidecar``: the diagram editor's requests about one source.

The Dialogram platform starts one process per request, writes one JSON line on
stdin, ``{"file": <absolute path>, "op": "ac.<operation>", "args": {...}}``,
and reads the answer from stdout: ``{"status": "ok", "file", "revision",
"diagnostic"}``, or ``{"status": "error", "file", "revision", "message",
"diagnostic": {"code", ...}}``. ``revision`` is ``sha256:<hex>`` of the file's
bytes. An edit that carries ``args.expectedRevision`` is refused with
``concurrent_source_modification`` when the file has changed since. The process
always exits 0; a failure is an answer.

Queries:

* ``getCapabilities``: the protocol version and the operations answered here;
* ``exportModuleGraph``: one module's graph, the one ``args.network`` (or
  ``args.workflow``) names, else the file's top; ``args.rootNetwork`` with
  ``args.instancePath`` names the module an instance path under a root
  reaches;
* ``listTaskTypes``: the modules the source can instantiate;
* ``listInstanceNames``: the names the module ``args.workflow`` binds;
* ``listQueueTypes``, ``listStateTypes``, ``listTableTypes``,
  ``listMemoryTypes``, ``listActorKinds``, ``listFunctions`` and
  ``listStructTypes``: the ``candidates`` a palette entry picks from, the types
  a queue, state or table can hold, each memory of each type, a Rule and a
  Method, the functions a value can call, or the Structs it can build.

Edits, each on the module ``args.workflow`` names (see
:mod:`pycircuit._ide.edit`): ``createNode``, ``createTaskType``,
``renameNode``, ``deleteNode``, ``connect``, ``deleteEdge`` and
``updateNodeParameter``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

PREFIX = "ac"
PROTOCOL_VERSION = 2
EXPORT_OP = "exportModuleGraph"
#: Each list query's answer, from the source.
LISTS: dict[str, Callable[[Any], dict[str, Any]]] = {
    "listTaskTypes": lambda e: {"types": e.types()},
    "listInstanceNames": lambda e: {"names": e.names()},
    "listQueueTypes": lambda e: {"candidates": e.candidates("queue")},
    "listStateTypes": lambda e: {"candidates": e.candidates("state")},
    "listMemoryTypes": lambda e: {"candidates": e.candidates("memory")},
    "listActorKinds": lambda e: {"candidates": e.candidates("actor")},
    "listTableTypes": lambda e: {"candidates": e.candidates("table")},
    "listFunctions": lambda e: {"candidates": e.candidates("function")},
    "listStructTypes": lambda e: {"candidates": e.candidates("struct")},
}
QUERIES = ("getCapabilities", EXPORT_OP, *LISTS)

#: Each edit, from its request arguments (the platform's names for them).
EDITS: dict[str, Callable[[Any, dict[str, Any]], None]] = {
    "createNode": lambda e, a: e.create(
        a.get("type"), a.get("name"), a.get("params") or {}, a.get("declare")
    ),
    "createTaskType": lambda e, a: e.create_type(a.get("kind"), a.get("name")),
    "renameNode": lambda e, a: e.rename(a.get("old"), a.get("new")),
    "deleteNode": lambda e, a: e.delete(a.get("name")),
    "connect": lambda e, a: e.connect(a.get("from_port"), a.get("to_port")),
    "deleteEdge": lambda e, a: e.disconnect(a.get("to_expr")),
    "updateNodeParameter": lambda e, a: e.set_parameter(
        a.get("entity"), a.get("parameterName"), a.get("newValue")
    ),
}
OPERATIONS = (*QUERIES, *EDITS)


def revision(file: Path) -> str:
    try:
        return "sha256:" + hashlib.sha256(file.read_bytes()).hexdigest()
    except OSError:
        return ""


def _ok(diagnostic: dict[str, Any], file: Path | None = None) -> dict[str, Any]:
    answer: dict[str, Any] = {"status": "ok", "diagnostic": diagnostic}
    if file is not None:
        answer.update(file=str(file), revision=revision(file))
    return answer


def _error(
    message: str, code: str, file: Path | None = None, **details: Any
) -> dict[str, Any]:
    answer: dict[str, Any] = {
        "status": "error",
        "message": message,
        "diagnostic": {"code": code, **details},
    }
    if file is not None:
        answer.update(file=str(file), revision=revision(file))
    return answer


def handle(request: dict[str, Any]) -> dict[str, Any]:
    op = str(request.get("op", ""))
    operation = op.removeprefix(f"{PREFIX}.")
    args = dict(request.get("args") or {})
    if operation == "getCapabilities":
        return _ok(
            {
                "protocolVersion": PROTOCOL_VERSION,
                "supportedOps": list(OPERATIONS),
                "features": {},
                # The create-node flow reads this older, prefixed form.
                "capabilities": {"supportedOps": [f"{PREFIX}.{o}" for o in OPERATIONS]},
            }
        )
    if operation not in OPERATIONS:
        return _error(
            f"{op or 'a request without an op'} is not supported", "unsupported_op"
        )
    file = Path(str(request.get("file", "")))
    try:
        return (
            _export(file, args)
            if operation == EXPORT_OP
            else _edit(file, operation, args)
        )
    except ModuleNotFoundError as error:
        if error.name != "libcst":
            raise
        from .plan import NEEDS_LIBCST

        return _error(NEEDS_LIBCST, "missing_dependency")


def _export(file: Path, args: dict[str, Any]) -> dict[str, Any]:
    from .graph import document, nested, pick_module, syntax_errors
    from .model import load

    try:
        model = load(file)
    except OSError as error:
        return _error(f"cannot read {file}: {error.strerror}", "unreadable_source")
    errors = syntax_errors(model)
    if errors:
        return _error(errors[0]["message"], "invalid_source", file, errors=errors)
    try:
        root = args.get("rootNetwork")
        if root:
            module = nested(
                pick_module(model, root), list(args.get("instancePath") or [])
            )
        else:
            module = pick_module(model, args.get("network") or args.get("workflow"))
    except LookupError as error:
        return _error(error.args[0], "unknown_module", file, candidates=error.args[1])
    return _ok({"graph": payload(document(module))}, file)


def _edit(file: Path, operation: str, args: dict[str, Any]) -> dict[str, Any]:
    """A list query or an edit of the module ``args.workflow`` names."""
    from .edit import EditError, SourceEdit

    expected = args.pop("expectedRevision", None)
    if expected is not None and str(expected) != revision(file):
        return _error(
            "the source changed since expectedRevision",
            "concurrent_source_modification",
            file,
            expectedRevision=str(expected),
            actualRevision=revision(file),
        )
    try:
        edit = SourceEdit(file, args.get("workflow"))
        if operation in LISTS:
            return _ok(LISTS[operation](edit), file)
        before = file.read_text(encoding="utf-8")
        EDITS[operation](edit, args)
        text = edit.text()
    except OSError as error:
        return _error(f"cannot read {file}: {error.strerror}", "unreadable_source")
    except EditError as error:
        return _error(str(error), error.code, file, **error.details)
    if text != before:
        file.write_text(text, encoding="utf-8")
    return _ok({}, file)


def payload(doc: dict[str, Any]) -> dict[str, Any]:
    """A graph document in the sidecar's raw shape: node metadata under
    ``metadata`` with the source ``location`` beside it, and edge ends as
    ``{"portId"}``."""
    graph = doc["graph"]
    nodes = []
    for node in graph["nodes"]:
        metadata = dict(node.get("meta", {}))
        location = metadata.pop("source", None)
        raw = {key: value for key, value in node.items() if key != "meta"}
        raw["metadata"] = metadata
        if location:
            raw["location"] = location
        nodes.append(raw)
    edges = [
        {
            "id": edge["id"],
            "from": {"portId": edge["from"]},
            "to": {"portId": edge["to"]},
            "scope": edge["scope"],
            "metadata": edge["meta"],
        }
        for edge in graph["edges"]
    ]
    return {
        "network": graph["id"].removeprefix("wf:"),
        "nodes": nodes,
        "edges": edges,
        "metadata": graph["meta"],
    }


def main() -> int:
    line = next((text for text in sys.stdin.read().splitlines() if text.strip()), "")
    try:
        request = json.loads(line)
        response = handle(request) if isinstance(request, dict) else None
        if response is None:
            response = _error("the request is not a JSON object", "bad_request")
    except json.JSONDecodeError as error:
        response = _error(f"the request is not JSON: {error.msg}", "bad_request")
    except Exception as error:  # noqa: BLE001 - every failure is an answer
        response = _error(f"{type(error).__name__}: {error}", "internal_error")
    sys.stdout.write(json.dumps(response) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
