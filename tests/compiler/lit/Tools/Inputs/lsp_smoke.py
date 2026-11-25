"""Drive pycircuit-lsp-server over stdio: the MLIR viewer's region/block tree of
a document, beside MLIR's own language server requests."""

import json
import pathlib
import subprocess
import sys

server, document = sys.argv[1], pathlib.Path(sys.argv[2]).resolve()
process = subprocess.Popen([server], stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def send(message):
    body = json.dumps({"jsonrpc": "2.0", **message}).encode()
    process.stdin.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
    process.stdin.flush()


def receive():
    length = 0
    while (line := process.stdout.readline()) not in (b"\r\n", b""):
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":")[1])
    return json.loads(process.stdout.read(length))


def request(ident, method, params):
    send({"id": ident, "method": method, "params": params})
    while (message := receive()).get("id") != ident:
        pass
    assert "error" not in message, message
    return message["result"]


uri = document.as_uri()
initialized = request(1, "initialize", {"processId": None, "capabilities": {}})
assert initialized["capabilities"]["experimental"]["mlir"]["regionBlockTree"] is True
send({"method": "initialized", "params": {}})
opened = {"uri": uri, "languageId": "mlir", "version": 1, "text": document.read_text()}
send({"method": "textDocument/didOpen", "params": {"textDocument": opened}})
tree = request(2, "mlir/regionBlockTree", {"textDocument": {"uri": uri}})
operations = {op["id"]: op for op in tree["operations"]}
by_name = {}
for op in operations.values():
    by_name.setdefault(op["name"], []).append(op)
(constant,) = by_name["ac.bits.constant"]
assert constant["resultNames"] == ["%value"]
assert constant["sourceLocation"] == {"file": "top.py", "line": 3, "column": 5}
(module,) = by_name["ac.module"]
assert operations[constant["parentOperationId"]] is module
# A pyCircuit module's body is a set of operations, as the registered dialect
# says through MLIR's region-kind interface.
(body,) = [r for r in tree["regions"] if r["parentOperationId"] == module["id"]]
assert body["regionKind"] == "graph"
# Each call names its callee: the declaration, resolved to its operation.
calls = by_name["func.call"]
assert [call["operandNames"] for call in calls] == [["%a"], ["%once"]]
for call in calls:
    (reference,) = call["symbolRefs"]
    target = operations[reference["targetOperationId"]]
    assert (reference["kind"], target["name"], target["symbolName"]) == (
        "invokes",
        "func.func",
        "inc",
    )

# Everything else is MLIR's own server, reached through this one.
start = constant["range"]["start"]
where = {"line": start["line"], "character": start["character"] + 1}
hover = request(
    3, "textDocument/hover", {"textDocument": {"uri": uri}, "position": where}
)
assert "ac.bits.constant" in hover["contents"]["value"]
request(4, "shutdown", None)
send({"method": "exit"})
assert process.wait(timeout=30) == 0
