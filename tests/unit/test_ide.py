"""The editor draws a pyCircuit source from its Python text."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from pycircuit._ide.plan import main
from pycircuit._ide.sidecar import handle

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]


def _plan(tmp_path: Path, source: Path, *extra: str) -> dict:
    output = tmp_path / "plan.json"
    assert main(["plan", str(source), "-o", str(output), *extra]) == 0
    return json.loads(output.read_text(encoding="utf-8"))


def _families(graph: dict) -> dict[str, str]:
    return {
        node["label"]: node["meta"]["definitionAnnotations"][0]["name"]
        for node in graph["nodes"]
        if node.get("meta", {}).get("definitionAnnotations")
    }


def _links(graph: dict, role: str) -> set[tuple[str, str]]:
    labels = {node["id"]: node["label"] for node in graph["nodes"]}
    ports = {
        port["id"]: (labels[node["id"]], port["name"])
        for node in graph["nodes"]
        for port in node["ports"]
    }
    return {
        (".".join(ports[edge["from"]]), ".".join(ports[edge["to"]]))
        for edge in graph["edges"]
        if edge["meta"]["role"] == role
    }


def test_rules_queues_and_state_accesses(tmp_path: Path) -> None:
    source = REPO / "examples/queue_rule_pipeline/queue_rule_pipeline.py"
    doc = _plan(tmp_path, source, "--hierarchy")
    graph = doc["graph"]

    assert "errors" not in doc
    assert graph["id"] == "wf:QueueRulePipeline"
    assert _families(graph) == {
        "ingress": "queue",
        "egress": "queue",
        "accumulator": "instance",
        "transferred": "state",
        "transfer": "rule",
        "progress": "rule",
        "put": "method",
        "get": "method",
        "snapshot": "method",
    }
    # A state is a node of its own kind: Dialogram keeps `state` for an
    # automaton's states, which it draws as names without ports.
    (state,) = [node for node in graph["nodes"] if node["label"] == "transferred"]
    assert state["kind"] == "variable"
    assert [port["name"] for port in state["ports"]] == [""]
    # Each access is drawn the way its data moves.
    assert {
        ("ingress.pop", "transfer.ingress.pop"),
        ("transfer.accumulator.add", "accumulator.add"),
        ("transfer.egress.push", "egress.push"),
        ("put.ingress.push", "ingress.push"),
        ("egress.pop", "get.egress.pop"),
    } <= _links(graph, "access")
    # A state is one node, and each use of it one edge from its one port: a
    # Rule that writes it has no arrowhead, whatever it also reads.
    labels = {node["id"]: node["label"] for node in graph["nodes"]}
    (state,) = [node for node in graph["nodes"] if node["label"] == "transferred"]
    assert len(state["ports"]) == 1
    assert {
        labels[edge["toNode"]]: (edge["meta"]["access"], "undirected" in edge["meta"])
        for edge in graph["edges"]
        if edge["fromNode"] == state["id"]
    } == {
        "transfer": ("read-write", True),
        "snapshot": ("read", False),
        "progress": ("read", False),
    }
    # A Rule reading the module's inputs takes them as data.
    game = REPO / "examples/dodgeball_game/dodgeball_game.py"
    assert ("START.START", "advance_game.START") in _links(
        _plan(tmp_path, game)["graph"], "data"
    )
    # The child module is a drill-down with its own graph.
    (child,) = doc["hierarchy"]["children"]
    assert (child["path"], child["workflowName"]) == (["accumulator"], "Accumulator")
    assert _families(child["graph"]["graph"]) == {
        "total": "state",
        "add": "method",
        "snapshot": "method",
    }


def test_shared_reference_across_sources(tmp_path: Path) -> None:
    folder = REPO / "examples/sibling_calls"
    doc = _plan(tmp_path, folder / "sibling_calls.py", "--hierarchy")
    assert _links(doc["graph"], "reference") == {
        ("counter.self", "Writer.counter"),
        ("counter.self", "Reader.counter"),
    }
    # An anonymous instance is called by its module, in the diagram and in
    # the path that drills into it.
    paths = {tuple(child["path"]) for child in doc["hierarchy"]["children"]}
    assert paths == {("counter",), ("Writer",), ("Reader",)}

    writer = _plan(tmp_path, folder / "clients.py", "--workflow", "Writer")["graph"]
    assert _families(writer) == {"counter": "reference", "write": "rule"}
    assert _links(writer, "access") == {
        ("write.counter.increment", "counter.increment")
    }


def test_unfinished_source_still_draws(tmp_path: Path) -> None:
    source = tmp_path / "draft.py"
    header = "import pycircuit as ac\n\n\n@ac.module\ndef Draft(a: ac.u8) -> ac.u8:\n"
    source.write_text(header + "    return a + missing_name\n", encoding="utf-8")
    graph = _plan(tmp_path, source)["graph"]
    # A computation is named by its line, and opens on what it computes.
    assert ("a.a", "line 6.a") in _links(graph, "data")
    (logic,) = [node for node in graph["nodes"] if node["kind"] == "logic"]
    inside = logic["meta"]["inner"]
    assert sorted(node["label"] for node in inside["nodes"]) == ["+", "missing_name"]
    assert {
        "from": f"{logic['id']}/n0:out:out",
        "to": f"port:{logic['id']}:result",
    } in (inside["edges"])

    source.write_text(header + "    return a +\n", encoding="utf-8")
    doc = _plan(tmp_path, source, "--best-effort")
    assert doc["partial"] is True and doc["graph"]["nodes"] == []
    (error,) = doc["errors"]
    assert (error["file"], error["line"]) == (str(source), 6)


def test_leaf_bindings_structs_and_one_step_computations(tmp_path: Path) -> None:
    graph = _plan(tmp_path, REPO / "examples/fifo_loopback/fifo_loopback.py")["graph"]
    links = _links(graph, "data")
    # A queue bound to the module's values takes them as inputs.
    assert ("in_valid.in_valid", "buffer.in_valid") in links
    # A Struct built from values takes each field as an input.
    assert _families(graph)["FifoResult"] == "struct"
    assert ("buffer.ready", "FifoResult.in_ready") in links
    # The Struct it gives is a bundle, a port per field, which the editor
    # draws as one bus: the whole value is an edge from every field.
    (built,) = [node for node in graph["nodes"] if node["label"] == "FifoResult"]
    bundle = [port for port in built["ports"] if port["direction"] == "out"]
    assert [(port["name"], port["group"]) for port in bundle] == [
        ("in_ready", "result"),
        ("out_valid", "result"),
        ("out_data", "result"),
    ]
    assert {
        edge["from"] for edge in graph["edges"] if edge["toNode"] == "wf:output:result"
    } == {port["id"] for port in bundle}

    # A call of a function is a node of its own, with its parameters.
    fmac = _plan(tmp_path, REPO / "examples/bf16_fmac/bf16_fmac.py")["graph"]
    assert _families(fmac)["partial_products"] == "function"
    assert ("a_in.a_in", "partial_products.a_in") in _links(fmac, "data")

    source = REPO / "examples/functional_float/fp32_product_sum.py"
    graph = _plan(tmp_path, source)["graph"]
    # One operator is the node itself; each field it reads is written where
    # its edge ends.
    (line,) = [node for node in graph["nodes"] if node["label"] == "line 22"]
    assert line["type"] == "&" and "inner" not in line["meta"]
    paths = {
        edge["to"].rsplit(":", 1)[-1]: edge["meta"].get("toSliceLabel")
        for edge in graph["edges"]
        if edge["toNode"] == line["id"]
    }
    assert paths == {"left": "valid", "right": "valid"}
    # A field read leaves the field's own port of the bundle.
    assert ("product.valid", "line 22.left") in _links(graph, "data")


def _edit(file: Path, op: str, **args: object) -> dict:
    return handle({"file": str(file), "op": f"ac.{op}", "args": args})


def test_edits_rename_create_and_delete(tmp_path: Path) -> None:
    source = tmp_path / "queue_rule_pipeline.py"
    shutil.copy(REPO / "examples/queue_rule_pipeline/queue_rule_pipeline.py", source)
    module = {"workflow": "QueueRulePipeline"}
    for op, args in [
        ("renameNode", {"old": "accumulator", "new": "acc"}),
        ("renameNode", {"old": "transferred", "new": "moved"}),
        ("createNode", {"type": "Accumulator", "name": "spare"}),
        ("createTaskType", {"kind": "task", "name": "Doubler"}),
        ("createNode", {"type": "Doubler", "name": "doubler"}),
        # A palette entry declares what it picked: the type a queue or state
        # holds, or a Rule.
        (
            "createNode",
            {"name": "spool", "declare": "queue", "params": {"type": "Packet"}},
        ),
        (
            "createNode",
            {"name": "last", "declare": "state", "params": {"type": "Packet"}},
        ),
        ("createNode", {"name": "drain", "declare": "rule"}),
        (
            "createNode",
            {"name": "words", "declare": "sync_mem", "params": {"type": "ac.u8"}},
        ),
        # A table of a type, and a call of a function, by what it calls.
        (
            "createNode",
            {"name": "cache", "declare": "table", "params": {"type": "Packet"}},
        ),
        (
            "createNode",
            {"name": "joined", "declare": "function", "params": {"type": "ac.concat"}},
        ),
        ("deleteNode", {"name": "progress"}),
        (
            "updateNodeParameter",
            {"entity": "egress", "parameterName": "depth", "newValue": "4"},
        ),
    ]:
        assert _edit(source, op, **module, **args)["status"] == "ok", (op, args)

    graph = _plan(tmp_path, source)["graph"]
    families = _families(graph)
    assert {"acc", "moved", "spare", "doubler"} <= set(families)
    assert "progress" not in families
    created = ("spool", "last", "words", "drain", "cache", "ac.concat")
    assert [families[n] for n in created] == [
        "queue",
        "state",
        "memory",
        "rule",
        "state",
        "function",
    ]
    text = source.read_text()
    assert "last: Packet = Packet()" in text
    states = _edit(source, "listStateTypes")["diagnostic"]["candidates"]
    assert {"Packet", "ac.u8"} <= {candidate["value"] for candidate in states}
    # A rename reaches every use: the Rule now calls and writes the new names.
    assert ("transfer.acc.add", "acc.add") in _links(graph, "access")
    assert ("moved.", "transfer.moved") in _links(graph, "state")
    assert "egress = ac.queue[Packet](depth=4, latency=1)" in text

    # A Method's name is its callers' too: the diagram leaves it to the source.
    refused = _edit(source, "renameNode", **module, old="put", new="push")
    assert refused["status"] == "error"


def test_tuple_outputs_are_named_by_what_is_returned(tmp_path: Path) -> None:
    source = tmp_path / "pairs.py"
    source.write_text(
        "import pycircuit as ac\n\n\n"
        "@ac.struct\nclass PairWord:\n    a: ac.u8\n    b: ac.u8\n\n\n"
        "@ac.module\ndef Inc(value: ac.u8) -> ac.u8:\n    return value + 1\n\n\n"
        "@ac.module\n"
        "def Split(x: ac.u8, y: ac.u8) -> tuple[\n"
        "    ac.u8, PairWord, ac.u8, ac.u8, ac.u8, ac.u8, ac.u8, ac.u8, ac.u8\n"
        "]:\n"
        "    count: ac.u8 = 0\n"
        "    total = x + y\n"
        "    pair = PairWord(a=x, b=y)\n"
        "    a = Inc(x)\n\n"
        "    @ac.method\n"
        "    def b() -> ac.u8:\n"
        "        return count\n\n"
        "    return total, PairWord(a=y, b=x), x, x & y, pair.a, count, pair.b, "
        "y.trunc(4), a\n\n\n"
        "@ac.module\n"
        "def Top(x: ac.u8) -> tuple[ac.u8, ac.u8]:\n"
        "    total, *rest = Split(x, x)\n"
        "    return total, total\n",
        encoding="utf-8",
    )
    named = [
        "total",  # a name
        "pair_word",  # the Struct a call builds
        "result_2",  # a parameter's name: an instance's input has it
        "result_3",  # an expression
        "result_4",  # the field `a` names the instance `a`, which it is not
        "count",  # the state it returns
        "result_6",  # the field `b` names a Method: an instance's port has it
        "result_7",  # a method of a value
        "a",  # the instance it returns
    ]

    def outputs(graph: dict) -> list[str]:
        return [n["label"] for n in graph["nodes"] if n["kind"] == "wf-output"]

    split = _plan(tmp_path, source, "--workflow", "Split")["graph"]
    assert outputs(split) == named

    # A caller's instance has the same outputs. A name returned twice names
    # neither output.
    top = _plan(tmp_path, source, "--workflow", "Top")["graph"]
    (instance,) = [n for n in top["nodes"] if n["label"] == "Split"]
    assert {
        port.get("group") or port["name"]
        for port in instance["ports"]
        if port["direction"] == "out"
    } == set(named)
    assert outputs(top) == ["result_0", "result_1"]
    assert {
        ("Split.total", "result_0.result_0"),
        ("Split.total", "result_1.result_1"),
    } <= _links(top, "data")

    # An edit finds an output by its place in the return. The output is
    # called by what it returns, so it is renamed with it.
    answer = _edit(
        source,
        "connect",
        workflow="Split",
        from_port={"type": "workflow", "name": "y"},
        to_port={"type": "workflow", "name": "total"},
    )
    assert answer["status"] == "ok"
    assert "return y, PairWord(a=y, b=x), x, x & y, pair.a," in source.read_text()
    split = _plan(tmp_path, source, "--workflow", "Split")["graph"]
    assert outputs(split)[0] == "result_0"


def test_connections_are_call_arguments(tmp_path: Path) -> None:
    source = tmp_path / "wiring.py"
    source.write_text(
        "import pycircuit as ac\n\n\n"
        "@ac.module\ndef Inc(value: ac.u8, step: ac.u8) -> ac.u8:\n"
        "    return value + step\n\n\n"
        "@ac.module\ndef Top(a: ac.u8, b: ac.u8) -> ac.u8:\n"
        "    once = Inc(a, b)\n    return once\n",
        encoding="utf-8",
    )
    top = {"workflow": "Top"}

    def actor(name: str, port: str) -> dict:
        return {"type": "actor", "actor": name, "port": port}

    assert (
        _edit(source, "createNode", **top, type="Inc", name="twice")["status"] == "ok"
    )
    for source_port, target_port in [
        ({"type": "workflow", "name": "a"}, actor("twice", "value")),
        (actor("once", "result"), actor("twice", "step")),
        (actor("twice", "result"), {"type": "workflow", "name": "result"}),
    ]:
        answer = _edit(
            source, "connect", **top, from_port=source_port, to_port=target_port
        )
        assert answer["status"] == "ok"
    answer = _edit(source, "deleteEdge", **top, from_expr="'a'", to_expr="once.value")
    assert answer["status"] == "ok"

    text = source.read_text()
    assert "once = Inc(step=b)" in text
    assert "twice = Inc(value=a, step=once)" in text
    assert "return twice" in text
    assert _links(_plan(tmp_path, source)["graph"], "data") == {
        ("b.b", "once.step"),
        ("a.a", "twice.value"),
        ("once.result", "twice.step"),
        ("twice.result", "result.result"),
    }

    # An edit made against an older text is refused, not merged.
    stale = _edit(
        source, "deleteNode", **top, name="twice", expectedRevision="sha256:0"
    )
    assert stale["diagnostic"]["code"] == "concurrent_source_modification"


def test_sidecar_exports_a_drill_down() -> None:
    source = REPO / "examples/queue_rule_pipeline/queue_rule_pipeline.py"
    requests = [
        {"op": "ac.getCapabilities", "args": {}},
        {
            "file": str(source),
            "op": "ac.exportModuleGraph",
            "args": {
                "rootNetwork": "QueueRulePipeline",
                "instancePath": ["accumulator"],
            },
        },
    ]
    # The sidecar process imports this checkout's package, as this one does.
    path = [str(REPO / "python"), os.environ.get("PYTHONPATH", "")]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in path if p)}
    answers = []
    for request in requests:
        completed = subprocess.run(
            [sys.executable, "-m", "pycircuit._ide.sidecar"],
            input=json.dumps(request) + "\n",
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        answers.append(json.loads(completed.stdout))
    capabilities, export = answers

    assert "exportModuleGraph" in capabilities["diagnostic"]["supportedOps"]
    graph = export["diagnostic"]["graph"]
    assert graph["network"] == "Accumulator"
    families = {
        n["label"]: n["metadata"]["definitionAnnotations"][0]["name"]
        for n in graph["nodes"]
    }
    assert families == {"total": "state", "add": "method", "snapshot": "method"}
