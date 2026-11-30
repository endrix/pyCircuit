"""Module definitions -> Dialogram graph documents.

The document is the shape Dialogram's ``cli-plan`` acquisition reads from
``pycircuit-ide plan --format graph``: ``{"version", "graph": {"id", "nodes",
"edges", "subgraphs", "meta"}, "partial"?, "errors"?}``, with ``--hierarchy``
adding the ``hierarchy`` outline of nested instance graphs.

One module definition is one graph, drawn from what its source declares
(:mod:`pycircuit._ide.model`):

* its data inputs and outputs are ``wf-input`` / ``wf-output`` boundary nodes;
* a child instance is a node: an ordinary module is an ``instance`` the
  diagram drills into, a ``queue``, ``memory`` or ``register`` a standard leaf;
* its state, Rules, Methods and module reference parameters are nodes of
  their own families (a state of kind ``variable``, since Dialogram keeps
  ``state`` for an automaton's states), and a module-scope computation is a
  ``logic`` node;
* values are ``data`` edges; one that reads a field of its source says
  which where it ends (``meta.toSlice``);
* each use of a state is one ``state`` edge from it: a Rule or Method that
  writes it, whatever it also reads, has no arrowhead, and a reader one;
* each Method call of a Rule or Method is an ``access`` edge, drawn the way
  its data moves: towards the target when the call passes arguments (or its
  result is unused), away from it otherwise;
* a reference an instantiation passes (``Writer(counter)``) is a ``reference``
  edge from the instance it names to the receiving instance.
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any

from .logic import inner
from .model import Definition, Endpoint, Location, SourceModel

DOC_VERSION = "1.1"
ROOT_SCOPE = "scope:root"
#: Deeper than any real hierarchy; a guard against a definition nesting itself.
MAX_DEPTH = 32
DEFAULT_HIERARCHY_BUDGET = 500


def node_id(name: str) -> str:
    return f"node:{ROOT_SCOPE}:{name}"


class _Graph:
    """One graph under construction: nodes with their ports, and edges."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.ports: dict[str, dict[str, dict[str, Any]]] = {}
        self.owner: dict[str, str] = {}
        self.edges: dict[str, dict[str, Any]] = {}
        #: A port that carries a Struct is a bundle of one port per field,
        #: which the editor draws as one bus and opens on its fields.
        self.buses: dict[str, dict[str, str]] = {}

    def node(self, ident: str, kind: str, label: str, **fields: Any) -> str:
        if ident not in self.nodes:
            node = {"id": ident, "kind": kind, "label": label, "scope": ROOT_SCOPE}
            node.update({k: v for k, v in fields.items() if v is not None})
            self.nodes[ident] = node
            self.ports[ident] = {}
        return ident

    def port(
        self,
        node: str,
        key: str,
        direction: str,
        *,
        name: str | None = None,
        value_type: str | None = None,
        role: str = "data",
        fields: list[Any] | None = None,
    ) -> str:
        ident = f"port:{node}:{key}"
        if ident in self.buses:
            return ident
        shown = key if name is None else name
        if fields and len(fields) > 1 and ident not in self.ports[node]:
            members = self.buses[ident] = {}
            for part in fields:
                member = members[part.name] = f"{ident}.{part.name}"
                port = {
                    "id": member,
                    "name": part.name,
                    "direction": direction,
                    "role": role,
                    "group": shown,
                }
                if part.type:
                    port["type"] = part.type
                self.ports[node][member] = port
                self.owner[member] = node
            self.owner[ident] = node
            return ident
        if ident not in self.ports[node]:
            port: dict[str, Any] = {
                "id": ident,
                "name": key if name is None else name,
                "direction": direction,
                "role": role,
            }
            if value_type:
                port["type"] = value_type
            self.ports[node][ident] = port
            self.owner[ident] = node
        return ident

    def edge(self, source: str, target: str, role: str, **meta: Any) -> None:
        """A connection. Between bundles it is one edge per field: a field
        read leaves its own, and a whole Struct every one of them."""
        sources, targets = self.buses.get(source), self.buses.get(target)
        # The field an edge reads is written where the edge ends: edges that
        # read different fields of one port share their first stretch, and
        # each ends at a port of its own.
        field = meta.pop("label", None)
        if field:
            meta["toSlice"] = meta["toSliceLabel"] = field
        read = str(field or "").split(".")[0]
        if sources and read in sources:
            source, sources = sources[read], None
        if sources and targets:
            shared = [name for name in sources if name in targets]
            pairs = [(sources[name], targets[name]) for name in shared] or list(
                zip(sources.values(), targets.values(), strict=False)
            )
        elif sources:
            pairs = [(member, target) for member in sources.values()]
        elif targets:
            pairs = [(source, member) for member in targets.values()]
        else:
            pairs = [(source, target)]
        for source, target in pairs:
            ident = f"edge:{source}->{target}"
            if ident not in self.edges:
                self.edges[ident] = {
                    "id": ident,
                    "from": source,
                    "to": target,
                    "fromNode": self.owner[source],
                    "toNode": self.owner[target],
                    "scope": ROOT_SCOPE,
                    "meta": {"role": role, **{k: v for k, v in meta.items() if v}},
                }

    def finish(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        nodes = [
            {**node, "ports": list(self.ports[ident].values())}
            for ident, node in self.nodes.items()
        ]
        return nodes, list(self.edges.values())


def _meta(family: str, where: Location | None) -> dict[str, Any]:
    meta: dict[str, Any] = {"definitionAnnotations": [{"name": family}]}
    if where:
        meta["source"] = where.to_json()
    return meta


def _signature(arguments: list[Any], results: list[Any]) -> str:
    text = ", ".join(f"{a.name}: {a.type}" if a.type else a.name for a in arguments)
    types = [r.type or "?" for r in results]
    if not types:
        return f"({text})"
    returns = types[0] if len(types) == 1 else f"tuple[{', '.join(types)}]"
    return f"({text}) -> {returns}"


def document(
    definition: Definition, errors: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """The graph document of one module definition."""
    return _ModuleGraph(definition).document(errors or [])


class _ModuleGraph:
    def __init__(self, definition: Definition) -> None:
        self.d = definition
        self.graph = _Graph()
        self.instances = {i.id: i for i in definition.instances}
        self.wires = {w.id: w for w in definition.wires}
        self.constants = 0

    def document(self, errors: list[dict[str, Any]]) -> dict[str, Any]:
        d, graph = self.d, self.graph
        for port in d.inputs:
            ident = graph.node(f"wf:input:{port.name}", "wf-input", port.name)
            graph.port(ident, "out", "out", name=port.name, value_type=port.type)
        for port in d.outputs:
            ident = graph.node(f"wf:output:{port.name}", "wf-output", port.name)
            graph.port(ident, "in", "in", name=port.name, value_type=port.type)
        for name, module in d.references.items():
            meta = _meta("reference", d.location)
            meta["referencedEntityName"] = module.name
            meta["referencedSource"] = module.location.to_json()
            graph.node(node_id(name), "reference", name, type=module.name, meta=meta)
        for instance in d.instances:
            self._instance_node(instance)
        for name, value_type, where in d.states:
            # Of kind `variable`: Dialogram keeps `state` for an automaton's
            # states, which it draws as names without ports.
            ident = graph.node(
                node_id(name),
                "variable",
                name,
                type=value_type,
                meta=_meta("state", where),
            )
            # One unnamed port: every use of the state is an edge from it.
            graph.port(
                ident, "state", "out", name="", value_type=value_type, role="state"
            )
        for actor in d.actors:
            ident = graph.node(
                node_id(actor.name),
                actor.kind,
                actor.name,
                type=_signature(actor.arguments, actor.results),
                meta=_meta(actor.kind, actor.location),
            )
            for port in actor.results if actor.kind == "rule" else []:
                # A Rule's result is a value of the module's wiring.
                graph.port(
                    ident, port.name, "out", value_type=port.type, fields=port.fields
                )
        # Every port before any edge: an edge finds a bundle where it ends.
        for instance in d.instances:
            self._instance_ports(instance)
        for instance in d.instances:
            self._instance_wires(instance)
        for actor in d.actors:
            for name, endpoint in actor.captures:
                self._wire(endpoint, node_id(actor.name), f"capture:{name}", name)
            self._accesses(node_id(actor.name), actor.accesses)
        for wire in d.wires:
            if wire.family:
                # A call is drawn whether or not its value is used yet.
                self._logic(wire.id, wire.outputs[0])
        for port, endpoint in d.results:
            source = self._source(endpoint)
            if source:
                target = f"port:wf:output:{port}:in"
                if target in graph.owner:
                    graph.edge(source, target, "data", label=endpoint.field)

        nodes, edges = graph.finish()
        meta: dict[str, Any] = {
            "file": str(d.file),
            "unitKind": d.kind,
            "symbol": d.name,
            "source": d.location.to_json(),
        }
        doc: dict[str, Any] = {
            "version": DOC_VERSION,
            "graph": {
                "id": f"wf:{d.name}",
                "nodes": nodes,
                "edges": edges,
                "subgraphs": [_root_scope(nodes, edges)],
                "meta": meta,
            },
        }
        if errors:
            doc["partial"] = True
            doc["errors"] = errors
        return doc

    def _instance_node(self, instance: Any) -> None:
        meta = _meta(instance.family, instance.location)
        meta["referencedEntityName"] = instance.callee
        if instance.parameters:
            meta["parameters"] = instance.parameters
        if instance.definition is not None:
            meta["networkInstance"] = True
            meta["referencedSource"] = instance.definition.location.to_json()
        self.graph.node(
            node_id(instance.id),
            "instance",
            instance.id,
            type=instance.callee,
            meta=meta,
        )

    def _instance_ports(self, instance: Any) -> None:
        ident = node_id(instance.id)
        definition = instance.definition
        if definition is None:
            return
        inputs = {p.name: p for p in definition.inputs}
        # Every input has its port, bound or not, for an edit to connect.
        for name in definition.parameters:
            if name in definition.references:
                self.graph.port(ident, name, "in", role="reference")
            else:
                port = inputs[name]
                self.graph.port(
                    ident, name, "in", value_type=port.type, fields=port.fields
                )
        for port in definition.outputs:
            self.graph.port(
                ident, port.name, "out", value_type=port.type, fields=port.fields
            )

    def _instance_wires(self, instance: Any) -> None:
        ident = node_id(instance.id)
        definition = instance.definition
        types = {p.name: p.type for p in definition.inputs} if definition else {}
        for argument in instance.arguments:
            if argument.reference:
                self._reference(argument, ident)
            else:
                self._wire(
                    argument.value,
                    ident,
                    argument.formal,
                    argument.formal,
                    types.get(argument.formal),
                )

    def _reference(self, argument: Any, ident: str) -> None:
        handle = argument.value
        target = self.graph.port(ident, argument.formal, "in", role="reference")
        if handle is None or node_id(handle.node) not in self.graph.nodes:
            return
        source = self.graph.port(node_id(handle.node), "self", "out", role="reference")
        self.graph.edge(source, target, "reference")

    def _wire(
        self,
        endpoint: Endpoint | None,
        node: str,
        key: str,
        name: str,
        value_type: str | None = None,
    ) -> None:
        source = self._source(endpoint)
        if source:
            target = self.graph.port(node, key, "in", name=name, value_type=value_type)
            if endpoint.kind == "state":
                self.graph.edge(
                    source, target, "state", label=endpoint.field, access="read"
                )
            else:
                self.graph.edge(source, target, "data", label=endpoint.field)

    def _source(self, endpoint: Endpoint | None) -> str | None:
        """The port that drives a wire from ``endpoint``, made if needed."""
        if endpoint is None:
            return None
        graph = self.graph
        if endpoint.kind == "input":
            boundary = f"wf:input:{endpoint.node}"
            return f"port:{boundary}:out" if boundary in graph.nodes else None
        if endpoint.kind == "state":
            return graph.port(node_id(endpoint.node), "state", "out")
        if endpoint.kind in ("instance", "rule") and endpoint.port is not None:
            holder = node_id(endpoint.node)
            return (
                graph.port(holder, endpoint.port, "out")
                if holder in graph.nodes
                else None
            )
        if endpoint.kind == "constant":
            self.constants += 1
            ident = graph.node(
                node_id(f"constant{self.constants}"),
                "constant",
                endpoint.node,
                meta=_meta("logic", None),
            )
            return graph.port(ident, "out", "out")
        if endpoint.kind == "wire":
            return self._logic(endpoint.node, endpoint.port or "out")
        return None

    def _logic(self, wire_id: str, output: str) -> str:
        """One module-scope computation: the values it reads in, each value
        bound from it out."""
        ident = node_id(wire_id)
        wire = self.wires[wire_id]
        if wire.family and ident not in self.graph.nodes:
            self._called(ident, wire)
        if ident not in self.graph.nodes:
            meta = _meta("logic", wire.location)
            meta["facts"] = [
                {
                    "label": "Computes",
                    "value": f"```python\n{wire.code}\n```",
                    "markdown": True,
                }
            ]
            steps = inner(wire, ident)
            nodes, edges = steps["nodes"], steps["edges"]
            feeds = {e["to"]: e["from"] for e in edges}
            own = f"port:{ident}:in:"
            # A field read straight from an input is the path its edge
            # carries, not a step.
            picks = {
                f"{n['id']}:out:out": (source.removeprefix(own), n["label"][1:])
                for n in nodes
                if n["label"].startswith(".")
                and (source := feeds.get(f"{n['id']}:in:value", "")).startswith(own)
            }
            computing = [n for n in nodes if f"{n['id']}:out:out" not in picks]
            # The step that gives its value names what it computes.
            last = next(
                (
                    e["from"].split(":out:")[0]
                    for e in edges
                    if e["to"].startswith(f"port:{ident}:")
                ),
                None,
            )
            computes = next((n["label"] for n in nodes if n["id"] == last), None)
            flat = len(computing) <= 1
            if not flat:
                # More than one step: opened in place, it draws them.
                meta["inner"] = steps
            self.graph.node(ident, "logic", wire.label, type=computes, meta=meta)
            if flat:
                # One step is the node itself: its inputs are the step's.
                inputs = dict(wire.inputs)
                for pin in (computing or nodes)[0]["ports"]:
                    read, path = picks.get(feeds.get(pin["id"], ""), ("", ""))
                    if not read:
                        read = feeds.get(pin["id"], "").removeprefix(own)
                    if pin["direction"] == "in" and read in inputs:
                        endpoint = inputs[read]
                        if path:
                            joined = ".".join(filter(None, [endpoint.field, path]))
                            endpoint = replace(endpoint, field=joined)
                        operand = pin["name"]
                        self._wire(endpoint, ident, f"in:{operand}", operand)
            else:
                for name, endpoint in wire.inputs:
                    self._wire(endpoint, ident, f"in:{name}", name)
            for name in wire.outputs:
                self.graph.port(ident, name, "out")
        return self.graph.port(ident, output, "out")

    def _called(self, ident: str, wire: Any) -> None:
        """One call of a Struct, a function or a Rule template: an input per
        field or parameter, in order, each fed by its argument."""
        family = wire.family
        meta = _meta(family, wire.location)
        meta["facts"] = [
            {
                "label": "Builds" if family == "struct" else "Calls",
                "value": f"```python\n{wire.code}\n```",
                "markdown": True,
            }
        ]
        self.graph.node(ident, family, wire.label, type=family, meta=meta)
        types = {f.name: f.type for f in wire.fields}
        for part in wire.fields:
            self.graph.port(
                ident,
                f"in:{part.name}",
                "in",
                name=part.name,
                value_type=part.type,
                fields=part.fields,
            )
        # Its outputs before its inputs are wired: a value may feed back.
        for index, name in enumerate(wire.outputs):
            result = wire.results[index] if index < len(wire.results) else None
            self.graph.port(
                ident,
                name,
                "out",
                value_type=result.type if result else None,
                fields=result.fields if result else None,
            )
        for name, endpoint in wire.inputs:
            self._wire(endpoint, ident, f"in:{name}", name, types.get(name))

    def _accesses(self, actor: str, accesses: list[Any]) -> None:
        """A Rule's or Method's effects: one ``state`` edge from each state it
        uses, and an ``access`` edge for each Method it calls. Every read
        observes the committed value, so reading and writing a state is one
        edge, without an arrowhead, and no loop."""
        uses: dict[str, set[str]] = {}
        for access in accesses:
            if access.target.kind == "state":
                uses.setdefault(access.target.node, set()).add(access.operation)
            else:
                self._access(actor, access)
        for state, operations in uses.items():
            if node_id(state) not in self.graph.nodes:
                continue
            source = self.graph.port(node_id(state), "state", "out")
            target = self.graph.port(
                actor, f"state:{state}", "in", name=state, role="state"
            )
            writes = "write" in operations
            mode = "-".join(op for op in ("read", "write") if op in operations)
            self.graph.edge(source, target, "state", access=mode, undirected=writes)

    def _access(self, actor: str, access: Any) -> None:
        target, graph = access.target, self.graph
        holder = node_id(target.node)
        if holder not in graph.nodes:
            return
        if target.kind == "method":
            operation, label = "call", target.node
        else:
            operation = access.operation
            label = f"{graph.nodes[holder]['label']}.{operation}"
        inward = access.inward
        there = graph.port(holder, operation, "in" if inward else "out", role="access")
        here = graph.port(
            actor,
            f"{label}:{'out' if inward else 'in'}",
            "out" if inward else "in",
            name=label,
            role="access",
        )
        if inward:
            graph.edge(here, there, "access", operation=access.operation)
        else:
            graph.edge(there, here, "access", operation=access.operation)


def _root_scope(
    nodes: list[dict[str, Any]], edges: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "id": ROOT_SCOPE,
        "kind": "root",
        "parent": None,
        "controlNodeId": None,
        "children": [],
        "nodes": [n["id"] for n in nodes],
        "edges": [e["id"] for e in edges],
    }


def hierarchy(
    root: Definition, budget: int = DEFAULT_HIERARCHY_BUDGET
) -> dict[str, Any]:
    """The root's document plus ``hierarchy``, the ``{graph, hierarchy}``
    envelope Dialogram's hierarchy cache reads: every nested instance with its
    own document, breadth first under ``budget``. A path step is the instance's
    label. An instance past the budget, past :data:`MAX_DEPTH` or of a
    definition on its own lineage is listed ``truncated`` without a graph."""
    top = _entry(root, [], None)
    graphs = 1
    queue = deque([(root, top, ((root.file, root.name),))])
    while queue:
        parent, entry, lineage = queue.popleft()
        for instance in parent.instances:
            child = instance.definition
            if child is None:
                continue
            path = [*entry["path"], instance.id]
            key = (child.file, child.name)
            if len(path) > MAX_DEPTH or key in lineage or graphs >= budget:
                entry["children"].append(
                    {
                        "path": path,
                        "workflowName": child.name,
                        "sourcePath": str(child.file),
                        "nodeId": node_id(instance.id),
                        "children": [],
                        "truncated": True,
                    }
                )
                continue
            nested = _entry(child, path, node_id(instance.id))
            graphs += 1
            entry["children"].append(nested)
            queue.append((child, nested, (*lineage, key)))
    exported = top.pop("graph")
    return {**exported, "hierarchy": top}


def _entry(
    definition: Definition, path: list[str], ident: str | None
) -> dict[str, Any]:
    doc = document(definition)
    entry: dict[str, Any] = {
        "path": path,
        "workflowName": definition.name,
        "sourcePath": str(definition.file),
        "children": [],
        "graph": doc,
        "nodeCount": sum(
            1
            for n in doc["graph"]["nodes"]
            if n["kind"] not in ("wf-input", "wf-output")
        ),
    }
    if ident:
        entry["nodeId"] = ident
    return entry


def nested(root: Definition, path: list[str]) -> Definition:
    """The definition an instance path under ``root`` reaches."""
    current = root
    for step in path:
        found = next((i for i in current.instances if i.id == step), None)
        if found is None or found.definition is None:
            raise LookupError(f"{current.name} has no module instance {step!r}", [])
        current = found.definition
    return current


def pick_module(model: SourceModel, requested: str | None) -> Definition:
    """The module a request is about.

    ``requested`` wins. Otherwise the file's top: the module no other module
    in the file instantiates, a System first, then the one named like the
    file, then the first. A :class:`LookupError` carries the candidates.
    """
    modules = list(model.definitions.values())
    names = [m.name for m in modules]
    if requested:
        if requested in model.definitions:
            return model.definitions[requested]
        raise LookupError(f"no module {requested!r} in {model.path.name}", names)
    if not modules:
        raise LookupError(f"{model.path.name} defines no module", names)
    used = {i.callee for m in modules for i in m.instances}
    tops = [m for m in modules if m.name not in used] or modules
    systems = [m for m in tops if m.kind == "system"]
    if len(systems) == 1:
        return systems[0]
    stem = model.path.stem.replace("_", "").lower()
    for module in tops:
        if module.name.lower() == stem:
            return module
    return tops[0]


def failure_document(
    name: str, file: Path, errors: list[dict[str, Any]]
) -> dict[str, Any]:
    """An empty partial document for a file that cannot be drawn."""
    return {
        "version": DOC_VERSION,
        "partial": True,
        "errors": errors,
        "graph": {
            "id": f"wf:{name}",
            "nodes": [],
            "edges": [],
            "subgraphs": [_root_scope([], [])],
            "meta": {"file": str(file)},
        },
    }


def syntax_errors(model: SourceModel) -> list[dict[str, Any]]:
    error = model.error
    if error is None:
        return []
    return [
        {
            "message": f"invalid syntax: {error.message}",
            "severity": "error",
            "file": str(model.path),
            "line": error.raw_line,
            "column": error.raw_column + 1,
        }
    ]


__all__ = [
    "DEFAULT_HIERARCHY_BUDGET",
    "document",
    "failure_document",
    "hierarchy",
    "nested",
    "pick_module",
    "syntax_errors",
]
