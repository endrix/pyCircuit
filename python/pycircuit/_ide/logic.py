"""The inside of a logic node: the expression it computes, drawn as a graph.

Each operator, call, field read and constant of the expression is a node, and
each operand an edge into it. A value read from outside arrives at one of the
logic node's own inputs; the expression's value leaves by its outputs. The
graph is the node's ``meta.inner``, which an editor draws when the node is
opened in place.
"""

from __future__ import annotations

from typing import Any

import libcst as cst

from .model import Wire, dotted

_CODE = cst.Module(body=[])
#: Literals, drawn as the constant they are.
_LITERALS = (cst.Integer, cst.Float, cst.Imaginary, cst.SimpleString)
_LONGEST = 24


def _text(node: cst.CSTNode) -> str:
    text = " ".join(_CODE.code_for_node(node).split())
    return text if len(text) <= _LONGEST else text[: _LONGEST - 3] + "..."


def inner(wire: Wire, ident: str) -> dict[str, Any]:
    """The graph inside the logic node ``ident`` that computes ``wire``."""
    return _Inside(wire, ident).graph()


class _Inside:
    def __init__(self, wire: Wire, ident: str) -> None:
        self.wire, self.ident = wire, ident
        self.nodes: list[dict[str, Any]] = []
        self.edges: list[dict[str, str]] = []

    def graph(self) -> dict[str, Any]:
        expression, outputs = self.wire.expression, self.wire.outputs
        if isinstance(expression, cst.Call) and len(outputs) > 1:
            # Unpacked results are the call's own outputs.
            pins = self._call(expression, outputs)
        else:
            pins = [self.value(expression)] * len(outputs)
        for pin, output in zip(pins, outputs, strict=True):
            if pin:
                self.edges.append({"from": pin, "to": f"port:{self.ident}:{output}"})
        return {"nodes": self.nodes, "edges": self.edges}

    def node(
        self, label: str, operands: list[tuple[str, cst.CSTNode | str | None]]
    ) -> str:
        """A node with an input per operand, each fed by its value, and one
        output, which is returned."""
        return self._node(label, operands, ["out"])[0]

    def _node(
        self,
        label: str,
        operands: list[tuple[str, cst.CSTNode | str | None]],
        outputs: list[str],
        family: str = "logic",
    ) -> list[str]:
        # Pins are named under the logic node: two open at once share none.
        ident = f"{self.ident}/n{len(self.nodes)}"
        ports = [
            {"id": f"{ident}:in:{name}", "name": name, "direction": "in"}
            for name, _ in operands
        ]
        ports += [
            {"id": f"{ident}:out:{name}", "name": name, "direction": "out"}
            for name in outputs
        ]
        self.nodes.append(
            {
                "id": ident,
                "kind": "logic",
                "label": label,
                "ports": ports,
                "meta": {"definitionAnnotations": [{"name": family}]},
            }
        )
        for name, operand in operands:
            source = operand if isinstance(operand, str) else self.value(operand)
            if source:
                self.edges.append({"from": source, "to": f"{ident}:in:{name}"})
        return [f"{ident}:out:{name}" for name in outputs]

    def value(self, node: cst.CSTNode | None) -> str | None:
        """The pin carrying ``node``'s value."""
        if node is None:
            return None
        read = self.wire.reads.get(id(node))
        if read is not None:
            name, field = read
            pin = f"port:{self.ident}:in:{name}"
            return self.node(f".{field}", [("value", pin)]) if field else pin
        if isinstance(node, _LITERALS) or dotted(node) is not None:
            # A literal, or a name the module does not bind: a constant or
            # an Enum member, say.
            return self.node(_text(node), [])
        if isinstance(node, cst.BinaryOperation | cst.BooleanOperation):
            return self.node(
                _text(node.operator), [("left", node.left), ("right", node.right)]
            )
        if isinstance(node, cst.UnaryOperation):
            return self.node(_text(node.operator), [("operand", node.expression)])
        if isinstance(node, cst.Comparison):
            if len(node.comparisons) == 1:
                (target,) = node.comparisons
                return self.node(
                    _text(target.operator),
                    [("left", node.left), ("right", target.comparator)],
                )
            operands = [("0", node.left)] + [
                (str(i), c.comparator) for i, c in enumerate(node.comparisons, 1)
            ]
            label = " ".join(_text(c.operator) for c in node.comparisons)
            return self.node(label, operands)
        if isinstance(node, cst.IfExp):
            return self.node(
                "if", [("if", node.test), ("then", node.body), ("else", node.orelse)]
            )
        if isinstance(node, cst.Call):
            return self._call(node, ["out"])[0]
        if isinstance(node, cst.Attribute):
            return self.node(f".{node.attr.value}", [("value", node.value)])
        if isinstance(node, cst.Subscript):
            return self._subscript(node)
        if isinstance(node, cst.Tuple | cst.List):
            return self.node(
                "tuple", [(str(i), e.value) for i, e in enumerate(node.elements)]
            )
        # Anything else is one node of its own, fed by what it reads.
        return self.node(_text(node), self._reads_in(node))

    def _call(self, call: cst.Call, outputs: list[str]) -> list[str]:
        operands: list[tuple[str, cst.CSTNode | str | None]] = []
        name = dotted(call.func)
        if name is None:
            # A method of a computed value: the value is its first operand.
            name = (
                f".{call.func.attr.value}"
                if isinstance(call.func, cst.Attribute)
                else "call"
            )
            operands.append(("self", getattr(call.func, "value", call.func)))
        for i, argument in enumerate(call.args):
            key = argument.keyword.value if argument.keyword else f"arg{i}"
            operands.append((f"{argument.star}{key}", argument.value))
        family = self.wire.families.get(id(call), "logic")
        return self._node(name, operands, outputs, family)

    def _subscript(self, node: cst.Subscript) -> str | None:
        """A slice or an index: written on the node when it is static, else
        an operand."""
        indices = [element.slice for element in node.slice]
        if not any(self._reads_in(index) for index in indices):
            label = "[" + ", ".join(_text(index) for index in indices) + "]"
            return self.node(label, [("value", node.value)])
        operands = [("value", node.value)]
        for i, index in enumerate(indices):
            value = index.value if isinstance(index, cst.Index) else index
            operands.append((f"index{i}" if len(indices) > 1 else "index", value))
        return self.node("[ ]", operands)

    def _reads_in(self, node: cst.CSTNode) -> list[tuple[str, str]]:
        """The module values ``node`` reads, as operands named by what they
        read, each from the input it arrives at."""
        found: dict[str, str] = {}

        def visit(current: cst.CSTNode) -> None:
            read = self.wire.reads.get(id(current))
            if read is not None:
                found.setdefault(read[0], f"port:{self.ident}:in:{read[0]}")
                return
            for child in current.children:
                visit(child)

        visit(node)
        return list(found.items())
