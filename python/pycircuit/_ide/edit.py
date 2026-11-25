# ruff: noqa: N802 -- libcst dispatches visit_<Node> methods by node class.
"""Source edits a diagram asks for, made on the Python text with libcst.

An edit reads the source as :mod:`pycircuit._ide.model` does, changes the
statements of one module definition and returns the new text, keeping the
formatting and comments of everything it does not change:

* ``create`` adds an instance of a module the source can call,
  ``name = Module()``, and leaves its inputs for ``connect`` to bind; or it
  declares state, a queue or a memory of a type the source names, or an empty
  Rule or Method; ``create_type`` adds a new module to instantiate;
* ``rename`` renames an instance, state or Rule and each use of it in the
  module; an anonymous instance gets the name as its binding;
* ``delete`` removes what declares an instance, state, Rule, Method or input;
* ``connect`` binds an instance's input (``formal=value``) or sets the value a
  module output returns; ``disconnect`` removes an instance's argument;
* ``set_parameter`` rewrites a leaf's configuration, such as a queue's
  ``depth``, or a module instance's static keyword.

What a Rule or Method does, and a module-scope computation, are code: the
diagram draws them and the source changes them. An edit compiles nothing; the
compiler stays the authority on whether the result is a design.
"""

from __future__ import annotations

import keyword
from pathlib import Path
from typing import Any

import libcst as cst

from .graph import document, pick_module
from .model import (
    VALUE_FUNCTIONS,
    Definition,
    Instance,
    Resolver,
    SourceReader,
    dotted,
    flatten,
)
from .project import discover

#: The standard leaves the palette declares, by constructor: what a new one is
#: configured with, and what it is.
LEAVES = {
    "table": ("init=0", ""),
    "queue": ("depth=2, latency=1", ""),
    "sync_mem": ("depth=16", "synchronous read"),
    "sync_mem_dp": ("depth=16", "synchronous read, two read ports"),
    "byte_mem": ("depth=16", "asynchronous read, whole-byte words"),
}
MEMORIES = ("sync_mem", "sync_mem_dp", "byte_mem")


class EditError(Exception):
    """An edit the source cannot take, with a code the editor can act on."""

    def __init__(
        self, message: str, code: str = "unsupported_edit", **details: Any
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details


def _identifier(name: Any) -> str:
    text = str(name or "").strip()
    if not text.isidentifier() or keyword.iskeyword(text):
        raise EditError(f"{text!r} is not a Python name", "invalid_name")
    return text


def _expression(text: Any) -> cst.BaseExpression:
    try:
        return cst.parse_expression(str(text).strip())
    except cst.ParserSyntaxError:
        raise EditError(
            f"{text!r} is not a Python expression", "invalid_value"
        ) from None


def _drop(items: list[Any], index: int) -> list[Any]:
    """``items`` without the one at ``index``; the new last one keeps the
    comma style of the old last one."""
    kept = items[:index] + items[index + 1 :]
    if index == len(items) - 1 and kept:
        kept[-1] = kept[-1].with_changes(comma=items[index].comma)
    return kept


def _keyword(name: str, value: cst.BaseExpression) -> cst.Arg:
    none = cst.SimpleWhitespace("")
    return cst.Arg(
        value=value,
        keyword=cst.Name(name),
        equal=cst.AssignEqual(whitespace_before=none, whitespace_after=none),
    )


def _append(call: cst.Call, new: cst.Arg) -> cst.Call:
    """``call`` with ``new`` as its last argument, laid out like the others: a
    call written one argument per line keeps that, and its trailing comma."""
    args = list(call.args)
    last = args[-1].comma if args else None
    if not isinstance(last, cst.Comma):
        return call.with_changes(args=[*args, new])
    if len(args) > 1 and isinstance(args[-2].comma, cst.Comma):
        between = args[-2].comma
    elif isinstance(last.whitespace_after, cst.ParenthesizedWhitespace):
        between = cst.Comma(whitespace_after=call.whitespace_before_args)
    else:
        between = cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))
    args[-1] = args[-1].with_changes(comma=between)
    return call.with_changes(args=[*args, new.with_changes(comma=last)])


def _argument(call: cst.Call, name: str, order: list[str]) -> int | None:
    """Where ``call`` binds ``name``: by keyword, or by its place among the
    positional arguments (in ``order``, or ``arg<i>`` for a leaf's)."""
    args = list(call.args)
    for i, argument in enumerate(args):
        if argument.keyword is not None and argument.keyword.value == name:
            return i
    if name in order:
        index = order.index(name)
    elif name.startswith("arg") and name[3:].isdigit():
        index = int(name[3:])
    else:
        return None
    positional = [i for i, a in enumerate(args) if a.keyword is None and not a.star]
    return positional[index] if index < len(positional) else None


def _ordinal(args: list[cst.Arg], at: int) -> int:
    """The place of ``args[at]`` among the positional arguments."""
    return sum(1 for a in args[:at] if a.keyword is None and not a.star)


def _with_value(call: cst.Call, at: int, value: cst.BaseExpression) -> cst.Call:
    args = list(call.args)
    args[at] = args[at].with_changes(value=value)
    return call.with_changes(args=args)


def _end(spec: Any) -> tuple[str | None, str]:
    """A connection end: ``(None, name)`` for one of the module's own ports,
    else ``(node label, port)``."""
    if not isinstance(spec, dict):
        raise EditError("a connection needs both ends", "invalid_endpoint")
    if spec.get("type") == "workflow" or "actor" not in spec:
        return None, str(spec.get("name", ""))
    return str(spec.get("actor", "")), str(spec.get("port", ""))


class _Changes(cst.CSTTransformer):
    """One pass that replaces nodes of the original tree, found by identity,
    and gives a block it empties a ``pass``."""

    def __init__(self, changes: dict[int, Any]) -> None:
        super().__init__()
        self.changes = changes

    def on_leave(self, original_node: Any, updated_node: Any) -> Any:
        change = self.changes.get(id(original_node))
        if change is not None:
            updated_node = change(updated_node) if callable(change) else change
        if isinstance(updated_node, cst.IndentedBlock) and not updated_node.body:
            return updated_node.with_changes(
                body=[cst.SimpleStatementLine([cst.Pass()])]
            )
        return updated_node


class _Rename(cst.CSTTransformer):
    """``old`` to ``new`` wherever the module binds or reads the name: not a
    field name, a keyword, an annotation, or inside a nested function or
    lambda whose own parameter it is."""

    def __init__(self, old: str, new: str) -> None:
        super().__init__()
        self.old, self.new = old, new

    def _shadows(self, params: cst.Parameters) -> bool:
        names = [*params.posonly_params, *params.params, *params.kwonly_params]
        names += [
            p for p in (params.star_arg, params.star_kwarg) if isinstance(p, cst.Param)
        ]
        return any(param.name.value == self.old for param in names)

    def leave_Name(self, original_node: cst.Name, updated_node: cst.Name) -> cst.Name:
        if updated_node.value == self.old:
            return updated_node.with_changes(value=self.new)
        return updated_node

    def visit_Attribute(self, node: cst.Attribute) -> bool:
        return False

    def leave_Attribute(
        self, original_node: cst.Attribute, updated_node: cst.Attribute
    ) -> cst.Attribute:
        return updated_node.with_changes(value=original_node.value.visit(self))

    def visit_Arg(self, node: cst.Arg) -> bool:
        return False

    def leave_Arg(self, original_node: cst.Arg, updated_node: cst.Arg) -> cst.Arg:
        return updated_node.with_changes(value=original_node.value.visit(self))

    def visit_Annotation(self, node: cst.Annotation) -> bool:
        return False

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return not self._shadows(node.params)

    def leave_FunctionDef(
        self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef
    ) -> cst.FunctionDef:
        if self._shadows(original_node.params):
            # A guard is read where the Rule is declared.
            decorators = [d.visit(self) for d in original_node.decorators]
            return updated_node.with_changes(decorators=decorators)
        return updated_node

    def visit_Lambda(self, node: cst.Lambda) -> bool:
        return not self._shadows(node.params)


class _Names(cst.CSTVisitor):
    """Every name a definition binds or reads, as :class:`_Rename` sees them."""

    def __init__(self) -> None:
        super().__init__()
        self.found: set[str] = set()

    def visit_Name(self, node: cst.Name) -> None:
        self.found.add(node.value)

    def visit_Attribute(self, node: cst.Attribute) -> bool:
        node.value.visit(self)
        return False

    def visit_Arg(self, node: cst.Arg) -> bool:
        node.value.visit(self)
        return False


class _Types(cst.CSTVisitor):
    """The types a source writes: its annotations, through tuples, and the
    values its queues hold."""

    def __init__(self, reader: SourceReader) -> None:
        super().__init__()
        self.reader = reader
        self.found: list[cst.BaseExpression] = []

    def visit_Annotation(self, node: cst.Annotation) -> None:
        self._add(node.annotation)

    def visit_Call(self, node: cst.Call) -> None:
        func = node.func
        if isinstance(func, cst.Subscript) and (
            self.reader.pycircuit_name(func.value) == "queue"
        ):
            for element in func.slice:
                if isinstance(element.slice, cst.Index):
                    self._add(element.slice.value)

    def _add(self, node: cst.BaseExpression) -> None:
        if isinstance(node, cst.Subscript) and dotted(node.value) == "tuple":
            for element in node.slice:
                if isinstance(element.slice, cst.Index):
                    self._add(element.slice.value)
        else:
            self.found.append(node)


class _Lines(cst.CSTVisitor):
    """The line each small statement is on."""

    def __init__(self) -> None:
        super().__init__()
        self.line: dict[int, cst.SimpleStatementLine] = {}

    def visit_SimpleStatementLine(self, node: cst.SimpleStatementLine) -> None:
        for small in node.body:
            self.line[id(small)] = node


class SourceEdit:
    """The changes made to one module definition of one source."""

    def __init__(self, file: Path, workflow: str | None) -> None:
        text = file.read_text(encoding="utf-8")
        self.reader = SourceReader(file, text, Resolver(discover(file)))
        self.model = self.reader.read()
        if self.model.error is not None:
            raise EditError(
                f"{file.name} does not parse: {self.model.error.message}",
                "invalid_source",
            )
        try:
            self.definition: Definition = pick_module(self.model, workflow)
        except LookupError as error:
            raise EditError(
                error.args[0], "unknown_module", candidates=error.args[1]
            ) from None
        self.function = self.reader.functions[self.definition.name]
        self.statements = list(flatten(self.function.body.body))
        self.changes: dict[int, Any] = {}

    def text(self) -> str:
        return self.reader.module.visit(_Changes(self.changes)).code

    # -- what the module declares --------------------------------------------------

    def names(self) -> list[str]:
        """Every name the module binds at its scope."""
        d = self.definition
        found = [*d.parameters, *(i.id for i in d.instances)]
        found += [name for name, _, _ in d.states] + [a.name for a in d.actors]
        for statement in self.statements:
            for target in getattr(statement, "targets", []):
                elements = getattr(target.target, "elements", None)
                nodes = [e.value for e in elements] if elements else [target.target]
                found += [n.value for n in nodes if isinstance(n, cst.Name)]
        return sorted(set(found))

    def types(self) -> list[str]:
        """The modules this source can instantiate, by the names it calls
        them: its own and those it imports."""
        own = [name for name, d in self.model.definitions.items() if d.kind == "module"]
        imported = [
            name
            for name in self.model.imports
            if (found := self.reader.resolver.definition(self.model, name)) is not None
            and found.kind == "module"
        ]
        return sorted({*own, *imported})

    def data_types(self) -> dict[str, str]:
        """Each type the source can name a value of, as it writes it, and the
        value a new variable of it starts at: its own and imported Structs
        and Enums, and the pyCircuit types it writes."""
        found = {}
        for name in [*self.model.data_types, *self.model.imports]:
            if (zero := self._zero(name)) is not None:
                found[name] = zero
        written = _Types(self.reader)
        self.reader.module.visit(written)
        for node in written.found:
            text = self.reader.module.code_for_node(node)
            if text not in found and self._pycircuit_type(node):
                found[text] = "0"
        return found

    def candidates(self, kind: str) -> list[dict[str, Any]]:
        """What a palette entry for ``kind`` offers: the types a queue or
        state can hold, each memory of each type, or a Rule and a Method."""
        if kind == "actor":
            return [
                self._candidate("rule", "Rule", "commits on its own when it can"),
                self._candidate("method", "Method", "a Rule or a caller calls it"),
            ]
        if kind == "function":
            return [
                self._candidate("function", name, description)
                for name, description in self.functions().items()
            ]
        if kind == "struct":
            return [
                self._candidate("struct", name, f"{len(fields)} fields")
                for name, fields in self.structs().items()
            ]
        types = self.data_types()
        if kind == "memory":
            return [
                self._candidate(
                    "memory",
                    text,
                    LEAVES[memory][1],
                    label=f"{self._pycircuit(memory)}[{text}]",
                    declare=memory,
                )
                for memory in MEMORIES
                for text in types
            ]
        return [
            self._candidate(kind, text, f"starts at {zero}" if kind == "state" else "")
            for text, zero in types.items()
        ]

    def _declared(self, table: str) -> dict[str, Any]:
        """What the source can name of the model's ``table`` (``functions`` or
        ``data_types``): its own and those it imports."""
        found = {}
        for name in [*getattr(self.model, table), *self.model.imports]:
            source = self.reader.resolver.declaring(self.model, name)
            if source and source[1] in getattr(source[0], table):
                found[name] = getattr(source[0], table)[source[1]]
        return found

    def functions(self) -> dict[str, str]:
        """Each function a module-scope value can call, as the source writes
        it, and what it is: its own, those it imports and pyCircuit's."""
        found = {
            name: f"({', '.join(p.name for p in parameters)})"
            for name, (family, parameters, _) in self._declared("functions").items()
            if family == "function"
        }
        for name in sorted(VALUE_FUNCTIONS):
            found[self._pycircuit(name)] = "pyCircuit"
        return found

    def structs(self) -> dict[str, list[Any]]:
        """Each Struct the source can build, and its fields."""
        return {
            name: declared.fields
            for name, declared in self._declared("data_types").items()
            if declared.fields is not None
        }

    @staticmethod
    def _candidate(
        kind: str,
        value: str,
        description: str,
        label: str | None = None,
        declare: str | None = None,
    ) -> dict[str, Any]:
        return {
            "label": label or value,
            "description": description,
            "type": kind,
            "value": value,
            "nodeArgs": {"declare": declare or kind},
        }

    def _pycircuit_type(self, node: cst.BaseExpression) -> bool:
        if isinstance(node, cst.Subscript):
            node = node.value
        return self.reader.pycircuit_name(node) is not None

    def _zero(self, text: str) -> str | None:
        """The value a new variable of the type ``text`` starts at, or None
        when ``text`` is not a type the source can name."""
        try:
            node = cst.parse_expression(text)
        except cst.ParserSyntaxError:
            return None
        if self._pycircuit_type(node):
            return "0"
        found = self.reader.resolver.declaring(self.model, text)
        if found is None or found[1] not in found[0].data_types:
            return None
        return found[0].data_types[found[1]].zero.format(text)

    def _pycircuit(self, name: str) -> str:
        """How the source writes ``pycircuit.<name>``."""
        for local, original in self.reader.direct.items():
            if original == name:
                return local
        if self.reader.namespaces:
            return f"{min(self.reader.namespaces)}.{name}"
        raise EditError(f"{self.reader.path.name} does not import pycircuit")

    def _instance(self, name: str) -> Instance | None:
        return next((i for i in self.definition.instances if i.id == name), None)

    def _state(self, name: str) -> cst.AnnAssign | None:
        return next(
            (
                s
                for s in self.statements
                if isinstance(s, cst.AnnAssign) and dotted(s.target) == name
            ),
            None,
        )

    def _actor(self, name: str) -> cst.FunctionDef | None:
        return next(
            (
                s
                for s in self.statements
                if isinstance(s, cst.FunctionDef) and s.name.value == name
            ),
            None,
        )

    def _kind(self, name: str) -> str:
        """What ``name``, a node's label, is in the module."""
        d = self.definition
        if self._instance(name):
            return "instance"
        if self._state(name):
            return "state"
        actor = next((a for a in d.actors if a.name == name), None)
        if actor:
            return actor.kind
        if name in d.references:
            return "reference"
        if any(p.name == name for p in d.inputs):
            return "input"
        if any(p.name == name for p in d.outputs):
            return "output"
        if any(w.label == name for w in d.wires):
            return "logic"
        raise EditError(
            f"{d.name} declares no {name!r}", "node_not_found", candidates=self.names()
        )

    def _line(self, small: cst.CSTNode) -> cst.SimpleStatementLine:
        lines = _Lines()
        self.function.visit(lines)
        return lines.line[id(small)]

    def _remove(self, small: cst.CSTNode) -> None:
        line = self._line(small)
        target = line if len(line.body) == 1 else small
        self.changes[id(target)] = cst.RemovalSentinel.REMOVE

    def _replace(self, node: cst.CSTNode, change: Any) -> None:
        self.changes[id(node)] = change

    # -- the edits -----------------------------------------------------------------

    def create(
        self,
        type_name: Any,
        name: Any,
        params: dict[str, Any],
        declare: Any = None,
    ) -> None:
        """An instance of ``type_name``, or what ``declare`` names: state or
        a standard leaf (``queue``, ``sync_mem``, ...) of the type
        ``params["type"]``, or an empty ``rule`` or ``method``."""
        if declare:
            self._declare(str(declare), _identifier(name), params)
            return
        type_name, name = _identifier(type_name), _identifier(name)
        if type_name not in self.types() or type_name == self.definition.name:
            raise EditError(
                f"{self.definition.name} cannot instantiate {type_name!r}",
                "unknown_type",
                candidates=[t for t in self.types() if t != self.definition.name],
            )
        callee = self.reader.resolver.definition(self.model, type_name)
        outputs = callee.outputs if callee else []
        targets = (
            [name]
            if len(outputs) <= 1
            else [f"{name}_{i}" for i in range(len(outputs))]
        )
        self._free(*targets)
        statics = [
            f"{_identifier(k)}={str(v).strip()}"
            for k, v in params.items()
            if str(v).strip() and _expression(v)
        ]
        line = cst.parse_statement(
            f"{', '.join(targets)} = {type_name}({', '.join(statics)})\n"
        )
        self._insert(line, self._after_declarations())

    def _declare(self, kind: str, name: str, params: dict[str, Any]) -> None:
        self._free(name)
        if kind in ("rule", "method"):
            actor = cst.parse_statement(
                f"@{self._pycircuit(kind)}\ndef {name}() -> None:\n    pass\n"
            )
            self._insert(
                actor.with_changes(leading_lines=[cst.EmptyLine(indent=False)]),
                self._after_actors(),
            )
            return
        text = str(params.get("type") or "").strip()
        if kind in ("function", "struct"):
            known = self.functions() if kind == "function" else self.structs()
            if text not in known:
                raise EditError(
                    f"{text!r} is not a {kind} {self.reader.path.name} names",
                    "unknown_type",
                    candidates=list(known),
                )
            # Its arguments are bound in the source or by connecting them.
            line = cst.parse_statement(f"{name} = {text}()\n")
            body = list(self.function.body.body)
            self._insert(line, self._before_return(body, before_actors=False))
            return
        if kind != "state" and kind not in LEAVES:
            raise EditError(f"a module declares no {kind!r}", "unknown_type")
        zero = self._zero(text)
        if zero is None:
            raise EditError(
                f"{text!r} is not a type {self.reader.path.name} names",
                "unknown_type",
                candidates=list(self.data_types()),
            )
        if kind == "table":
            line = f"{name} = {self._pycircuit('table')}[4, {text}](init=0)\n"
        elif kind == "state":
            line = f"{name}: {text} = {zero}\n"
        else:
            line = f"{name} = {self._pycircuit(kind)}[{text}]({LEAVES[kind][0]})\n"
        self._insert(cst.parse_statement(line), self._after_declarations())

    def create_type(self, kind: Any, name: Any) -> None:
        """A new module, ``name``, before the source's first definition."""
        name = _identifier(name)
        if kind not in (None, "task"):
            raise EditError(f"a pyCircuit source declares no {kind} type")
        model = self.model
        if name in {*model.definitions, *model.data_types, *model.imports}:
            raise EditError(
                f"{name!r} is already declared in {self.reader.path.name}",
                "name_taken",
            )
        u8 = self._pycircuit("u8")
        module = cst.parse_statement(
            f"@{self._pycircuit('module')}\n"
            f"def {name}(value: {u8}) -> {u8}:\n    return value\n"
        ).with_changes(
            leading_lines=[cst.EmptyLine(indent=False), cst.EmptyLine(indent=False)]
        )
        functions = {id(f) for f in self.reader.functions.values()}
        at = next(
            i for i, s in enumerate(self.reader.module.body) if id(s) in functions
        )
        self._replace(
            self.reader.module,
            lambda m: m.with_changes(body=[*m.body[:at], module, *m.body[at:]]),
        )

    def _free(self, *names: str) -> None:
        taken = [n for n in names if n in self.names()]
        if taken:
            raise EditError(
                f"{taken[0]!r} is already declared in {self.definition.name}",
                "name_taken",
            )

    def _after_declarations(self) -> int:
        """After the module's last instance or state declaration, else before
        its first Rule, Method or return."""
        body = list(self.function.body.body)
        declarations = {id(i.statement) for i in self.definition.instances}
        index = None
        for position, statement in enumerate(body):
            if isinstance(statement, cst.SimpleStatementLine) and any(
                id(s) in declarations or isinstance(s, cst.AnnAssign)
                for s in statement.body
            ):
                index = position + 1
        return self._before_return(body) if index is None else index

    def _after_actors(self) -> int:
        """After the module's last Rule or Method, else before its return."""
        body = list(self.function.body.body)
        actors = [i for i, s in enumerate(body) if isinstance(s, cst.FunctionDef)]
        return actors[-1] + 1 if actors else self._before_return(body, False)

    @staticmethod
    def _before_return(body: list[cst.CSTNode], before_actors: bool = True) -> int:
        return next(
            (
                position
                for position, statement in enumerate(body)
                if (before_actors and isinstance(statement, cst.FunctionDef))
                or (
                    isinstance(statement, cst.SimpleStatementLine)
                    and isinstance(statement.body[0], cst.Return)
                )
            ),
            len(body),
        )

    def _insert(self, line: cst.BaseStatement, index: int) -> None:
        def insert(block: cst.IndentedBlock) -> cst.IndentedBlock:
            statements = list(block.body)
            return block.with_changes(
                body=[*statements[:index], line, *statements[index:]]
            )

        self._replace(self.function.body, insert)

    def rename(self, old: Any, new: Any) -> None:
        old, new = str(old or "").strip(), _identifier(new)
        if old == new:
            return
        kind = self._kind(old)
        if kind in ("method", "input", "reference", "output"):
            raise EditError(
                f"{old} is part of {self.definition.name}'s interface, which its "
                "callers name too: rename it in the source"
            )
        if kind == "logic":
            raise EditError(f"{old} is a computation: rename its value in the source")
        names = _Names()
        self.function.visit(names)
        if new in names.found:
            raise EditError(
                f"{new!r} already names something in {self.definition.name}",
                "name_taken",
            )
        instance = self._instance(old)
        if instance is not None and not self._named(instance, old):
            if not isinstance(instance.statement, cst.Expr):
                raise EditError(
                    f"{old} has no name of its own: its results are bound one by one",
                )
            self._replace(
                instance.statement,
                cst.Assign([cst.AssignTarget(cst.Name(new))], instance.statement.value),
            )
            return
        self._replace(self.function, lambda function: function.visit(_Rename(old, new)))

    @staticmethod
    def _named(instance: Instance, name: str) -> bool:
        targets = getattr(instance.statement, "targets", [])
        return len(targets) == 1 and dotted(targets[0].target) == name

    def delete(self, name: Any) -> None:
        name = str(name or "").strip()
        kind = self._kind(name)
        if kind == "instance":
            self._remove(self._instance(name).statement)
        elif kind == "state":
            self._remove(self._state(name))
        elif kind in ("rule", "method"):
            self._replace(self._actor(name), cst.RemovalSentinel.REMOVE)
        elif kind in ("input", "reference"):
            index = self.definition.parameters.index(name)
            self._replace(
                self.function.params,
                lambda p: p.with_changes(params=_drop(list(p.params), index)),
            )
        else:
            what = "a computation" if kind == "logic" else "an output"
            raise EditError(f"{name} is {what}: change it in the source")

    def connect(self, source: Any, target: Any) -> None:
        value = _expression(self._value(*_end(source)))
        actor, port = _end(target)
        if actor is None:
            self._set_output(port, value)
            return
        instance = self._instance(actor)
        called = next(
            (w for w in self.definition.wires if w.family and w.label == actor), None
        )
        if instance is not None and port in self._inputs(instance):
            order = instance.definition.parameters if instance.definition else []
            call = instance.statement.value
        elif called is not None:
            # A function's argument or a Struct's field, by name or place.
            order, call = [f.name for f in called.fields], called.expression
        else:
            raise EditError(
                f"only an input of a module instance, a function call or a "
                f"Struct is bound from the diagram, not {actor}.{port}: what a "
                f"Rule or Method does is its code"
            )

        def bind(call: cst.Call) -> cst.Call:
            at = _argument(call, port, order)
            if at is None:
                return _append(call, _keyword(port, value))
            return _with_value(call, at, value)

        self._replace(call, bind)

    @staticmethod
    def _inputs(instance: Instance) -> list[str]:
        """A module's inputs, or the values a leaf is bound to."""
        if instance.definition is not None:
            return instance.definition.parameters
        return [argument.formal for argument in instance.arguments]

    def _value(self, actor: str | None, port: str) -> str:
        """The expression that reads the value at ``actor``'s ``port``."""
        d = self.definition
        if actor is None:
            if port not in d.parameters:
                raise EditError(f"{d.name} has no input {port!r}", "port_not_found")
            return port
        kind = self._kind(actor)
        if kind in ("state", "rule", "reference"):
            return actor
        if kind == "logic" and port in self.names():
            return port
        if kind != "instance":
            raise EditError(
                f"{actor}.{port} has no name to read: bind it in the source"
            )
        instance = self._instance(actor)
        if self._role(actor, port) == "access":
            raise EditError(f"{actor}.{port} is a Method: a Rule or Method calls it")
        if instance.definition is None:
            return f"{actor}.{port}"
        outputs = [p.name for p in instance.definition.outputs]
        if port not in outputs:
            raise EditError(
                f"{instance.callee} has no output {port!r}", "port_not_found"
            )
        targets = getattr(instance.statement, "targets", [])
        target = targets[0].target if len(targets) == 1 else None
        if isinstance(target, cst.Name) and len(outputs) == 1:
            return target.value
        elements = getattr(target, "elements", None)
        if elements and len(elements) == len(outputs):
            element = elements[outputs.index(port)].value
            if isinstance(element, cst.Name):
                return element.value
        raise EditError(f"{actor}'s {port} has no name: bind its results in the source")

    def _role(self, label: str, port: str) -> str | None:
        for node in document(self.definition)["graph"]["nodes"]:
            if node["label"] == label:
                for candidate in node["ports"]:
                    if candidate["name"] == port:
                        return candidate["role"]
        return None

    def _set_output(self, name: str, value: cst.BaseExpression) -> None:
        outputs = [p.name for p in self.definition.outputs]
        if name not in outputs:
            raise EditError(
                f"{self.definition.name} has no output {name!r}", "port_not_found"
            )
        returns = [s for s in self.statements if isinstance(s, cst.Return)]
        if len(outputs) == 1:
            if returns:
                self._replace(returns[-1], lambda r: r.with_changes(value=value))
            else:
                line = cst.SimpleStatementLine([cst.Return(value)])
                self._replace(
                    self.function.body, lambda b: b.with_changes(body=[*b.body, line])
                )
            return
        elements = getattr(returns[-1].value, "elements", None) if returns else None
        if not elements or len(elements) != len(outputs):
            raise EditError(
                f"{self.definition.name} returns no tuple of its {len(outputs)} "
                "outputs to set"
            )
        index = outputs.index(name)

        def set_element(statement: cst.Return) -> cst.Return:
            items = list(statement.value.elements)
            items[index] = items[index].with_changes(value=value)
            return statement.with_changes(
                value=statement.value.with_changes(elements=items)
            )

        self._replace(returns[-1], set_element)

    def disconnect(self, target: Any) -> None:
        """Unbind the argument that an edge into ``target``, an
        ``instance.formal``, draws."""
        text = str(target or "").strip()
        actor, _, port = text.partition(".")
        instance = self._instance(actor)
        if instance is None or port not in self._inputs(instance):
            raise EditError(
                f"only a module instance's argument is removed from the diagram, "
                f"not {text}: an output keeps a value, and what a Rule or Method "
                "does is its code"
            )
        order = instance.definition.parameters if instance.definition else []
        at = _argument(instance.statement.value, port, order)
        if at is None:
            raise EditError(f"{text} is not bound", "edge_not_found")
        given = list(instance.statement.value.args)
        later = [i for i in range(at + 1, len(given)) if given[i].keyword is None]
        if (
            given[at].keyword is None
            and later
            and _ordinal(given, later[-1]) >= len(order)
        ):
            # A leaf's positional arguments have no names to move them to.
            raise EditError(
                f"the arguments after {text} are bound by place: change it in the source"
            )

        def unbind(call: cst.Call) -> cst.Call:
            given, args = list(call.args), list(call.args)
            if given[at].keyword is None:
                # Each positional argument after it is bound by keyword instead.
                for later in range(at + 1, len(given)):
                    if given[later].keyword is None and not given[later].star:
                        formal = order[_ordinal(given, later)]
                        args[later] = _keyword(formal, given[later].value).with_changes(
                            comma=given[later].comma
                        )
            return call.with_changes(args=_drop(args, at))

        self._replace(instance.statement.value, unbind)

    def set_parameter(self, entity: Any, name: Any, value: Any) -> None:
        entity, name = str(entity or "").strip(), str(name or "").strip()
        instance = self._instance(entity)
        if instance is None:
            raise EditError(
                f"{self.definition.name} has no instance {entity!r}", "node_not_found"
            )
        if name in self._inputs(instance):
            raise EditError(f"{name} is an input of {entity}: connect a value to it")
        expression = _expression(value)

        def update(call: cst.Call) -> cst.Call:
            if name == "type" and isinstance(call.func, cst.Subscript):
                elements = list(call.func.slice)
                elements[0] = elements[0].with_changes(slice=cst.Index(expression))
                return call.with_changes(func=call.func.with_changes(slice=elements))
            at = _argument(call, name, [])
            if at is None:
                return _append(call, _keyword(_identifier(name), expression))
            return _with_value(call, at, expression)

        self._replace(instance.statement.value, update)


__all__ = ["EditError", "SourceEdit"]
