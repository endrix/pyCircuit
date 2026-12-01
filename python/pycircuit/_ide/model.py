"""What a pyCircuit source declares, read from its Python text with libcst.

This is the editor's language-level view of a source: the modules it defines,
their ports, the instances, queues, memories and state each one declares, its
Rules and Methods, the module-scope values that connect them and the effects
every Rule and Method names. It is read without running or compiling anything,
so it answers at once and also for a source that does not compile yet; the
compiler stays the authority on what a design means.

Names bind as the language binds them: a module-scope assignment is a wire, an
annotated one is persistent state, a call of a module is an instance (whose
results a call written before it may already read), and a nested Rule's name
denotes its results.
"""

from __future__ import annotations

import keyword
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import libcst as cst
from libcst.metadata import MetadataWrapper, PositionProvider

from .project import discover

#: pycircuit constructors that allocate a standard leaf, by family.
LEAF_FAMILIES = {
    "queue": "queue",
    "sync_mem": "memory",
    "sync_mem_dp": "memory",
    "byte_mem": "memory",
    "dff": "register",
    "dffe": "register",
}
#: pycircuit functions of values: each call is a function node.
VALUE_FUNCTIONS = {
    "concat",
    "popcount",
    "count_leading_zeros",
    "count_trailing_zeros",
    "priority_encode",
    "onehot_encode",
    "enum_to_bits",
    "four_state",
    "case_eq",
    "is_known",
}
DEFINITION_DECORATORS = {"module", "system"}
ACTOR_DECORATORS = {"rule", "method"}


@dataclass
class Location:
    file: str
    line: int
    column: int

    def to_json(self) -> dict[str, Any]:
        return {"file": self.file, "line": self.line, "column": self.column}


@dataclass
class Port:
    name: str
    type: str | None = None
    #: The fields of the Struct it carries, when its type is one.
    fields: list[Port] = field(default_factory=list, repr=False, compare=False)


@dataclass
class DataType:
    """A Struct or Enum a source declares: the value a new variable of it
    starts at, written with ``{}`` for the name it is called by, and a
    Struct's fields in order (None for an Enum)."""

    zero: str
    fields: list[Port] | None = None


@dataclass(frozen=True)
class Endpoint:
    """Where a value comes from. ``kind`` is ``input``, ``state``, ``rule``,
    ``instance`` or ``wire`` (``node`` and its output ``port``; no port for a
    handle such as a queue), ``reference`` (a module reference parameter),
    ``method`` (one of the module's own) or ``constant`` (``node`` is its
    text); ``field`` is the path read from it."""

    kind: str
    node: str
    port: str | None = None
    field: str = ""


@dataclass
class Argument:
    formal: str
    value: Endpoint | None
    reference: bool = False


@dataclass
class Instance:
    """A child instance, queue, memory or other standard leaf."""

    id: str  # unique in its module: the binding, else the callee's name
    callee: str
    family: str
    location: Location
    definition: Definition | None = None
    arguments: list[Argument] = field(default_factory=list)
    parameters: list[dict[str, str]] = field(default_factory=list)
    #: The module-scope statement that makes it, for an edit to find.
    statement: Any = field(default=None, repr=False, compare=False)


@dataclass
class Wire:
    """A module-scope value computed from others: one logic node, named by
    the line it is computed on."""

    id: str
    label: str
    location: Location
    inputs: list[tuple[str, Endpoint]] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    #: What it computes, as written.
    code: str = ""
    #: When it is one call rather than a computation: ``struct``, ``function``
    #: or ``rule`` (a Rule template), what it calls, and the callee's fields
    #: or parameters (``inputs`` are by these).
    family: str | None = None
    callee: str | None = None
    fields: list[Port] = field(default_factory=list)
    #: What the callee returns, in the order of ``outputs``.
    results: list[Port] = field(default_factory=list)
    #: The family of each such call inside its expression, by identity.
    families: dict[int, str] = field(default_factory=dict, repr=False, compare=False)
    #: The expression, and each read in it (by identity): the input it
    #: arrives at and the field it then reads.
    expression: Any = field(default=None, repr=False, compare=False)
    reads: dict[int, tuple[str, str]] = field(
        default_factory=dict, repr=False, compare=False
    )


@dataclass
class Access:
    """One effect of a Rule or Method on what it names: a call of a Method
    (``operation``), or a ``read`` or ``write`` of state. ``inward`` when data
    flows from the actor to the target."""

    operation: str
    target: Endpoint
    inward: bool
    location: Location


@dataclass
class Actor:
    name: str
    kind: str  # ``rule`` or ``method``
    location: Location
    arguments: list[Port] = field(default_factory=list)
    results: list[Port] = field(default_factory=list)
    captures: list[tuple[str, Endpoint]] = field(default_factory=list)
    accesses: list[Access] = field(default_factory=list)


@dataclass
class Definition:
    name: str
    kind: str  # ``module`` or ``system``
    file: Path
    location: Location
    parameters: list[str] = field(default_factory=list)  # in call order
    inputs: list[Port] = field(default_factory=list)
    references: dict[str, Definition] = field(default_factory=dict)
    outputs: list[Port] = field(default_factory=list)
    instances: list[Instance] = field(default_factory=list)
    states: list[tuple[str, str | None, Location]] = field(default_factory=list)
    wires: list[Wire] = field(default_factory=list)
    actors: list[Actor] = field(default_factory=list)
    results: list[tuple[str, Endpoint | None]] = field(default_factory=list)


@dataclass
class SourceModel:
    path: Path
    definitions: dict[str, Definition] = field(default_factory=dict)
    imports: dict[str, tuple[str, str]] = field(default_factory=dict)
    data_types: dict[str, DataType] = field(default_factory=dict)
    #: Each function it declares that is no module: ``function``, or ``rule``
    #: for a Rule template, its parameters and its results.
    functions: dict[str, tuple[str, list[Port], list[Port]]] = field(
        default_factory=dict
    )
    error: cst.ParserSyntaxError | None = None


class Resolver:
    """Reads sources on demand and finds the definition a name denotes."""

    def __init__(self, project: Any) -> None:
        self.project = project
        self.models: dict[Path, tuple[tuple[int, int], SourceModel]] = {}

    def model(self, path: Path, text: str | None = None) -> SourceModel:
        """The model of ``path``, or of its unsaved ``text``."""
        path = path.resolve()
        if text is not None:
            return SourceReader(path, text, self).read()
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        cached = self.models.get(path)
        if cached and cached[0] == stamp:
            return cached[1]
        reader = SourceReader(path, path.read_text(encoding="utf-8"), self)
        # Registered before it is read, so that an import cycle ends.
        self.models[path] = (stamp, reader.model)
        return reader.read()

    def definition(self, model: SourceModel, name: str) -> Definition | None:
        """The module ``name`` denotes in ``model``: its own, or one it
        imports, through re-exporting sources."""
        found = self.declaring(model, name)
        return found[0].definitions.get(found[1]) if found else None

    def declaring(
        self, model: SourceModel, name: str
    ) -> tuple[SourceModel, str] | None:
        """The source that declares what ``name`` denotes in ``model``, and the
        name it declares it by."""
        seen: set[tuple[Path, str]] = set()
        while (model.path, name) not in seen:
            seen.add((model.path, name))
            if any(
                name in d
                for d in (model.definitions, model.data_types, model.functions)
            ):
                return model, name
            if name not in model.imports:
                return None
            module, name = model.imports[name]
            source = self.project.resolve(f"{module}.{name}")
            source = source or self.project.resolve(module)
            if source is None:
                return None
            try:
                model = self.model(source.path)
            except (OSError, UnicodeDecodeError):
                return None
        return None


def load(
    file: Path, source_root: str | None = None, package_prefix: str | None = None
) -> SourceModel:
    """The model of ``file``, resolving its imports in its project."""
    root = Path(source_root) if source_root else None
    return Resolver(discover(file, root, package_prefix)).model(file)


def dotted(node: cst.CSTNode | None) -> str | None:
    if isinstance(node, cst.Name):
        return node.value
    if isinstance(node, cst.Attribute):
        base = dotted(node.value)
        return f"{base}.{node.attr.value}" if base else None
    return None


def reads(node: cst.CSTNode) -> list[cst.BaseExpression]:
    """The names and dotted field reads an expression takes values from:
    not a callee, an attribute's field name, a keyword or a lambda."""
    found: list[cst.BaseExpression] = []

    def visit(current: cst.CSTNode) -> None:
        if isinstance(current, cst.Name | cst.Attribute) and dotted(current):
            found.append(current)
        elif isinstance(current, cst.Attribute):
            visit(current.value)
        elif isinstance(current, cst.Call):
            if isinstance(current.func, cst.Attribute) and not dotted(current.func):
                visit(current.func.value)
            for argument in current.args:
                visit(argument.value)
        elif not isinstance(current, cst.Lambda):
            for child in current.children:
                visit(child)

    visit(node)
    return found


def calls(node: cst.CSTNode) -> list[cst.Call]:
    found: list[cst.Call] = []

    def visit(current: cst.CSTNode) -> None:
        if isinstance(current, cst.Call):
            found.append(current)
        if not isinstance(current, cst.Lambda):
            for child in current.children:
                visit(child)

    visit(node)
    return found


def flatten(statements: Iterable[cst.CSTNode]) -> Iterator[cst.CSTNode]:
    """Small statements and definitions, through compound statements."""
    for statement in statements:
        if isinstance(statement, cst.SimpleStatementLine):
            yield from statement.body
        elif isinstance(statement, cst.If | cst.For | cst.While | cst.With | cst.Else):
            yield from flatten(statement.body.body)
            orelse = getattr(statement, "orelse", None)
            if orelse is not None:
                yield from flatten([orelse])
        else:
            yield statement


def _tuple(node: cst.CSTNode | None) -> list[cst.BaseExpression] | None:
    if isinstance(node, cst.Tuple | cst.List):
        return [element.value for element in node.elements]
    return None


def _returned_name(value: cst.BaseExpression) -> tuple[str, bool] | None:
    """The name a returned value is known by, and whether it is the value's
    own (a name returned as it is): a name, the field a read names, or the
    Struct or function a call builds, in snake_case. A call of a value's
    method (``word.trunc(8)``) names nothing."""
    own = isinstance(value, cst.Name)
    if isinstance(value, cst.Name):
        name = value.value
    elif isinstance(value, cst.Attribute):
        name = value.attr.value
    elif isinstance(value, cst.Call) and dotted(value.func):
        base, _, last = dotted(value.func).rpartition(".")
        if base and not last[:1].isupper():
            return None
        name = _snake(last)
    else:
        return None
    if not name.isidentifier() or keyword.iskeyword(name):
        return None
    return name, own


def _snake(name: str) -> str:
    """``PcpiRequest`` -> ``pcpi_request``, ``IRQState`` -> ``irq_state``."""
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()


class SourceReader:
    """Reads one source: its imports, then every definition's signature, then
    every definition's body."""

    def __init__(self, path: Path, text: str, resolver: Resolver) -> None:
        self.path = path
        self.text = text
        self.resolver = resolver
        self.model = SourceModel(path)
        self.namespaces: set[str] = set()  # `ac` of `import pycircuit as ac`
        self.direct: dict[str, str] = {}  # `from pycircuit import rule as r`
        self.functions: dict[str, cst.FunctionDef] = {}
        #: Every port read here, to learn which carry a Struct once all the
        #: source's types are known.
        self.ports: list[Port] = []

    def read(self) -> SourceModel:
        try:
            wrapper = MetadataWrapper(cst.parse_module(self.text))
        except cst.ParserSyntaxError as error:
            self.model.error = error
            return self.model
        self.module = wrapper.module
        self.positions = wrapper.resolve(PositionProvider)
        readers = []
        for statement in self.module.body:
            if isinstance(statement, cst.SimpleStatementLine):
                for small in statement.body:
                    self._import(small)
            elif isinstance(statement, cst.ClassDef):
                self._data_type(statement)
            elif isinstance(statement, cst.FunctionDef):
                kind = self.decorated(statement, DEFINITION_DECORATORS)
                if kind:
                    name = statement.name.value
                    definition = Definition(
                        name, kind, self.path, self.where(statement)
                    )
                    self.model.definitions[name] = definition
                    self.functions[name] = statement
                    readers.append(ModuleReader(self, definition, statement))
                else:
                    template = self.decorated(statement, ACTOR_DECORATORS) == "rule"
                    self.model.functions[statement.name.value] = (
                        "rule" if template else "function",
                        [
                            self.port(
                                p.name.value,
                                p.annotation.annotation if p.annotation else None,
                            )
                            for p in statement.params.params
                        ],
                        self.results(statement.returns),
                    )
        for reader in readers:
            reader.signature()
        for reader in readers:
            reader.body()
        for port in self.ports:
            found = self.resolver.declaring(self.model, port.type or "")
            declared = found[0].data_types.get(found[1]) if found else None
            if declared is not None and declared.fields:
                port.fields = declared.fields
        return self.model

    def port(self, name: str, annotation: cst.BaseExpression | None) -> Port:
        made = Port(name, self.type_text(annotation))
        self.ports.append(made)
        return made

    def where(self, node: cst.CSTNode) -> Location:
        start = self.positions[node].start
        return Location(str(self.path), start.line, start.column + 1)

    def code(self, node: cst.CSTNode) -> str:
        return " ".join(self.module.code_for_node(node).split())

    def type_text(self, node: cst.BaseExpression | None) -> str | None:
        """A type as written, without the pycircuit namespace (``u8``)."""
        if node is None:
            return None
        text = self.code(node)
        for namespace in self.namespaces:
            text = text.replace(f"{namespace}.", "")
        return text

    def _import(self, node: cst.BaseSmallStatement) -> None:
        if isinstance(node, cst.Import):
            for alias in node.names:
                if dotted(alias.name) == "pycircuit":
                    bound = alias.asname.name if alias.asname else alias.name
                    self.namespaces.add(dotted(bound) or "pycircuit")
        elif isinstance(node, cst.ImportFrom) and not node.relative:
            module = dotted(node.module)
            if module is None or isinstance(node.names, cst.ImportStar):
                return
            for alias in node.names:
                original = dotted(alias.name) or ""
                local = dotted(alias.asname.name) if alias.asname else original
                if module == "pycircuit":
                    self.direct[local or original] = original
                else:
                    self.model.imports[local or original] = (module, original)

    def pycircuit_name(self, node: cst.CSTNode | None) -> str | None:
        """``queue`` for ``ac.queue``, or a ``queue`` imported from pycircuit."""
        name = dotted(node)
        if name is None:
            return None
        head, _, rest = name.partition(".")
        if rest and head in self.namespaces and "." not in rest:
            return rest
        return self.direct.get(name)

    def _data_type(self, node: cst.ClassDef) -> None:
        """A Struct starts at its zero, ``T()``; an Enum at its first member."""
        kind = self.decorated(node, {"struct", "encoding"})
        if kind == "struct":
            fields = [
                self.port(dotted(line.target) or "?", line.annotation.annotation)
                for line in flatten(node.body.body)
                if isinstance(line, cst.AnnAssign)
            ]
            self.model.data_types[node.name.value] = DataType("{}()", fields)
        elif kind == "encoding":
            members = [
                dotted(target.target)
                for line in flatten(node.body.body)
                if isinstance(line, cst.Assign)
                for target in line.targets
            ]
            if members and members[0]:
                self.model.data_types[node.name.value] = DataType("{}." + members[0])

    def decorated(
        self, function: cst.FunctionDef | cst.ClassDef, names: set[str]
    ) -> str | None:
        for decorator in function.decorators:
            expression = decorator.decorator
            if isinstance(expression, cst.Call):
                expression = expression.func
            name = self.pycircuit_name(expression)
            if name in names:
                return name
        return None

    def results(self, returns: cst.Annotation | None) -> list[Port]:
        """Output ports from a return annotation: ``result`` for one value,
        ``result_<i>`` for each element of a ``tuple[...]``."""
        if returns is None or dotted(returns.annotation) == "None":
            return []
        annotation = returns.annotation
        if isinstance(annotation, cst.Subscript) and dotted(annotation.value) in (
            "tuple",
            "Tuple",
            "typing.Tuple",
        ):
            return [
                self.port(f"result_{index}", element.slice.value)
                for index, element in enumerate(annotation.slice)
                if isinstance(element.slice, cst.Index)
            ]
        return [self.port("result", annotation)]


class ModuleReader:
    """Reads one definition: its ports, declarations, wires and actors."""

    def __init__(
        self, reader: SourceReader, definition: Definition, function: cst.FunctionDef
    ) -> None:
        self.reader = reader
        self.definition = definition
        self.function = function
        self.env: dict[str, Endpoint] = {}
        self.methods: set[str] = set()
        self.wires = 0

    def signature(self) -> None:
        d = self.definition
        for param in self.function.params.params:
            name = param.name.value
            annotation = param.annotation.annotation if param.annotation else None
            d.parameters.append(name)
            module = dotted(annotation)
            found = self._definition(module) if module and "." not in module else None
            if found is not None:
                d.references[name] = found
            else:
                d.inputs.append(self.reader.port(name, annotation))
        d.outputs = self.reader.results(self.function.returns)
        self._name_outputs()

    def _name_outputs(self) -> None:
        """The outputs of a tuple take the names the module returns them by:
        a returned name, the field a returned read names, or the Struct or
        function a returned call builds, in snake_case. Named here, before
        any body is read, because a caller binds an instance's outputs by
        these names.

        An output keeps ``result_<i>`` when no name is found for it, when its
        returns name it differently, or when another output would have the
        same name. It also keeps it rather than take a name that is already a
        port of the module's instances (a parameter's, a Method's, ``self``)
        or another node's label (a state's, a table's, a Rule's, an
        instance's) unless it returns that very node: an edit asked of one
        would otherwise land on the other."""
        d = self.definition
        if len(d.outputs) < 2:
            return
        returns = [
            values
            for statement in flatten(self.function.body.body)
            if isinstance(statement, cst.Return)
            for values in [_tuple(statement.value)]
            if values is not None and len(values) == len(d.outputs)
        ]
        if not returns:
            return
        ports = set(d.parameters) | {port.name for port in d.outputs} | {"self"}
        labels = self._labels(ports)
        names: list[str | None] = []
        for index in range(len(d.outputs)):
            found = {_returned_name(values[index]) for values in returns}
            only = found.pop() if len(found) == 1 else None
            if only is None or only[0] in ports or (only[0] in labels and not only[1]):
                names.append(None)
            else:
                names.append(only[0])
        for port, name in zip(d.outputs, names, strict=True):
            if name is not None and names.count(name) == 1:
                port.name = name

    def _labels(self, ports: set[str]) -> set[str]:
        """The labels of the module's other nodes: its states and tables, its
        Rules and its instances. Its Methods' names join ``ports``: an
        instance of the module has a port for each."""
        labels: set[str] = set()
        for statement in flatten(self.function.body.body):
            if isinstance(statement, cst.FunctionDef):
                kind = self.reader.decorated(statement, ACTOR_DECORATORS)
                if kind == "method":
                    ports.add(statement.name.value)
                elif kind:
                    labels.add(statement.name.value)
            elif isinstance(statement, cst.AnnAssign):
                if isinstance(statement.target, cst.Name):
                    labels.add(statement.target.value)
            elif isinstance(statement, cst.Assign | cst.Expr):
                made = self._construct(statement.value)
                targets = getattr(statement, "targets", [])
                target = targets[0].target if len(targets) == 1 else None
                if isinstance(target, cst.Name) and (
                    made or self._table(statement.value)
                ):
                    labels.add(target.value)
                elif made:
                    labels.add(made[1])
        return labels

    def body(self) -> None:
        d = self.definition
        for name in d.parameters:
            kind = "reference" if name in d.references else "input"
            self.env[name] = Endpoint(kind, name)
        statements = list(flatten(self.function.body.body))
        actors = []
        for statement in statements:
            if isinstance(statement, cst.FunctionDef):
                kind = self.reader.decorated(statement, ACTOR_DECORATORS)
                if kind:
                    actors.append((kind, statement))
                if kind == "method":
                    self.methods.add(statement.name.value)
                elif kind == "rule":
                    name = statement.name.value
                    self.env[name] = Endpoint("rule", name, "result")
        made = self._instances(statements)
        for statement in statements:
            if id(statement) in made:
                self._bind(made[id(statement)], statement)
            elif not isinstance(statement, cst.FunctionDef):
                self._statement(statement)
        for kind, statement in actors:
            ActorReader(self, kind, statement).read()
        lines = Counter(w.location.line for w in d.wires if not w.callee)
        called = Counter(w.callee for w in d.wires if w.callee)
        numbered: Counter[str] = Counter()
        for wire in sorted(d.wires, key=lambda w: (w.location.line, w.location.column)):
            if wire.callee:
                # Called twice, it is numbered, as an anonymous instance.
                wire.label = wire.callee
                if called[wire.callee] > 1:
                    numbered[wire.callee] += 1
                    wire.label += f"#{numbered[wire.callee]}"
                continue
            wire.label = f"line {wire.location.line}"
            if lines[wire.location.line] > 1:
                wire.label += f":{wire.location.column}"

    # -- instances ---------------------------------------------------------------

    def _definition(self, name: str) -> Definition | None:
        return self.reader.resolver.definition(self.reader.model, name)

    def _construct(self, node: cst.CSTNode | None) -> tuple[str, str, Any] | None:
        """``(family, callee, definition)`` when ``node`` creates an instance."""
        if not isinstance(node, cst.Call):
            return None
        target = node.func.value if isinstance(node.func, cst.Subscript) else node.func
        leaf = self.reader.pycircuit_name(target)
        if leaf in LEAF_FAMILIES:
            return LEAF_FAMILIES[leaf], leaf, None
        name = dotted(node.func)
        definition = self._definition(name) if name and "." not in name else None
        return ("instance", name, definition) if definition else None

    def _instances(self, statements: list[cst.CSTNode]) -> dict[int, Instance]:
        """Every instance, made before any statement binds, so that a call may
        read the results of one made after it. An anonymous one is called by
        its callee, numbered when the module calls it more than once."""
        found = []
        for statement in statements:
            made = self._construct(getattr(statement, "value", None))
            if made and isinstance(statement, cst.Assign | cst.Expr):
                targets = getattr(statement, "targets", [])
                target = targets[0].target if len(targets) == 1 else None
                name = target.value if isinstance(target, cst.Name) else None
                found.append((statement, made, name, target))
        named = {name for *_, name, _ in found if name}
        anonymous = Counter(made[1] for _, made, name, _ in found if not name)
        numbered: Counter[str] = Counter()
        instances: dict[int, Instance] = {}
        for statement, (family, callee, definition), name, target in found:
            if name is None:
                name = callee
                if anonymous[callee] > 1 or callee in named:
                    numbered[callee] += 1
                    name = f"{callee}#{numbered[callee]}"
            instance = Instance(
                name,
                callee,
                family,
                self.reader.where(statement.value),
                definition,
                statement=statement,
            )
            self.definition.instances.append(instance)
            instances[id(statement)] = instance
            self._bind_results(instance, target, only_new=True)
        return instances

    def _bind_results(
        self, instance: Instance, target: cst.CSTNode | None, only_new: bool = False
    ) -> None:
        outputs = instance.definition.outputs if instance.definition else []
        if isinstance(target, cst.Name):
            port = outputs[0].name if len(outputs) == 1 else None
            bindings = [(target.value, port)]
        else:
            bindings = [
                (element.value, outputs[i].name if i < len(outputs) else None)
                for i, element in enumerate(_tuple(target) or [])
                if isinstance(element, cst.Name)
            ]
        for name, port in bindings:
            if not (only_new and name in self.env):
                self.env[name] = Endpoint("instance", instance.id, port)

    def _bind(self, instance: Instance, statement: cst.CSTNode) -> None:
        call: cst.Call = statement.value
        definition = instance.definition
        if isinstance(call.func, cst.Subscript):
            for element in call.func.slice:
                if isinstance(element.slice, cst.Index):
                    text = self.reader.type_text(element.slice.value)
                    instance.parameters.append({"name": "type", "value": text})
        order = definition.parameters if definition else []
        position = 0
        for argument in call.args:
            if argument.keyword is not None:
                name = argument.keyword.value
            else:
                name = order[position] if position < len(order) else f"arg{position}"
                position += 1
            if definition is None and any(
                self._binding(read) for read in reads(argument.value)
            ):
                # A value a leaf is bound to, as a queue's raw `in_valid`.
                value = self.value(argument.value, name)
                instance.arguments.append(Argument(name, value))
            elif definition is None or name not in definition.parameters:
                # A leaf's configuration, or a static keyword (`W=7`).
                text = self.reader.code(argument.value)
                instance.parameters.append({"name": name, "value": text})
            elif name in definition.references:
                handle = self._binding(argument.value)
                instance.arguments.append(Argument(name, handle, reference=True))
            else:
                value = self.value(argument.value, name)
                instance.arguments.append(Argument(name, value))
        targets = getattr(statement, "targets", [])
        self._bind_results(instance, targets[0].target if targets else None)

    # -- module-scope statements -------------------------------------------------

    def _statement(self, statement: cst.CSTNode) -> None:
        d = self.definition
        if isinstance(statement, cst.AnnAssign) and isinstance(
            statement.target, cst.Name
        ):
            name = statement.target.value
            annotation = self.reader.type_text(statement.annotation.annotation)
            d.states.append((name, annotation, self.reader.where(statement)))
            self.env[name] = Endpoint("state", name)
        elif isinstance(statement, cst.Assign) and len(statement.targets) == 1:
            target = statement.targets[0].target
            names, values = _tuple(target), _tuple(statement.value)
            table = self._table(statement.value)
            if isinstance(target, cst.Name) and table:
                # A table is storage the module owns, as its other state is.
                d.states.append((target.value, table, self.reader.where(statement)))
                self.env[target.value] = Endpoint("state", target.value)
            elif isinstance(target, cst.Name):
                self.env[target.value] = self.value(statement.value, target.value)
            elif names and values and len(values) == len(names):
                for element, value in zip(names, values, strict=True):
                    if isinstance(element, cst.Name):
                        self.env[element.value] = self.value(value, element.value)
            elif names:
                outputs = [dotted(element) or "_" for element in names]
                callee = self._callee(statement.value)
                if callee is not None:
                    wire = self._pack(statement.value, callee, outputs)
                else:
                    wire = self._wire(statement.value, outputs)
                for output in outputs:
                    self.env[output] = Endpoint("wire", wire.id, output)
        elif isinstance(statement, cst.Return) and statement.value is not None:
            values = _tuple(statement.value) or [statement.value]
            for index, value in enumerate(values):
                outputs = d.outputs
                port = (
                    outputs[index].name if index < len(outputs) else f"result_{index}"
                )
                d.results.append((port, self.value(value, port)))

    def value(self, node: cst.BaseExpression, name: str) -> Endpoint | None:
        """What a module-scope expression reads: a binding or a field of one,
        a constant, or a new logic node computing it."""
        found = self._binding(node)
        if found is not None:
            return found
        if isinstance(node, cst.Integer | cst.SimpleString) or dotted(node) in (
            "True",
            "False",
            "None",
        ):
            return Endpoint("constant", self.reader.code(node))
        callee = self._callee(node)
        if callee is not None:
            return Endpoint("wire", self._pack(node, callee, [name]).id, name)
        return Endpoint("wire", self._wire(node, [name]).id, name)

    def _table(self, node: cst.CSTNode) -> str | None:
        """The type of the table ``node`` allocates (``table[2, Entry]``)."""
        made = node.func if isinstance(node, cst.Call) else None
        if isinstance(made, cst.Subscript) and (
            self.reader.pycircuit_name(made.value) == "table"
        ):
            return self.reader.type_text(made)
        return None

    def _callee(self, node: cst.CSTNode) -> tuple[str, list[Port], list[Port]] | None:
        """What ``node`` calls, when it is one call of a Struct, a function or
        a Rule template: its family, its fields or parameters, and what it
        returns."""
        name = dotted(node.func) if isinstance(node, cst.Call) else None
        if not name:
            return None
        if self.reader.pycircuit_name(node.func) in VALUE_FUNCTIONS:
            return "function", [], []
        found = self.reader.resolver.declaring(self.reader.model, name)
        if found is None:
            return None
        declared = found[0].data_types.get(found[1])
        if declared is not None and declared.fields is not None:
            return "struct", declared.fields, [Port(name, name, declared.fields)]
        return found[0].functions.get(found[1])

    def _pack(
        self,
        call: cst.Call,
        callee: tuple[str, list[Port], list[Port]],
        outputs: list[str],
    ) -> Wire:
        """One call of a Struct, a function or a Rule template: each argument
        a value of its own, as an instance's argument is."""
        self.wires += 1
        wire = Wire(
            f"logic{self.wires}",
            "",
            self.reader.where(call),
            [],
            outputs,
            code=self.reader.module.code_for_node(call).strip(),
            family=callee[0],
            callee=dotted(call.func),
            expression=call,
            fields=callee[1],
            results=callee[2],
        )
        names = [f.name for f in wire.fields]
        position = 0
        for argument in call.args:
            if argument.star:
                continue
            if argument.keyword is not None:
                formal = argument.keyword.value
            else:
                formal = names[position] if position < len(names) else f"arg{position}"
                position += 1
            value = self.value(argument.value, formal)
            if value is not None:
                wire.inputs.append((formal, value))
        self.definition.wires.append(wire)
        return wire

    def _binding(self, node: cst.CSTNode) -> Endpoint | None:
        if isinstance(node, cst.Name):
            return self.env.get(node.value)
        if isinstance(node, cst.Attribute):
            base = self._binding(node.value)
            if base is None or base.kind in ("reference", "method"):
                return None
            if base.kind == "instance" and base.port is None:
                # A signal of a handle: a queue's `valid`, `data` or `ready`.
                return Endpoint("instance", base.node, node.attr.value)
            path = f"{base.field}.{node.attr.value}".lstrip(".")
            return Endpoint(base.kind, base.node, base.port, path)
        return None

    def _wire(self, node: cst.BaseExpression, outputs: list[str]) -> Wire:
        self.wires += 1
        wire = Wire(
            f"logic{self.wires}",
            "",
            self.reader.where(node),
            [],
            outputs,
            code=self.reader.module.code_for_node(node).strip(),
            expression=node,
            families={
                id(c): found[0] for c in calls(node) if (found := self._callee(c))
            },
        )
        seen: set[str] = set()
        for read in reads(node):
            endpoint = self._binding(read)
            if endpoint is None or endpoint.kind == "reference":
                continue
            # One input per name read; its edge reads the field the name is
            # bound to, and the field read past it is drawn inside.
            name = self.read_name(read, endpoint)
            bound = self.env.get(name.split(".")[0])
            path = bound.field if bound and bound.port == endpoint.port else ""
            wire.reads[id(read)] = (name, endpoint.field[len(path) :].lstrip("."))
            if name not in seen:
                seen.add(name)
                arriving = Endpoint(endpoint.kind, endpoint.node, endpoint.port, path)
                wire.inputs.append((name, arriving))
        self.definition.wires.append(wire)
        return wire

    def read_name(self, read: cst.BaseExpression, endpoint: Endpoint) -> str:
        """What a read is called on the port it arrives at: the name it reads
        (``old`` of ``old.pc``), or a handle's signal (``requests.valid``)."""
        head = (dotted(read) or "?").split(".")[0]
        handle = self.env.get(head)
        if handle and handle.kind == "instance" and handle.port is None:
            return f"{head}.{endpoint.port}"
        return head


class ActorReader:
    """Reads one Rule or Method: the values it captures, the state it reads
    and writes and the Methods it calls."""

    def __init__(
        self, module: ModuleReader, kind: str, function: cst.FunctionDef
    ) -> None:
        self.module = module
        self.reader = module.reader
        self.function = function
        self.actor = Actor(function.name.value, kind, self.reader.where(function))
        self.locals: set[str] = set()

    def read(self) -> None:
        actor, function = self.actor, self.function
        for param in function.params.params:
            annotation = param.annotation.annotation if param.annotation else None
            actor.arguments.append(self.reader.port(param.name.value, annotation))
            self.locals.add(param.name.value)
        actor.results = self.reader.results(function.returns)
        for decorator in function.decorators:
            if isinstance(decorator.decorator, cst.Call):
                for argument in decorator.decorator.args:  # guard=lambda: ...
                    value = argument.value
                    self._expression(
                        value.body if isinstance(value, cst.Lambda) else value
                    )
        self._block(function.body.body)
        self.module.definition.actors.append(actor)

    def _block(self, statements: Iterable[cst.CSTNode]) -> None:
        for statement in statements:
            if isinstance(statement, cst.SimpleStatementLine):
                self._block(statement.body)
            elif isinstance(statement, cst.Expr):
                self._expression(statement.value, used=False)
            elif isinstance(statement, cst.Assign | cst.AnnAssign | cst.AugAssign):
                if statement.value is not None:
                    self._expression(statement.value)
                if isinstance(statement, cst.Assign):
                    targets = [target.target for target in statement.targets]
                else:
                    targets = [statement.target]
                for target in targets:
                    if isinstance(statement, cst.AugAssign):
                        self._expression(target)
                    self._assign(target, statement)
            elif isinstance(statement, cst.Return) and statement.value is not None:
                self._expression(statement.value)
            elif isinstance(statement, cst.Assert):
                self._expression(statement.test)
            elif isinstance(
                statement, cst.If | cst.While | cst.For | cst.With | cst.Else
            ):
                if isinstance(statement, cst.If | cst.While):
                    self._expression(statement.test)
                elif isinstance(statement, cst.For):
                    self._expression(statement.iter)
                    self._assign(statement.target, statement)
                elif isinstance(statement, cst.With):
                    for item in statement.items:
                        self._expression(item.item)
                self._block(statement.body.body)
                orelse = getattr(statement, "orelse", None)
                if orelse is not None:
                    self._block([orelse])

    def _assign(self, target: cst.CSTNode, statement: cst.CSTNode) -> None:
        for element in _tuple(target) or [target]:
            head = element.value if isinstance(element, cst.StarredElement) else element
            while isinstance(head, cst.Attribute | cst.Subscript):
                if isinstance(head, cst.Subscript):
                    for index in head.slice:
                        self._expression(index)
                head = head.value
            if not isinstance(head, cst.Name):
                continue
            found = self.module.env.get(head.value)
            if head.value not in self.locals and found and found.kind == "state":
                self._access("write", found, True, statement)
            else:
                self.locals.add(head.value)

    def _expression(self, node: cst.CSTNode, used: bool = True) -> None:
        for call in calls(node):
            self._call(call, used or call is not node)
        for read in reads(node):
            self._read(read)

    def _call(self, call: cst.Call, used: bool) -> None:
        func = call.func
        if isinstance(func, cst.Name) and func.value in self.module.methods:
            target = Endpoint("method", func.value, "call")
            self._access("call", target, True, call)
            return
        holder = dotted(func.value) if isinstance(func, cst.Attribute) else None
        if holder is None or holder in self.locals:
            return
        found = self.module.env.get(holder)
        if found and found.kind in ("instance", "reference") and found.port is None:
            target = Endpoint(found.kind, found.node, func.attr.value)
            self._access(func.attr.value, target, bool(call.args) or not used, call)

    def _read(self, read: cst.BaseExpression) -> None:
        head = (dotted(read) or "").split(".", 1)[0]
        if not head or head in self.locals:
            return
        found = self.module._binding(read)
        if found is None:
            return
        if found.kind == "state":
            self._access("read", Endpoint("state", found.node), False, read)
        elif found.kind == "input" or found.port is not None:
            whole = Endpoint(found.kind, found.node, found.port)
            if all(existing != whole for _, existing in self.actor.captures):
                self.actor.captures.append((self.module.read_name(read, found), whole))

    def _access(
        self, operation: str, target: Endpoint, inward: bool, node: cst.CSTNode
    ) -> None:
        for existing in self.actor.accesses:
            if (existing.operation, existing.target, existing.inward) == (
                operation,
                target,
                inward,
            ):
                return
        self.actor.accesses.append(
            Access(operation, target, inward, self.reader.where(node))
        )
