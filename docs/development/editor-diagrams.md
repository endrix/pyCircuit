# Editor diagrams

An editor draws a pyCircuit source from its Python text. The Dialogram `ac-ide`
extension, which lives in its own repository, opens a source as a diagram of
one module. pyCircuit answers the diagram's requests through two entry points:

- `pycircuit-ide plan` prints the graph document a diagram is drawn from.
- `pycircuit-sidecar` answers one editor request per process, edits included.

Both read the source with [libcst](https://libcst.readthedocs.io/) and neither
compiles anything. A diagram is drawn at once, and a source that does not
compile yet still draws. The compiler stays the authority on what a design
means. Install the reader with the `ide` extra: `pip install 'pycircuit-hisi[ide]'`.

```sh
pycircuit-ide plan examples/queue_rule_pipeline/queue_rule_pipeline.py \
  --format graph --hierarchy --best-effort
```

The command draws the file's top module: the one no other module in the file
instantiates, a System first. `--workflow NAME` selects another module.
`--hierarchy` adds the `hierarchy` outline, with one graph for each nested
instance of an ordinary module. `--best-effort` turns a source that cannot be
read into an empty `partial` document whose `errors` give the file, line and
column.

## Finding the sources

A diagram follows imports to the modules a source instantiates. The file's
folder is the source root, or `--source-root` names another one. Sources import
each other as `<package>.<path>`. The package prefix is a build setting that the
sources do not declare, so it is inferred from how the root's sources import one
another. `--package-prefix` overrides the inferred prefix. An import that does
not resolve in the root may name a provider folder beside it whose name is the
package, as the example builds lay them out: `functional_float.word_arithmetic`
resolves to `../functional_float/word_arithmetic.py`.

## What the document draws

Each graph shows one module definition, read as the language binds its names:

- Data inputs and outputs are boundary nodes. A parameter whose annotation is a
  module is a `reference` node: an existing instance passed in. One output is
  `result`. The outputs of a tuple are called by what the module returns in
  their place: a name, the field a read names, or the Struct or function a
  call builds, in snake_case (`return request, irqs.eoi, PcpiRequest(...)`
  gives `request`, `eoi` and `pcpi_request`). An instance's outputs are its
  module's. An output is `result_<i>` when it is returned as an expression or
  a value's method call (`word.trunc(8)`), under different names by different
  returns, or under a name another output has. It is also `result_<i>` rather
  than take a name its instances already have a port of (a parameter's, a
  Method's, `self`), or another node's label (a state's, a table's, a Rule's,
  an instance's) unless it returns that node by its name: an edit asked of
  one would otherwise reach the other. An output is called by what it
  returns, so an edit that returns something else in its place renames it.
- Each call of a module is an `instance` node that the diagram opens. An
  instance bound to a name is called by that name. An anonymous one is called
  by its module, numbered when the module is called more than once. A
  `queue`, `memory` or `register` node is a standard leaf. A leaf's argument
  that reads a module value, such as a queue's raw `in_valid`, is one of its
  inputs; one that reads none, such as `depth`, is its configuration.
- Module-scope state, Rules and Methods are nodes of their own.
- `data` edges carry values. One that reads a field of its source says which
  in `meta.toSlice` and `meta.toSliceLabel`, which the editor writes at the
  end of the edge. The field is the source's; it is written at the target
  because edges that read different fields of one port share their first
  stretch, and each ends at a port of its own. A module-scope
  computation, such as a helper call, is one `logic` node, named by the line
  it is on (`line 42`, with the column when the line has two), and typed by
  the step that gives its value. One step, such as a single call, is the node
  itself, with that step's inputs; a field it reads from an input is the
  path its edge carries. A computation of more steps has a `meta.inner`
  graph, which the editor opens in place: each operator, call, field read
  and constant a node, fed from the logic node's inputs. Its `meta.facts`
  give the code it computes.
- A Struct built from values, such as a returned `FifoResult(...)`, is a
  `struct` node called by its Struct, numbered when the module builds it
  more than once. It has an input per field, in declaration order and of the
  field's type, each fed by its argument as an instance's input is; a field
  left out keeps its zero.
- A call of a function, the source's own, one it imports or a pyCircuit
  value function such as `ac.concat`, is a `function` node called by what it
  calls and numbered the same way, with an input per parameter. A call of a
  source-global Rule template is such a node of the `rule` family. A call is
  drawn whether or not its value is used.
- A table, `name = ac.table[N, T](...)`, is a `state` node.
- A port that carries a Struct, on an instance, a function call, a Struct
  node or a Rule's result, is a bundle: one port per field, each with the
  port's name as its `group`. The editor draws a bundle as one bus and opens
  it on its fields. A whole Struct passed between two bundles is an edge per
  field, which the editor draws as one while either is closed; a field read
  leaves the field's own port. A Struct of one field, and a module's own
  inputs, outputs and state, stay one port.
- `access` edges connect a Rule or Method to each Method it calls, a queue's
  or memory's included. Each edge points the way the data moves.
- A state is one node, of kind `variable` and family `state`, with one
  unnamed port, and each use of it one `state` edge from that port, with
  `meta.access` `read`, `write` or `read-write`. A Rule or Method that writes
  the state has an undirected edge (no arrowhead), whether or not it also
  reads it: every read observes the committed value, so a read and a write
  make no loop. A Rule, Method, computation or input that only reads it has an
  arrow towards itself.
- `reference` edges run from an existing instance to every module that it is
  passed to.

## The sidecar

The editor starts `pycircuit-sidecar`, writes one JSON request line on stdin,
`{"file", "op": "ac.<operation>", "args"}`, and reads one answer from stdout.
The process always exits 0. Its answer is either
`{"status": "ok", "file", "revision", "diagnostic"}` or
`{"status": "error", "file", "revision", "message", "diagnostic": {"code"}}`.
The `revision` is the SHA-256 of the file's bytes.

- `getCapabilities` lists the operations answered.
- `exportModuleGraph` exports the graph of the module that `args.network`
  names, or of the module that `args.rootNetwork` and `args.instancePath`
  reach.
- `listTaskTypes` lists the modules the source can instantiate: its own and
  those it imports. `listInstanceNames` lists the names a module binds.
- `listQueueTypes` and `listStateTypes` list, as `candidates`, the types a
  queue or state can hold: the Structs and Enums the source declares or
  imports, and the pyCircuit types it writes. `listMemoryTypes` lists each
  memory, `sync_mem`, `sync_mem_dp` and `byte_mem`, of each of those types.
  `listActorKinds` lists a Rule and a Method. `listTableTypes` lists the
  types a table can hold, `listFunctions` the functions a value can call and
  `listStructTypes` the Structs the source can build.

The other operations edit the module that `args.workflow` names. Each one
rewrites the source with libcst and keeps the formatting and comments of what
it does not change:

| Operation | Source change |
| --- | --- |
| `createNode` | `name = Module()` after the last instance or state, inputs unbound |
| `createNode` with `declare` | `name: T = 0` (a Struct starts at `T()`, an Enum at its first member), `name = ac.queue[T](depth=2, latency=1)`, `name = ac.sync_mem[T](depth=16)` and the other memories, `name = ac.table[4, T](init=0)`, an empty `@ac.rule` or `@ac.method`, or `name = f()` for a `function` or `struct`, whose arguments `connect` then binds |
| `createTaskType` | a new module, `Name(value: ac.u8) -> ac.u8`, before the source's first module |
| `connect` | an instance's argument, `formal=value`, or the value `return` gives an output |
| `deleteEdge` | an instance's argument removed; later positional arguments become keywords |
| `renameNode` | an instance, state or Rule and every use of it in the module |
| `deleteNode` | the declaration of an instance, state, Rule, Method or input |
| `updateNodeParameter` | a leaf's configuration, such as a queue's `depth`, or a static keyword |

An edit that carries `args.expectedRevision` is refused with
`concurrent_source_modification` when the file has changed since. A Rule's or
Method's body and a module-scope computation are code, and the diagram does not
edit them. Neither does it rename a Method or an input, whose callers name it
too. No edit compiles the source, so an edit can leave a design that does not
compile, such as a new instance whose inputs are not bound yet.

The documents carry no hardware semantics, and no compiler stage consumes
them.

## The IR in the MLIR viewer

`pycircuit-lsp-server` is MLIR's language server with pyCircuit's dialects
registered. It also answers `mlir/regionBlockTree`, the request the MLIR viewer
draws a document from. The tree describes every operation, region and block,
with these details:

- SSA names and types.
- The symbols each operation names, resolved to the operation they denote.
- Region terminators and the parent results they yield.
- Graph regions.
- The Python source location of each operation.

Every field comes from the parsed IR and MLIR's interfaces, never from an
operation's name.

To open a source unit's `.ac` body in VS Code, set `mlir.lspServerPath` to
`pycircuit-lsp-server` and associate the files with MLIR:
`"files.associations": {"*.ac": "mlir"}`. The viewer's diagram editor opens
`.mlir` files, so copy a unit to that extension to draw it. The server runs
MLIR's own server as a child process, so it is built on POSIX hosts only.
