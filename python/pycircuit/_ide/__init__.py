"""The editor's view of pyCircuit sources, read from their Python text.

* ``pycircuit-ide plan`` prints the graph document a diagram of one module is
  drawn from (:mod:`pycircuit._ide.plan`);
* ``pycircuit-sidecar`` answers one diagram-editor request per process
  (:mod:`pycircuit._ide.sidecar`);
* ``pycircuit-lsp-server`` starts the toolchain's language server for
  pyCircuit IR (:mod:`pycircuit._ide.lsp`).

The first two read sources with libcst (the ``ide`` extra) and compile
nothing: :mod:`pycircuit._ide.model` reads, :mod:`pycircuit._ide.graph` draws.
"""
