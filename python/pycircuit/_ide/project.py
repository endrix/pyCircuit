"""Find the sources one diagram reads.

Sources import each other as ``<package>.<path>``; the package is a build
setting the sources do not declare. The file's own folder is its source root
and its package is the prefix the folder's sources use for one another. An
import that does not resolve there may name a provider folder beside it whose
name is the package (``functional_float.word_arithmetic`` is
``../functional_float/word_arithmetic.py``), as the example builds lay them out.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

#: Package-prefix inference reads at most this many sources of the root.
_SCAN_LIMIT = 200


@dataclass(frozen=True)
class Diagnostic:
    message: str
    file: str | None = None
    line: int | None = None
    column: int | None = None
    severity: str = "error"

    def to_json(self) -> dict[str, object]:
        out: dict[str, object] = {"message": self.message, "severity": self.severity}
        for key in ("file", "line", "column"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        return out


@dataclass(frozen=True)
class Source:
    """One Python source, the root it is captured from and its package."""

    root: Path
    package: str
    path: Path


def _module_file(root: Path, package: str, module: str) -> Path | None:
    parts = module.split(".")
    prefix = package.split(".") if package else []
    if parts[: len(prefix)] != prefix or len(parts) == len(prefix):
        return None
    candidate = root.joinpath(*parts[len(prefix) :]).with_suffix(".py")
    return candidate if candidate.is_file() else None


def _imported_modules(path: Path) -> list[str]:
    try:
        tree = ast.parse(path.read_bytes(), filename=str(path))
    except (OSError, SyntaxError, ValueError):
        return []
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            modules.append(node.module)
            modules.extend(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
    return modules


def _infer_package(root: Path) -> str:
    """The prefix the root's sources use to import each other (``""`` if none)."""
    votes: Counter[str] = Counter()
    for index, path in enumerate(sorted(root.rglob("*.py"))):
        if index >= _SCAN_LIMIT:
            break
        for module in _imported_modules(path):
            parts = module.split(".")
            for split in range(len(parts)):
                rest = root.joinpath(*parts[split:]).with_suffix(".py")
                if rest.is_file() and rest != path:
                    votes[".".join(parts[:split])] += 1
    return votes.most_common(1)[0][0] if votes else ""


class Project:
    """The file's own root and package, and the provider roots it reaches."""

    def __init__(self, root: Path, package: str) -> None:
        self.root = root
        self.package = package
        self.roots: dict[str, Path] = {package: root}

    def source(self, path: Path) -> Source:
        return Source(self.root, self.package, path)

    def resolve(self, module: str) -> Source | None:
        """The source a module name denotes: in a known root, or a provider."""
        for package, root in self.roots.items():
            path = _module_file(root, package, module)
            if path is not None:
                return Source(root, package, path)
        package = module.split(".", 1)[0]
        provider = self.root.parent / package
        if package in self.roots or not provider.is_dir():
            return None
        path = _module_file(provider, package, module)
        if path is None:
            return None
        self.roots[package] = provider
        return Source(provider, package, path)


def discover(
    file: Path, source_root: Path | None = None, package: str | None = None
) -> Project:
    root = (source_root or file.parent).resolve()
    return Project(root, _infer_package(root) if package is None else package)


__all__ = ["Diagnostic", "Project", "Source", "discover"]
