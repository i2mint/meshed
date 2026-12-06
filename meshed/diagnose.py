"""REPL-time diagnosis of a set of functions you intend to mesh into a DAG (lined#10).

Making a DAG from a bag of functions fails one error at a time: the parameter merger stops at the first
parameter whose kind, default or annotation disagrees, you relax one flag, and the next one fails.
:func:`diagnose_mesh` looks at all the functions at once and reports every disagreement, so you can
decide in one pass:

- **kind, default and annotation mismatches** of a parameter name that several functions share (the
  things ``parameter_merger``'s ``same_kind``, ``same_default`` and ``same_annotation`` flags are about);
- annotations are compared by *compatibility*, not equality: ``int`` meets ``float``, a subclass meets its
  base class, ``Any`` or a missing annotation meets everything (:func:`annotations_compatible`). A
  compatible pair is reported as safe to relax rather than as a mismatch;
- **near-miss names**: a parameter used by only one function that is one typo or plural away from a name
  another function uses or produces (``waveform`` / ``wavefrom``), which a mesh would silently leave as two
  separate inputs.

The report suggests the fix: :meth:`MeshReport.suggested_merger` is a ready ``parameter_merge`` for
``DAG(..., parameter_merge=...)`` with exactly the flags the report says must be relaxed, and every mismatch
names the ``i2.Sig`` wrapper (``ch_names``, ``ch_defaults``, ``ch_kinds``, ``ch_annotations``) that would fix
it at the source instead.

>>> def f(x: int, k=1): ...
>>> def g(x: float, k=2): ...
>>> report = diagnose_mesh([f, g])
>>> [(m.param, m.aspect, m.severity) for m in report.mismatches]
[('x', 'annotation', 'compatible'), ('k', 'default', 'conflict')]
>>> report.flags_to_relax  # the merger compares by equality, so a compatible pair needs its flag too
{'same_annotation': False, 'same_default': False}
>>> print(report.explain())  # doctest: +NORMALIZE_WHITESPACE
2 mismatches over 2 functions:
- k: default differs (f=1, g=2): conflict. Suggested: Sig.ch_defaults on one of them, or same_default=False
- x: annotation differs (f=int, g=float): compatible, safe to relax. Suggested: same_annotation=False
"""

from __future__ import annotations

import difflib
import inspect
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from inspect import Parameter

__all__ = [
    "DFLT_NEAR_MISS_CUTOFF",
    "Mismatch",
    "MeshReport",
    "NearMiss",
    "annotations_compatible",
    "diagnose_mesh",
]

#: ``difflib`` similarity (0 to 1) above which two different names are called a near miss.
DFLT_NEAR_MISS_CUTOFF = 0.85

_ASPECTS = ("kind", "default", "annotation")
_FLAG_OF = {aspect: f"same_{aspect}" for aspect in _ASPECTS}
_SIG_FIX = {
    "kind": "Sig.ch_kinds",
    "default": "Sig.ch_defaults",
    "annotation": "Sig.ch_annotations",
}
_NUMERIC_TOWER = {bool: (int, float, complex), int: (float, complex), float: (complex,)}

#: ``Callable[[a, b], bool]``: is annotation ``a`` acceptable where ``b`` is expected?
AnnotationCompat = Callable[[object, object], bool]


def _satisfies(a, b) -> bool:
    """Whether a value annotated ``a`` can be used where ``b`` is expected."""
    if a is b or a == b:
        return True
    if a is typing.Any or b is typing.Any or a is Parameter.empty or b is Parameter.empty:
        return True
    if b in _NUMERIC_TOWER.get(a, ()):
        return True
    a_members, b_members = _union_members(a), _union_members(b)
    if len(a_members) > 1 or len(b_members) > 1:
        return all(any(_satisfies(x, y) for y in b_members) for x in a_members)
    a_origin, b_origin = typing.get_origin(a) or a, typing.get_origin(b) or b
    if isinstance(a_origin, type) and isinstance(b_origin, type):
        try:
            return issubclass(a_origin, b_origin)
        except TypeError:
            return False
    return False


def _union_members(annotation) -> tuple:
    origin = typing.get_origin(annotation)
    if origin is typing.Union or (origin is not None and getattr(origin, "__name__", "") == "UnionType"):
        return typing.get_args(annotation)
    if type(annotation).__name__ == "UnionType":  # ``int | None``
        return typing.get_args(annotation)
    return (annotation,)


def annotations_compatible(a, b) -> bool:
    """Whether two annotations can meet in one mesh input: either one satisfies the other.

    Not equality: a value of the narrower type does what the wider one needs. ``Any`` and a missing
    annotation meet everything; ``int`` meets ``float`` (the numeric tower); a subclass meets its base;
    ``X`` meets ``X | None``; generics compare by their origin (``list[int]`` meets ``list[str]``: the
    element types are not checked).

    >>> annotations_compatible(int, float), annotations_compatible(float, int)
    (True, True)
    >>> annotations_compatible(int, str)
    False
    >>> annotations_compatible(int, int | None), annotations_compatible(bool, int)
    (True, True)
    >>> annotations_compatible(inspect.Parameter.empty, str), annotations_compatible(typing.Any, bytes)
    (True, True)
    >>> annotations_compatible(list[int], typing.Sequence[int])
    True
    """
    return _satisfies(a, b) or _satisfies(b, a)


@dataclass(frozen=True)
class Mismatch:
    """Functions disagreeing on one aspect of a shared parameter name."""

    param: str
    aspect: str  #: ``kind``, ``default`` or ``annotation``
    values: Mapping[str, object]  #: function name -> that function's value
    severity: str  #: ``conflict`` (needs a decision) or ``compatible`` (safe to relax)

    @property
    def flag(self) -> str:
        """The ``parameter_merger`` flag that, set to ``False``, lets this pass."""
        return _FLAG_OF[self.aspect]

    @property
    def suggestion(self) -> str:
        if self.severity == "compatible":
            return f"compatible, safe to relax. Suggested: {self.flag}=False"
        return f"conflict. Suggested: {_SIG_FIX[self.aspect]} on one of them, or {self.flag}=False"

    def __str__(self) -> str:
        shown = ", ".join(f"{fn}={_show(v)}" for fn, v in self.values.items())
        head = f"{self.param}: {self.aspect} differs ({shown}): "
        return head + self.suggestion


@dataclass(frozen=True)
class NearMiss:
    """A parameter name used by one function that nearly matches another name in the mesh."""

    param: str
    function: str
    resembles: str  #: the other name
    where: str  #: ``argument of <fn>`` or ``output of <fn>``
    score: float

    def __str__(self) -> str:
        return (
            f"{self.param} (argument of {self.function}) looks like {self.resembles} "
            f"({self.where}). Suggested: Sig.ch_names on {self.function}"
        )


@dataclass
class MeshReport:
    """Everything :func:`diagnose_mesh` found about a set of functions."""

    functions: Sequence[str]
    mismatches: list[Mismatch] = field(default_factory=list)
    near_misses: list[NearMiss] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when the functions mesh with the strictest merger and no name is suspicious."""
        return not self.mismatches and not self.near_misses

    @property
    def flags_to_relax(self) -> dict[str, bool]:
        """The ``parameter_merger`` flags to pass as ``False`` for every mismatch to be accepted."""
        return {m.flag: False for m in self.mismatches}

    def suggested_merger(self) -> Callable:
        """A ``parameter_merge`` for ``DAG(...)``: ``parameter_merger`` with only the needed flags relaxed.

        >>> def f(x: int): ...
        >>> def g(x: float): ...
        >>> merger = diagnose_mesh([f, g]).suggested_merger()
        >>> merger(*(inspect.signature(h).parameters["x"] for h in (f, g))).name
        'x'
        """
        from meshed.util import parameter_merger

        return partial(parameter_merger, **self.flags_to_relax)

    def explain(self) -> str:
        """A readable account: one line per mismatch or near miss, with its suggested fix."""
        if self.ok:
            return f"{len(self.functions)} functions mesh as they are."
        lines = []
        if self.mismatches:
            lines.append(f"{len(self.mismatches)} mismatches over {len(self.functions)} functions:")
            lines += [f"- {m}" for m in sorted(self.mismatches, key=lambda m: (m.severity != "conflict", m.param, m.aspect))]
        if self.near_misses:
            lines.append(f"{len(self.near_misses)} near-miss names:")
            lines += [f"- {n}" for n in self.near_misses]
        return "\n".join(lines)


def _show(value) -> str:
    if value is Parameter.empty:
        return "<empty>"
    if value is Parameter.POSITIONAL_ONLY or isinstance(value, type(Parameter.POSITIONAL_ONLY)):
        return value.name
    return getattr(value, "__name__", None) if isinstance(value, type) else repr(value)


def _name_of(func: Callable) -> str:
    return getattr(func, "__name__", None) or type(func).__name__


def diagnose_mesh(
    funcs: Iterable[Callable],
    *,
    compatible: AnnotationCompat = annotations_compatible,
    near_miss_cutoff: float = DFLT_NEAR_MISS_CUTOFF,
) -> MeshReport:
    """Report every way ``funcs`` disagree about the parameters they share, and the names that nearly match.

    ``compatible`` decides whether two different annotations can meet (default
    :func:`annotations_compatible`); ``near_miss_cutoff`` is the ``difflib`` ratio for suspicious names.
    A function whose signature cannot be introspected is skipped. String annotations are resolved
    (``typing.get_type_hints``) before they are compared; one that cannot be resolved is compared as written.
    """
    funcs = list(funcs)
    names = [_name_of(f) for f in funcs]
    params_by_name: dict[str, list[tuple[str, Parameter]]] = {}
    for func, name in zip(funcs, names):
        try:
            parameters = inspect.signature(func).parameters
        except (TypeError, ValueError):
            continue
        hints = _resolved_hints(func)
        for p in parameters.values():
            if p.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
                continue
            if p.name in hints:  # string annotations (``from __future__ import annotations``) resolved
                p = p.replace(annotation=hints[p.name])
            params_by_name.setdefault(p.name, []).append((name, p))

    report = MeshReport(functions=names)
    for param, users in params_by_name.items():
        if len(users) < 2:
            continue
        for aspect in _ASPECTS:
            values = {fn: getattr(p, aspect if aspect != "annotation" else "annotation") for fn, p in users}
            distinct = list(dict.fromkeys(map(_hashable, values.values())))
            if len(distinct) < 2:
                continue
            severity = "conflict"
            if aspect == "annotation" and all(compatible(a, b) for a in values.values() for b in values.values()):
                severity = "compatible"
            report.mismatches.append(Mismatch(param, aspect, values, severity))

    produced = {name: f"output of {name}" for name in names}
    argument_names = {
        p: [fn for fn, _ in users] for p, users in params_by_name.items()
    }
    shared = {p for p, users in params_by_name.items() if len(users) > 1}
    candidates = set(argument_names) | set(produced)
    for param, users in params_by_name.items():
        if param in shared or param in produced:
            continue  # shared: already a mesh input; produced: already wired to the function that makes it
        others = sorted(candidates - {param})
        for match in difflib.get_close_matches(param, others, n=1, cutoff=near_miss_cutoff):
            if any(n.param == match and n.resembles == param for n in report.near_misses):
                continue  # the pair was reported from the other side
            where = produced.get(match) or f"argument of {', '.join(argument_names[match])}"
            report.near_misses.append(
                NearMiss(param, users[0][0], match, where, difflib.SequenceMatcher(None, param, match).ratio())
            )
    return report


def _resolved_hints(func: Callable) -> dict:
    """The function's annotations with strings resolved to types; ``{}`` when they cannot be."""
    try:
        return typing.get_type_hints(func)
    except Exception:  # unresolvable forward reference, builtin, partial...
        return {}


def _hashable(value):
    try:
        hash(value)
        return value
    except TypeError:
        return repr(value)
