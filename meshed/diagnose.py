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
- k: default differs (f_=1, g_=2): conflict. Suggested: Sig.ch_defaults on one of them, or same_default=False
- x: annotation differs (f_=int, g_=float): compatible, safe to relax. Suggested: same_annotation=False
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


def _normalise(annotation):
    """Strip wrappers that do not change what a value must be: ``Annotated``, ``NewType``, ``TypeVar``, ``Literal``."""
    while True:
        origin = typing.get_origin(annotation)
        if origin is typing.Annotated:
            annotation = typing.get_args(annotation)[0]
        elif hasattr(annotation, "__supertype__"):  # NewType
            annotation = annotation.__supertype__
        elif isinstance(annotation, typing.TypeVar):
            annotation = annotation.__bound__ or typing.Any
        elif origin is typing.Literal:
            kinds = {type(v) for v in typing.get_args(annotation)}
            return kinds.pop() if len(kinds) == 1 else typing.Any
        else:
            return annotation


def _satisfies(a, b) -> bool:
    """Whether a value annotated ``a`` can be used where ``b`` is expected."""
    if isinstance(a, list) and isinstance(
        b, list
    ):  # the parameter list of a Callable[[...], R]
        return len(a) == len(b) and all(_satisfies(x, y) for x, y in zip(a, b))
    a, b = _normalise(a), _normalise(b)
    if a is b or a == b:
        return True
    if (
        a is typing.Any
        or b is typing.Any
        or a is Parameter.empty
        or b is Parameter.empty
    ):
        return True
    if b in _NUMERIC_TOWER.get(a, ()):
        return True
    a_members, b_members = _union_members(a), _union_members(b)
    if len(a_members) > 1 or len(b_members) > 1:
        return all(any(_satisfies(x, y) for y in b_members) for x in a_members)
    a_origin, b_origin = typing.get_origin(a) or a, typing.get_origin(b) or b
    if not (isinstance(a_origin, type) and isinstance(b_origin, type)):
        return False
    try:
        if not issubclass(a_origin, b_origin):
            return False
    except TypeError:
        return False
    a_args, b_args = typing.get_args(a), typing.get_args(b)
    if a_args and b_args and a_origin is b_origin and len(a_args) == len(b_args):
        return all(
            _satisfies(x, y) for x, y in zip(a_args, b_args)
        )  # same container: the elements must fit too
    return True


def _union_members(annotation) -> tuple:
    origin = typing.get_origin(annotation)
    if origin is typing.Union or type(annotation).__name__ == "UnionType":
        return typing.get_args(annotation)
    return (annotation,)


def annotations_compatible(a, b) -> bool:
    """Whether two annotations can meet in one mesh input: either one satisfies the other.

    Not equality: a value of the narrower type does what the wider one needs. ``Any`` and a missing
    annotation meet everything; ``int`` meets ``float`` (the numeric tower); a subclass meets its base;
    ``X`` meets ``X | None``; ``Annotated``, ``NewType``, ``TypeVar`` and ``Literal`` are looked through; a
    generic meets another of the same container only when its elements fit (``list[int]`` meets
    ``list[float]``, not ``list[str]``); different containers meet by their origin classes
    (``list[int]`` meets ``Sequence[int]``).

    >>> annotations_compatible(int, float), annotations_compatible(float, int)
    (True, True)
    >>> annotations_compatible(int, str)
    False
    >>> annotations_compatible(int, int | None), annotations_compatible(bool, int)
    (True, True)
    >>> annotations_compatible(inspect.Parameter.empty, str), annotations_compatible(typing.Any, bytes)
    (True, True)
    >>> annotations_compatible(list[int], typing.Sequence[int]), annotations_compatible(list[int], list[str])
    (True, False)
    >>> annotations_compatible(typing.Literal["a"], str)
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
        shown = ", ".join(
            f"{fn}={v if self.aspect == 'annotation' and isinstance(v, str) else _show(v)}"
            for fn, v in self.values.items()
        )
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

    functions: Sequence[
        str
    ]  #: the unique node names of the functions, as the DAG calls them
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
            lines.append(
                f"{len(self.mismatches)} mismatches over {len(self.functions)} functions:"
            )
            lines += [
                f"- {m}"
                for m in sorted(
                    self.mismatches,
                    key=lambda m: (m.severity != "conflict", m.param, m.aspect),
                )
            ]
        if self.near_misses:
            lines.append(f"{len(self.near_misses)} near-miss names:")
            lines += [f"- {n}" for n in self.near_misses]
        return "\n".join(lines)


def _show(value) -> str:
    if value is Parameter.empty:
        return "<empty>"
    if value is Parameter.POSITIONAL_ONLY or isinstance(
        value, type(Parameter.POSITIONAL_ONLY)
    ):
        return value.name
    return getattr(value, "__name__", None) if isinstance(value, type) else repr(value)


def _name_of(func: Callable) -> str:
    return getattr(func, "__name__", None) or type(func).__name__


def _same(values: Sequence) -> bool:
    """Whether all values are equal by the merger's own test (``==``); a comparison that fails is a difference."""
    first, *rest = values
    try:
        return all(bool(v == first) for v in rest)
    except Exception:  # e.g. numpy arrays: the truth value is ambiguous
        return False


def _resolved(annotation, func):
    """A string annotation evaluated in the function's module; unresolvable ones stay as written."""
    if isinstance(annotation, str):
        try:
            return eval(annotation, getattr(func, "__globals__", {}))  # noqa: S307 (the code's own annotation)
        except Exception:
            return annotation
    return annotation


def diagnose_mesh(
    funcs: Iterable[Callable],
    *,
    compatible: AnnotationCompat = annotations_compatible,
    near_miss_cutoff: float = DFLT_NEAR_MISS_CUTOFF,
) -> MeshReport:
    """Report every way ``funcs`` disagree about the inputs they share, and the names that nearly match.

    ``funcs`` are callables or ``FuncNode`` s. They are wired exactly as ``DAG`` wires them (an argument named
    like another function's output is connected to it, ``bind`` is honoured, functions are told apart by
    their unique node names), and only the **input** variables of that mesh, the ones ``DAG`` must merge,
    are compared, with the merger's own test (``==`` on the raw kind, default and annotation). So
    ``report.ok`` means ``DAG(funcs)`` builds with the default merger, and ``report.suggested_merger()`` always
    builds it.

    ``compatible`` decides whether two different annotations (string annotations evaluated in their module)
    can meet, default :func:`annotations_compatible`; ``near_miss_cutoff`` is the ``difflib`` ratio for
    suspicious names.
    """
    from meshed.dag import DAG
    from meshed.itools import root_nodes
    from meshed.util import not_set_to_empty

    dag = DAG(
        list(funcs), parameter_merge=lambda first, *_: first
    )  # accept everything: we do the judging
    roots = set(root_nodes(dag._node_graph))
    names = [node.name for node in dag.func_nodes]
    outputs = {node.out for node in dag.func_nodes}

    users: dict[str, list[tuple[str, Parameter, object]]] = {}
    for node in dag.func_nodes:
        for arg, src in node.bind.items():
            if src in roots:
                param = not_set_to_empty(node.sig.parameters[arg]).replace(name=src)
                users.setdefault(src, []).append((node.name, param, node.func))

    report = MeshReport(functions=names)
    for param, found in users.items():
        if len(found) < 2:
            continue
        for aspect in _ASPECTS:
            values = {fn: getattr(p, aspect) for fn, p, _ in found}
            if _same(list(values.values())):
                continue
            severity = "conflict"
            if aspect == "annotation":
                resolved = [_resolved(p.annotation, func) for _, p, func in found]
                if all(compatible(a, b) for a in resolved for b in resolved):
                    severity = "compatible"
            report.mismatches.append(Mismatch(param, aspect, values, severity))

    argument_names = {p: [fn for fn, _, _ in found] for p, found in users.items()}
    candidates = set(argument_names) | outputs
    for param, found in users.items():
        if len(found) > 1:
            continue  # shared: already one mesh input
        for match in difflib.get_close_matches(
            param, sorted(candidates - {param}), n=1, cutoff=near_miss_cutoff
        ):
            if any(
                n.param == match and n.resembles == param for n in report.near_misses
            ):
                continue  # the pair was reported from the other side
            where = (
                f"output of {match}"
                if match in outputs
                else f"argument of {', '.join(argument_names[match])}"
            )
            report.near_misses.append(
                NearMiss(
                    param,
                    found[0][0],
                    match,
                    where,
                    difflib.SequenceMatcher(None, param, match).ratio(),
                )
            )
    return report
