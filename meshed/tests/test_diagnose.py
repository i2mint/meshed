"""Diagnosing a set of functions before meshing them (lined#10): all mismatches at once, with the fix."""

import inspect
import typing
from functools import partial

import pytest

from meshed import DAG, FuncNode
from meshed.diagnose import annotations_compatible, diagnose_mesh
from meshed.util import ValidationError


def load(path: str, *, header: bool = True):  # kind differs below
    ...


def f(x: int, k=1, *, mode="a"): ...
def g(x: float, k=2, mode="a"): ...
def h(x: str, k=1): ...


def test_every_disagreement_is_reported_in_one_pass_where_the_dag_fails_one_at_a_time():
    with pytest.raises(ValidationError):  # the status quo: the first mismatch only
        DAG([f, g])
    report = diagnose_mesh([f, g])
    found = {(m.param, m.aspect, m.severity) for m in report.mismatches}
    assert found == {
        ("x", "annotation", "compatible"),
        ("k", "default", "conflict"),
        ("mode", "kind", "conflict"),
    }
    assert report.flags_to_relax == {"same_annotation": False, "same_default": False, "same_kind": False}


def test_the_suggested_merger_makes_the_dag_build_and_relaxes_nothing_more():
    report = diagnose_mesh([f, g])
    dag = DAG([f, g], parameter_merge=report.suggested_merger())
    assert set(inspect.signature(dag).parameters) == {"x", "k", "mode"}
    assert diagnose_mesh([lambda y: y, f]).flags_to_relax == {}  # nothing shared, nothing relaxed
    assert diagnose_mesh([f, g]).suggested_merger().keywords == {
        "same_annotation": False, "same_default": False, "same_kind": False,
    }


def test_incompatible_annotations_are_a_conflict_and_compatible_ones_are_not():
    report = diagnose_mesh([f, h])
    [annotation] = [m for m in report.mismatches if m.aspect == "annotation"]
    assert annotation.severity == "conflict" and annotation.values == {"f_": int, "h_": str}
    assert "Sig.ch_annotations" in annotation.suggestion


@pytest.mark.parametrize(
    "a,b,expected",
    [
        (int, float, True),
        (bool, int, True),
        (int, str, False),
        (int, int | None, True),
        (str, int | None, False),
        (inspect.Parameter.empty, bytes, True),
        (typing.Any, bytes, True),
        (list[int], typing.Sequence[int], True),
        (dict, list, False),
    ],
)
def test_annotation_compatibility_is_satisfaction_in_either_direction_not_equality(a, b, expected):
    assert annotations_compatible(a, b) is expected
    assert annotations_compatible(b, a) is expected


def test_a_custom_compatibility_rule_is_honoured():
    strict = diagnose_mesh([f, g], compatible=lambda a, b: a == b)
    assert {m.severity for m in strict.mismatches if m.aspect == "annotation"} == {"conflict"}


def test_a_typo_in_an_argument_name_is_a_near_miss_of_the_name_it_should_be():
    def load_wave(waveform): ...
    def clean(wavefrom): ...
    def report_on(clean): ...  # shares a name with a function's output: already wired, not a miss

    report = diagnose_mesh([load_wave, clean, report_on])
    [near] = report.near_misses  # the pair is reported once, not from both sides
    assert {near.param, near.resembles} == {"wavefrom", "waveform"}
    assert "Sig.ch_names on" in str(near)


def test_string_annotations_are_resolved_before_they_are_compared():
    namespace = {}
    exec("from __future__ import annotations\ndef a(x: int): ...\ndef b(x: float): ...", namespace)
    report = diagnose_mesh([namespace["a"], namespace["b"]])
    assert [m.severity for m in report.mismatches] == ["compatible"]


def test_functions_that_agree_are_ok():
    def p(x, y=1): ...
    def q(x, y=1): ...

    report = diagnose_mesh([p, q])
    assert report.ok and report.explain() == "2 functions mesh as they are."


def test_var_args_are_compared_as_the_dag_does():
    def a(*args, **kwargs): ...
    def b(*args: int, **kwargs: str): ...

    report = diagnose_mesh([a, b])
    assert {m.param for m in report.mismatches} == {"args", "kwargs"}
    DAG([a, b], parameter_merge=report.suggested_merger())


def _builds(funcs, **kw):
    try:
        DAG(funcs, **kw)
        return True
    except Exception:  # the merger's ValidationError, or a numpy default's ambiguous ==
        return False


def _mk(default):
    def same(x=default): ...

    return same


class Ambiguous:
    """Like a numpy array as a default: ``==`` has no truth value."""

    def __eq__(self, other):
        return self

    def __bool__(self):
        raise ValueError("The truth value is ambiguous")

    __hash__ = None


NAN = float("nan")
CASES = {
    "same-named lambdas": [lambda x=1: x, lambda x=2: x],
    "same-named closures": [_mk(1), _mk(2)],
    "partials": [partial(lambda x, y: x, y=1), partial(lambda x, y: x, y=2)],
    "param named like an output": [
        lambda x: x,  # replaced below by real functions with an output name
    ],
    "nan default": [_mk(NAN), _mk(NAN)],
    "ambiguous == defaults": [_mk(Ambiguous()), _mk(Ambiguous())],
    "string vs real annotation": None,  # built below
    "annotated vs bare": None,
    "kinds": [f, g],
    "all agree": [lambda x: x, lambda x: x],
}


def _outputs_wired():
    def a(x: int) -> int: ...
    def b(a: str = "z"): ...
    def c(a: int): ...

    return [a, b, c]


def _future_annotations():
    ns = {}
    exec("from __future__ import annotations\ndef p(x: 'int'): ...", ns)
    def q(x: int): ...

    return [ns["p"], q]


def _annotated():
    def p(x: typing.Annotated[int, "meta"]): ...
    def q(x: int): ...

    return [p, q]


CASES["param named like an output"] = _outputs_wired()
CASES["string vs real annotation"] = _future_annotations()
CASES["annotated vs bare"] = _annotated()


@pytest.mark.parametrize("name", CASES)
def test_the_report_agrees_with_what_the_dag_actually_does(name):
    funcs = CASES[name]
    report = diagnose_mesh(funcs)
    assert report.ok == _builds(funcs) or (report.near_misses and not report.mismatches and _builds(funcs))
    assert _builds(funcs, parameter_merge=report.suggested_merger())


def test_a_parameter_that_is_another_functions_output_is_wired_not_compared():
    report = diagnose_mesh(_outputs_wired())
    assert report.ok  # `a` is produced by function a: the DAG connects it, no merge happens


def test_functions_with_the_same_name_are_told_apart_by_their_node_names():
    report = diagnose_mesh([lambda x=1: x, lambda x=2: x])
    [m] = report.mismatches
    assert len(m.values) == 2 and m.aspect == "default"


def test_bind_of_a_funcnode_is_honoured():
    def a(p, k=1): ...
    def b(q, k=2): ...

    nodes = [FuncNode(a, bind={"p": "p", "k": "k"}), FuncNode(b, bind={"q": "other", "k": "k"})]
    report = diagnose_mesh(nodes)
    assert [(m.param, m.aspect) for m in report.mismatches] == [("k", "default")]
    assert _builds(nodes, parameter_merge=report.suggested_merger())


@pytest.mark.parametrize(
    "a,b,expected",
    [
        (list[int], list[str], False),
        (list[int], list[float], True),
        (typing.Callable[[int], str], typing.Callable[[str], int], False),
        (typing.Literal["a"], str, True),
        (typing.NewType("UserId", int), int, True),
        (typing.TypeVar("T"), int, True),
        (typing.Annotated[int, "m"], int, True),
    ],
)
def test_generics_and_wrappers(a, b, expected):
    assert annotations_compatible(a, b) is expected


def test_one_unresolvable_annotation_does_not_spoil_the_others():
    ns = {}
    exec("from __future__ import annotations\ndef p(x: int, y: Undefined): ...", ns)

    def q(x: float): ...

    report = diagnose_mesh([ns["p"], q])
    assert [(m.param, m.severity) for m in report.mismatches] == [("x", "compatible")]


def test_explain_lists_conflicts_before_compatible_ones_with_the_fix():
    text = diagnose_mesh([f, g]).explain()
    lines = text.splitlines()
    assert lines[0] == "3 mismatches over 2 functions:"
    kinds = ["compatible" if "safe to relax" in line else "conflict" for line in lines[1:]]
    assert kinds == sorted(kinds, key=lambda k: k != "conflict")  # conflicts first
    assert "Suggested: same_annotation=False" in text and "Sig.ch_defaults" in text
