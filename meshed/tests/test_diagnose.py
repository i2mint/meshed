"""Diagnosing a set of functions before meshing them (lined#10): all mismatches at once, with the fix."""

import inspect
import typing

import pytest

from meshed import DAG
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
    only_annotations = diagnose_mesh([lambda y: y, f])  # shares nothing
    assert only_annotations.flags_to_relax == {}


def test_incompatible_annotations_are_a_conflict_and_compatible_ones_are_not():
    report = diagnose_mesh([f, h])
    [annotation] = [m for m in report.mismatches if m.aspect == "annotation"]
    assert annotation.severity == "conflict" and annotation.values == {"f": int, "h": str}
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


def test_functions_that_agree_are_ok_and_unintrospectable_ones_are_skipped():
    def p(x, y=1): ...
    def q(x, y=1): ...

    report = diagnose_mesh([p, q, print])
    assert report.ok and report.explain() == "3 functions mesh as they are."


def test_var_args_are_never_compared():
    def a(*args, **kwargs): ...
    def b(*args: int, **kwargs: str): ...

    assert diagnose_mesh([a, b]).ok


def test_explain_lists_conflicts_before_compatible_ones_with_the_fix():
    text = diagnose_mesh([f, g]).explain()
    lines = text.splitlines()
    assert lines[0] == "3 mismatches over 2 functions:"
    kinds = ["compatible" if "safe to relax" in line else "conflict" for line in lines[1:]]
    assert kinds == sorted(kinds, key=lambda k: k != "conflict")  # conflicts first
    assert "Suggested: same_annotation=False" in text and "Sig.ch_defaults" in text
