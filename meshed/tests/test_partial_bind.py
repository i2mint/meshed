"""``DAG.partial`` fixes inputs by their variable names, through each node's ``bind``."""

from inspect import signature

import pytest

from meshed import DAG, FuncNode


def _add(x, y):
    return x + y


def _mult(x, y):
    return x * y


def _renamed_dag():
    return DAG(
        [
            FuncNode(_add, name="add", bind={"x": "a", "y": "b"}, out="s"),
            FuncNode(_mult, name="mult", bind={"x": "s", "y": "c"}, out="p"),
        ]
    )


def test_partial_fixes_a_renamed_input():
    dag = _renamed_dag()
    assert str(signature(dag)) == "(a, b, c)"
    new_dag = dag.partial(b=3)
    assert str(signature(new_dag)) == "(a, c, b=3)"
    assert new_dag(1, c=2) == dag(1, 3, 2) == 8


def test_partial_does_not_fix_a_parameter_whose_variable_has_another_name():
    dag = _renamed_dag()
    # "y" is a parameter name of both functions but no variable of the DAG
    with pytest.raises(TypeError):
        dag.partial(y=10)
    new_dag = dag.partial(c=10)
    assert new_dag(1, 2) == 30  # mult's y (variable c) fixed, add's y (b) untouched


def test_partial_fixes_only_the_node_bound_to_the_variable():
    def first(a):
        return ("s1", a)

    def second(a):
        return ("s2", a)

    dag = DAG(
        [
            FuncNode(first, name="first", out="s1"),  # its a reads variable a
            FuncNode(second, name="second", bind={"a": "z"}, out="s2"),
        ]
    )
    new_dag = dag.partial(a=99)
    assert str(signature(new_dag)) == "(z, a=99)"  # z gets no default
    assert new_dag(z=1) == (("s1", 99), ("s2", 1))
