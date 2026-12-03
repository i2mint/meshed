"""``ReactiveScope`` chains: an output triggers its consumers, whatever the node order.

See https://github.com/i2mint/meshed/issues/111 (part 2).
"""

import itertools

import pytest

from meshed import FuncNode
from meshed.scrap.reactive_scope import ReactiveScope


def _f(a):
    return a + 1


def _h(x):
    return x * 2


def _k(y):
    return y - 3


NODES = [
    lambda: FuncNode(_f, out="x"),
    lambda: FuncNode(_h, out="y"),
    lambda: FuncNode(_k, out="z"),
]


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_chain_is_independent_of_node_order(order):
    s = ReactiveScope([NODES[i]() for i in order])
    s["a"] = 1
    assert dict(s) == {"a": 1, "x": 2, "y": 4, "z": 1}


def test_write_in_the_middle_only_triggers_downstream():
    s = ReactiveScope([NODES[i]() for i in range(3)])
    s["x"] = 10
    assert dict(s) == {"x": 10, "y": 20, "z": 17}


def test_node_waits_until_all_its_inputs_are_there():
    def add(a, b):
        return a + b

    s = ReactiveScope([FuncNode(add, out="c"), FuncNode(_h, bind={"x": "c"}, out="d")])
    s["a"] = 1
    assert "c" not in s
    s["b"] = 2
    assert dict(s) == {"a": 1, "b": 2, "c": 3, "d": 6}
