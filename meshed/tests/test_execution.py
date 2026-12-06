"""The execution-strategy seam of ``DAG`` and the rendering split."""

import threading

from meshed import DAG, FuncNode
from meshed.execution import levels, threaded_levels, topological_order


def f(a):
    return a + 1


def g(a):
    return a * 2


def h(f, g):
    return f + g


def test_default_strategy_is_the_topological_order():
    assert DAG([f, g, h]).execution_strategy is topological_order
    assert DAG([h, g, f])(3) == 10


def test_a_custom_strategy_sees_the_nodes_in_order_and_may_stop_early():
    seen = []

    def spy(func_nodes, scope):
        for node in func_nodes:
            seen.append(node.name)
            yield node.call_on_scope(scope)

    assert DAG([f, g, h], execution_strategy=spy)(3) == 10
    assert seen == ["f_", "g_", "h_"]


def test_levels_group_independent_nodes_and_order_rewrites():
    nodes = [FuncNode(f, out="x"), FuncNode(g, out="y"), FuncNode(h, out="x")]
    assert [[n.out for n in level] for level in levels(nodes[:2])] == [["x", "y"]]
    # a node writing a variable an earlier node wrote comes after it
    two_writers = [FuncNode(f, out="x"), FuncNode(g, name="g2", out="x")]
    assert [len(level) for level in levels(two_writers)] == [1, 1]


def test_threaded_levels_runs_independent_nodes_at_once():
    barrier = threading.Barrier(2, timeout=5)

    def slow_f(a):
        barrier.wait()  # only passes if g runs at the same time
        return a + 1

    def slow_g(a):
        barrier.wait()
        return a * 2

    nodes = [FuncNode(slow_f, out="f"), FuncNode(slow_g, out="g"), FuncNode(h)]
    assert DAG(nodes, execution_strategy=threaded_levels())(3) == 10


def test_the_strategy_survives_deriving_a_dag():
    strategy = threaded_levels(max_workers=2)
    dag = DAG([f, g, h], execution_strategy=strategy)
    assert dag["a":"h"].execution_strategy is strategy
    assert dag.partial(a=1).execution_strategy is strategy
    assert (dag + DAG([lambda h: h])).execution_strategy is strategy
    assert dag.copy().execution_strategy is strategy


def test_rendering_methods_are_the_same_public_names():
    from meshed.dag import dag_to_code, print_dag_string
    from meshed.rendering import DagRendering

    assert issubclass(DAG, DagRendering)
    dag = DAG([f, g, h])
    assert dag.synopsis_string().splitlines()[0] == "a -> f_ -> f"
    assert (
        "def " in dag.to_code() and callable(dag_to_code) and callable(print_dag_string)
    )
