"""Execution strategies: how a ``DAG`` runs its func nodes on a scope.

A strategy is a callable ``(func_nodes, scope) -> iterator of outputs``: it calls every
func node on the scope (each reads its arguments from it and writes its output into it)
and yields each output as it is computed. ``DAG(..., execution_strategy=...)`` takes one;
the default, :func:`topological_order`, is what a ``DAG`` always did: the nodes, one
after the other, in the topological order the DAG stored them in.

>>> from meshed import DAG
>>> def f(a): return a + 1
>>> def g(a): return a * 2
>>> def h(f, g): return f + g
>>> DAG([f, g, h], execution_strategy=threaded_levels())(3)
10
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, MutableMapping
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any

#: ``(func_nodes, scope) -> outputs``: call each node on the scope, yield each output.
ExecutionStrategy = Callable[[Iterable[Any], MutableMapping], Iterator[Any]]


def topological_order(
    func_nodes: Iterable[Any], scope: MutableMapping
) -> Iterator[Any]:
    """Call the func nodes one after the other, in the order given (the DAG's
    topological order). The default strategy.

    >>> class N:
    ...     def __init__(self, k): self.k = k
    ...     def call_on_scope(self, scope): scope[self.k] = self.k; return self.k
    >>> list(topological_order([N('a'), N('b')], {}))
    ['a', 'b']
    """
    for func_node in func_nodes:
        yield func_node.call_on_scope(scope)


def levels(func_nodes: Iterable[Any]) -> list[list[Any]]:
    """Group func nodes into levels: the nodes of a level depend only on earlier levels,
    so they can run at the same time. A node that writes a variable an earlier node also
    writes comes after it (the later write wins, as in sequential order).

    >>> from meshed import FuncNode
    >>> nodes = [FuncNode(lambda a: a, name='f', out='f'),
    ...          FuncNode(lambda a: a, name='g', out='g'),
    ...          FuncNode(lambda f, g: f + g, name='h', out='h')]
    >>> [[n.out for n in level] for level in levels(nodes)]
    [['f', 'g'], ['h']]
    """
    level_of_var: dict[str, int] = {}
    grouped: list[list[Any]] = []
    for node in func_nodes:
        inputs = [v for v in node.bind.values() if isinstance(v, str)]
        depth = 1 + max(
            (level_of_var.get(v, -1) for v in [*inputs, node.out]), default=-1
        )
        level_of_var[node.out] = depth
        while len(grouped) <= depth:
            grouped.append([])
        grouped[depth].append(node)
    return grouped


@dataclass(frozen=True)
class ThreadedLevels:
    """A strategy that runs the nodes of each level (see :func:`levels`) in threads.

    Useful when the functions wait (I/O, a service); for pure Python computation the GIL
    gives no speedup. The scope must tolerate writes from several threads (a ``dict``
    does).

    - Each yielded output stands for a whole level: the outputs of a level come, in the
      nodes' order, once every node of it has finished, so the scope is consistent at
      every yield (stepping with ``call_on_scope_iteratively`` goes level by level).
    - If nodes of a level fail, the others of that level still finish, then the first
      failure in node order is raised; the scope then holds that level's other outputs.
    - It relies on the nodes being in the DAG's topological order with callable binds
      resolved to names, as a ``DAG`` stores them: it is a strategy for a ``DAG``, not
      for an arbitrary list of nodes.
    - Each (nested) DAG with this strategy opens its own pool per call.

    Instances compare by value and can be pickled.
    """

    max_workers: int | None = None

    def __call__(self, func_nodes, scope):
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for level in levels(func_nodes):
                futures = [pool.submit(node.call_on_scope, scope) for node in level]
                wait(futures)
                yield from (future.result() for future in futures)


threaded_levels = (
    ThreadedLevels  # the factory spelling: ``threaded_levels(max_workers=4)``
)
