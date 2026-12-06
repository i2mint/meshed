# meshed.execution

Execution strategies: how a `DAG` runs its func nodes on a scope.

A strategy is a callable `(func_nodes, scope) -> iterator of outputs`: it calls every
func node on the scope (each reads its arguments from it and writes its output into it)
and yields each output as it is computed. `DAG(..., execution_strategy=...)` takes one;
the default, [`topological_order()`](#meshed.execution.topological_order), is what a `DAG` always did: the nodes, one
after the other, in the topological order the DAG stored them in.

```pycon
>>> from meshed import DAG
>>> def f(a): return a + 1
>>> def g(a): return a * 2
>>> def h(f, g): return f + g
>>> DAG([f, g, h], execution_strategy=threaded_levels())(3)
10
```

### Module Attributes

| [`ExecutionStrategy`](#meshed.execution.ExecutionStrategy)   | call each node on the scope, yield each output.   |
|----------------------------------------------------------------------|---------------------------------------------------|

### Functions

| [`levels`](#meshed.execution.levels)(func_nodes)                   | Group func nodes into levels: the nodes of a level depend only on earlier levels, so they can run at the same time.   |
|---------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------|
| [`topological_order`](#meshed.execution.topological_order)(func_nodes, scope) | Call the func nodes one after the other, in the order given (the DAG's topological order).                            |

### Classes

| [`ThreadedLevels`](#meshed.execution.ThreadedLevels)([max_workers])   | A strategy that runs the nodes of each level (see [`levels()`](#meshed.execution.levels)) in threads.   |
|----------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------|
| [`threaded_levels`](#meshed.execution.threaded_levels)                 |                                                                                                                            |

### meshed.execution.ExecutionStrategy

call each node on the scope, yield each output.

* **Type:**
  `(func_nodes, scope) -> outputs`

alias of [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)], [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)], [`Iterator`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterator)[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### *class* meshed.execution.ThreadedLevels(max_workers=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A strategy that runs the nodes of each level (see [`levels()`](#meshed.execution.levels)) in threads.

Useful when the functions wait (I/O, a service); for pure Python computation the GIL
gives no speedup. The scope must tolerate writes from several threads (a `dict`
does).

- Each yielded output stands for a whole level: the outputs of a level come, in the
  nodes’ order, once every node of it has finished, so the scope is consistent at
  every yield (stepping with `call_on_scope_iteratively` goes level by level).
- If nodes of a level fail, the others of that level still finish, then the first
  failure in node order is raised; the scope then holds that level’s other outputs.
- It relies on the nodes being in the DAG’s topological order with callable binds
  resolved to names, as a `DAG` stores them: it is a strategy for a `DAG`, not
  for an arbitrary list of nodes.
- Each (nested) DAG with this strategy opens its own pool per call.

Instances compare by value and can be pickled.

### meshed.execution.levels(func_nodes)

Group func nodes into levels: the nodes of a level depend only on earlier levels,
so they can run at the same time. A node that writes a variable an earlier node also
writes comes after it (the later write wins, as in sequential order).

```pycon
>>> from meshed import FuncNode
>>> nodes = [FuncNode(lambda a: a, name='f', out='f'),
...          FuncNode(lambda a: a, name='g', out='g'),
...          FuncNode(lambda f, g: f + g, name='h', out='h')]
>>> [[n.out for n in level] for level in levels(nodes)]
[['f', 'g'], ['h']]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### meshed.execution.threaded_levels

alias of [`ThreadedLevels`](#meshed.execution.ThreadedLevels)

### meshed.execution.topological_order(func_nodes, scope)

Call the func nodes one after the other, in the order given (the DAG’s
topological order). The default strategy.

```pycon
>>> class N:
...     def __init__(self, k): self.k = k
...     def call_on_scope(self, scope): scope[self.k] = self.k; return self.k
>>> list(topological_order([N('a'), N('b')], {}))
['a', 'b']
```

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterator)[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]
