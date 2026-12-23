# meshed.rendering

Rendering a `DAG`: as text, as code, as a dot digraph.

The methods live in [`DagRendering`](#meshed.rendering.DagRendering), a mixin that [`meshed.dag.DAG`](meshed.dag.html.md#meshed.dag.DAG)
inherits, so `dag.synopsis_string()`, `dag.dot_digraph()` and friends are
unchanged; `dag_to_code` and `print_dag_string` are re-exported by
`meshed.dag`. Nothing here imports `meshed.dag`: a renderer only needs what a dag
exposes (`func_nodes`, `name`).

### Functions

| [`dag_to_code`](#meshed.rendering.dag_to_code)(dag)                   | Convert a DAG to code.                                                                                             |
|-------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------|
| [`print_dag_string`](#meshed.rendering.print_dag_string)(dag[, bind_info]) | Print `dag.synopsis_string(bind_info)`; the default shows an input as `param=var` only where the two names differ. |

### Classes

| [`DagRendering`](#meshed.rendering.DagRendering)()   | The ways to show a DAG: text, code, dot.   |
|-------------------------------------------------------------------|--------------------------------------------|

### *class* meshed.rendering.DagRendering

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

The ways to show a DAG: text, code, dot. Mixed into `meshed.dag.DAG`.

#### dot_digraph(start_lines=(), `*`, end_lines=(), vnode_shape='none', fnode_shape='box', func_display=True)

Make lines for dot (graphviz) specification of DAG

```pycon
>>> from meshed import DAG, FuncNode
>>> def add(a, b=1): return a + b
>>> def mult(x, y=3): return x * y
>>> def exp(mult, a): return mult ** a
>>> func_nodes = [
...     FuncNode(add, out='x'), FuncNode(mult, name='the_product'), FuncNode(exp)
... ]
>>> lines = list(DAG(func_nodes).dot_digraph_body())
>>> lines[0]
'x [label="x" shape="none"]'
```

#### dot_digraph_ascii(start_lines=(), `*`, end_lines=(), vnode_shape='none', fnode_shape='box', func_display=True)

Make lines for dot (graphviz) specification of DAG

```pycon
>>> from meshed import DAG, FuncNode
>>> def add(a, b=1): return a + b
>>> def mult(x, y=3): return x * y
>>> def exp(mult, a): return mult ** a
>>> func_nodes = [
...     FuncNode(add, out='x'), FuncNode(mult, name='the_product'), FuncNode(exp)
... ]
>>> lines = list(DAG(func_nodes).dot_digraph_body())
>>> lines[0]
'x [label="x" shape="none"]'
```

#### dot_digraph_body(start_lines=(), `*`, end_lines=(), vnode_shape='none', fnode_shape='box', func_display=True)

Make lines for dot (graphviz) specification of DAG

```pycon
>>> from meshed import DAG, FuncNode
>>> def add(a, b=1): return a + b
>>> def mult(x, y=3): return x * y
>>> def exp(mult, a): return mult ** a
>>> func_nodes = [
...     FuncNode(add, out='x'), FuncNode(mult, name='the_product'), FuncNode(exp)
... ]
>>> lines = list(DAG(func_nodes).dot_digraph_body())
>>> lines[0]
'x [label="x" shape="none"]'
```

#### synopsis_string(bind_info='var_nodes')

Join the `synopsis_string` of every func node, one per line in topological
order; `bind_info` controls how inputs are shown (see
`FuncNode.synopsis_string`).

#### to_code()

Render the DAG as the source of a function named after the DAG, one `out =
node_name(args)` line per func node (see `dag_to_code`).

### meshed.rendering.dag_to_code(dag)

Convert a DAG to code.

```pycon
>>> from meshed import code_to_dag
>>> @code_to_dag
... def dag():
...     a = func1(x, y)
...     b = func2(a, z)
...     c = func3(a, w=b)
>>>
```

Original DAG:

```pycon
>>> print(dag.synopsis_string())
x,y -> func1 -> a
a,z -> func2 -> b
a,b -> func3 -> c
```

Generated code using dag_to_code function:

```pycon
>>> code = dag_to_code(dag)
>>> print(code)
def dag():
    a = func1(x, y)
    b = func2(a, z)
    c = func3(a, w=b)
```

Test round-trip conversion:

```pycon
>>> dag2 = code_to_dag(code)
>>> print(dag2.synopsis_string())
x,y -> func1 -> a
a,z -> func2 -> b
a,b -> func3 -> c

>>> # Verify they're equivalent:
>>> dag.synopsis_string() == dag2.synopsis_string()
True
```

### meshed.rendering.print_dag_string(dag, bind_info='hybrid')

Print `dag.synopsis_string(bind_info)`; the default shows an input as
`param=var` only where the two names differ.
