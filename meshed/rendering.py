"""Rendering a ``DAG``: as text, as code, as a dot digraph.

The methods live in :class:`DagRendering`, a mixin that :class:`meshed.dag.DAG`
inherits, so ``dag.synopsis_string()``, ``dag.dot_digraph()`` and friends are
unchanged; ``dag_to_code`` and ``print_dag_string`` are re-exported by
``meshed.dag``. Nothing here imports ``meshed.dag``: a renderer only needs what a dag
exposes (``func_nodes``, ``name``).
"""

from __future__ import annotations

from functools import wraps

from meshed.base import BindInfo, dflt_configs, func_nodes_to_code
from meshed.viz import add_new_line_if_none, dot_lines_of_objs


class DagRendering:
    """The ways to show a DAG: text, code, dot. Mixed into ``meshed.dag.DAG``."""

    def to_code(self):
        """Render the DAG as the source of a function named after the DAG, one ``out =
        node_name(args)`` line per func node (see ``dag_to_code``).
        """
        return dag_to_code(self)

    def synopsis_string(self, bind_info: BindInfo = "var_nodes"):
        """Join the ``synopsis_string`` of every func node, one per line in topological
        order; ``bind_info`` controls how inputs are shown (see
        ``FuncNode.synopsis_string``).
        """
        return "\n".join(
            func_node.synopsis_string(bind_info) for func_node in self.func_nodes
        )

    # TODO: Give more control (merge with lined)
    def dot_digraph_body(
        self,
        start_lines=(),
        *,
        end_lines=(),
        vnode_shape: str = dflt_configs["vnode_shape"],
        fnode_shape: str = dflt_configs["fnode_shape"],
        func_display: bool = dflt_configs["func_display"],
    ):
        """Make lines for dot (graphviz) specification of DAG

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
        """
        if isinstance(start_lines, str):
            start_lines = start_lines.split()  # TODO: really? split on space?
        if isinstance(end_lines, str):
            end_lines = end_lines.split()
        kwargs = dict(
            vnode_shape=vnode_shape, fnode_shape=fnode_shape, func_display=func_display
        )
        yield from dot_lines_of_objs(
            self.func_nodes, start_lines=start_lines, end_lines=end_lines, **kwargs
        )

    @wraps(dot_digraph_body)
    def dot_digraph_ascii(self, *args, **kwargs):
        """Get an ascii art string that represents the pipeline"""
        from meshed.util import dot_to_ascii

        return dot_to_ascii("\n".join(self.dot_digraph_body(*args, **kwargs)))

    @wraps(dot_digraph_body)
    def dot_digraph(self, *args, **kwargs):
        """Return a ``graphviz.Digraph`` of the DAG, taking the same arguments as
        ``dot_digraph_body``; raises ``ModuleNotFoundError`` if ``graphviz`` is not
        installed.
        """
        try:
            import graphviz
        except (ModuleNotFoundError, ImportError) as e:
            raise ModuleNotFoundError(
                f"{e}\nYou may not have graphviz installed. "
                f"See https://pypi.org/project/graphviz/."
            )
        # Note: Since graphviz 0.18, need to have a newline in body lines!
        body = list(map(add_new_line_if_none, self.dot_digraph_body(*args, **kwargs)))
        return graphviz.Digraph(body=body)


def print_dag_string(dag, bind_info: BindInfo = "hybrid"):
    """Print ``dag.synopsis_string(bind_info)``; the default shows an input as
    ``param=var`` only where the two names differ.
    """
    print(dag.synopsis_string(bind_info=bind_info))


def dag_to_code(dag):
    """
    Convert a DAG to code.

    >>> from meshed import code_to_dag
    >>> @code_to_dag
    ... def dag():
    ...     a = func1(x, y)
    ...     b = func2(a, z)
    ...     c = func3(a, w=b)
    >>>

    Original DAG:

    >>> print(dag.synopsis_string())  # doctest: +NORMALIZE_WHITESPACE
    x,y -> func1 -> a
    a,z -> func2 -> b
    a,b -> func3 -> c
    <BLANKLINE>

    Generated code using dag_to_code function:

    >>> code = dag_to_code(dag)
    >>> print(code)  # doctest: +NORMALIZE_WHITESPACE
    def dag():
        a = func1(x, y)
        b = func2(a, z)
        c = func3(a, w=b)
    <BLANKLINE>

    Test round-trip conversion:

    >>> dag2 = code_to_dag(code)
    >>> print(dag2.synopsis_string())  # doctest: +NORMALIZE_WHITESPACE
    x,y -> func1 -> a
    a,z -> func2 -> b
    a,b -> func3 -> c
    <BLANKLINE>
    >>> # Verify they're equivalent:
    >>> dag.synopsis_string() == dag2.synopsis_string()
    True
    """
    return func_nodes_to_code(dag.func_nodes, dag.name)
