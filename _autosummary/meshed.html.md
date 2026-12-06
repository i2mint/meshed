# meshed

`meshed` contains a set of tools that allow the developer to provide a collection
of python objects (think functions) and some policy of how these should be connected
and get an aggregate object that will use the underlying objects in some way.

If you want something concrete, think of the python objects to be functions,
and the aggregation policies to be things like “function composition” (pipelines)
or DAGs.
But the intent is to be able to get more general aggregations than those.

## Extras

`itools.py` contain tools that enable operations on graphs where graphs are represented
by an adjacency Mapping.

### Modules

| [`base`](meshed.base.html.md#module-meshed.base)               | Define `FuncNode`, the unit of computation that `meshed` assembles into DAGs.       |
|----------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------|
| [`cached_dag`](meshed.cached_dag.html.md#module-meshed.cached_dag)   | Compute any var node of a DAG from what it depends on, caching what was computed.   |
| [`caching`](meshed.caching.html.md#module-meshed.caching)         | Turn functions into cached properties of a class.                                   |
| [`components`](meshed.components.html.md#module-meshed.components)   | Ready-made extraction components for meshed graphs.                                 |
| [`composition`](meshed.composition.html.md#module-meshed.composition) | Specific use of FuncNode and DAG                                                    |
| [`dag`](meshed.dag.html.md#module-meshed.dag)                 | Making DAGs                                                                         |
| [`diagnose`](meshed.diagnose.html.md#module-meshed.diagnose)       | REPL-time diagnosis of a set of functions you intend to mesh into a DAG (lined#10). |
| [`execution`](meshed.execution.html.md#module-meshed.execution)     | Execution strategies: how a `DAG` runs its func nodes on a scope.                   |
| [`ext`](meshed.ext.html.md#module-meshed.ext)                 | vendors                                                                             |
| [`itools`](meshed.itools.html.md#module-meshed.itools)           | Graph operations over adjacency mappings.                                           |
| [`makers`](meshed.makers.html.md#module-meshed.makers)           | Makers                                                                              |
| [`rendering`](meshed.rendering.html.md#module-meshed.rendering)     | Rendering a `DAG`: as text, as code, as a dot digraph.                              |
| [`slabs`](meshed.slabs.html.md#module-meshed.slabs)             | Tools to generate slabs.                                                            |
| [`tools`](meshed.tools.html.md#module-meshed.tools)             | Tools to work with meshed                                                           |
| [`util`](meshed.util.html.md#module-meshed.util)               | Function-wrapping, naming, and small data helpers shared across `meshed`.           |
| [`viz`](meshed.viz.html.md#module-meshed.viz)                 | Visualization utilities for the meshed package.                                     |
