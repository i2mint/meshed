"""
`meshed` contains a set of tools that allow the developer to provide a collection
of python objects (think functions) and some policy of how these should be connected
and get an aggregate object that will use the underlying objects in some way.

If you want something concrete, think of the python objects to be functions,
and the aggregation policies to be things like "function composition" (pipelines)
or DAGs.
But the intent is to be able to get more general aggregations than those.

Extras
------

`itools.py` contain tools that enable operations on graphs where graphs are represented
by an adjacency Mapping.
"""

from meshed.dag import (
    DAG,
    ch_funcs,
    ch_names,
    DuplicateOutsWarning,
    RepeatedNamesWarning,
    BindToFuncNodeNameWarning,
    repeated_names,
    duplicate_outs,
    warn_on_duplicate_outs,
    ignore_duplicate_outs,
    raise_on_duplicate_outs,
)
from meshed.execution import topological_order, threaded_levels, ThreadedLevels
from meshed.base import FuncNode, compare_signatures
from meshed.makers import code_to_dag, code_to_fnodes, dot_to_dag
from meshed.itools import random_graph, topological_sort
from meshed.slabs import Slabs
from meshed.diagnose import diagnose_mesh, annotations_compatible
from meshed.util import (
    iterize,
    ConditionalIterize,
    instance_checker,
    replace_item_in_iterable,
    parameter_merger,
    provides,
    Pipe,
)
from meshed.components import Itemgetter, AttrGetter
from meshed.caching import LazyProps
from meshed.cached_dag import CachedDag
