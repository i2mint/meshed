# meshed.diagnose

REPL-time diagnosis of a set of functions you intend to mesh into a DAG (lined#10).

Making a DAG from a bag of functions fails one error at a time: the parameter merger stops at the first
parameter whose kind, default or annotation disagrees, you relax one flag, and the next one fails.
[`diagnose_mesh()`](#meshed.diagnose.diagnose_mesh) looks at all the functions at once and reports every disagreement, so you can
decide in one pass:

- **kind, default and annotation mismatches** of a parameter name that several functions share (the
  things `parameter_merger`’s `same_kind`, `same_default` and `same_annotation` flags are about);
- annotations are compared by *compatibility*, not equality: `int` meets `float`, a subclass meets its
  base class, `Any` or a missing annotation meets everything ([`annotations_compatible()`](#meshed.diagnose.annotations_compatible)). A
  compatible pair is reported as safe to relax rather than as a mismatch;
- **near-miss names**: a parameter used by only one function that is one typo or plural away from a name
  another function uses or produces (`waveform` / `wavefrom`), which a mesh would silently leave as two
  separate inputs.

The report suggests the fix: [`MeshReport.suggested_merger()`](#meshed.diagnose.MeshReport.suggested_merger) is a ready `parameter_merge` for
`DAG(..., parameter_merge=...)` with exactly the flags the report says must be relaxed, and every mismatch
names the `i2.Sig` wrapper (`ch_names`, `ch_defaults`, `ch_kinds`, `ch_annotations`) that would fix
it at the source instead.

```pycon
>>> def f(x: int, k=1): ...
>>> def g(x: float, k=2): ...
>>> report = diagnose_mesh([f, g])
>>> [(m.param, m.aspect, m.severity) for m in report.mismatches]
[('x', 'annotation', 'compatible'), ('k', 'default', 'conflict')]
>>> report.flags_to_relax  # the merger compares by equality, so a compatible pair needs its flag too
{'same_annotation': False, 'same_default': False}
>>> print(report.explain())
2 mismatches over 2 functions:
- k: default differs (f_=1, g_=2): conflict. Suggested: Sig.ch_defaults on one of them, or same_default=False
- x: annotation differs (f_=int, g_=float): compatible, safe to relax. Suggested: same_annotation=False
```

### Module Attributes

| [`DFLT_NEAR_MISS_CUTOFF`](#meshed.diagnose.DFLT_NEAR_MISS_CUTOFF)   | `difflib` similarity (0 to 1) above which two different names are called a near miss.   |
|--------------------------------------------------------------------------|-----------------------------------------------------------------------------------------|

### Functions

| [`annotations_compatible`](#meshed.diagnose.annotations_compatible)(a, b)                | Whether two annotations can meet in one mesh input: either one satisfies the other.             |
|----------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------|
| [`diagnose_mesh`](#meshed.diagnose.diagnose_mesh)(funcs, \*[, compatible, ...]) | Report every way `funcs` disagree about the inputs they share, and the names that nearly match. |

### Classes

| [`Mismatch`](#meshed.diagnose.Mismatch)(param, aspect, values, severity)        | Functions disagreeing on one aspect of a shared parameter name.                                             |
|---------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------|
| [`MeshReport`](#meshed.diagnose.MeshReport)(functions[, mismatches, near_misses]) | Everything [`diagnose_mesh()`](#meshed.diagnose.diagnose_mesh) found about a set of functions. |
| [`NearMiss`](#meshed.diagnose.NearMiss)(param, function, resembles, where, ...) | A parameter name used by one function that nearly matches another name in the mesh.                         |

### meshed.diagnose.DFLT_NEAR_MISS_CUTOFF *= 0.85*

`difflib` similarity (0 to 1) above which two different names are called a near miss.

### *class* meshed.diagnose.MeshReport(functions, mismatches=list(), near_misses=list())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Everything [`diagnose_mesh()`](#meshed.diagnose.diagnose_mesh) found about a set of functions.

#### explain()

A readable account: one line per mismatch or near miss, with its suggested fix.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

#### *property* flags_to_relax *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [bool](https://docs.python.org/3/builtins/functions.html#bool)]*

The `parameter_merger` flags to pass as `False` for every mismatch to be accepted.

#### functions *: [Sequence](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[str](https://docs.python.org/3/builtins/stdtypes.html#str)]*

the unique node names of the functions, as the DAG calls them

#### *property* ok *: [bool](https://docs.python.org/3/builtins/functions.html#bool)*

True when the functions mesh with the strictest merger and no name is suspicious.

#### suggested_merger()

A `parameter_merge` for `DAG(...)`: `parameter_merger` with only the needed flags relaxed.

```pycon
>>> def f(x: int): ...
>>> def g(x: float): ...
>>> merger = diagnose_mesh([f, g]).suggested_merger()
>>> merger(*(inspect.signature(h).parameters["x"] for h in (f, g))).name
'x'
```

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)

### *class* meshed.diagnose.Mismatch(param, aspect, values, severity)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Functions disagreeing on one aspect of a shared parameter name.

#### aspect *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)*

`kind`, `default` or `annotation`

#### *property* flag *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)*

The `parameter_merger` flag that, set to `False`, lets this pass.

#### severity *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)*

`conflict` (needs a decision) or `compatible` (safe to relax)

#### values *: [Mapping](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [object](https://docs.python.org/3/builtins/functions.html#object)]*

function name -> that function’s value

### *class* meshed.diagnose.NearMiss(param, function, resembles, where, score)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A parameter name used by one function that nearly matches another name in the mesh.

#### resembles *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)*

the other name

#### where *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)*

`argument of <fn>` or `output of <fn>`

### meshed.diagnose.annotations_compatible(a, b)

Whether two annotations can meet in one mesh input: either one satisfies the other.

Not equality: a value of the narrower type does what the wider one needs. `Any` and a missing
annotation meet everything; `int` meets `float` (the numeric tower); a subclass meets its base;
`X` meets `X | None`; `Annotated`, `NewType`, `TypeVar` and `Literal` are looked through; a
generic meets another of the same container only when its elements fit (`list[int]` meets
`list[float]`, not `list[str]`); different containers meet by their origin classes
(`list[int]` meets `Sequence[int]`).

```pycon
>>> annotations_compatible(int, float), annotations_compatible(float, int)
(True, True)
>>> annotations_compatible(int, str)
False
>>> annotations_compatible(int, int | None), annotations_compatible(bool, int)
(True, True)
>>> annotations_compatible(inspect.Parameter.empty, str), annotations_compatible(typing.Any, bytes)
(True, True)
>>> annotations_compatible(list[int], typing.Sequence[int]), annotations_compatible(list[int], list[str])
(True, False)
>>> annotations_compatible(typing.Literal["a"], str)
True
```

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### meshed.diagnose.diagnose_mesh(funcs, \*, compatible=<function annotations_compatible>, near_miss_cutoff=0.85)

Report every way `funcs` disagree about the inputs they share, and the names that nearly match.

`funcs` are callables or `FuncNode` s. They are wired exactly as `DAG` wires them (an argument named
like another function’s output is connected to it, `bind` is honoured, functions are told apart by
their unique node names), and only the **input** variables of that mesh, the ones `DAG` must merge,
are compared, with the merger’s own test (`==` on the raw kind, default and annotation). So
`report.ok` means `DAG(funcs)` builds with the default merger, and `report.suggested_merger()` always
builds it.

`compatible` decides whether two different annotations (string annotations evaluated in their module)
can meet, default [`annotations_compatible()`](#meshed.diagnose.annotations_compatible); `near_miss_cutoff` is the `difflib` ratio for
suspicious names.

* **Return type:**
  [`MeshReport`](#meshed.diagnose.MeshReport)
