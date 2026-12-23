"""Every DAG made from another one keeps its settings (scope, merging, name, output)."""

import pytest

from meshed import DAG
from meshed.dag import ch_funcs, ch_names


def f(a, b=1):
    return a + b


def g(f, c=2):
    return f * c


def h(x=3):
    return x


def _new_scope():
    return {"from_new_scope": True}


def _extract(scope, var_nodes):
    return ("extracted", tuple(var_nodes))


def _merge(*params):
    return params[0]


SETTINGS = dict(
    cache_last_scope=False,
    parameter_merge=_merge,
    new_scope=_new_scope,
    name="mine",
    extract_output_from_scope=_extract,
)


def _dag():
    return DAG([f, g], **SETTINGS)


DERIVED = {
    "partial": lambda d: d.partial(c=5),
    "getitem": lambda d: d["a":"f"],
    "add": lambda d: d + DAG([h]),
    "radd": lambda d: [h] + d,
    "copy": lambda d: d.copy(),
    "add_edge": lambda d: (d + DAG([h])).add_edge("h", "g", "c"),
    "ch_funcs method": lambda d: d.ch_funcs(g=lambda f, c=2: f - c),
    "ch_funcs function": lambda d: ch_funcs(d, func_mapping={"g": lambda f, c=2: f - c}),
    "ch_names": lambda d: ch_names(d, renamer="_x"),
}


@pytest.mark.parametrize("derive", DERIVED.values(), ids=list(DERIVED))
def test_derived_dag_keeps_the_settings(derive):
    derived = derive(_dag())
    assert type(derived) is DAG
    for setting, value in SETTINGS.items():
        assert getattr(derived, setting) == value, setting


def test_derived_dag_uses_the_settings():
    sliced = _dag()["a":"f"]
    assert sliced(1) == ("extracted", ("f",))  # the output function, not the default
    assert sliced.__name__ == "mine"


def test_parametrized_dag_factory_with_an_output_function_reading_a_leaf():
    from meshed.dag import parametrized_dag_factory

    def criss(aa, aaa):
        return aa + aaa

    def apple(criss, bb):
        return criss * bb

    for cache_last_scope in (True, False):
        dag = DAG(
            [criss, apple],
            extract_output_from_scope=lambda scope, var_nodes: ("out", scope["apple"]),
            cache_last_scope=cache_last_scope,
        )
        factory = parametrized_dag_factory(dag, "criss")
        assert factory(aa=1, aaa=2)(bb=3) == ("out", 9)


def test_ch_names_reports_only_new_duplicate_outs():
    from meshed import FuncNode

    calls = []

    def count(duplicates, *, dag_name=None):
        calls.append(duplicates)

    def other(a):
        return a

    # two nodes write 'f': reported once, when the dag is made
    dag = DAG([f, FuncNode(other, out="f", name="other")], on_duplicate_outs=count)
    assert len(calls) == 1
    ch_names(dag, renamer="_r")  # the same duplication, renamed: not new
    assert len(calls) == 1
