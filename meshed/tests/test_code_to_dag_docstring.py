"""``code_to_dag`` skips a function's docstring without ``ast.Str`` (gone in Python 3.14)."""

import ast
import types

from meshed import makers
from meshed.makers import code_to_dag


def test_docstring_is_skipped_without_ast_str(monkeypatch):
    # Python 3.14's ast module: no Str (3.12 and 3.13 still give it, deprecated)
    ast_314 = types.ModuleType("ast")
    vars(ast_314).update(
        (k, v) for k, v in vars(ast).items() if k not in {"Str", "__getattr__"}
    )
    monkeypatch.setattr(makers, "ast", ast_314)

    def user_story():
        """A docstring, the first statement of the body."""
        wfs = make_wfs()
        chks = chunker(wfs)

    dag = code_to_dag(user_story)
    assert {fn.name for fn in dag.func_nodes} == {"make_wfs", "chunker"}
