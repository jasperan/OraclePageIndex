"""Consistency checks that the mocked unit tests cannot make.

The SQL/PGQ queries only run against a live Oracle, so a typo in a graph name or label would
surface as an ORA- error in production. These tests compare the queries with ``setup_schema.sql``.
"""

import ast
import re
import tomllib
from pathlib import Path

import oracle_pageindex

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_SQL = ROOT / "setup_schema.sql"
QUERY_PACKAGES = ("oracle_pageindex", "api")

_IDENT = r'"[^"]+"|\w+'
_CREATE_GRAPH = re.compile(rf"CREATE\s+PROPERTY\s+GRAPH\s+({_IDENT})(.*?);", re.IGNORECASE | re.DOTALL)
_EDGE_TABLES = re.compile(r"\bEDGE\s+TABLES\b", re.IGNORECASE)
_LABEL = re.compile(rf"\bLABEL\s+({_IDENT})", re.IGNORECASE)
_GRAPH_TABLE = re.compile(rf"GRAPH_TABLE\s*\(\s*({_IDENT})", re.IGNORECASE)
_MATCH_BODY = re.compile(r"\bMATCH\b(.*?)\bCOLUMNS\b", re.IGNORECASE | re.DOTALL)
_VERTEX_LABEL = re.compile(rf"\(\s*\w+\s+IS\s+({_IDENT})", re.IGNORECASE)
_EDGE_LABEL = re.compile(rf"\[\s*\w+\s+IS\s+({_IDENT})\s*\]", re.IGNORECASE)


def _identifier(token):
    """Oracle folds unquoted identifiers to upper case and keeps quoted ones as written."""
    return token[1:-1] if token.startswith('"') else token.upper()


def _declared_graph():
    match = _CREATE_GRAPH.search(SCHEMA_SQL.read_text())
    assert match, "setup_schema.sql creates no property graph"
    vertex_part, edge_part = _EDGE_TABLES.split(match.group(2), maxsplit=1)
    return (
        _identifier(match.group(1)),
        {_identifier(t) for t in _LABEL.findall(vertex_part)},
        {_identifier(t) for t in _LABEL.findall(edge_part)},
    )


def _graph_queries():
    """Yield (file, SQL text) for every string literal that holds a GRAPH_TABLE query."""
    for package in QUERY_PACKAGES:
        for path in sorted((ROOT / package).glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and _GRAPH_TABLE.search(node.value)
                ):
                    yield f"{package}/{path.name}", node.value


def test_graph_table_queries_match_the_declared_property_graph():
    graph, vertex_labels, edge_labels = _declared_graph()
    used_vertices, used_edges, problems = set(), set(), []

    for where, sql in _graph_queries():
        for token in _GRAPH_TABLE.findall(sql):
            if _identifier(token) != graph:
                problems.append(f"{where}: queries graph {token}, the schema creates {graph}")
        for body in _MATCH_BODY.findall(sql):
            for token in _VERTEX_LABEL.findall(body):
                used_vertices.add(_identifier(token))
                if _identifier(token) not in vertex_labels:
                    problems.append(f"{where}: vertex label {token} is not declared in the schema")
            for token in _EDGE_LABEL.findall(body):
                used_edges.add(_identifier(token))
                if _identifier(token) not in edge_labels:
                    problems.append(f"{where}: edge label {token} is not declared in the schema")

    assert used_vertices and used_edges, "found no MATCH labels; the scan would pass vacuously"
    assert not problems, "\n".join(problems)


def test_live_oracle_tests_are_marked_integration():
    tree = ast.parse((ROOT / "tests" / "test_graph_integration.py").read_text())
    marks = [
        ast.unparse(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets)
    ]
    assert marks, "test_graph_integration.py has no module-level pytestmark"
    assert "pytest.mark.integration" in marks[0], "live-Oracle tests must carry pytest.mark.integration"


def test_package_version_matches_pyproject():
    with open(ROOT / "pyproject.toml", "rb") as f:
        declared = tomllib.load(f)["project"]["version"]
    assert oracle_pageindex.__version__ == declared
