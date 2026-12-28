"""schema.sql is split correctly without a database."""

from oracle_pageindex.db import schema_statements


def test_plsql_block_stays_whole_and_comments_go():
    statements = schema_statements()
    [block] = [s for s in statements if s.startswith("BEGIN")]
    assert block.rstrip().endswith("END;")
    assert all(not s.rstrip().endswith(";") for s in statements if s != block)
    assert not any("--" in s for s in statements if s != block)


def test_every_statement_can_be_repeated():
    for s in schema_statements():
        assert "IF NOT EXISTS" in s or "OR REPLACE" in s or s.startswith("BEGIN"), s[:60]
