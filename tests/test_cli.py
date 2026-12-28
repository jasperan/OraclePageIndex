"""What a user sees when something is wrong."""

import pytest

from oracle_pageindex.cli import main


@pytest.mark.parametrize("command", [["init"], ["docs"], ["ask", "Who supplies Acme?"]])
def test_an_unreachable_database_is_explained_not_dumped(command, capsys):
    assert main(["--dsn", "localhost:1/NOTHING", *command]) == 1
    message = capsys.readouterr().err
    assert "Cannot use Oracle at localhost:1/NOTHING" in message
    assert "doctor" in message


def test_a_missing_file_is_named_before_anything_connects(capsys):
    assert main(["--dsn", "localhost:1/NOTHING", "index", "missing.pdf"]) == 1
    assert "No such file: missing.pdf" in capsys.readouterr().err


def test_a_setting_that_is_not_a_number_is_named(monkeypatch, capsys):
    monkeypatch.setenv("PAGEINDEX_WORKERS", "four")
    assert main(["docs"]) == 1
    assert "PAGEINDEX_WORKERS must be a whole number" in capsys.readouterr().err
