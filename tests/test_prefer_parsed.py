"""prefer_parsed: precedence for metadata an ingestor owns (fresh parse wins)."""
from crucible_ingestion.utils import get_path, prefer_parsed, set_path


def test_parsed_values_and_lists_win():
    assert prefer_parsed({"n": 3, "runs": [1, 2, 3]}, {"n": 2, "runs": [1, 2]}) == {"n": 3, "runs": [1, 2, 3]}


def test_empty_parsed_values_keep_existing_ones():
    assert prefer_parsed({"gas": None, "note": ""}, {"gas": "Ar", "note": "x"}) == {"gas": "Ar", "note": "x"}


def test_keys_only_in_existing_are_dropped():
    assert prefer_parsed({"a": 1}, {"a": 0, "stale": 5}) == {"a": 1}


def test_nested_dicts_recurse():
    assert prefer_parsed({"x": {"a": 1, "b": None}}, {"x": {"a": 0, "b": 7, "c": 9}}) == {"x": {"a": 1, "b": 7}}


def test_paths():
    data = {}
    set_path(data, ("a", "b"), 1)
    assert data == {"a": {"b": 1}}
    assert get_path(data, ("a", "b")) == 1
    assert get_path(data, ("a", "missing")) is None
    assert get_path({"a": 1}, ("a", "b")) is None
