"""Spellings, and finding them in text."""

import pytest

from oracle_pageindex.names import NameIndex, name_key


@pytest.mark.parametrize(
    "a, b",
    [
        ("Apple Inc.", "APPLE"),
        ("the SEC", "SEC"),
        ("GPUs", "GPU"),
        ("Foxconn Technology Co., Ltd.", "Foxconn Technology"),
        ("Moody's", "Moody"),
        ("CUDA-X", "cuda x"),
    ],
)
def test_spellings_of_one_name_share_a_key(a, b):
    assert name_key(a) == name_key(b)


@pytest.mark.parametrize(
    "a, b", [("iPhone 15", "iPhone 16"), ("iOS", "iPadOS"), ("US", "U"), ("Paris", "Pari"), ("C++", "C#")]
)
def test_different_names_keep_different_keys(a, b):
    assert name_key(a) != name_key(b)


def test_every_mention_is_counted_but_not_parts_of_words():
    index = NameIndex({"Mac": "mac"})
    assert index.count("The Mac and the Mac mini. Macao is a place, an e-Mac is not. Mac's.") == {"mac": 3}


def test_the_longest_name_wins():
    index = NameIndex({"Mac": "mac", "Mac Studio": "studio", "MAC": "address"})
    assert index.count("A Mac Studio, a Mac, a MAC.") == {"studio": 1, "mac": 1, "address": 1}


def test_a_name_of_several_words_counts_inside_a_longer_one():
    index = NameIndex(
        {"NVIDIA DGX Cloud": "nvidia dgx", "DGX Cloud": "dgx", "Cloud": "cloud", "DGX Cloud Lepton": "lepton"}
        | {"Taiwan Semiconductor": "tsmc", "Taiwan Semiconductor Manufacturing": "tsmc"}
    )
    assert index.count("NVIDIA DGX Cloud, a Cloud. DGX Cloud Lepton.") == {
        "nvidia dgx": 1,
        "dgx": 2,
        "cloud": 1,
        "lepton": 1,
    }
    assert index.count("Taiwan Semiconductor Manufacturing") == {"tsmc": 1}


@pytest.mark.parametrize(
    "name, text, hits",
    [
        ("Samsung Electronics Co. Ltd", "Samsung Electronics Co., Ltd. and\nSamsung\nElectronics Co. Ltd", 2),
        ("U.S.", "The U.S. and the U.S.A. and us", 1),
        ("Data Center", "data center", 1),  # several words: any case
        ("Apple", "apple", 0),  # one word: the fruit is not the company
        ("SEC", "sec", 0),
        ("C++", "C++ and C", 1),
        ("H20", "H20, H200", 1),
    ],
)
def test_spelling_rules(name, text, hits):
    assert NameIndex({name: 1}).count(text)[1] == hits
