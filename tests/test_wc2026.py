from itertools import combinations

import pytest

from src.data import load_fixtures
from src.wc2026 import FINAL, GROUPS, QF, R16, R32, SF, THIRD_SLOTS, allocate_thirds


def test_groups_match_fixture_cliques():
    """Each declared group must be exactly one 4-clique of the fixture graph."""
    fx = load_fixtures()
    fx = fx[fx["tournament"] == "FIFA World Cup"]
    cliques = set()
    for letter, teams in GROUPS.items():
        ts = set(teams)
        sub = fx[fx["home_team"].isin(ts) & fx["away_team"].isin(ts)]
        assert len(sub) == 6, f"group {letter}: expected 6 intra-group fixtures, got {len(sub)}"
        cliques |= ts
    assert len(cliques) == 48


def test_r32_slot_coverage():
    slots = [s for pair in R32.values() for s in pair]
    winners = sorted(s[1] for s in slots if s.startswith("1"))
    runners = sorted(s[1] for s in slots if s.startswith("2"))
    thirds = [s for s in slots if s.startswith("3:")]
    assert winners == sorted(GROUPS)  # every group winner appears once
    assert runners == sorted(GROUPS)
    assert len(thirds) == 8
    # a third never meets its own group winner
    for m, (a, b) in R32.items():
        if b.startswith("3:"):
            assert a[1] not in b.split(":")[1]


def test_bracket_references_are_consistent():
    r32_matches = set(R32)
    assert {m for pair in R16.values() for m in pair} == r32_matches
    assert {m for pair in QF.values() for m in pair} == set(R16)
    assert {m for pair in SF.values() for m in pair} == set(QF)
    assert set(FINAL) == set(SF)


def test_allocate_thirds_simple():
    alloc = allocate_thirds(["A", "B", "C", "D", "E", "F", "G", "H"])
    assert alloc is not None
    assert sorted(alloc) == sorted(THIRD_SLOTS)
    for match, letter in alloc.items():
        assert letter in THIRD_SLOTS[match]
    assert sorted(alloc.values()) == ["A", "B", "C", "D", "E", "F", "G", "H"]


def test_allocate_thirds_every_combination_solvable():
    """All C(12,8)=495 combinations must admit a valid assignment."""
    for combo in combinations("ABCDEFGHIJKL", 8):
        alloc = allocate_thirds(list(combo))
        assert alloc is not None, f"no assignment for {combo}"
        assert sorted(alloc.values()) == sorted(combo)
        for match, letter in alloc.items():
            assert letter in THIRD_SLOTS[match]


def test_allocate_thirds_k_and_l_forced():
    # K only fits match 80, L only fits match 87.
    alloc = allocate_thirds(["K", "L", "A", "B", "C", "D", "E", "F"])
    assert alloc[80] == "K"
    assert alloc[87] == "L"
