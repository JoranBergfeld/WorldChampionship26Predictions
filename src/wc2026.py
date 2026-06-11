"""2026 FIFA World Cup format: groups, bracket, third-place allocation.

Sources (fetched 2026-06-11, cross-validated against the fixture graph in
data/results.csv — each group below is exactly one 4-clique of the 72
group fixtures):
- groups: FIFA final draw (2025-12-05), via fifa.com / mlssoccer.com
- bracket: en.wikipedia.org/wiki/2026_FIFA_World_Cup_knockout_stage

Team names use the dataset's spelling (Czech Republic, Turkey, ...).

Third-place allocation: each of the 8 third-place R32 slots accepts
thirds only from specific groups. FIFA's regulations fix one assignment
per combination of qualified groups (495 rows); that table is not
published in machine-readable form, so we solve the same constraints by
backtracking — qualified thirds are assigned best-ranked-first to the
scarcest compatible slot. This can differ from FIFA's row for some
combinations (documented approximation; affects only *which* strong
opponent a third meets, not whether it advances).
"""

from __future__ import annotations

GROUPS: dict[str, list[str]] = {
    "A": ["Mexico", "South Korea", "South Africa", "Czech Republic"],
    "B": ["Canada", "Switzerland", "Qatar", "Bosnia and Herzegovina"],
    "C": ["Brazil", "Morocco", "Scotland", "Haiti"],
    "D": ["United States", "Paraguay", "Turkey", "Australia"],
    "E": ["Germany", "Ecuador", "Ivory Coast", "Curaçao"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Iran", "Egypt", "New Zealand"],
    "H": ["Spain", "Uruguay", "Saudi Arabia", "Cape Verde"],
    "I": ["France", "Senegal", "Norway", "Iraq"],
    "J": ["Argentina", "Austria", "Algeria", "Jordan"],
    "K": ["Portugal", "Colombia", "Uzbekistan", "DR Congo"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}

# Round of 32. Slots: "1A" = winner of group A, "2A" = runner-up,
# "3:ABCDF" = best-third slot restricted to those groups.
R32: dict[int, tuple[str, str]] = {
    73: ("2A", "2B"),
    74: ("1E", "3:ABCDF"),
    75: ("1F", "2C"),
    76: ("1C", "2F"),
    77: ("1I", "3:CDFGH"),
    78: ("2E", "2I"),
    79: ("1A", "3:CEFHI"),
    80: ("1L", "3:EHIJK"),
    81: ("1D", "3:BEFIJ"),
    82: ("1G", "3:AEHIJ"),
    83: ("2K", "2L"),
    84: ("1H", "2J"),
    85: ("1B", "3:EFGIJ"),
    86: ("1J", "2H"),
    87: ("1K", "3:DEIJL"),
    88: ("2D", "2G"),
}

R16: dict[int, tuple[int, int]] = {
    89: (74, 77), 90: (73, 75), 91: (76, 78), 92: (79, 80),
    93: (83, 84), 94: (81, 82), 95: (86, 88), 96: (85, 87),
}
QF: dict[int, tuple[int, int]] = {97: (89, 90), 98: (93, 94), 99: (91, 92), 100: (95, 96)}
SF: dict[int, tuple[int, int]] = {101: (97, 98), 102: (99, 100)}
FINAL: tuple[int, int] = (101, 102)

KNOCKOUT_ROUNDS = ["R32", "R16", "QF", "SF", "F"]

THIRD_SLOTS: dict[int, frozenset[str]] = {
    m: frozenset(slot.split(":")[1])
    for m, pair in R32.items()
    for slot in pair
    if slot.startswith("3:")
}


def allocate_thirds(qualified: list[str]) -> dict[int, str] | None:
    """Assign 8 qualified third-place groups to the 8 third-place slots.

    ``qualified`` is the list of group letters ranked best-first. Returns
    {match_number: group_letter}, or None if no valid assignment exists
    (cannot happen for FIFA-legal combinations; guarded by tests).
    """
    assert len(qualified) == 8

    def backtrack(remaining: list[str], slots: dict[int, frozenset[str]],
                  acc: dict[int, str]) -> dict[int, str] | None:
        if not remaining:
            return acc
        # Most-constrained slot first keeps the search tiny and deterministic.
        open_slots = {m: g for m, g in slots.items() if m not in acc}
        m = min(open_slots, key=lambda k: (len(open_slots[k] & set(remaining)), k))
        for letter in remaining:  # best-ranked third gets the scarce slot first
            if letter in open_slots[m]:
                res = backtrack([x for x in remaining if x != letter], slots,
                                {**acc, m: letter})
                if res is not None:
                    return res
        return None

    return backtrack(list(qualified), THIRD_SLOTS, {})
