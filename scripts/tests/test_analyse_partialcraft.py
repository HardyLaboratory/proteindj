"""Tier A unit tests for analyse_partialcraft.py."""
from analyse_partialcraft import parse_ranges


class TestParseRanges:
    def test_range_and_single_position(self):
        assert parse_ranges('5-20,45') == [(5, 20), (45, 45)]

    def test_chain_prefix_is_dropped(self):
        assert parse_ranges('B5-20,B45') == [(5, 20), (45, 45)]

    def test_spaces_are_tolerated(self):
        assert parse_ranges(' 5-20 , 45-60 ') == [(5, 20), (45, 60)]

    def test_empty_spec_returns_empty(self):
        assert parse_ranges(None) == []
        assert parse_ranges('') == []

    def test_descending_spec_is_sorted(self):
        # locate_segments scans the design binder N to C and never looks back, so an
        # unsorted spec would leave its earlier segments unfindable and unmasked.
        assert parse_ranges('45-60,5-20') == [(5, 20), (45, 60)]
