import pytest

from tasks.finqa import FinQATask, _format_original_table


def test_spanning_header_is_repeated_over_its_columns():
    table = [
        ["", "December 31, 2014", "December 31, 2013"],
        ["($ in millions)", "Funded", "Total", "Funded", "Total"],
        ["Ingalls", "$5,609", "$7,498", "$6,335", "$8,905"],
    ]
    lines = _format_original_table(table).splitlines()
    assert lines[0] == " | December 31, 2014 | December 31, 2014 | December 31, 2013 | December 31, 2013"
    assert lines[2] == "Ingalls | $5,609 | $7,498 | $6,335 | $8,905"


def test_cells_are_cleaned_but_kept_as_printed():
    table = [["<i>In millions</i>", "2008"], ["Loss", "$(5)"], ["Rate", "(1.5)%"], ["Leases", "—"]]
    assert _format_original_table(table).splitlines() == [
        "In millions | 2008",
        "Loss | $-5",
        "Rate | -1.5%",
        "Leases | —",
    ]


def test_short_data_row_is_padded_not_spread():
    table = [["", "2005", "2004"], ["Spectrasite credit facility", "700,000"]]
    assert _format_original_table(table).splitlines()[1] == "Spectrasite credit facility | 700,000 | "


def test_unknown_table_format_is_rejected():
    with pytest.raises(ValueError):
        FinQATask(table_format="markdown")
