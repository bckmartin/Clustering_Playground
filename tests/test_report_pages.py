"""Execute the Python cells of every report page (a stand-in for `quarto render`).

Slow (fits every method several times), so it only runs with `pytest -m report`.
"""

from pathlib import Path

import pytest

from neuroclust.report import check_page

PAGES = sorted(Path(__file__).resolve().parents[1].joinpath("report").rglob("*.qmd"))


@pytest.mark.report
@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(p.parents[1])))
def test_page_executes(page):
    check_page(page)
