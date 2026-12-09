from unittest.mock import MagicMock, patch

import pytest
import requests

from docupilot import arxiv_client
from docupilot.arxiv_client import parse_feed, parse_openalex, search_arxiv, search_papers

FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/1706.03762v7</id>
    <published>2017-06-12T17:57:34Z</published>
    <title>Attention Is All
      You Need</title>
    <summary>  The dominant sequence transduction models.  </summary>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
    <link href="http://arxiv.org/abs/1706.03762v7" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/1706.03762v7" rel="related" type="application/pdf"/>
    <category term="cs.CL"/>
  </entry>
</feed>"""


def test_parse_feed():
    [p] = parse_feed(FEED)
    assert p.arxiv_id == "1706.03762v7"
    assert p.title == "Attention Is All You Need"
    assert p.summary == "The dominant sequence transduction models."
    assert p.authors == ["Ashish Vaswani", "Noam Shazeer"]
    assert p.pdf_url == "https://arxiv.org/pdf/1706.03762v7"
    assert p.year == "2017"
    assert p.cite_key == "vaswani2017attention"


def test_search_encodes_params_and_parses():
    resp = MagicMock(text=FEED)
    with patch("docupilot.arxiv_client.requests.get", return_value=resp) as get, \
            patch.object(arxiv_client, "_blocked_until", 0.0):
        papers = search_arxiv("attention  & transformers", max_results=3)
    assert len(papers) == 1
    params = get.call_args.kwargs["params"]
    assert params["search_query"] == "all:attention AND all:transformers"
    assert params["max_results"] == 3
    assert get.call_args.kwargs["timeout"] == 15.0


OPENALEX_WORK = {
    "title": "Attention Is All You Need",
    "publication_date": "2017-06-12",
    "authorships": [{"author": {"display_name": "Ashish Vaswani"}}],
    "locations": [{"landing_page_url": "https://doi.org/x"}, {"landing_page_url": "http://arxiv.org/abs/1706.03762"}],
    "abstract_inverted_index": {"dominant": [1], "The": [0], "models": [2]},
}


def test_parse_openalex_keeps_only_arxiv_works():
    no_arxiv = {**OPENALEX_WORK, "locations": [{"landing_page_url": "https://doi.org/y"}]}
    [p] = parse_openalex([OPENALEX_WORK, no_arxiv])
    assert p.arxiv_id == "1706.03762"
    assert p.summary == "The dominant models"
    assert p.pdf_url == "https://arxiv.org/pdf/1706.03762"
    assert p.cite_key == "vaswani2017attention"


def test_search_papers_falls_back_and_caches(tmp_path):
    rate_limited = requests.HTTPError(response=MagicMock(status_code=429))
    arxiv_resp = MagicMock(raise_for_status=MagicMock(side_effect=rate_limited))
    openalex_resp = MagicMock(json=MagicMock(return_value={"results": [OPENALEX_WORK]}))
    with patch("docupilot.arxiv_client.requests.get", side_effect=[arxiv_resp, openalex_resp]) as get, \
            patch("docupilot.arxiv_client.time.sleep"), \
            patch.object(arxiv_client, "_blocked_until", 0.0):
        [p] = search_papers("attention", 3, cache_dir=tmp_path)
        assert get.call_count == 2  # one arXiv attempt (429 -> no retry), then OpenAlex
        assert search_papers("attention", 3, cache_dir=tmp_path)[0] == p  # served from cache
        assert get.call_count == 2


def test_search_rejects_empty_query():
    with pytest.raises(ValueError):
        search_arxiv("   ")
