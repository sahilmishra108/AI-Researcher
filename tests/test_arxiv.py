from unittest.mock import MagicMock, patch

import pytest

from docupilot.arxiv_client import parse_feed, search_arxiv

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
    with patch("docupilot.arxiv_client.requests.get", return_value=resp) as get:
        papers = search_arxiv("attention  & transformers", max_results=3)
    assert len(papers) == 1
    params = get.call_args.kwargs["params"]
    assert params["search_query"] == "all:attention AND all:transformers"
    assert params["max_results"] == 3
    assert get.call_args.kwargs["timeout"] == 30.0


def test_search_rejects_empty_query():
    with pytest.raises(ValueError):
        search_arxiv("   ")
