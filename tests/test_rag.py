from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from docupilot.latex import to_latex
from docupilot.rag import KnowledgeBase, cited_sources, normalize_citations


def _doc(text, key="hu2023llm", page=1):
    return Document(page_content=text, metadata={"cite_key": key, "page": page, "arxiv_id": key, "title": key})


def _kb(fake_embeddings, paper):
    kb = KnowledgeBase(fake_embeddings)
    filler = [_doc(f"General discussion of transformers and training number {i}.", page=i) for i in range(1, 40)]
    target = _doc("We increase the LoRA rank r from 8 to 32, which improves accuracy to 61.9%.", page=12)
    kb.add(paper, filler + [target])
    return kb


def test_hybrid_retrieval_finds_exact_terms(fake_embeddings, paper):
    # The fake embeddings are random, so only keyword (BM25) matching can surface the right passage.
    kb = _kb(fake_embeddings, paper)
    top = kb.retrieve("What rank r does LoRA use?", k=3)
    assert top[0].metadata["page"] == 12


def test_keyword_only_mode(paper, monkeypatch):
    from docupilot.llm import make_embeddings

    monkeypatch.setenv("DOCUPILOT_EMBEDDINGS", "none")
    assert make_embeddings() is None
    kb = _kb(None, paper)
    assert kb.retrieve("What rank r does LoRA use?", k=3)[0].metadata["page"] == 12
    # No shared words: still returns passages rather than nothing.
    assert len(kb.retrieve("zzz qqq", k=2)) == 2


def test_retrieval_filtered_to_one_paper(fake_embeddings, paper):
    kb = _kb(fake_embeddings, paper)
    kb.add(paper, [_doc("LoRA rank details from another paper.", key="other2020paper", page=3)])
    docs = kb.retrieve("LoRA rank", k=5, arxiv_id="other2020paper")
    assert {d.metadata["cite_key"] for d in docs} == {"other2020paper"}


def test_normalize_citations():
    assert normalize_citations("Acc 61.9% 【hu2023llm†p.6】.") == "Acc 61.9% [hu2023llm, p. 6]."
    assert normalize_citations("see 【hu2023llm (p. 6)】") == "see [hu2023llm, p. 6]"
    assert normalize_citations("see [hu2023llm (p. 6)]") == "see [hu2023llm, p. 6]"
    assert normalize_citations("plain [hu2023llm]") == "plain [hu2023llm]"


def test_only_cited_sources_are_returned():
    docs = [_doc("a", page=6), _doc("b", page=7), _doc("c", key="other2020paper", page=1)]
    assert cited_sources("General background (not from the papers): AI is ...", docs) == []
    assert [d.metadata["page"] for d in cited_sources("Result [hu2023llm, p. 6].", docs)] == [6]
    assert len(cited_sources("Result [hu2023llm].", docs)) == 2
    # A cited page that wasn't retrieved still keeps the paper's passages in the list.
    both = cited_sources("A [hu2023llm, p. 7] and B [other2020paper, p. 9].", docs)
    assert [(d.metadata["cite_key"], d.metadata["page"]) for d in both] == [("hu2023llm", 7), ("other2020paper", 1)]
    assert [d.metadata["page"] for d in cited_sources("See [hu2023llm, pp. 6-7].", docs)] == [6, 7]


def test_follow_up_question_is_rewritten(fake_embeddings, paper):
    kb = _kb(fake_embeddings, paper)
    llm = FakeListChatModel(responses=["LoRA rank r used in experiments", "It uses r = 32 [hu2023llm, p. 12]."])
    history = [{"role": "user", "text": "Tell me about LoRA"}, {"role": "assistant", "text": "LoRA is ..."}]
    answer = kb.ask(llm, "what rank does it use?", history=history, k=3)
    assert answer.query == "LoRA rank r used in experiments"
    assert answer.grounded and answer.sources[0].metadata["page"] == 12


def test_latex_page_citations():
    out = to_latex("Shown in [hu2023llm, p. 6] and [a2020x; hu2023llm].", {"hu2023llm", "a2020x"})
    assert r"\cite[p.~6]{hu2023llm}" in out and r"\cite{a2020x,hu2023llm}" in out
