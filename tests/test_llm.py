import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from docupilot.config import Settings
from docupilot.llm import _json_structured, extract_json
from docupilot.schemas import SearchPlan


def test_extract_json_handles_fences_and_prose():
    assert extract_json('Sure!\n```json\n{"a": 1}\n```') == '{"a": 1}'
    assert extract_json('<think>{"no": 0}</think> Here: {"a": {"b": 2}} done') == '{"a": {"b": 2}}'
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_json_structured_repairs_invalid_output():
    llm = FakeListChatModel(responses=['{"wrong": 1}', '```json\n{"queries": ["rag", "retrieval qa"]}\n```'])
    plan = _json_structured(llm, SearchPlan).invoke("plan")
    assert plan.queries == ["rag", "retrieval qa"]


def test_json_structured_gives_up():
    llm = FakeListChatModel(responses=["nope"] * 3)
    with pytest.raises(RuntimeError, match="SearchPlan"):
        _json_structured(llm, SearchPlan).invoke("plan")


def test_schema_text_is_normalised():
    from docupilot.schemas import ReportSection

    s = ReportSection(heading="KG‑RAG", body="Para one.\\n\\nPara two with $\\nabla f$ and more.")
    assert s.heading == "KG-RAG"
    assert s.body == "Para one.\n\nPara two with $\\nabla f$ and more."


def test_billing_errors_are_fatal_and_readable():
    from docupilot.pipeline import raise_if_fatal

    class Err(Exception):
        status_code = 402
        body = {"error": "Purchase pre-paid credits"}

    with pytest.raises(RuntimeError, match="402: Purchase pre-paid credits.*no credits left"):
        raise_if_fatal(Err())
    raise_if_fatal(ValueError("not fatal"))  # other errors pass through untouched


def test_settings_pick_key_for_provider():
    s = Settings(provider="huggingface", hf_token="hf", google_api_key="g")
    assert s.api_key == "hf" and s.chat_model == s.hf_chat_model
    g = Settings(provider="gemini", hf_token="", google_api_key="g")
    assert g.require_api_key() == "g"
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        Settings(provider="huggingface", hf_token="").require_api_key()
    q = Settings(provider="groq", groq_api_key="gk")
    assert q.api_key == "gk" and q.chat_model == q.groq_chat_model
    assert q.embedding_model == q.hf_embedding_model  # local embeddings
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        Settings(provider="groq", groq_api_key="").require_api_key()
