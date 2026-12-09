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


def test_model_errors_become_safe_messages():
    from docupilot.pipeline import ModelServiceError, raise_if_fatal

    class Err(Exception):
        status_code = 404
        body = {"error": {"message": "The model `secret-model-name` does not exist"}}

    with pytest.raises(ModelServiceError) as info:
        raise_if_fatal(Err())
    assert "no longer available" in str(info.value)
    assert "secret-model-name" not in str(info.value)  # model name never reaches users
    raise_if_fatal(ValueError("not fatal"))  # other errors pass through untouched


def test_daily_quota_message():
    from docupilot.pipeline import ModelServiceError, raise_if_fatal

    class Err(Exception):
        status_code = 429

    daily = Err("Rate limit reached for model `secret-model` on tokens per day (TPD): Limit 200000. "
                "Please try again in 19m18.624s.")
    with pytest.raises(ModelServiceError) as info:
        raise_if_fatal(daily)
    assert str(info.value) == "The AI service's free daily allowance is used up. Please try again in about 19m."
    with pytest.raises(ModelServiceError) as info:
        raise_if_fatal(Err("Rate limit reached on tokens per minute (TPM)"))
    assert "Wait a minute" in str(info.value)


def test_settings_require_groq_key():
    assert Settings(groq_api_key="gk").require_api_key() == "gk"
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        Settings(groq_api_key="").require_api_key()
