import time

import pytest
from fastapi.testclient import TestClient

from docupilot.config import Settings
from docupilot.pipeline import ResearchPipeline
from docupilot.server import Limits, RateLimiter, create_app


@pytest.fixture
def client(tmp_path, paper, pdf_bytes, fake_llm, fake_embeddings):
    def factory():
        return ResearchPipeline(fake_llm, fake_embeddings, Settings(groq_api_key="secret-key", data_dir=tmp_path),
                                search_fn=lambda q, n: [paper], pdf_fetcher=lambda p: pdf_bytes)

    return TestClient(create_app(factory))


def wait_for(client, job_id, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_web_app_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "DocuPilot" in page.text
    assert client.get("/static/app.js").status_code == 200


def test_config_hides_secrets(client):
    cfg = client.get("/api/config").json()
    assert [s["id"] for s in cfg["steps"]][0] == "plan_queries"
    text = str(cfg).lower()
    assert "model" not in text and "key" not in text


def test_full_review_flow(client, pdf_bytes):
    created = client.post("/api/jobs", json={"topic": "transformers", "max_papers": 3})
    assert created.status_code == 201
    job = wait_for(client, created.json()["id"])
    assert job["status"] == "done", job["error"]
    assert job["completed_steps"] == ["plan_queries", "search", "ingest", "summarize", "synthesize", "render"]
    assert job["papers"][0]["number"] == 1 and job["papers"][0]["analysis"]["problem"] == "P"
    assert job["report"]["title"].startswith("A Review")

    events = client.get(f"/api/jobs/{job['id']}/events").text
    assert '"type": "done"' in events and events.count('"type": "step"') == 6

    pdf = client.get(f"/api/jobs/{job['id']}/report.pdf")
    assert pdf.content.startswith(b"%PDF") and "attachment" in pdf.headers["content-disposition"]
    assert r"\begin{document}" in client.get(f"/api/jobs/{job['id']}/report.tex").text

    answer = client.post(f"/api/jobs/{job['id']}/ask", json={"question": "What does it use?"}).json()
    assert "[vaswani2017attention]" in answer["answer"] and answer["sources"]

    up = client.post(f"/api/jobs/{job['id']}/documents", files={"file": ("my notes.pdf", pdf_bytes, "application/pdf")})
    assert up.status_code == 201 and up.json()["chunks"] > 0
    assert client.get(f"/api/jobs/{job['id']}").json()["documents"][0]["title"] == "my notes"

    assert any(j["id"] == job["id"] for j in client.get("/api/jobs").json())
    assert "secret-key" not in str(client.get(f"/api/jobs/{job['id']}").json())


def test_validation_and_errors(client):
    assert client.post("/api/jobs", json={"topic": "x"}).status_code == 422
    assert client.post("/api/jobs", json={"topic": "valid topic", "max_papers": 50}).status_code == 422
    assert client.get("/api/jobs/nope").status_code == 404
    job = wait_for(client, client.post("/api/jobs", json={"topic": "transformers"}).json()["id"])
    bad = client.post(f"/api/jobs/{job['id']}/documents", files={"file": ("a.pdf", b"not a pdf", "application/pdf")})
    assert bad.status_code == 415


def test_public_mode_limits_and_isolates_visitors(tmp_path, paper, pdf_bytes, fake_llm, fake_embeddings):
    def factory():
        return ResearchPipeline(fake_llm, fake_embeddings, Settings(groq_api_key="k", data_dir=tmp_path),
                                search_fn=lambda q, n: [paper], pdf_fetcher=lambda p: pdf_bytes)

    limits = Limits(reviews_per_hour=1, reviews_per_day_total=2, questions_per_hour=1)
    client = TestClient(create_app(factory, public=True, limits=limits))
    alice, bob, carol = ({"X-Forwarded-For": ip} for ip in ("1.1.1.1", "2.2.2.2", "3.3.3.3"))

    job = wait_for(client, client.post("/api/jobs", json={"topic": "transformers"}, headers=alice).json()["id"])
    again = client.post("/api/jobs", json={"topic": "transformers"}, headers=alice)
    assert again.status_code == 429 and "per hour" in again.json()["detail"]

    # Visitors only see their own reviews in the Recent list, but a shared link still opens.
    assert [j["id"] for j in client.get("/api/jobs", headers=alice).json()] == [job["id"]]
    assert client.get("/api/jobs", headers=bob).json() == []
    assert client.get(f"/api/jobs/{job['id']}", headers=bob).status_code == 200

    ask = {"question": "What does it use?"}
    assert client.post(f"/api/jobs/{job['id']}/ask", json=ask, headers=alice).status_code == 200
    assert client.post(f"/api/jobs/{job['id']}/ask", json=ask, headers=alice).status_code == 429

    wait_for(client, client.post("/api/jobs", json={"topic": "transformers"}, headers=bob).json()["id"])
    daily = client.post("/api/jobs", json={"topic": "transformers"}, headers=carol)
    assert daily.status_code == 429 and "daily" in daily.json()["detail"]
    assert client.get("/api/config").json()["public"] is True


def test_rate_limiter_window():
    now = [0.0]
    limiter = RateLimiter(clock=lambda: now[0])
    assert limiter.hit("a", "x", 2, 60) and limiter.hit("a", "x", 2, 60)
    assert not limiter.hit("a", "x", 2, 60)
    now[0] = 61
    assert limiter.hit("a", "x", 2, 60)


def test_missing_key_is_reported_without_details(tmp_path):
    def factory():
        Settings(groq_api_key="").require_api_key()

    res = TestClient(create_app(factory)).post("/api/jobs", json={"topic": "transformers"})
    assert res.status_code == 503 and "GROQ" not in res.text
