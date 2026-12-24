from tests.conftest import ADMIN_KEY, EMP_KEY, auth_header, make_client


def test_metrics_requires_auth_and_hides_question(client, caplog):
    denied = client.get("/metrics")
    assert denied.status_code == 401
    asked = client.post(
        "/ask",
        json={"question": "비밀질문_로그에_남기면_안됨"},
        headers=auth_header(),
    )
    assert asked.status_code == 200
    metrics = client.get("/metrics", headers=auth_header())
    assert metrics.status_code == 200
    data = metrics.json()
    assert data["requests"] >= 1
    joined = " ".join(record.getMessage() for record in caplog.records)
    assert "비밀질문_로그에_남기면_안됨" not in joined
    assert "비밀질문_로그에_남기면_안됨" not in metrics.text
    assert data["prompt_tokens"] >= 1
    assert data["completion_tokens"] >= 1


def test_model_swap_and_rollback(client):
    denied = client.post("/admin/model", json={"model": "gemma3:4b"}, headers=auth_header(EMP_KEY))
    assert denied.status_code == 403
    swapped = client.post("/admin/model", json={"model": "gemma4:e4b"}, headers=auth_header(ADMIN_KEY))
    assert swapped.status_code == 200
    assert swapped.json()["model"] == "gemma4:e4b"
    rolled = client.post("/admin/rollback", headers=auth_header(ADMIN_KEY))
    assert rolled.status_code == 200
    assert rolled.json()["model"] == "gemma4:e4b-it-qat"


def test_prometheus_metrics(client):
    response = client.get("/metrics", headers={**auth_header(), "Accept": "text/plain"})
    assert response.status_code == 200
    assert "docqa_requests_total" in response.text
