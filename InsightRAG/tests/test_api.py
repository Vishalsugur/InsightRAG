from fakes import ScriptedChatModel
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from insightrag import api


def test_health_and_ask(analyst_factory, monkeypatch):
    analyst = analyst_factory(ScriptedChatModel(messages=iter([AIMessage("Hello from the agent.")])))
    monkeypatch.setattr(api, "get_analyst", lambda: analyst)
    client = TestClient(api.app)

    health = client.get("/health").json()
    assert health["status"] == "ok" and "sales" in health["tables"]

    res = client.post("/ask", json={"question": "Say hello"})
    assert res.status_code == 200
    assert res.json()["answer"] == "Hello from the agent."


def test_upload_rejects_unknown_types(analyst_factory, monkeypatch):
    monkeypatch.setattr(api, "get_analyst", lambda: analyst_factory())
    res = TestClient(api.app).post("/upload", files={"files": ("x.exe", b"nope")})
    assert res.status_code == 400
