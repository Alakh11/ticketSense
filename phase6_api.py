"""Phase 6 (Tasks 11 & 12): FastAPI service (make_app) and 5 automated tests."""

import time
import uuid

from fastapi import FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field

from dataset import AGENT_INTENTS, load_datasets
from helpers import log_json, run_tests
from kartly_backend import HOLDING_REPLY, ORDERS, reset_db
from llm_client import LARGE, SMALL, broken_llm, garbage_llm, llm
from phase2_data import build_splits
from phase3_classifier import classify, make_prompts
from phase5_verify_scale import AGENT_MODEL, guarded_agent


class TicketIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    text: str = Field(min_length=1, max_length=2000)


class TicketOut(BaseModel):
    request_id: str
    intent: str
    action: str
    reply: str
    needs_human: bool


_DEFAULT_PROMPTS = None


def _get_default_prompts():
    global _DEFAULT_PROMPTS
    if _DEFAULT_PROMPTS is None:
        all_rows, _, _, reserved = load_datasets()
        _, _, pool = build_splits(all_rows, reserved, seed=42)
        _DEFAULT_PROMPTS = make_prompts(pool)
    return _DEFAULT_PROMPTS


def make_app(
    call=llm,
    prompts: dict[str, str] | None = None,
    winner: str = "v2-fewshot",
    chosen_model: str = SMALL,
    agent_model: str = AGENT_MODEL,
) -> FastAPI:
    """Build the TicketSense FastAPI app. Model caller is injectable for zero-cost failure testing."""
    app = FastAPI(title="TicketSense", version="1.0.0")

    @app.exception_handler(RequestValidationError)
    async def rejected(request: Request, err: RequestValidationError):
        request_id = uuid.uuid4().hex[:8]
        log_json(event="ticket_rejected", request_id=request_id, path=request.url.path, errors=len(err.errors()))
        return JSONResponse(
            status_code=422,
            headers={"X-Request-ID": request_id},
            content={"request_id": request_id, "detail": jsonable_encoder(err.errors())},
        )

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.post("/tickets", response_model=TicketOut)
    def handle_ticket(body: TicketIn, response: Response):
        request_id = uuid.uuid4().hex[:8]
        response.headers["X-Request-ID"] = request_id
        t0 = time.perf_counter()

        intent = "OTHER"
        action = "ESCALATE"
        reply = HOLDING_REPLY
        needs_human = True
        error_name = None

        try:
            active_prompts = prompts if prompts is not None else _get_default_prompts()
            cls = classify(body.text, winner, chosen_model, active_prompts, call=call, call_id="p6")
            intent = cls["intent"]
            if intent in AGENT_INTENTS and not cls["needs_human"]:
                res = guarded_agent(body.text, agent_model, intent=intent, call=call)
                action, reply, needs_human = res.action, res.reply, res.needs_human
            else:
                action, reply, needs_human = "ESCALATE", HOLDING_REPLY, True
        except Exception as err:
            intent, action, reply, needs_human = "OTHER", "ESCALATE", HOLDING_REPLY, True
            error_name = type(err).__name__
        finally:
            duration_ms = round((time.perf_counter() - t0) * 1000, 1)
            log_json(
                event="ticket_done",
                request_id=request_id,
                ticket_id=body.ticket_id,
                intent=intent,
                action=action,
                needs_human=needs_human,
                duration_ms=duration_ms,
                error=error_name,
            )

        return TicketOut(
            request_id=request_id,
            intent=intent,
            action=action,
            reply=reply,
            needs_human=needs_human,
        )

    return app


# --- Task 12: Five automated tests ---
def test_healthz():
    client = TestClient(make_app(call=broken_llm, prompts={"v2-fewshot": "x"}))
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_bad_input_422():
    client = TestClient(make_app(call=broken_llm, prompts={"v2-fewshot": "x"}))
    bad_payloads = [
        {"ticket_id": "T1"},  # missing text
        {"ticket_id": "T2", "text": ""},  # empty text
        {"ticket_id": "T3", "text": "x" * 2001},  # > 2000 chars
        {"ticket_id": "T4", "text": "hello", "extra": 123},  # extra field forbidden
    ]
    for payload in bad_payloads:
        r = client.post("/tickets", json=payload)
        assert r.status_code == 422, (payload, r.status_code)
        assert "X-Request-ID" in r.headers
        assert r.json().get("request_id") == r.headers["X-Request-ID"]


def test_happy_path():
    reset_db()
    shipped_id = next(oid for oid, o in ORDERS.items() if o["status"] == "shipped")
    client = TestClient(make_app(call=llm))
    r = client.post(
        "/tickets",
        json={"ticket_id": "T-HAPPY", "text": f"Where is my order {shipped_id}? Please track it."},
    )
    assert r.status_code == 200
    assert "X-Request-ID" in r.headers
    data = r.json()
    assert data["intent"] == "track_order", data
    assert data["action"] == "SHARE_STATUS", data
    assert data["needs_human"] is False, data
    assert shipped_id in data["reply"], data


def test_garbage_model_goes_to_human():
    client = TestClient(make_app(call=garbage_llm, prompts={"v2-fewshot": "x"}))
    r = client.post("/tickets", json={"ticket_id": "T-GARBAGE", "text": "Where is my order?"})
    assert r.status_code == 200
    data = r.json()
    assert data["needs_human"] is True
    assert data["action"] == "ESCALATE"


def test_model_down_goes_to_human():
    client = TestClient(make_app(call=broken_llm, prompts={"v2-fewshot": "x"}))
    r = client.post("/tickets", json={"ticket_id": "T-DOWN", "text": "Cancel order KRT-100000"})
    assert r.status_code == 200
    data = r.json()
    assert data["needs_human"] is True
    assert data["action"] == "ESCALATE"


if __name__ == "__main__":
    API_TESTS = run_tests(
        [
            test_healthz,
            test_bad_input_422,
            test_happy_path,
            test_garbage_model_goes_to_human,
            test_model_down_goes_to_human,
        ]
    )
