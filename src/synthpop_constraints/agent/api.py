"""HTTP interface for a frontend (``pip install "synthpop-constraints[api]"``).

    python -m synthpop_constraints.agent.api --dataset homicide=data/Synthetic_Homicide.csv \\
        --tables examples/homicide/rules.toml --port 8000

Datasets are registered on the server and never leave it; the frontend refers to them by name.
Model settings come from the environment (:meth:`LLMConfig.from_env`); with ``--no-llm`` (or no
key) the API still offers manual rules, validation, approval, audit and export.

Endpoints (JSON):

=======  ===============================================  =============================================
POST     /sessions                                        {dataset, requirements?: [{id, text}]}
GET      /sessions/{sid}                                  review state: requirements, rules, questions
POST     /sessions/{sid}/requirements                     {requirements: [{id, text}]}
POST     /sessions/{sid}/draft                            {requirements?: [ids]}  (the agent drafts)
POST     /sessions/{sid}/answers                          {answers: [{question_id, option?, text?}], by}
POST     /sessions/{sid}/revise                           {feedback: {requirement: reason}, by} (reject + redraft)
PUT      /sessions/{sid}/rules/{key}                      manual edit {requirement, when?, then, target?, by}
POST     /sessions/{sid}/rules/{key}/approve              {approver, acknowledge: [codes], note?}
POST     /sessions/{sid}/rules/{key}/reject               {by, reason}
POST     /sessions/{sid}/requirements/{rid}/decision      {decision: rejected|not_enforceable, by, reason}
POST     /sessions/{sid}/suggestions                      evidence-backed candidate rules
POST     /sessions/{sid}/suggestions/{cid}/adopt          {by, target?}
GET      /sessions/{sid}/export?format=toml|json&strict=  the approved rule file
GET      /sessions/{sid}/audit                            the hash-chained audit log (+ verification)
GET      /health                                          model provider/host/model (never the key)
=======  ===============================================  =============================================
"""

from __future__ import annotations

import argparse
import threading
import tomllib
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .agent import RuleAgent, adopt_suggestion, suggest
from .audit import verify_chain
from .llm import ChatClient, LLMConfig, OpenAICompatibleClient
from .privacy import PrivacyPolicy, PrivacyViolation
from .schemas import Answer, Requirement
from .session import ApprovalError, IncompleteRuleSetError, RuleSession


class DatasetSpec(BaseModel):
    data: Any  # a DataFrame
    tables: dict[str, dict[str, Any]] = Field(default_factory=dict)
    aliases: dict[str, str] = Field(default_factory=dict)
    reference: Any = None  # optional DataFrame (e.g. baseline synthetic data)

    model_config = {"arbitrary_types_allowed": True}


class NewSession(BaseModel):
    dataset: str
    requirements: list[Requirement] = Field(default_factory=list)


class Requirements(BaseModel):
    requirements: list[Requirement]


class DraftRequest(BaseModel):
    requirements: list[str] | None = None


class Answers(BaseModel):
    answers: list[Answer]
    by: str


class Feedback(BaseModel):
    feedback: dict[str, str]  # requirement id -> why its draft is rejected
    by: str


class ManualRule(BaseModel):
    requirement: str
    when: str | None = None
    then: str
    target: str | None = None
    description: str = ""
    by: str


class ApproveRequest(BaseModel):
    approver: str
    acknowledge: list[str] = Field(default_factory=list)
    note: str = ""


class RejectRequest(BaseModel):
    by: str
    reason: str


class DecisionRequest(BaseModel):
    decision: Literal["rejected", "not_enforceable"]
    by: str
    reason: str


class AdoptRequest(BaseModel):
    by: str
    target: str | None = None


def create_app(datasets: dict[str, DatasetSpec], client: ChatClient | None = None,
               policy: PrivacyPolicy | None = None, audit_dir: str | None = None,
               agent_options: dict[str, Any] | None = None) -> FastAPI:
    app = FastAPI(title="synthpop-constraints rule agent", version="0.1.0")
    sessions: dict[str, RuleSession] = {}
    locks: dict[str, threading.Lock] = {}
    agent = RuleAgent(client, **(agent_options or {})) if client is not None else None

    def get(sid: str) -> RuleSession:
        if sid not in sessions:
            raise HTTPException(404, f"no session {sid!r}")
        return sessions[sid]

    def guarded(sid: str, fn):
        s = get(sid)
        with locks[sid]:
            try:
                return fn(s)
            except (ApprovalError, IncompleteRuleSetError) as exc:
                raise HTTPException(409, str(exc)) from exc
            except PrivacyViolation as exc:
                raise HTTPException(403, str(exc)) from exc
            except KeyError as exc:
                raise HTTPException(404, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc

    def need_agent() -> RuleAgent:
        if agent is None:
            raise HTTPException(503, "no language model configured: write rules by hand (PUT /rules/{key})")
        return agent

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "llm": client.describe() if client is not None else None,
                "datasets": sorted(datasets)}

    @app.get("/datasets/{name}/card")
    def card(name: str) -> dict[str, Any]:
        if name not in datasets:
            raise HTTPException(404, f"no dataset {name!r}")
        from .privacy import DatasetCard
        return DatasetCard.from_frame(datasets[name].data, policy).as_dict()

    @app.post("/sessions")
    def new_session(body: NewSession) -> dict[str, Any]:
        if body.dataset not in datasets:
            raise HTTPException(404, f"no dataset {body.dataset!r}; known: {sorted(datasets)}")
        d = datasets[body.dataset]
        s = RuleSession(d.data, dataset_name=body.dataset, tables=d.tables, aliases=d.aliases, policy=policy,
                        reference=d.reference)
        if audit_dir:
            s.audit.path = Path(audit_dir) / f"{s.id}.jsonl"
        sessions[s.id], locks[s.id] = s, threading.Lock()
        if body.requirements:
            s.add_requirements(body.requirements)
        return s.summary()

    @app.get("/sessions/{sid}")
    def view(sid: str) -> dict[str, Any]:
        return get(sid).summary()

    @app.post("/sessions/{sid}/requirements")
    def add_requirements(sid: str, body: Requirements) -> dict[str, Any]:
        return guarded(sid, lambda s: (s.add_requirements(body.requirements), s.summary())[1])

    @app.post("/sessions/{sid}/draft")
    def draft(sid: str, body: DraftRequest) -> dict[str, Any]:
        a = need_agent()
        return guarded(sid, lambda s: {"turn": vars(a.draft(s, body.requirements)), "session": s.summary()})

    @app.post("/sessions/{sid}/answers")
    def answers(sid: str, body: Answers) -> dict[str, Any]:
        def run(s: RuleSession):
            if any(x.option is None for x in body.answers):
                turn = vars(need_agent().answer(s, body.answers, by=body.by))
            else:  # option choices need no model
                turn = {"versions": [f"{v.key}@{v.version}" for a in body.answers
                                     if (v := s.answer(a, body.by)) is not None]}
            return {"turn": turn, "session": s.summary()}
        return guarded(sid, run)

    @app.post("/sessions/{sid}/revise")
    def revise(sid: str, body: Feedback) -> dict[str, Any]:
        a = need_agent()
        return guarded(sid, lambda s: {"turn": vars(a.revise(s, body.feedback, by=body.by)), "session": s.summary()})

    @app.put("/sessions/{sid}/rules/{key}")
    def edit(sid: str, key: str, body: ManualRule) -> dict[str, Any]:
        return guarded(sid, lambda s: s.add_rule(body.requirement, key, body.then, body.when, body.target,
                                                 body.description, by=body.by).model_dump())

    @app.post("/sessions/{sid}/rules/{key}/approve")
    def approve(sid: str, key: str, body: ApproveRequest) -> dict[str, Any]:
        return guarded(sid, lambda s: s.approve(key, body.approver, body.acknowledge, body.note).model_dump())

    @app.post("/sessions/{sid}/rules/{key}/reject")
    def reject(sid: str, key: str, body: RejectRequest) -> dict[str, Any]:
        return guarded(sid, lambda s: (s.reject(key, body.by, body.reason), s.summary())[1])

    @app.post("/sessions/{sid}/requirements/{rid}/decision")
    def decide(sid: str, rid: str, body: DecisionRequest) -> dict[str, Any]:
        return guarded(sid, lambda s: s.decide(rid, body.decision, body.by, body.reason).model_dump())

    @app.post("/sessions/{sid}/suggestions")
    def suggestions(sid: str) -> list[dict[str, Any]]:
        return guarded(sid, lambda s: suggest(s, agent))

    @app.post("/sessions/{sid}/suggestions/{cid}/adopt")
    def adopt(sid: str, cid: str, body: AdoptRequest) -> dict[str, Any]:
        return guarded(sid, lambda s: adopt_suggestion(s, cid, body.by, body.target).model_dump())

    @app.get("/sessions/{sid}/export")
    def export(sid: str, format: Literal["toml", "json"] = "toml", strict: bool = True):
        text = guarded(sid, lambda s: s.export_toml(strict) if format == "toml" else s.export_json(strict))
        return PlainTextResponse(text, media_type="application/toml" if format == "toml" else "application/json")

    @app.get("/sessions/{sid}/audit")
    def audit(sid: str) -> dict[str, Any]:
        s = get(sid)
        return {"chain_valid": verify_chain(s.audit.events), "events": s.audit.events}

    return app


def main() -> None:  # pragma: no cover - CLI wrapper
    import uvicorn

    p = argparse.ArgumentParser(description="Run the rule agent API.")
    p.add_argument("--dataset", action="append", required=True, help="name=path.csv (repeatable)")
    p.add_argument("--tables", help="a rules .toml whose [tables] and [aliases] are user knowledge to load")
    p.add_argument("--reference", help="name=path.csv: reference data (e.g. baseline synthetic) for a dataset")
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--audit-dir", default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    extra: dict[str, Any] = {}
    if args.tables:
        spec = tomllib.loads(Path(args.tables).read_text("utf-8"))
        extra = {"tables": spec.get("tables", {}), "aliases": spec.get("aliases", {})}
    refs = dict(x.split("=", 1) for x in [args.reference] if x)
    datasets = {}
    for item in args.dataset:
        name, path = item.split("=", 1)
        ref = pd.read_csv(refs[name]) if name in refs else None
        datasets[name] = DatasetSpec(data=pd.read_csv(path), reference=ref, **extra)
    client = None if args.no_llm else OpenAICompatibleClient(LLMConfig.from_env())
    uvicorn.run(create_app(datasets, client, audit_dir=args.audit_dir), host=args.host, port=args.port)


if __name__ == "__main__":  # pragma: no cover
    main()
