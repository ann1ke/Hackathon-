"""An optional AI assistant for writing business rules (``pip install "synthpop-constraints[agent]"``).

The language model drafts; deterministic code validates; a person approves. The model never
sees data rows, never decides whether a record is valid and never produces data values. Without
a model, :class:`RuleSession` still offers validation, approval, audit and export.

    from synthpop_constraints.agent import RuleSession, RuleAgent, OpenAICompatibleClient

    session = RuleSession(df, tables={"cities_in_country": {...}})
    session.add_requirements([("1", "The birth city lies in the birth country.")])
    agent = RuleAgent(OpenAICompatibleClient())      # GreenPT by default; any OpenAI-compatible URL
    agent.draft(session)                              # drafts + questions, all validated
    session.approve("1", approver="data owner")       # a person decides
    rules = session.ruleset()                         # -> constrained_synthesiser(rules, df)
"""

from .agent import RuleAgent, TurnResult, adopt_suggestion, suggest
from .audit import AuditLog, verify_chain
from .llm import (
    ChatClient,
    ChatResponse,
    LLMConfig,
    OpenAICompatibleClient,
    RecordingClient,
    ReplayClient,
    ScriptedClient,
    ToolCall,
)
from .privacy import DatasetCard, OutboundGuard, PrivacyPolicy, PrivacyViolation
from .schemas import Answer, DerivationDraft, Question, Requirement, RuleDraft, Submission
from .session import ApprovalError, IncompleteRuleSetError, RuleSession, to_toml
from .validation import Validator, scramble

__all__ = [
    "Answer", "ApprovalError", "AuditLog", "ChatClient", "ChatResponse", "DatasetCard", "DerivationDraft",
    "IncompleteRuleSetError", "LLMConfig", "OpenAICompatibleClient", "OutboundGuard", "PrivacyPolicy",
    "PrivacyViolation", "Question", "RecordingClient", "ReplayClient", "Requirement", "RuleAgent", "RuleDraft",
    "RuleSession", "ScriptedClient", "Submission", "ToolCall", "TurnResult", "Validator", "adopt_suggestion",
    "scramble", "suggest", "to_toml", "verify_chain",
]
