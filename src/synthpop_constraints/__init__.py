"""synthpop-constraints: user-defined business rules for synthpop-py.

Rules go in as configuration (TOML/JSON) or a small Python API; out comes a
regular synthpop-py ``Synthesiser`` whose rule-aware columns use
:class:`ConstrainedMethod` and :class:`DerivedMethod`.
"""

from .expressions import Expression, ExpressionError
from .methods import ConstrainedMethod, DerivedMethod, InfeasibleRowsError, RuleWarning
from .modes import synthesise
from .ordering import OrderingError, plan_column_order
from .rules import Constraint, Derivation, RuleSet
from .synthesis import constrained_synthesiser, enforcement_report, synthesis_plan

__all__ = [
    "Constraint",
    "ConstrainedMethod",
    "Derivation",
    "DerivedMethod",
    "Expression",
    "ExpressionError",
    "InfeasibleRowsError",
    "OrderingError",
    "RuleSet",
    "RuleWarning",
    "constrained_synthesiser",
    "enforcement_report",
    "plan_column_order",
    "synthesise",
    "synthesis_plan",
]
__version__ = "0.1.0"
