"""RIKA: feedback-grounded, evidence-gated continual agent memory."""
from .engine import RIKA
from .models import Config, Trajectory, FeedbackSpan, Candidate, Route, Kind, Relation
from .state import KnowledgeState

__all__ = ["RIKA", "Config", "Trajectory", "FeedbackSpan", "Candidate",
           "Route", "Kind", "Relation", "KnowledgeState"]
