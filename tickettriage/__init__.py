"""TicketTriage AI — full-stack support-ticket triage with retrieval-grounded drafts."""
from .engine import TriageEngine, urgency_band, urgency_score, sentiment, queue_for
from .nlp import NaiveBayesClassifier, TfidfRetriever, tokenize

__version__ = "1.0.0"
__all__ = ["TriageEngine", "NaiveBayesClassifier", "TfidfRetriever", "tokenize",
           "urgency_band", "urgency_score", "sentiment", "queue_for", "__version__"]
