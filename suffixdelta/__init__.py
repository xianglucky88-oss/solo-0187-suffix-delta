"""Exact multi-document substring indexes."""
from .builder import build
from .documents import Document
from .fm_corpus import build_fm
from .lookup import count
from .positions import positions
from .receipts import Applied, reconcile
from .selection import Hit, MaskPlan, PhraseGroup, PlanInfeasible, ProbabilityConflict, plan
from .training import TrainingCorpus, TrainingDocument

__all__ = ['Document', 'build', 'build_fm', 'count', 'positions', 'Applied', 'reconcile',
           'Hit', 'MaskPlan', 'PhraseGroup', 'PlanInfeasible', 'ProbabilityConflict', 'plan',
           'TrainingCorpus', 'TrainingDocument']
