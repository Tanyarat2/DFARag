"""Canonical public API for our evidence-based proposed classifier."""
from importlib import import_module

_EXPORTS = {
    'Conversation': ('data.models', 'Conversation'),
    'ConversationTurn': ('data.models', 'ConversationTurn'),
    'FailureClassifier': ('pipeline.classifier', 'FailureClassifier'),
    'StagedFailureClassifier': ('pipeline.staged', 'StagedFailureClassifier'),
    'InputRecord': ('data.input_record', 'InputRecord'),
    'ClassificationResult': ('reporting.result', 'ClassificationResult'),
    'EvidenceFirstFailureClassifier': ('pipeline.record_classifier', 'EvidenceFirstFailureClassifier'),
    'save_classification_result': ('reporting.storage', 'save_classification_result'),
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module, symbol = _EXPORTS[name]
    value = getattr(import_module('.'+module, __name__), symbol)
    globals()[name] = value
    return value
