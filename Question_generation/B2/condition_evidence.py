"""Gold-blind supplementary packets for the existing MESEC condition hook."""
from copy import deepcopy

MAX_DIAGNOSTIC_QUESTIONS = 6
ALLOWED = {'B1': {'subquestions', 'xie_coverage'},
           'B2': {'subquestions', 'probe_observations', 'dynamic_diagnostic_state',
                  'diagnostic_review_findings', 'xie_coverage'}}


def b2_package(packet):
    required = {'subquestions', 'probe_observations', 'dynamic_diagnostic_state', 'diagnostic_review_findings'}
    if not isinstance(packet, dict) or not required <= set(packet):
        raise ValueError('B2 requires subquestions, probe observations, state and review findings')
    questions, observations = packet['subquestions'], packet['probe_observations']
    if not isinstance(questions, list) or not 1 <= len(questions) <= MAX_DIAGNOSTIC_QUESTIONS:
        raise ValueError('B2 needs one to six saved questions')
    if not isinstance(observations, list) or len(observations) != len(questions):
        raise ValueError('Every counted question needs a saved observation')
    if any(not isinstance(q, dict) or not isinstance(q.get('question'), str) or not q['question'].strip() for q in questions):
        raise ValueError('Saved questions must contain question text')
    if not isinstance(packet['dynamic_diagnostic_state'], dict) or not isinstance(packet['diagnostic_review_findings'], list):
        raise ValueError('Invalid B2 state or findings')
    return deepcopy(packet)
