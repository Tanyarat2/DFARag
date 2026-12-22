"""Lossless MTRAG selector compaction; canonical evidence IDs stay unchanged."""
import copy
import json
from collections import Counter

from .answer_provenance import reference_question_scope
from .clarifications import clarification_spans
from .question_hint import question_hint


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def passage_aliases(passages):
    return {f'p{index}': ident for index, ident in enumerate(passages, 1)}


def expand_judgment(judgment, aliases):
    """Expand only typed selector fields; never rewrite prose or infer identity."""
    result = copy.deepcopy(judgment)
    if not isinstance(result, dict):
        return result
    def expand(value):
        return [aliases.get(item, item) if isinstance(item, str) else item for item in value] if isinstance(value, list) else value
    if 'counterevidence' in result:
        result['counterevidence'] = expand(result['counterevidence'])
    comparison = result.get('comparison')
    if isinstance(comparison, dict):
        if 'source_passages' in comparison:
            comparison['source_passages'] = expand(comparison['source_passages'])
        for edge in comparison.get('source_relations', []) if isinstance(comparison.get('source_relations'), list) else []:
            if isinstance(edge, dict) and 'passages' in edge:
                edge['passages'] = expand(edge['passages'])
    return result


def compact_case(case, facts, passages, aliases):
    from .history_evidence import prompt_metadata
    from .conversation_packet import prompt_context
    resolution = (case.get('_classification_context') or {}).get('resolution') or {}
    return {
        'original_question': case['original_question'],
        'rewritten_question_hint': question_hint(case),
        'information_need': {key: resolution[key] for key in
            ('status', 'information_need', 'constraints', 'corrections', 'uncertainty', 'unresolved_terms') if key in resolution},
        'evaluated_answer': case['original_rag_answer'],
        'excluded_clarifications': clarification_spans(case['original_rag_answer']),
        'preceding_dialogue': case.get('conversation_history', []),
        'requirements': [{'fact_id': f['fact_id'], 'requirement': f['requirement']} for f in facts['facts']],
        # Same complete sentence catalog as before: no passage or quotation is
        # pruned. Aliases are explicit local selectors, never document ranks.
        'complete_generator_passages': {alias: {'record_ref': passages[ident]['ref'], 'text': passages[ident]['quote'],
            **({'history_metadata': passages[ident]['history_metadata']} if passages[ident].get('history_metadata') else {})}
                                        for alias, ident in aliases.items()},
        'reference_subject_scope_only': reference_question_scope(case),
        'input_scope': case.get('trace_status'),
        'history_evidence': prompt_metadata(case),
        **({'conversation_input_distinction': prompt_context(case)}
           if case.get('pipeline_metadata', {}).get('dataset') == 'MTRAG' else {}),
    }


def proposals(selected, passages, aliases):
    quotes = {(passages[ident]['ref'], passages[ident]['quote']): alias for alias, ident in aliases.items()}
    scopes, result = {}, []
    for claim in selected:
        scope = claim.get('inspected_refs', [])
        existing = next((key for key, value in scopes.items() if value == scope), None)
        key = existing or f'inspection_{len(scopes) + 1}'
        scopes[key] = scope
        record = {name: claim.get(name) for name in ('claim_id', 'claim', 'claim_type', 'answer_quote', 'source_status')}
        for name in ('source_matches', 'contradicting_matches'):
            record[name] = [quotes.get((match.get('ref'), match.get('quote')), match)
                            if isinstance(match, dict) else match for match in claim.get(name, [])]
        record['inspected_scope'] = key
        result.append(record)
    return {'source_map_proposals': result, 'source_map_inspection_scopes': scopes}


def compact_schema(value):
    """Reuse repeated enum definitions instead of copying every selector list."""
    value = copy.deepcopy(value)
    counts, nodes = Counter(), {}
    def count(node):
        if isinstance(node, dict):
            if node.get('type') == 'string' and isinstance(node.get('enum'), list):
                key = dumps(node)
                if len(key) > 100:
                    counts[key] += 1
                    nodes[key] = node
            for item in node.values(): count(item)
        elif isinstance(node, list):
            for item in node: count(item)
    count(value['schema'])
    names = {key: f'selector_{index}' for index, key in enumerate((k for k, n in counts.items() if n > 1), 1)}
    def replace(node):
        if isinstance(node, dict):
            key = dumps(node)
            if key in names:
                return {'$ref': '#/$defs/' + names[key]}
            return {key: replace(item) for key, item in node.items()}
        if isinstance(node, list): return [replace(item) for item in node]
        return node
    value['schema'] = replace(value['schema'])
    if names:
        value['schema']['$defs'] = {name: nodes[key] for key, name in names.items()}
    return value
