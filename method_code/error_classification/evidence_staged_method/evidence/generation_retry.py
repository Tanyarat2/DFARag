"""Keep semantic decisions distinct from formatting repairs in generation retries."""
import copy


class GenerationRetryGuard:
    def __init__(self):
        self.first = {}

    def prepare(self, raw):
        result = copy.deepcopy(raw) if isinstance(raw, dict) else raw
        decisions = []
        if not isinstance(result, dict): return result, decisions
        for claim in result.get('claims', []):
            if not isinstance(claim, dict): continue
            ident, comparison = claim.get('claim_id'), claim.get('comparison')
            if not isinstance(ident, str) or not isinstance(comparison, dict): continue
            verdict = comparison.get('verdict')
            if verdict not in ('equivalent','changed','not_established','uncertain','question_premise'): continue
            if ident not in self.first:
                self.first[ident] = copy.deepcopy(claim)
                continue
            previous = self.first[ident]
            old = previous['comparison']['verdict']
            # Also protect relevance: a structural retry must not silently turn
            # correct background into a response to another information need.
            changed = (verdict != old or claim.get('question_relation') != previous.get('question_relation'))
            if not changed: continue
            reassessment = claim.get('semantic_reassessment') or {}
            reason = reassessment.get('reason')
            roles = claim.get('evidence_roles', [])
            target = [r for r in roles if isinstance(r,dict) and r.get('claim_id')==ident
                and r.get('role') in ('supports','contradicts','misinterpreted_source')]
            new_ids = reassessment.get('new_passage_ids', [])
            old_ids = {r.get('passage_id') for r in previous.get('evidence_roles', []) if isinstance(r,dict)}
            new_evidence = bool(new_ids) and all(r in {t.get('passage_id') for t in target} - old_ids for r in new_ids)
            # A separately explained reassessment may use an existing passage;
            # it still has to pass all ordinary meaning/role validation below.
            explicit = (reassessment.get('previous_verdict') == old
                and isinstance(reason,str) and reason.strip()
                and (target or verdict in ('not_established','uncertain','question_premise')))
            if explicit or new_evidence:
                decisions.append(dict(claim_id=ident,previous_verdict=old,proposed_verdict=verdict,
                    action='semantic_reassessment_proposed',reason=reason,new_evidence=new_evidence))
                continue
            proposed = copy.deepcopy(comparison)
            # Restore substantive meanings, keeping corrected citation selections.
            for key in ('verdict','source_meaning','answer_meaning','changed_dimensions','explanation',
                        'answer_relation','question_premise_quote'):
                if key in previous['comparison']: comparison[key]=copy.deepcopy(previous['comparison'][key])
            claim['application'] = {'equivalent':'correct','changed':'misapplied'}.get(old,'unknown')
            for key in ('question_relation','mismatch','question_mismatch','fabrication'):
                if key in previous: claim[key]=copy.deepcopy(previous[key])
            claim['retry_preservation'] = dict(previous_verdict=old,rejected_comparison=proposed)
            decisions.append(dict(claim_id=ident,previous_verdict=old,proposed_verdict=verdict,
                action='preserved_original_judgment',reason='Structural retry supplied no new evidence or explicit semantic reassessment.'))
        return result, decisions
