"""Bounded shared API transport with per-role accounting and cache reuse."""
import copy
from concurrent.futures import CancelledError
from common import BUDGET, read, write, digest

ROLE_LIMITS = {'planning': BUDGET['max_planning_requests'],
    'question_review': BUDGET['max_question_reviews'],
    'original_scope': BUDGET['max_original_scope_checks'],
    'fresh_verification': BUDGET['max_fresh_answer_checks'],
    'classification': BUDGET['max_classification_requests'],
    'intent': 3, 'replay_review': 2}


class ContractError(RuntimeError):
    pass


class Model:
    def __init__(self, runner, folder, stop=None):
        self.runner = runner
        self.folder = folder
        self.stop = stop
        self.ledger_path = folder / 'api_ledger.json'
        self.ledger = read(self.ledger_path) if self.ledger_path.exists() else []

    def ask(self, role, stage, prompt, validate, tokens=3000, repairs=1):
        # Exact successful logical requests can resume even after the role ceiling.
        identity = digest([role, stage, prompt])
        cache_path = self.folder / 'validated' / f'{identity}.json'
        if cache_path.exists():
            return validate(read(cache_path))
        feedback = ''
        for attempt in range(repairs + 1):
            if self.stop is not None and self.stop():
                raise CancelledError('Run stopped before next model request')
            if sum(r['role'] == role for r in self.ledger) >= ROLE_LIMITS[role]:
                raise ContractError(f'{role} request budget exhausted; checkpoints retained')
            entry = {'role': role, 'stage': stage, 'attempt': attempt + 1,
                     'logical_request_sha256': identity, 'status': 'pending'}
            self.ledger.append(entry)
            write(self.ledger_path, self.ledger)
            result = self.runner.ask_json(stage=stage + f'_format_{attempt}',
                prompt=prompt + feedback, validator=lambda value: isinstance(value, dict),
                max_completion_tokens=tokens, json_mode=True, temperature=None)
            entry.update(usage=result.get('usage', {}), cache_hit=result.get('cache_hit', False),
                         request_hash=result.get('request_hash'))
            entry['billed_this_request'] = not result.get('cache_hit', False)
            entry['new_request_usage'] = {} if result.get('cache_hit', False) else result.get('usage', {})
            raw = result.get('parsed')
            if raw is None:
                raw = result.get('invalid_output')
            if raw is None and result.get('error_type') not in ('invalid_json', 'output_validation'):
                entry.update(status='transport_error', error_type=result.get('error_type'))
                write(self.ledger_path, self.ledger)
                error = RuntimeError(result.get('error', 'Model request failed'))
                error.status_code = result.get('http_status')
                raise error
            try:
                value = validate(copy.deepcopy(raw))
            except (ValueError, TypeError, KeyError) as error:
                entry.update(status='contract_error', error=str(error)[:600])
                write(self.folder / 'invalid' / f'{identity}_{attempt}.json', {'output': raw, 'error': str(error)})
                feedback = '\nFORMAT/EVIDENCE CORRECTION: ' + str(error) + '\nPreserve the material target; use exact supplied refs and quotes. Return the complete corrected JSON.'
                write(self.ledger_path, self.ledger)
                if attempt == repairs:
                    raise ContractError(str(error)) from error
                continue
            entry['status'] = 'valid'
            write(self.ledger_path, self.ledger)
            write(cache_path, value)
            return value
