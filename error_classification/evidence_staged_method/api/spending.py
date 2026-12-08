"""Read-only OpenRouter allowance checks and shared per-pilot spending accounting."""
from decimal import Decimal, InvalidOperation
from urllib.parse import urlsplit


class SpendingError(RuntimeError):
    """Stop before another paid request; never change a key or its allowance."""


def dollars(value, *, positive=False):
    try:
        if isinstance(value, bool):
            raise ValueError
        amount = Decimal(str(value))
        if not amount.is_finite() or amount < 0 or positive and amount <= 0:
            raise ValueError
        return amount
    except (InvalidOperation, ValueError, TypeError):
        raise SpendingError('Spending amounts must be finite nonnegative USD values; the pilot budget must be positive') from None


def validate_allowance(data, budget):
    budget = dollars(budget, positive=True)
    if not isinstance(data, dict):
        raise SpendingError('Provider allowance response is unavailable; no paid request made')
    remaining = data.get('limit_remaining')
    if remaining is None and data.get('limit') is not None:
        raise SpendingError('Remaining key allowance is unknown; no paid request made')
    if remaining is not None and dollars(remaining) < budget:
        raise SpendingError(f'Remaining key allowance ${dollars(remaining):.5f} is below the declared pilot budget ${budget:.5f}; no paid request made')
    return {'status': 'passed', 'pilot_budget_usd': float(budget),
        'key_limit_usd': data.get('limit'), 'key_remaining_usd': remaining,
        'key_usage_usd': data.get('usage'), 'key_reset': data.get('limit_reset'),
        'account_credit_balance_verified': False,
        'limitation': 'This checks the key allowance, not account credits or other concurrent workloads.'}


def check_openrouter_allowance(base_url, key, budget):
    """A metadata GET only. Call exclusively in an explicitly authorized paid path."""
    if urlsplit(base_url).hostname != 'openrouter.ai':
        return {'status': 'not_supported_for_provider', 'pilot_budget_usd': float(dollars(budget, positive=True))}
    if not isinstance(key, str) or not key.strip():
        raise SpendingError('The selected API credential is not loaded; no paid request made')
    import httpx
    try:
        with httpx.Client(timeout=30) as client:
            response = client.get(base_url.rstrip('/') + '/auth/key', headers={'Authorization': 'Bearer ' + key})
    except Exception as error:
        raise SpendingError('Read-only allowance check failed: ' + type(error).__name__) from None
    if response.status_code != 200:
        raise SpendingError(f'Read-only allowance check returned HTTP {response.status_code}; no paid request made')
    try:
        data = response.json()['data']
    except (ValueError, KeyError, TypeError):
        raise SpendingError('Provider allowance response is malformed; no paid request made') from None
    return validate_allowance(data, budget)


class SpendingGuard:
    """Between-request guard. One in-flight request can exceed remaining budget."""
    def __init__(self, budget):
        self.budget = dollars(budget, positive=True)
        self.spent = Decimal('0')
        self.unknown_cost_responses = 0
        self.seen = set()

    def before_request(self):
        if self.unknown_cost_responses:
            raise SpendingError('A response omitted actual USD cost; budget accounting is unresolved, so further paid requests are stopped')
        if self.spent >= self.budget:
            raise SpendingError(f'Declared pilot budget reached: ${self.spent:.5f} reported against ${self.budget:.5f}; further paid requests stopped')

    def observe(self, response_id, usage):
        if response_id is not None and response_id in self.seen:
            return
        if response_id is not None:
            self.seen.add(response_id)
        if not isinstance(usage, dict) or usage.get('cost') is None:
            self.unknown_cost_responses += 1
            return
        try:
            self.spent += dollars(usage['cost'])
        except SpendingError:
            self.unknown_cost_responses += 1

    def snapshot(self):
        return {'budget_usd': float(self.budget), 'reported_cost_usd': float(self.spent),
            'unknown_cost_responses': self.unknown_cost_responses,
            'remaining_budget_usd': float(max(Decimal('0'), self.budget - self.spent)),
            'enforcement': 'Checked before each fresh logical model request; in-flight requests and SDK transport retries can overshoot. Not a provider-enforced hard cap.'}
