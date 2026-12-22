"""classify_conditions.py with the shared per-minute gate (ESEC/multi_turn/rate_gate.py) before every OpenAI request and
more transport retries (new-account 429s, 2026-12-18). Prompts and replies unchanged; no locked file edited."""
import runpy, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from error_classification.ESEC.multi_turn import rate_gate          # noqa: E402
import openai                                                         # noqa: E402
from openai.resources.chat.completions import Completions            # noqa: E402

_create = Completions.create
def create(self, *a, **k):
    rate_gate.wait()
    return _create(self, *a, **k)
Completions.create = create
_init = openai.OpenAI.__init__
def init(self, *a, **k):
    k['max_retries'] = max(8, k.get('max_retries') or 0)
    _init(self, *a, **k)
openai.OpenAI.__init__ = init
sys.argv = [str(Path(__file__).with_name('classify_conditions.py'))] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
