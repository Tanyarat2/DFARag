# Answer judging

Run commands from the repository root through the [launcher](../run.py).
See the [User Guide](../USER_GUIDE.md) for installation and workflow order.

## Preview prepared input

    python run.py judge --input judge_run/runs/Vector/input.json --dry-run --limit 1

This validates a selected conversation and prints judge prompts without API calls.
The checked-in runs already contain prepared inputs. Use those files when
rechecking the original answers. Choose a new output for a new inference run.

    python run.py judge --input judge_run/runs/Vector/input.json --output runtime/judge/vector_new.json --model qwen/qwen3-32b --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY

Set OPENROUTER_API_KEY in the terminal before execution. Use --help to inspect
token budgets, retries, workers, checkpoint and resume options. Executing the
command above uses the configured API.

## New data

The native files require the field conversion described below. They cannot be
passed directly to the generic JSONL importer.

    python run.py prepare --src path/to/export.jsonl --out judge_run/runs/new_run

The generic JSONL importer expects conversation_id, task_id, a positive turn,
question, answer, and retrieved_passages containing the actual generator context.
It needs matching reference answers and answerability labels. Supply a matching
reference with --reference when the shared gold_support.json does not cover it.
Turns must be consecutive from 1 within each conversation.

The native dataset/multi-turn3 and multi-turn-n records instead use raw_user_query
and generation_passages. Map fields explicitly and retain source histories and
reference provenance before importing new native exports. The current annotation
interface already reads these native records alongside its prepared runs.

For a new run to appear in annotation, keep input.json and out.mtrag.json under
judge_run/runs/<run-name>/. Results written elsewhere by the direct judge do not
automatically create an annotation run. Preserve existing inputs, judgments and
reviewer files when starting a new experiment.

## Score

The reference-based judge assigns RB_llm from 1 to 10 using faithfulness,
appropriateness and completeness. RAGAS statement extraction and verification
provide RL_F as the fraction of supported statements. We combine RB_llm/10 and
RL_F using their harmonic mean. If no statements are extracted, we use RB_llm/10.
The result is zero if the harmonic denominator is zero.

For answerable and partially answerable turns, full abstention earns zero and
other answers retain the combined score. For unanswerable and conversational
turns, full abstention earns one and other answers earn zero. Unknown
answerability retains the combined score. The default incorrect cutoff is 0.7.
These combination and conversational-turn policies are project adaptations.

Judgments select cases for human review. They do not assign failure types.
Saved result records retain individual metric values and model settings.

## Recovery and earlier scripts

Use --resume-from with the direct judge and preserve the original input/config.
Turn checkpoints support recovery inside partially judged conversations. Check
the CLI help before restarting a paid run.

The older judge_run/run.py wrapper accepts source exports through --src.
queue_remaining_judges.py targets historical conversation exports and uses Linux
process controls. Those source exports are external to this checkout. Use the
direct prepared-input judge through the root launcher for current local runs.

## Checks

    python run.py check

The judge suite uses mocked model responses. It tests scoring, failed response
retries, partial recovery, thresholds and preservation of earlier judgments.
