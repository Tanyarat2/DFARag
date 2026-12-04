import fs from 'node:fs/promises';
import path from 'node:path';
import assert from 'node:assert/strict';

const root = process.cwd();
const out = path.join(root, 'outputs', 'conversation_matching_20261202');
const readJson = async p => JSON.parse(await fs.readFile(path.join(root, p), 'utf8'));
const registry = await readJson('annotate_server/conversation_numbers.json');
const headers = ['rag', 'conversation_id', 'C_conversation_number', 'convos_conversation_number', 'C_run', 'convos_run', 'C_input_position_1based', 'convos_input_position_1based', 'C_storage', 'Failure_data_first_turn_incorrect', 'Failure_data_first_turn_score'];
const rows = [];
const summary = [];
for (const rag of ['HippoRag', 'Raptor', 'SelfRAG', 'Vector']) {
  const cRun = `C_${rag}_q3_32b`;
  const oldRun = `convos_${rag.toLowerCase()}_q3_32b`;
  const current = await readJson(`judge_run/runs/${cRun}/input.json`);
  const previous = await readJson(`judge_run/runs/${oldRun}/input.json`);
  const originals = (await readJson(`judge_run/runs/${cRun}/first_turn_original.json`)).records;
  const failures = await readJson(`Failure_data/${rag}.json`);
  const cIndex = new Map(current.map((r, i) => [r.id, i + 1]));
  const oldIndex = new Map(previous.map((r, i) => [r.id, i + 1]));
  const originalIndex = new Map(originals.map(r => [r.id, r]));
  const firstFailures = new Map(failures.filter(r => r.turn === 1 && r.judge_evaluation.label === 'incorrect').map(r => [r.id, r]));
  assert.equal(cIndex.size, current.length);
  assert.equal(oldIndex.size, previous.length);
  assert.deepEqual(new Set(originalIndex.keys()), new Set(firstFailures.keys()));
  for (const id of cIndex.keys()) assert(oldIndex.has(id), `${rag}: missing convos ID ${id}`);
  for (const id of originalIndex.keys()) {
    assert(oldIndex.has(id));
    assert.deepEqual(originalIndex.get(id).evaluation.turn_evaluations[0], firstFailures.get(id).judge_evaluation);
  }
  const sorted = [...oldIndex.keys()].sort((a,b) => Number(registry[a].slice(1)) - Number(registry[b].slice(1)));
  for (const id of sorted) {
    assert(registry[id]);
    const storage = cIndex.has(id) ? 'input.json' : originalIndex.has(id) ? 'first_turn_original.json' : 'not_present';
    rows.push([rag, id, storage === 'not_present' ? '' : registry[id], registry[id], cRun, oldRun, cIndex.get(id) ?? '', oldIndex.get(id), storage, firstFailures.has(id), firstFailures.get(id)?.judge_evaluation.scores.conditioned_score ?? '']);
  }
  const originalsOnly = originals.filter(r => !cIndex.has(r.id)).length;
  summary.push({rag, convos: previous.length, matched_C_input: current.length, matched_original_first_failure: originalsOnly, not_in_C: previous.length - current.length - originalsOnly});
}
const quote = v => '"' + String(v).replaceAll('"', '""') + '"';
const csv = [headers, ...rows].map(row => row.map(quote).join(',')).join('\r\n') + '\r\n';
await fs.mkdir(out, {recursive:true});
const filename = path.join(out, 'C_to_convos_conversation_mapping.csv');
await fs.writeFile(filename, '\ufeff' + csv, 'utf8');
assert.equal(rows.length, 328);
assert.equal(rows.filter(r => r[8] === 'input.json').length, 296);
assert.equal(rows.filter(r => r[8] === 'first_turn_original.json').length, 0);
console.log(JSON.stringify({filename, rows: rows.length, summary}, null, 2));
