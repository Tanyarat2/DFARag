"""Shared dataset/run discovery and reviewer identities."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEGACY_RUNS = {"Vector": "convos_vector_q3_32b", "HippoRag": "convos_hipporag_q3_32b",
               "Raptor": "convos_raptor_q3_32b", "SelfRAG": "convos_selfrag_q3_32b"}
RUNS = {method: f"C_{method}_q3_32b" for method in LEGACY_RUNS}
CONVERSATION_RUNS = {method: f"Conversation_{method}" for method in ('HippoRag', 'Raptor')}
RAG_RUNS = {name: name for name in ('Vector', 'HippoRag', 'Raptor')}
RAG_N_RUNS = {name: name for name in ('Vector_N', 'HippoRag_N', 'Raptor_N', 'SelfRAG_N')}
ANNOTATORS = ("PS", "KH", "WN")
DEFAULT_DATASET = 'RAG'
DATASETS = ('RAG', 'RAG_N', 'C_', 'convos_', 'Conversation_')


def archived_run(name):
    normalized = name.casefold()
    return name.startswith(('_', '.')) or '_backup_' in normalized or '_before_' in normalized


def dataset_for_run(name):
    """Keep navigation in the run's own dataset, including future named RAGs."""
    if name.startswith('C_'):
        return 'C_'
    if name.startswith('convos_'):
        return 'convos_'
    if name.startswith('Conversation_'):
        return 'Conversation_'
    if name.endswith('_N'):
        return 'RAG_N'
    return DEFAULT_DATASET


def runs_for_dataset(dataset='C_', runs_dir=None):
    if dataset == 'C_':
        return RUNS
    if dataset == 'convos_':
        return LEGACY_RUNS
    if dataset == 'Conversation_':
        return CONVERSATION_RUNS
    if dataset in ('RAG', 'RAG_N'):
        if runs_dir is None:
            return RAG_N_RUNS if dataset == 'RAG_N' else RAG_RUNS
        runs_dir = Path(runs_dir)
        reserved = set(RUNS.values()) | set(LEGACY_RUNS.values()) | set(CONVERSATION_RUNS.values())
        found = {}
        if not runs_dir.is_dir():
            return found
        for folder in sorted(runs_dir.iterdir(), key=lambda path: path.name.casefold()):
            family_name = folder.name.casefold()
            if (not folder.is_dir() or folder.name in reserved or archived_run(folder.name) or
                    family_name.startswith(('c_', 'convos_', 'conversation_'))):
                continue
            if folder.name.endswith('_N') != (dataset == 'RAG_N'):
                continue
            if not ((folder / 'input.json').is_file() or any(folder.glob('out.mtrag*.json'))):
                continue
            rag_name = folder.name if folder.name in RAG_N_RUNS or folder.name == 'Raptor' else None
            input_path = folder / 'input.json'
            if input_path.is_file():
                try:
                    sample = json.loads(input_path.read_text(encoding='utf-8-sig'))
                    first = sample[0] if isinstance(sample, list) and sample else {}
                    metadata = first.get('metadata', {}) if isinstance(first, dict) else {}
                    rag_name = rag_name or metadata.get('rag')
                except (OSError, ValueError, TypeError):
                    pass
            if not rag_name and 'rag' not in folder.name.casefold():
                continue
            # The run folder remains the stable key used by saved annotations;
            # its folder name is also the method label shown in both pages.
            found[folder.name] = folder.name
        return found
    raise ValueError('Choose dataset C_, convos_, Conversation_, RAG or RAG_N.')
