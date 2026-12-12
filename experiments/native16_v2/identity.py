"""Offline corpus/lineage identity adapter. Never imports annotations or calls a model."""
from pathlib import Path
import copy
import hashlib
import json
import zipfile

POLICY='verified_corpus_document_bounds_v2'
normal=lambda text:' '.join(text.replace('\x00',' ').split())
digest=lambda text:hashlib.sha256(text.encode()).hexdigest()

class CorpusLookup:
    def __init__(self,root,needed):
        self.passages={};self.documents=set();self.fingerprints={}
        for domain,ids in needed.items():
            path=Path(root)/'passage_level'/f'{domain}.jsonl';hasher=hashlib.sha256()
            wanted=set()
            for line in path.open('rb'):
                hasher.update(line);row=json.loads(line);pid=str(row.get('_id',row.get('id')))
                if pid not in ids:continue
                parts=pid.rsplit('-',2)
                if len(parts)!=3 or not all(p.isdecimal() for p in parts[1:]):continue
                self.passages[(domain,pid)]={'doc_id':parts[0],'text':row['text']};wanted.add(parts[0])
            self.fingerprints[str(path)]=hasher.hexdigest()
            archive=Path(root)/'document_level'/f'{domain}.jsonl.zip'
            self.fingerprints[str(archive)]=hashlib.sha256(archive.read_bytes()).hexdigest()
            with zipfile.ZipFile(archive) as zipped:
                names=[n for n in zipped.namelist() if n.endswith('.jsonl')]
                if len(names)!=1:raise ValueError('Ambiguous document archive')
                with zipped.open(names[0]) as stream:
                    for line in stream:
                        row=json.loads(line);did=str(row.get('document_id',row.get('_id',row.get('id'))))
                        if did in wanted:self.documents.add((domain,did))

    def document(self,domain,pid):
        passage=self.passages.get((domain,pid))
        if not passage or (domain,passage['doc_id']) not in self.documents:return None
        return passage['doc_id']

def original_summaries(path):
    """Index original provenance by case identity AND node, not node number alone."""
    result={}
    for line in Path(path).open():
        if not line.strip():continue
        row=json.loads(line)
        for p in row.get('original_retrieved_candidates') or []:
            pid=str(p.get('id',p.get('chunk_id')))
            if pid.startswith('raptor:summary:'):
                result[(str(row['id']),int(row['turn']),pid)]=p
    return result

def required_ids(cases,bases,summaries):
    needed={}
    for meta,base in zip(cases,bases):
        ids=needed.setdefault(meta['domain'],set())
        for field in ('reference_passages','retrieved_candidates','generation_context'):
            for p in base.get(field) or []:
                ids.add(p['chunk_id'])
                source=summaries.get((meta['conversation_id'],meta['original_turn'],p['chunk_id']))
                if source:ids.update(source.get('source_passage_ids') or [])
    return needed

def enrich_case(base,meta,lookup,summaries):
    case=copy.deepcopy(base);proof={};reference_verified=True
    for field in ('reference_passages','retrieved_candidates','generation_context'):
        if case.get(field) is None:continue
        evidence=[]
        for p in case[field]:
            pid=p['chunk_id'];domain=meta['domain'];known=lookup.passages.get((domain,pid))
            did=lookup.document(domain,pid)
            if known and did and normal(known['text'])==normal(p['text']):
                p['doc_id']=did
                bounds={'verified':True,'kind':'literal_corpus_passage','certain_doc_ids':[did],
                    'possible_doc_ids':[did],'upper_bound_complete':True}
            else:
                source=summaries.get((meta['conversation_id'],meta['original_turn'],pid))
                leaves=(source or {}).get('source_passage_ids') or []
                docs=[lookup.document(domain,leaf) for leaf in leaves]
                if (source and leaves and all(docs)
                        and normal(source['text'])==normal(p['text'])):
                    bounds={'verified':True,'kind':'original_summary_lineage','certain_doc_ids':[],
                        'possible_doc_ids':sorted(set(docs)),'upper_bound_complete':True,
                        'source_passage_ids':list(leaves),'summary_text_sha256':digest(p['text'])}
                else:
                    bounds={'verified':False,'kind':'unverified','certain_doc_ids':[],
                        'possible_doc_ids':[],'upper_bound_complete':False}
            p['document_identity_bounds']=bounds
            evidence.append({'chunk_id':pid,'bounds':bounds,'saved_text_sha256':digest(p['text'])})
            if field=='reference_passages' and (not bounds['verified'] or bounds['kind']!='literal_corpus_passage'):
                reference_verified=False
        proof[field]=evidence
    refs=case.get('reference_passages') or []
    reference_verified=reference_verified and bool(refs)
    # Never use a verified subset of an incomplete reference set as the full set.
    case['gold_source_documents']=([{'doc_id':did} for did in sorted({p['doc_id'] for p in refs})]
        if reference_verified else None)
    case['pipeline_metadata']['document_membership_enrichment']={
        'policy':POLICY,'reference_passages_verified':reference_verified,
        'summary_policy':'Descendant documents are a possible-membership upper bound, not guaranteed preserved facts.',
        'evidence_proof_sha256':digest(json.dumps(proof,sort_keys=True)),
        'gold_failure_labels_used':False}
    return case,proof
