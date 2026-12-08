"""Strict output shapes for the shared-fact engine; no case-specific labels."""

def obj(properties):
    return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}


def array(items): return {'type':'array','items':items}
def string(): return {'type':'string'}
def nullable(): return {'type':['string','null']}
def enum(values): return {'type':'string','enum':list(values)}
def ref(keys): return enum(keys) if keys else string()
def schema(name,value): return {'name':name,'strict':True,'schema':value}


def facts_schema(refs):
    return schema('essential_facts',obj({'facts':array(obj({
        'fact_id':string(),'requirement':string(),
        'source_status':enum(['supported','no_source_support','unknown']),
        'expected_answer':nullable(),'supporting_text':nullable(),
        'source_refs':dict(array(ref(refs)), **({'minItems':1} if refs else {})), 'reason':string()}))}))


def trace_schema(ids,refs):
    properties={'fact_id':enum(ids) if ids else string()}
    for name,prefixes in [('indexed',('I:',)),('retrieval',('R:',)),('generator',('G:','H:'))]:
        keys=[k for k in refs if k.startswith(prefixes)]
        properties[name]=obj({'status':enum(['present','missing','unknown']), 'reason':string(),
            'matches':array(obj({'ref':ref(keys),'quote':string()}))})
    return schema('fact_stage_trace',obj({'traces':array(obj(properties))}))


def _support_ref(keys):
    return dict(keys) if isinstance(keys, dict) and set(keys) == {'$ref'} else ref(keys)


def sufficient_set_schema(refs, components, *, map_set_ids=None):
    """AND within each set; alternatives are separate sets. Text is always cited."""
    properties = {
        'set_id': string(),
        # Selecting an immutable catalog record restores its exact text in Python.
        'passages': array(obj({'ref': _support_ref(refs), 'contribution': string()})),
        'component_support': array(obj({'component_id': ref(components),
            'passage_refs': array(_support_ref(refs)), 'justification': string()})),
        'qualifier_support': obj({q: obj({'passage_refs': array(_support_ref(refs)), 'justification': string()})
            for q in ['entity','timeframe','relationship','quantity','other']}),
        'sufficiency_justification': string(), 'minimality_justification': string(),
    }
    if isinstance(components, dict) and components:
        properties['component_support'] = obj({ident: obj({
            'passage_refs': array(_support_ref(refs)),
            'justification': dict(string(), description='Explain evidence for: '+description),
        }) for ident, description in components.items()})
    if map_set_ids is not None:
        properties['based_on_support_set_ids'] = array(ref(map_set_ids))
    return obj(properties)


def support_map_schema(refs):
    qualifiers = obj({key: nullable() for key in ['entity','timeframe','relationship','quantity','other']})
    result = schema('essential_support_map_v4', obj({
        'resolved_question': string(),
        'scope_resolution': obj({'status': enum(['resolved','unresolved']), 'reason': string(),
            'history_turn_indices': array({'type':'integer','minimum':0})}),
        'facts': array(obj({'fact_id': string(), 'requirement': string(), 'essential_reason': string(),
            'expected_answer': nullable(), 'qualifiers': qualifiers,
            'components': array(obj({'component_id': string(), 'description': string()})),
            'support_sets': array(sufficient_set_schema({'$ref':'#/$defs/passage_ref'}, [])), 'unresolved_reason': nullable()})),
        'excluded_details': array(obj({'detail': string(),
            'classification': enum(['optional','redundant','ambiguous']), 'reason': string(),
            'merged_into_fact_id': nullable()})),
    }))
    result['schema']['$defs'] = {'passage_ref': ref(refs)}
    return result


def support_trace_schema(facts, refs):
    # One schema per aspect binds proof IDs to that aspect's actual components.
    properties, definitions = {}, {}
    for fact in facts['facts']:
        stages = {}
        components = {c['component_id']:c['description'] for c in fact['components']}
        map_sets = [s['set_id'] for s in fact['support_sets'] if not s.get('validation_errors')]
        for name, prefixes in [('indexed', ('I:',)), ('retrieval', ('R:',)), ('generator', ('G:','H:'))]:
            definitions[name+'_ref'] = ref([key for key in refs if key.startswith(prefixes)])
            keys = {'$ref':'#/$defs/'+name+'_ref'}
            stages[name] = obj({'status': enum(['present','partial','missing','unresolved']),
                'support_sets': array(sufficient_set_schema(keys, components, map_set_ids=map_sets)),
                'partial_evidence': array(obj({'ref': _support_ref(keys),
                    'contribution': string(), 'component_ids': array(ref(components))})),
                'inspected_refs': array(_support_ref(keys)), 'reason': string(), 'unresolved_reason': nullable()})
        properties[fact['fact_id']] = obj(stages)
    result = schema('essential_support_trace_v4', obj({'traces': obj(properties)}))
    result['schema']['$defs'] = definitions
    return result


def checks_schema(codes,refs):
    return obj({code:obj({'status':enum(['defect','no_defect','unknown']),'reason':string(),
        'evidence':array(ref(refs))}) for code in codes})


def stage_schema(codes,refs):
    return schema('stage_checks',obj({'checks':checks_schema(codes,refs)}))


def answer_sources_schema(refs, passages=None, tokens=None, *, require_fidelity=False):
    match = ref(passages) if passages is not None else obj({'ref':ref(refs),'quote':string()})
    span = ({'answer_start_token': ref(tokens), 'answer_end_token': ref(tokens)} if tokens is not None else
            {'answer_quote':string(), 'occurrence':{'type':'integer','minimum':0}})
    result = schema('answer_source_mapping', obj({'claims':array(obj({
        'claim_id':string(), **span,
        'claim':string(), 'source_status':enum(['matched','contradicted','not_found','unknown']),
        'source_matches':array(match), 'contradicting_matches':array(match),
        'inspected_refs':array(ref(refs)), 'reason':string()})), 'reason':string()}))
    if require_fidelity:
        item=result['schema']['properties']['claims']['items']
        item['properties'].update(answer_entailment=enum(['entailed','not_entailed','unresolved']),
            answer_entailment_reason=string(),numeric_resolutions=array(obj({
                'claim_value':string(),'answer_basis_quote':string(),'derivation':string()})))
        item['required']=list(item['properties'])
    return result


def generation_schema(ids,refs,answer,provenance=None,passages=None,*,require_relationships=False,scope_doc_ids=(),phase2=False,e10_conversion_guard=False):
    claim = obj({'answer_quote':string(),'fact_ids':array(enum(ids) if ids else string()),
        'relation':enum(['supported','unsupported','misapplied','unknown']),
        'source_matches':array(obj({'ref':ref([k for k in refs if k!='answer']),'quote':string()})),
        'mismatch':nullable(),'reason':string()})
    if provenance is not None:
        # A failed claim must not prevent assessment of other validated claims.
        from error_classification.evidence_staged_method.evidence.answer_provenance import valid_source_claims
        # Legacy callers can supply claim IDs alone when inspecting this schema.
        mapped = valid_source_claims(provenance) if 'status' in provenance else provenance['claims']
        claim = obj({'claim_id':ref([c['claim_id'] for c in mapped]),
            'fact_ids':array(enum(ids) if ids else string()),
            'application':enum(['correct','misapplied','unknown']),
            'question_relation':enum(['answers_request','different_need','background','unknown']),
            'counterevidence':array(ref(passages or {})),
            'comparison':obj({
                'source_meaning':nullable(), 'answer_meaning':string(),
                'source_passages':array(ref(passages or {})),
                'verdict':enum(['equivalent','changed','not_established','uncertain']),
                'changed_dimensions':array(enum(['entity','time','event','measure','relationship','negation','quantity','modality'])),
                'explanation':string()}),
            'mismatch':nullable(), 'question_mismatch':nullable(), 'reason':string()})
        if require_relationships:
            comparison=claim['properties']['comparison']['properties']
            edge={'subject':nullable(),'relation':string(),'object':nullable(),'time':nullable()}
            comparison.update(requested_relationship=string(),
                target_scope_doc_ids=array(ref(scope_doc_ids)),
                answer_relation=obj(dict(edge)),
                source_relations=array(obj(dict(edge,passages=array(ref(passages or {}))))),
                question_premise_quote=nullable())
            comparison['verdict']=enum(['equivalent','changed','not_established','uncertain','question_premise'])
            claim['properties']['comparison']['required']=list(comparison)
    if phase2:
        claim['properties'].update(evidence_roles=array(obj({'claim_id':string(),
            'passage_id':ref(passages or {}),
            'role':enum(['supports','contradicts','misinterpreted_source','related_context','insufficient']),
            'justification':string()})), component_ids=array(string()), fabrication=obj({
            'basis':enum(['invented_specific_detail','source_absence_only','uncertain','not_applicable']),
            'new_detail_quote':nullable(), 'justification':string(),
            'alternatives_considered':string()}))
        claim['properties']['semantic_reassessment']=obj({'previous_verdict':nullable(),
            'reason':nullable(),'new_passage_ids':array(ref(passages or {}))})
        claim['properties']['meaning_change']={'anyOf':[{'type':'null'},obj({
            'passage_id':ref(passages or {}),'source_proposition':string(),
            'answer_interpretation':string(),'demonstrated_change':string()})]}
        claim['properties']['assertion_scope']=obj({
            'assessed_assertion':ref([c.get('claim','') for c in mapped]) if provenance is not None else string(),
            'only_this_assertion':{'type':'boolean'},'explanation':string()})
        claim['required']=list(claim['properties'])
    if e10_conversion_guard and not phase2:
        claim['properties']['fabrication'] = obj({
            'basis':enum(['invented_specific_detail','source_absence_only','uncertain','not_applicable']),
            'new_detail_quote':nullable(), 'justification':string(), 'alternatives_considered':string()})
        claim['required'] = list(claim['properties'])
    result = schema('generation_checks',obj({
        'requirements':array(obj({'fact_id':enum(ids) if ids else string(),
            'response_behavior':enum(['answered','abstained','partial_with_limitation','not_addressed','unknown']),
            'acknowledged_limitation':{'type':'boolean'},
            'answer_assertion':{'type':['string','null'],'enum':[answer,None]},'limitation_quote':nullable()})),
        'claims':array(claim),
        'omissions':array(obj({'fact_id':enum(ids) if ids else string(),'reason':string()})),
        'findings':array(obj({'code':enum(['E11','E15','E16'] if provenance is not None else ['E11','E14','E15','E16']),
            'reason':string(),'evidence':dict(array(ref(refs)),minItems=1)})),
        'primary_failure':{'type':['string','null'],'enum':[None]+[f'E{i}' for i in range(10,17)]},
        'reason':string()}))
    if phase2:
        extra=result['schema']['properties']['findings']['items']
        extra['properties']['status']=enum(['defect','no_defect','unknown'])
        extra['required']=list(extra['properties'])
        result['schema']['properties']['aspect_coverage']=array(obj({
            'fact_id':ref(ids), 'components':array(obj({
                'component_id':string(), 'requirement':string(), 'essential_reason':string(),
                'state':enum(['covered','partial','incorrect','omitted','unresolved']),
                'claim_ids':array(ref([c['claim_id'] for c in mapped]) if provenance is not None else string()),
                'missing_information':nullable(),
                'generator_support_status':enum(['sufficient','partial','absent','unresolved']),
                'generator_support':array(obj({'passage_id':ref(passages or {}),'contribution':string()})),
                'support_justification':string(), 'reason':string()}))}))
        omissions=result['schema']['properties']['omissions']['items']
        omissions['properties']['component_id']=string()
        omissions['required']=list(omissions['properties'])
        result['schema']['required']=list(result['schema']['properties'])
        component=result['schema']['properties']['aspect_coverage']['items']['properties']['components']['items']
        component['properties'].update(qualifier_checks=obj({d:enum(['preserved','missing','incorrect','unresolved','not_required'])
                for d in ['entity','timeframe','relationship','quantity','units']}),
            required_answer_form=enum(['exact_count','exact_quantity','qualified_fact','summary']),
            answer_form=enum(['exact','lower_bound','upper_bound','vague','examples','none','other','unresolved']),
            exact_count_support={'anyOf':[{'type':'null'},obj({'kind':enum(['explicit_total','enumeration','unresolved']),
                'total':{'type':['integer','null'],'minimum':0},'total_passage_id':nullable(),
                'items':array(obj({'description':string(),'passage_ids':array(ref(passages or {}))})),
                'scope_justification':string()})]})
        component['required']=list(component['properties'])
    return result


def primary_schema(codes, ids, refs, tokens=None):
    """Only existing findings may be selected; unresolved attribution is valid."""
    if tokens is not None:
        boundary = {'type': ['string', 'null'], 'enum': [None] + list(tokens)}
        return schema('cross_stage_primary_ids', obj({
            'primary_failure': {'type': ['string', 'null'], 'enum': [None] + list(codes)},
            'reason': string(), 'answer_start_token': dict(boundary), 'answer_end_token': dict(boundary),
            'fact_ids': array(enum(ids) if ids else string()),
            'evidence_refs': array(ref(refs)),
        }))
    return schema('cross_stage_primary', obj({
        'primary_failure': {'type': ['string', 'null'], 'enum': [None] + list(codes)},
        'reason': string(),
        'answer_quote': nullable(),
        'fact_ids': array(enum(ids) if ids else string()),
        'evidence': array(obj({'ref': ref(refs), 'quote': nullable()})),
    }))
