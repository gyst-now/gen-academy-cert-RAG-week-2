"""Paired 50-question comparison through the real route/retrieve/respond graph.

No database writes. Pass --baseline to an unchanged checkout of main and use the
same --env and --snapshot for every treatment. Saves after every request.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

from dotenv import load_dotenv


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summarize(rows):
    summaries = {}
    for variant in sorted({r['variant'] for r in rows}):
        selected = [r for r in rows if r['variant'] == variant]
        evidence = [r for r in selected if r['expected_status'] == 'answered']
        times = sorted(r['elapsed_seconds'] for r in selected)
        def group_score(row, key):
            ids = {x['id'] for x in row.get(key, [])}
            groups = row['evidence_groups']
            hits = [not ids.isdisjoint(accepted) for accepted in groups.values()]
            return mean(hits), all(hits)
        for row in evidence:
            row['evidence_recall'], row['evidence_complete'] = group_score(row, 'retrieved')
            row['citation_coverage'], row['answer_complete'] = group_score(row, 'cited')
        summaries[variant] = dict(
            questions=len(selected), answerable=len(evidence),
            route_pass=sum(r.get('route_pass',False) for r in selected),
            evidence_recall=mean(r['evidence_recall'] for r in evidence) if evidence else None,
            evidence_complete=sum(r['evidence_complete'] for r in evidence),
            citation_coverage=mean(r['citation_coverage'] for r in evidence) if evidence else None,
            answer_complete=sum(r['answer_complete'] for r in evidence),
            source_fidelity_pass=sum(r.get('source_fidelity') is True for r in selected),
            factual_answers=sum(r.get('response',{}).get('status')=='answered' for r in selected),
            clarification_pass=sum(r.get('clarification_pass') is True for r in selected),
            clarification_cases=sum('required_fields' in r for r in selected),
            errors=sum('error' in r for r in selected),
            mean_seconds=mean(times), max_seconds=max(times), p95_seconds=times[max(0, int(.95*len(times)+.999)-1)],
            splits=sum(bool(r.get('subqueries')) for r in selected),
            mean_model_calls=mean(r.get('model_calls',0) for r in selected),
            partial_disclosure_pass=sum(r.get('partial_pass') is True for r in selected),
            partial_disclosure_cases=sum('expected_partial' in r for r in selected),
            mean_input_tokens=mean(r.get('input_tokens',0) for r in selected),
            mean_output_tokens=mean(r.get('output_tokens',0) for r in selected),
        )
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env',type=Path,required=True)
    parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--ids',nargs='*')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--order-offset',type=int,default=0)
    parser.add_argument('--suite',type=Path,default=Path(__file__).with_name('eval_50.json'))
    parser.add_argument('--variants',nargs='+',default=['main','hybrid_split','dense_split'])
    args=parser.parse_args()
    load_dotenv(args.env)
    os.environ['POLICY_STORE']='supabase'
    os.environ['POLICY_RERANK']='0'
    import rag
    baseline=load_module('main_baseline_rag',args.baseline/'rag.py')
    available={'main':(baseline,'hybrid'),'hybrid_split':(rag,'hybrid_split'),
               'dense_split':(rag,'dense_split'),'fact_coverage':(rag,'fact_coverage')}
    if not set(args.variants)<=available.keys() or len(set(args.variants))!=len(args.variants):
        parser.error('Unknown or duplicate evaluation variant')
    variants={name:available[name] for name in args.variants}
    cases_path=args.suite
    cases=json.loads(cases_path.read_text(encoding='utf-8'))
    if args.ids: cases=[c for c in cases if c['id'] in args.ids]
    snapshot=json.loads(args.snapshot.read_text(encoding='utf-8'))
    by_id={c['id']:c for c in snapshot}
    report=dict(started_utc=datetime.now(timezone.utc).isoformat(),
                baseline_commit='6ef0e7b84daea4f514f0dfd7faf127e0d1347287',
                suite_sha256=hashlib.sha256(cases_path.read_bytes()).hexdigest(),
                snapshot_sha256=hashlib.sha256(args.snapshot.read_bytes()).hexdigest(),
                k=5,chat_model=os.environ['CHAT_MODEL'],embed_model=os.environ['EMBED_MODEL'],
                order_offset=args.order_offset,
                variants=args.variants,
                suite_canonical_sha256=hashlib.sha256(json.dumps(json.loads(cases_path.read_text(encoding='utf-8')),sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
                treatment_source_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                         for name in ('rag.py','evidence.py','clarification.py')},
                timing='Sequential in-process graph calls, rotated variant order; includes model and database networking; excludes HTTP app transport and cold startup.',cases=[])
    if args.resume and args.output.exists():
        previous=json.loads(args.output.read_text(encoding='utf-8'))
        for key in ('baseline_commit','suite_sha256','snapshot_sha256','chat_model','embed_model','order_offset','variants','treatment_source_sha256'):
            if previous.get(key,0 if key=='order_offset' else None)!=report[key]:
                parser.error(f'Resume provenance mismatch: {key}')
        report=previous
    done={(r['id'],r['variant']) for r in report['cases']}
    for position,case in enumerate(cases):
        names=list(variants)
        offset=(position+args.order_offset)%len(names)
        names=names[offset:]+names[:offset]
        for name in names:
            if (case['id'],name) in done: continue
            module,variant=variants[name]
            os.environ['POLICY_RETRIEVAL_VARIANT']=variant
            row={**case,'variant':name,'subqueries':[],'model_calls':0,'input_tokens':0,'output_tokens':0}
            original_subqueries=module.subqueries
            original_model=module.chat_model
            class CountingModel:
                def invoke(self,messages):
                    row['model_calls']+=1
                    reply=original_model().invoke(messages)
                    usage=getattr(reply,'usage_metadata',None) or {}
                    row['input_tokens']+=usage.get('input_tokens',0)
                    row['output_tokens']+=usage.get('output_tokens',0)
                    return reply
            def capture(query):
                parts=original_subqueries(query)
                row['subqueries']=parts
                return parts
            module.subqueries=capture
            module.chat_model=lambda: CountingModel()
            start=perf_counter()
            try:
                result=module.chat_graph.invoke({k:case[k] for k in ('question','previous_question') if k in case})
                response=result['response']
                row.update(response=response,routing=result['routing'].model_dump(),
                           retrieved=[{'id':d.id,'source':d.metadata['source'],'section':d.metadata['section']} for d in result.get('documents',[])],cited=response['sources'])
                for key in ('coverage_check','candidate_count','candidate_ids','evidence_queries','selection_invalid','clarification_context'):
                    if key in result:row[key]=result[key]
                row['route_pass']=response['status']==case['expected_status']
                if 'expected_partial' in case:
                    row['partial_pass']=(response['status']=='answered' and ('do not verify the remaining part' in response['answer'])==case['expected_partial'])
                if 'required_fields' in case:
                    missing=set(result['routing'].missing_details)
                    row['clarification_pass']=(response['status']=='clarify' and set(case['required_fields'])<=missing and missing.isdisjoint(case.get('forbidden_fields',[])))
                    text=response['answer'].casefold()
                    row['clarification_pass'] = row['clarification_pass'] and all(term.casefold() in text for term in case.get('clarification_contains',[])) and not any(term.casefold() in text for term in case.get('clarification_excludes',[]))
                if response['status']=='answered':
                    sources=response['sources']
                    exact=all(s['id'] in by_id and s['excerpt']==by_id[s['id']]['content'] and s['url']==by_id[s['id']]['metadata']['url'] for s in sources)
                    expected='\n\n'.join(f"{s['title']} — {s['section']} (scope: {s['scope']})\n"+s['excerpt'] for s in sources)
                    suffix='\n\nThe available handbook passages do not verify the remaining part of your question.'
                    row['source_fidelity']=bool(sources) and exact and response['answer'] in (expected,expected+suffix)
            except Exception as exc:
                # Exception types only: provider URLs/headers may contain credentials.
                row['error']=type(exc).__name__
                row['route_pass']=False
                row['retrieved']=[]
                row['cited']=[]
            finally:
                module.subqueries=original_subqueries
                module.chat_model=original_model
            row['elapsed_seconds']=perf_counter()-start
            report['cases'].append(row)
            report['summary']=summarize(report['cases'])
            report['updated_utc']=datetime.now(timezone.utc).isoformat()
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
            print(case['id'],name,row.get('response',{}).get('status',row.get('error')),round(row['elapsed_seconds'],2),flush=True)
    print(json.dumps(report['summary'],indent=2),flush=True)


if __name__=='__main__': main()
