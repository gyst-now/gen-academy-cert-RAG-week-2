"""Summarize final revision runs without conflating development and holdout data."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from evaluate_50 import summarize
ROOT=Path(__file__).resolve().parent


def validate(report,fixture):
    if len(report['cases'])!=2*len(fixture) or len({(r['id'],r['variant']) for r in report['cases']})!=2*len(fixture):
        raise ValueError('Every question must appear once in each arm')
    expected={c['id']:c for c in fixture}
    for row in report['cases']:
        case=expected[row['id']]
        if row['variant'] not in ('main','fact_coverage') or {key:row.get(key) for key in case}!=case:
            raise ValueError(f'Changed question or label: {row["id"]}')
    digest=hashlib.sha256(json.dumps(fixture,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    if report['suite_canonical_sha256']!=digest:raise ValueError('Fixture hash mismatch')


def paired(rows):
    index={(r['id'],r['variant']):r for r in rows}
    gains=[];losses=[]
    for (id,variant),baseline in index.items():
        if variant!='main' or baseline['expected_status']!='answered':continue
        candidate=index[id,'fact_coverage']
        if candidate['answer_complete'] and not baseline['answer_complete']:gains.append(id)
        if baseline['answer_complete'] and not candidate['answer_complete']:losses.append(id)
    return {'gains':gains,'losses':losses}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regression',type=Path,required=True)
    parser.add_argument('--validation',type=Path,required=True)
    parser.add_argument('--holdout',type=Path,nargs=2,required=True)
    parser.add_argument('--before-verifier',type=Path)
    parser.add_argument('--runtime-snapshot',type=Path,default=ROOT,
                        help='Exact runtime files used for the full comparison')
    parser.add_argument('--targeted-followup',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    reports=[json.loads(p.read_text(encoding='utf-8')) for p in [args.regression,args.validation,*args.holdout]]
    fixtures=[json.loads((ROOT/n).read_text(encoding='utf-8')) for n in ['eval_50.json','eval_validation_50.json','eval_holdout_15.json','eval_holdout_15.json']]
    for report,fixture in zip(reports,fixtures):validate(report,fixture)
    keys=('baseline_commit','snapshot_sha256','chat_model','embed_model','k','treatment_source_sha256')
    if any(any(report[k]!=reports[0][k] for k in keys) for report in reports):parser.error('Different code, corpus or models in final runs')
    for name,digest in reports[0]['treatment_source_sha256'].items():
        if hashlib.sha256((args.runtime_snapshot/name).read_bytes()).hexdigest()!=digest:parser.error(f'Runtime changed: {name}')
    result={'provenance':{k:reports[0][k] for k in keys},'runs':[],'failures':[]}
    names=['old_50_regression','validation_50_retest','holdout_15_pass_1','holdout_15_pass_2']
    additions=json.loads((ROOT/'eval_50_equivalents.json').read_text(encoding='utf-8'))['additions']
    for number,(name,report) in enumerate(zip(names,reports)):
        rows=report['cases']
        run={'suite':name,'summary':summarize(rows),'paired':paired(rows),
             'fully_supported':summarize([r for r in rows if r['expected_status']=='answered' and not r.get('expected_partial')]),
             'suite_sha256':report['suite_sha256'],'suite_canonical_sha256':report['suite_canonical_sha256']}
        if number==0:
            sensitivity=deepcopy(rows)
            for row in sensitivity:
                for group,ids in additions.get(row['id'],{}).items():row['evidence_groups'][group]=list(set(row['evidence_groups'][group])|set(ids))
            run['equivalent_source_sensitivity']=summarize(sensitivity)
        result['runs'].append(run)
        for row in rows:
            cited={s['id'] for s in row['cited']}
            missing=[label for label,ids in row.get('evidence_groups',{}).items() if cited.isdisjoint(ids)]
            problems=[]
            if not row['route_pass']:problems.append('response type')
            if row.get('clarification_pass') is False:problems.append('missing or repeated clarification field')
            if row.get('partial_pass') is False:problems.append('partial disclosure')
            if missing:problems.append('expected evidence missing')
            if row.get('source_fidelity') is False:problems.append('source fidelity')
            if row.get('error'):problems.append(row['error'])
            if problems:result['failures'].append({'suite':name,'id':row['id'],'variant':row['variant'],'problems':problems,'missing':missing,
                'coverage_check':row.get('coverage_check',[]),'cited_ids':[s['id'] for s in row['cited']],
                'expected_missing_in_candidate_pool':[label for label,ids in row.get('evidence_groups',{}).items()
                    if row.get('candidate_ids') is not None and set(ids).isdisjoint(row['candidate_ids'])]})
    holdout=result['runs'][2:]
    result['assessment']={'unmerged':True,
        'holdout_complete_supported_evidence':all(r['summary']['fact_coverage']['answer_complete']==9 for r in holdout),
        'holdout_clarification_all_pass':all(r['summary']['fact_coverage']['clarification_pass']==3 for r in holdout),
        'holdout_partial_disclosure_all_pass':all(r['summary']['fact_coverage']['partial_disclosure_pass']==2 for r in holdout),
        'source_fidelity_all_pass':all(r['summary']['fact_coverage']['source_fidelity_pass']==r['summary']['fact_coverage']['factual_answers'] for r in result['runs']),
        'holdout_p95_below_ten_seconds':all(r['summary']['fact_coverage']['p95_seconds']<10 for r in holdout),
        'holdout_no_complete_citation_losses':all(not r['paired']['losses'] for r in holdout)}
    if args.before_verifier:
        before=json.loads(args.before_verifier.read_text(encoding='utf-8'));validate(before,fixtures[1])
        result['before_verifier_development']={'source_hashes':before['treatment_source_sha256'],'summary':summarize(before['cases']),
            'note':'Fresh for b5ef676, then used as development data for verifier and repeated-reason fixes.'}
    if args.targeted_followup:
        followup=json.loads(args.targeted_followup.read_text(encoding='utf-8'))
        result['targeted_followup']={'summary':summarize(followup['cases']),
            'source_hashes':followup['treatment_source_sha256'],
            'note':'Separate post-comparison V17 guard check. Not included in the 260-run totals. Routing fixed; caregiver evidence still incomplete.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({'assessment':result['assessment'],'runs':[{k:v for k,v in r.items() if k not in ('fully_supported','equivalent_source_sensitivity')} for r in result['runs']]},indent=2))


if __name__=='__main__':main()
