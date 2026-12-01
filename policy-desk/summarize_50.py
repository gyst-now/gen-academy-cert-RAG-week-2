"""Recompute comparison metrics and export a reviewable per-question CSV."""
import argparse
import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from evaluate_50 import summarize


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path,nargs='+')
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    reports=[json.loads(p.read_text(encoding='utf-8')) for p in args.runs]
    provenance=('baseline_commit','snapshot_sha256','chat_model','embed_model','k')
    if any(any(r[key]!=reports[0][key] for key in provenance) for r in reports):
        parser.error('Runs have different provenance')
    summary={'provenance':{k:reports[0][k] for k in provenance},'runs':[]}
    fixture=json.loads(Path(__file__).with_name('eval_50.json').read_text(encoding='utf-8'))
    fixture_by_id={c['id']:c for c in fixture}
    for report in reports:
        for row in report['cases']:
            expected=fixture_by_id[row['id']]
            if {key:row.get(key) for key in expected}!=expected:
                parser.error(f'Question or label changed: {row["id"]}')
    # The file was normalized from CRLF to LF after pass 1 began. Retain both
    # byte hashes and require exact parsed fixture equality for every record.
    summary['provenance']['suite_bytes_sha256_by_run']=[r['suite_sha256'] for r in reports]
    summary['provenance']['suite_canonical_sha256']=hashlib.sha256(json.dumps(fixture,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    equivalents=json.loads(Path(__file__).with_name('eval_50_equivalents.json').read_text(encoding='utf-8'))['additions']
    exports=[]
    for number,report in enumerate(reports,1):
        rows=report['cases']
        if len(rows)!=150 or len({(r['id'],r['variant']) for r in rows})!=150:
            parser.error('Each run must contain all 50 questions for all three arms')
        run={'run':number,'overall':summarize(rows),'partitions':{},'paired':{}}
        sensitivity=deepcopy(rows)
        for row in sensitivity:
            for group,ids in equivalents.get(row['id'],{}).items():
                if group not in row['evidence_groups']:
                    parser.error(f'Unknown evidence group in sensitivity labels: {row["id"]}/{group}')
                row['evidence_groups'][group]=list(set(row['evidence_groups'][group])|set(ids))
        run['equivalent_source_sensitivity']=summarize(sensitivity)
        run['new_equivalent_source_sensitivity']=summarize([r for r in sensitivity if r['partition']=='new'])
        for partition in sorted({r['partition'] for r in rows}):
            run['partitions'][partition]=summarize([r for r in rows if r['partition']==partition])
        indexed={(r['id'],r['variant']):r for r in rows}
        for variant in ('hybrid_split','dense_split'):
            wins=[]; losses=[]
            for (id,name),baseline in indexed.items():
                if name!='main' or baseline['expected_status']!='answered':continue
                treatment=indexed[id,variant]
                if treatment['answer_complete'] and not baseline['answer_complete']:wins.append(id)
                if baseline['answer_complete'] and not treatment['answer_complete']:losses.append(id)
            run['paired'][variant]={'citation_completeness_gains':wins,'citation_completeness_losses':losses}
        summary['runs'].append(run)
        for row in rows:
            cited={s['id'] for s in row.get('cited',[])}
            missing=[name for name,accepted in row.get('evidence_groups',{}).items() if cited.isdisjoint(accepted)]
            exports.append(dict(run=number,id=row['id'],partition=row['partition'],variant=row['variant'],
                                question=row['question'],previous_question=row.get('previous_question',''),
                                expected_status=row['expected_status'],actual_status=row.get('response',{}).get('status',row.get('error')),
                                route_pass=row['route_pass'],clarification_pass=row.get('clarification_pass'),
                                evidence_recall=row.get('evidence_recall'),evidence_complete=row.get('evidence_complete'),
                                citation_coverage=row.get('citation_coverage'),complete_expected_citations=row.get('answer_complete'),
                                source_fidelity=row.get('source_fidelity'),seconds=round(row['elapsed_seconds'],3),
                                model_calls=row['model_calls'],subqueries=json.dumps(row['subqueries'],ensure_ascii=False),
                                missing_evidence='; '.join(missing),retrieved_ids='; '.join(d['id'] for d in row['retrieved']),
                                cited_ids='; '.join(d['id'] for d in row['cited']),answer=row.get('response',{}).get('answer','')))
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/'comparison-summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    with (args.output_dir/'question-comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(exports[0]));writer.writeheader();writer.writerows(exports)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
