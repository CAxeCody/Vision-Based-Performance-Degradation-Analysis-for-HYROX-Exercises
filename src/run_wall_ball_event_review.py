"""Prepare/review observable Wall Ball events without changing shared outputs."""
import argparse
from pathlib import Path
from hyrox.aqa.event_workflow import prepare_review,execute_review


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    prepare=sub.add_parser('prepare',help='Freeze matched source windows and a blind annotation page; no model run')
    for name in ('analysis-dir','video','review-config'):
        prepare.add_argument('--'+name,required=True,type=Path)
    prepare.add_argument('--source-group-id',required=True)
    prepare.add_argument('--split',required=True,choices=['development','development_teaching','prospective_evaluation'])
    prepare.add_argument('--output-root',type=Path,default=Path('outputs/wall_ball_event_review'))
    prepare.add_argument('--rep-ids',type=int,nargs='+')
    prepare.add_argument('--reference-rep',type=int)
    prepare.add_argument('--limit',type=int,default=3)
    prepare.add_argument('--source-map',type=Path)
    run=sub.add_parser('compare',help='Run explicitly selected local-model arms over frozen cases')
    run.add_argument('--prepared-dir',required=True,type=Path)
    run.add_argument('--model',default='qwen3-vl:4b-instruct')
    run.add_argument('--endpoint',default='http://127.0.0.1:11434')
    run.add_argument('--methods',nargs='+',default=['v2_sparse','events_sparse','events_dense'],
        choices=['v2_sparse','events_sparse','events_dense'])
    run.add_argument('--annotations',type=Path,help='Attributed human event labels, optional; blank/assistant labels do not produce accuracy')
    args=vars(p.parse_args(argv));command=args.pop('command')
    result=prepare_review(**args) if command=='prepare' else execute_review(**args)
    print(result,flush=True)
    return result


if __name__=='__main__':main()
