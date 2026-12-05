"""Run a frozen feedback request on a local Ollama model. Never uploads to cloud."""
import argparse
from pathlib import Path
from hyrox.feedback.local_model import run_local
from hyrox.feedback.report import comparison_report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--condition',choices=('evidence_only','video_only','video_plus_evidence','all'),default='all')
    p.add_argument('--model',default='qwen3-vl:4b-instruct')
    p.add_argument('--endpoint',default='http://127.0.0.1:11434')
    p.add_argument('--seed',type=int,default=5810)
    args=p.parse_args(argv)
    outputs=[]
    for condition in ('evidence_only','video_only','video_plus_evidence') if args.condition=='all' else (args.condition,):
        print('Running '+condition,flush=True)
        output=run_local(args.run_dir,condition,model=args.model,endpoint=args.endpoint,seed=args.seed)
        outputs.append(output)
        print(output,flush=True)
    print(comparison_report(args.run_dir,outputs),flush=True)


if __name__=='__main__':main()
