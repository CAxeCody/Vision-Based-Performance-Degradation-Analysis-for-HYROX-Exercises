"""Audit externally obtained model JSON against a frozen feedback request; no API calls."""
import argparse
from pathlib import Path
from hyrox.exports import write_json
from hyrox.feedback.io import read_json
from hyrox.feedback.protocol import audit_response, digest


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--condition",choices=("evidence_only","video_only","video_plus_evidence"),required=True)
    parser.add_argument("--response",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True,help="New audit JSON; existing file is never overwritten")
    args=parser.parse_args(argv)
    request=read_json(args.run_dir/'requests'/f'{args.condition}.json')
    original=request["request_sha256"]
    if digest({k:v for k,v in request.items() if k!="request_sha256"})!=original:
        raise ValueError("Frozen request has been modified")
    if request['status']=='blocked_missing_video':
        raise ValueError("Cannot evaluate video condition without the frozen visual inputs")
    result=audit_response(read_json(args.response),request,read_json(args.run_dir/'evidence.json'))
    write_json(args.output,result)
    print(args.output)


if __name__=="__main__": main()
