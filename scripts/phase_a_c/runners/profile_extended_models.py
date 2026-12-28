"""Separate CPU process for one prospective timing session; no final-data API."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from extended.holdout import load_development
from extended.session import configure,finish_session,SessionBudgetReached
from extended.timing import profile_batch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',required=True,type=Path)
    parser.add_argument('--session',required=True,type=int)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--run-hours',type=float)
    args=parser.parse_args()
    protocol=json.loads((args.output_dir/'measurement_contract.json').read_text())['protocol']
    arrays={name:load_development(meta['sealed_directory']) for name,meta in protocol['datasets'].items()}
    session=configure(args.run_hours,args.output_dir)
    session.activate()
    profile_batch(args.output_dir,protocol,arrays,session=args.session,resume=args.resume)


if __name__=='__main__':
    try:
        main()
    except SessionBudgetReached:
        finish_session('PAUSED_TIMING_SESSION')
        raise SystemExit(75)
    except BaseException:
        finish_session('FAILED_TIMING_SESSION')
        raise
    else:
        finish_session('COMPLETED_TIMING_SESSION')
