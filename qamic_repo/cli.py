"""Safeguarded stage runner. Test inference is DISABLED on the frozen project."""
from __future__ import annotations
from pathlib import Path
import argparse, os, subprocess, sys

LOCKED={27}
POSTTEST=set(range(28,32))
def main(argv=None):
    parser=argparse.ArgumentParser(description="Run historical QAMIC stage code; Step 27 always blocked")
    parser.add_argument("step",type=int,choices=range(6,32))
    parser.add_argument("--project-root",type=Path,required=True,help="Existing local project containing datasets and prior outputs")
    parser.add_argument("--confirm-development-work",action="store_true",help="Required to launch a developmental training stage")
    args=parser.parse_args(argv)
    if args.step==27:
        print("BLOCKED: original Uli Q2 test was consumed once in Step 27. Do not rerun test inference.",file=sys.stderr)
        return 2
    if args.step<=26 and not args.confirm_development_work:
        print("BLOCKED: development/pretest stage requires --confirm-development-work; use only in an appropriate fresh or controlled workspace.",file=sys.stderr)
        return 2
    stage=Path(__file__).resolve().parents[1]/"stages"/f"step{args.step:02d}.py"
    env=os.environ.copy();env["QAMIC_ROOT"]=str(args.project_root.resolve())
    print("Stage:",stage,"Project:",env["QAMIC_ROOT"],flush=True)
    return subprocess.call([sys.executable,str(stage)],env=env)
if __name__=="__main__":sys.exit(main())
