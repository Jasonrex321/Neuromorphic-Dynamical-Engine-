"""Terminal entry point that does not require a desktop/Tk installation."""
import argparse
import json
import backend

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check",action="store_true")
parser.add_argument("--export",choices=("0.2","0.3"))
parser.add_argument("--solver",choices=("dp8","irkgl16"),default="dp8")
options=parser.parse_args()
if options.check: print(json.dumps(backend.verify_release(full=True),indent=2))
elif options.export: print(backend.export_training(options.export,options.solver))
else: parser.error("Choose --check or --export 0.2|0.3")
