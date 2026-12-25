"""Command-line access to the standalone correction and the other SpaAnno commands."""
import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="spaanno refine",
        description="Apply one local residual update to fixed spatial predictions (CPU).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input", metavar="FOLDER", help="Folder with labelled expression and coordinate tables")
    mode.add_argument("--example", metavar="FOLDER", help="Write four example CSVs to a new folder")
    parser.add_argument("--out-dir", metavar="FOLDER", help="New results folder")
    args = parser.parse_args(argv)
    if args.example is not None and args.out_dir:
        parser.error("Use --out-dir only with --input.")
    if args.input is not None and not args.out_dir:
        parser.error("Specify --out-dir with --input.")
    try:
        from .tables import make_example, run
        if args.example is not None:
            make_example(args.example)
            print(f"Example: {args.example}")
            return
        result = run(args.input, args.out_dir)
        print(f"Updated {result['updated_entries']} entries in {result['sections']} section(s).")
        print(f"Results: {args.out_dir}")
    except (OSError, ValueError, ArithmeticError) as error:
        parser.error(str(error))


def entry(argv=None):
    """Keep the standard commands on the original CLI path."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "refine":
        return main(args[1:])
    from spaanno import cli
    if args in (["--help"], ["-h"]):
        app = cli.parser()
        app.epilog = "Additional command: spaanno refine --help  (correct an existing projection)"
        app.print_help()
        return
    return cli.main(args)

