"""Run from the repository root with python -m shared.skills."""
import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import analysis, publication
from .dataset import digest, discover, inspect, search_catalog

OPERATIONS = ("profile", "passport", "quality", "statistics", "hypotheses", "model", "cluster", "ideas", "bundle")
RENDERS = ("figure", "notebook", "html")


def research(operation, csv_path, plan_path):
    plan, frame, sections = inspect(csv_path, plan_path)
    if operation in sections:
        return sections[operation]
    quality = sections["quality"]
    if quality["missing_key_rows"] or quality["repeated_key_rows"]:
        raise ValueError("Resolve missing or repeated observation keys; inspect quality first")
    features, target = plan.get("features", []), plan.get("target")
    if operation in ("statistics", "hypotheses", "model") and not (features and target):
        raise ValueError("Declare numeric features and target in the plan")
    if operation == "cluster" and not features:
        raise ValueError("Declare numeric features in the plan")
    run_all = operation == "bundle"
    if target and features and (operation in ("statistics", "hypotheses", "ideas") or run_all):
        sections["statistics"] = analysis.statistics(frame, plan)
    if operation == "hypotheses" or (run_all and plan.get("hypotheses")):
        sections["hypotheses"] = analysis.hypotheses(sections["statistics"], plan)
    if target and features and (operation == "model" or run_all):
        sections["model"] = analysis.fit(frame, plan)
    if features and (operation == "cluster" or (run_all and plan.get("cluster", True))):
        sections["cluster"] = analysis.cluster(frame, plan)
    if operation == "ideas" or run_all:
        sections["ideas"] = publication.ideas(sections)
    if run_all:
        return {"format": "research-bundle-v1", "plan_sha256": digest(plan_path) if plan_path else None, **sections}
    return sections[operation]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(data)
            tmp.flush()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="op", required=True)
    remote = commands.add_parser("discover", help="query public DataCite dataset metadata by DOI")
    remote.add_argument("query")
    remote.add_argument("--limit",type=int,default=5)
    remote.add_argument("-o","--output",type=Path)
    lookup = commands.add_parser("search", help="search dataset metadata in a CSV catalog")
    lookup.add_argument("catalog", type=Path)
    lookup.add_argument("query")
    lookup.add_argument("-o", "--output", type=Path)
    for op in OPERATIONS:
        cmd = commands.add_parser(op)
        cmd.add_argument("csv", type=Path)
        cmd.add_argument("--plan", type=Path, help="JSON data dictionary and analysis assumptions")
        cmd.add_argument("-o", "--output", type=Path)
    for op in RENDERS:
        cmd = commands.add_parser(op)
        cmd.add_argument("bundle", type=Path)
        cmd.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        inputs = [getattr(args, k, None) for k in ("csv", "plan", "bundle", "catalog")]
        if args.output and any(p and p.resolve() == args.output.resolve() for p in inputs):
            raise ValueError("Output would overwrite an input")
        if args.op not in RENDERS:
            if args.op == "search":
                result = search_catalog(args.catalog, args.query)
            elif args.op == "discover":
                result = discover(args.query, args.limit)
            else:
                result = research(args.op, args.csv, args.plan)
            data = (json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2)+"\n").encode()
        else:
            bundle = json.loads(args.bundle.read_text())
            if bundle.get("format") != "research-bundle-v1":
                raise ValueError("Expected research-bundle-v1")
            if args.op == "figure":
                data = publication.figure(bundle)
            elif args.op == "notebook":
                data = publication.notebook(args.bundle, args.bundle.resolve().parent).encode()
            else:
                data = publication.html(bundle).encode()
        if args.output:
            write(args.output, data)
        else:
            sys.stdout.buffer.write(data)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"{args.op}: {exc}\n")


if __name__ == "__main__":
    main()
