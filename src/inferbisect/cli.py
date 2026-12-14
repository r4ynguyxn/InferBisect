"""Inspect, validate, and bounded run CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn

from . import __version__
from .gate import evaluate
from .manifest import ManifestError, load

CODES = {"VALID": 0, "INVALID": 20, "UNTESTABLE": 21}


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        raise ManifestError(message)


def _sanitize(value: Any, root: Path) -> Any:
    if isinstance(value, str):
        for original, substitute in (
            (str(root.resolve()), "<WORKSPACE>"),
            (str(Path.home()), "<HOME>"),
        ):
            for variant in (original.replace("\\", "\\\\"), original):
                value = re.sub(re.escape(variant), substitute, value, flags=re.IGNORECASE)
        value = re.sub(r"(?i)Bearer [A-Za-z0-9_-]+", "Bearer <REDACTED>", value)
        return value
    if isinstance(value, list):
        return [_sanitize(item, root) for item in value]
    if isinstance(value, dict):
        return {key: _sanitize(item, root) for key, item in value.items()}
    return value


def main(argv: list[str] | None = None) -> int:
    parser = Parser(prog="inferbisect")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "validate"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True, type=Path)
        p.add_argument("--root", type=Path, default=Path.cwd())
        p.add_argument("--out", type=Path)
        p.add_argument("--json", action="store_true")
        p.add_argument(
            "--gpu-layers", type=int, help="Controlled test override; mismatch is INVALID"
        )
    run = sub.add_parser("run")
    run.add_argument("--config", required=True, type=Path)
    run.add_argument("--root", type=Path, default=Path.cwd())
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--json", action="store_true")
    compare = sub.add_parser("compare")
    compare.add_argument("--bundle", required=True, type=Path)
    compare.add_argument("--policy", required=True, type=Path)
    compare.add_argument("--out", required=True, type=Path)
    compare.add_argument("--metric")
    compare.add_argument("--aa-bundle", type=Path)
    compare.add_argument("--aa", action="store_true", help="Analyze this bundle as an A/A experiment")
    compare.add_argument("--retrospective", action="store_true")
    compare.add_argument("--json", action="store_true")
    for command in ("report","export"):
        action = sub.add_parser(command, help="Render offline results or export a reviewed reproduction directory")
        action.add_argument("--comparison",type=Path,required=True)
        action.add_argument("--bundle",type=Path,required=command=="export", help="Original evidence directory")
        action.add_argument("--policy",type=Path,help="Original policy matching the recorded SHA256")
        action.add_argument("--out",type=Path,required=True,help="New directory")
        formats=["markdown","html"] if command=="report" else ["reproduction"]
        action.add_argument("--format",choices=formats,default=formats[0])
        action.add_argument("--json",action="store_true")
    try:
        args = parser.parse_args(argv)
        if args.out:
            from .evidence import guard_path
            guard_path(args.out)
            if args.command in ("inspect","validate") and (args.out.exists() or args.out.with_name(args.out.stem+".raw.json").exists()):
                raise FileExistsError(args.out)
        if args.command in ("inspect","validate","run") and sys.platform!="win32":
            print("WINDOWS_JOB_UNSUPPORTED",file=sys.stderr)
            return 21
        if args.command in ("report","export"):
            from .reporting import generate
            try:
                result_data=generate(args.comparison,args.out,args.format,args.bundle,args.policy)
            except (KeyError,TypeError,AttributeError,IndexError,OverflowError,RecursionError) as exc:
                raise ValueError("Malformed comparison or evidence. Check required fields.") from exc
            print(json.dumps(result_data) if args.json else f"{args.command} {result_data['verdict']} -> {args.out}")
            return 0
        if args.command == "run":
            from .coordinator import run_experiment

            outcome = run_experiment(args.config, args.root, args.out)
            if args.json:
                print(json.dumps(outcome, indent=2))
            else:
                print(
                    f"run: {outcome['status']} {outcome['completed_runs']}/{outcome['planned_runs']} "
                    f"complete_blocks={outcome['complete_blocks']}"
                )
                print(f"evidence: {args.out}")
            return (
                0
                if outcome["status"] == "COMPLETE"
                else (130 if outcome["status"] == "CANCELLED" else 21)
            )
        if args.command == "compare":
            from .comparison import compare_bundle

            outcome = compare_bundle(
                args.bundle, args.policy, args.out, metric=args.metric,
                aa_bundle=args.aa_bundle, retrospective=args.retrospective, aa_only=args.aa,
            )
            if args.json:
                print(json.dumps(outcome, indent=2))
            else:
                print(f"compare: {outcome['verdict']} {outcome['reason']}")
                print(f"analysis: {args.out}")
            return {"GOOD": 0, "STABLE": 0, "BAD": 22, "INCONCLUSIVE": 23,
                    "INVALID": 24, "UNTESTABLE": 25}[outcome["verdict"]]
        manifest = load(args.config)
        result = evaluate(manifest, args.root, override_layers=args.gpu_layers)
        result.update(
            schema_version="1.0.0",
            timestamp=datetime.now(timezone.utc).isoformat(),
            experiment_id=str(uuid.uuid4()),
            source_trust="USER_DECLARED",
            publisher_verified=False,
            limitations=[
                "Local hashes and self-reported build do not prove publisher provenance.",
                "Suspended process may remain if controller crashes before Job assignment.",
            ],
        )
        result = _sanitize(result, args.root)
        raw = {
            "schema_version": "1.0.0",
            "logs": result.pop("raw", None),
            "props": result.pop("props", None),
        }
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            raw_path = args.out.with_name(args.out.stem + ".raw.json")
            if args.out.exists() or raw_path.exists():
                raise FileExistsError(f"{args.out} or {raw_path}")
            payload = json.dumps(raw, indent=2, ensure_ascii=False, default=str).encode("utf-8")
            with raw_path.open("xb") as handle:
                handle.write(payload)
            result["raw_evidence"] = raw_path.name
            result["raw_sha256"] = hashlib.sha256(payload).hexdigest()
            with args.out.open("x", encoding="utf-8") as handle:
                json.dump(result, handle, indent=2, ensure_ascii=False, default=str)
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
        else:
            print(f"{args.command}: {result['status']}")
            for item in result["checks"]:
                if item["status"] != "VALID":
                    print(f"  {item['id']}: {item['status']} {item['reason']}")
            if args.out:
                print(f"evidence: {args.out}")
        return CODES[result["status"]]
    except FileExistsError as exc:
        print(f"EVIDENCE_EXISTS: {exc}", file=sys.stderr)
        return 64
    except (ManifestError, OSError, ValueError) as exc:
        print(f"CONFIG_ERROR: {exc}", file=sys.stderr)
        return 64


if __name__ == "__main__":
    raise SystemExit(main())
