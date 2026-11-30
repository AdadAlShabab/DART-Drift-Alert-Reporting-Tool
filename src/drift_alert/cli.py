"""Command line interface: ``drift`` / ``python -m drift_alert``."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys

from drift_alert import __version__
from drift_alert.baseline import (
    BaselineError,
    create_baseline,
    list_baselines,
    load_latest_baseline,
    prune_baselines,
    to_jsonable,
)
from drift_alert.config import ConfigError, DriftConfig, load_config
from drift_alert.data import DataError, load_table
from drift_alert.pipeline import run_report


def _kinds(config: DriftConfig) -> dict[str, str]:
    return {feature.name: feature.kind for feature in config.features if feature.kind}


def _reference_source(config: DriftConfig, override: str | None):
    if override:
        return dataclasses.replace(config.reference, path=override)
    if not config.reference.path:
        raise ConfigError(
            "no reference data configured: add a 'reference:' section to the config or pass --reference"
        )
    return config.reference


def cmd_demo(args: argparse.Namespace) -> int:
    from drift_alert.demo import run_demo

    bundle, info = run_demo(
        args.config,
        args.out,
        seed=args.seed,
        reference_rows=args.reference_rows,
        live_rows=args.live_rows,
    )
    print(
        f"Generated {info['reference_rows']:,} reference rows and {info['live_rows']:,} live rows "
        f"in {info['data_dir']}/ (reference churn rate {info['reference_churn_rate']:.1%})."
    )
    print(
        f"Baseline v{info['baseline_version']} "
        f"{'created' if info['baseline_created'] else 'reused'}; "
        f"model {info['model_version']} fitted on the reference data."
    )
    print()
    print(bundle.console_text)
    html_path = bundle.paths.get("html")
    if html_path:
        print(f"\nOpen the report: {html_path}")
    return 0


def cmd_baseline_create(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    source = _reference_source(config, args.reference)
    reference = load_table(source, kinds=_kinds(config))
    baseline, created = create_baseline(
        config, reference, notes=args.notes or "", force=args.force, reuse=not args.no_reuse
    )
    state = "created" if created else "reused (identical data/model signature)"
    print(f"Baseline v{baseline.version} {state}.")
    print(f"  name       : {baseline.manifest['meta']['name']}")
    print(f"  rows       : {baseline.manifest['meta']['row_count']:,}")
    print(f"  data hash  : {baseline.manifest['meta']['data_hash']}")
    print(f"  model      : {baseline.manifest['meta'].get('model_version')}")
    print(f"  artifact   : {baseline.path}")
    if args.prune is not None:
        removed = prune_baselines(config, keep=args.prune)
        if removed:
            print(f"  pruned     : {', '.join(removed)}")
    return 0


def cmd_baseline_list(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    registry = list_baselines(config)
    if not registry["versions"]:
        print(f"No baselines for '{config.name}'. Run 'drift baseline create'.")
        return 0
    print(f"Baselines for '{config.name}' (latest v{registry['latest']}):")
    print(f"{'ver':>4}  {'created':<20} {'rows':>9}  {'model':<22} {'hash':<12} artifact")
    for entry in registry["versions"]:
        print(
            f"{entry['version']:>4}  {entry['created_at'][:19]:<20} {entry['rows']:>9,}  "
            f"{str(entry.get('model_version'))[:22]:<22} {str(entry['data_hash'])[:12]:<12} "
            f"{entry['artifact']}"
        )
    return 0


def cmd_baseline_show(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    baseline = load_latest_baseline(config, args.version)
    summary = {
        "meta": baseline.manifest.get("meta"),
        "schema": baseline.manifest.get("schema", {}).get("columns"),
        "features": {
            name: {
                "kind": info.get("kind"),
                "n_obs": (info.get("summary") or {}).get("n_obs", info.get("n_obs")),
                "missing_rate": info.get("missing_rate"),
            }
            for name, info in baseline.features.items()
        },
        "correlations": baseline.manifest.get("correlations", {}).get("columns"),
        "pca": {
            "columns": baseline.manifest.get("pca", {}).get("columns"),
            "n_components": baseline.manifest.get("pca", {}).get("n_components"),
        },
        "model": baseline.manifest.get("model"),
        "arrays": sorted(baseline.arrays.keys()),
    }
    print(json.dumps(to_jsonable(summary), indent=2))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    bundle = run_report(
        config,
        live_path=args.live,
        labels_path=args.labels,
        baseline_version=args.version,
        out_dir=args.out,
        send_alerts=args.send_alerts,
    )
    if not args.quiet:
        print(bundle.console_text)
    decision = bundle.report["verdict"]["decision"]
    if args.fail_on and decision == args.fail_on:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drift",
        description="DART (Drift Alert Reporting Tool) - detect, explain and action production drift.",
    )
    parser.add_argument("--version", action="version", version=f"dart {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="generate synthetic data, build a baseline and report")
    demo.add_argument("--config", default="configs/demo.yaml")
    demo.add_argument("--out", default="reports")
    demo.add_argument("--seed", type=int, default=7)
    demo.add_argument("--reference-rows", type=int, default=30_000)
    demo.add_argument("--live-rows", type=int, default=12_000)
    demo.set_defaults(func=cmd_demo)

    baseline = sub.add_parser("baseline", help="build, list and inspect training fingerprints")
    baseline_sub = baseline.add_subparsers(dest="baseline_command", required=True)

    create = baseline_sub.add_parser("create", help="snapshot reference data into a versioned artifact")
    create.add_argument("--config", required=True)
    create.add_argument("--reference", help="override reference data path/URL")
    create.add_argument("--notes", default="")
    create.add_argument("--force", action="store_true", help="create a new version even if identical")
    create.add_argument("--no-reuse", action="store_true", help="never reuse an identical baseline")
    create.add_argument("--prune", type=int, default=None, help="keep only the newest N artifacts")
    create.set_defaults(func=cmd_baseline_create)

    listing = baseline_sub.add_parser("list", help="list stored versions")
    listing.add_argument("--config", required=True)
    listing.set_defaults(func=cmd_baseline_list)

    show = baseline_sub.add_parser("show", help="print a baseline manifest summary")
    show.add_argument("--config", required=True)
    show.add_argument("--version", type=int, default=None)
    show.set_defaults(func=cmd_baseline_show)

    report = sub.add_parser("report", help="run a drift report against a live batch")
    report.add_argument("--config", required=True)
    report.add_argument("--live", help="override the live batch path")
    report.add_argument("--labels", help="CSV with delayed labels, aligned row-for-row")
    report.add_argument("--version", type=int, default=None, help="baseline version to use")
    report.add_argument("--out", default=None, help="output directory")
    report.add_argument("--send-alerts", action="store_true", help="actually deliver alerts")
    report.add_argument("--fail-on", choices=["retrain", "investigate"], default=None,
                        help="exit non-zero when this decision is reached (CI/cron)")
    report.add_argument("--quiet", action="store_true", help="only write files")
    report.set_defaults(func=cmd_report)

    version = sub.add_parser("version", help="print the version")
    version.set_defaults(func=lambda _args: (print(__version__), 0)[1])
    return parser


def main(argv: list[str] | None = None) -> int:
    try:  # keep unicode report output from crashing on legacy consoles
        sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):  # pragma: no cover
        pass
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (ConfigError, DataError, BaselineError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:  # pragma: no cover
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
