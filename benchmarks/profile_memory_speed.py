from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
import time
import tracemalloc

from src.pipeline import execute_smartbeef_pipeline


@dataclass(frozen=True, slots=True)
class BenchmarkRecord:
    n_animals: int
    n_genotyped: int
    n_snps: int
    h_inv_nnz: int
    data_gen_seconds: float
    h_inv_seconds: float
    pcg_solver_seconds: float
    ml_seconds: float
    bioecon_seconds: float
    total_runtime_seconds: float
    peak_memory_mb: float


def profile_single_scale(
    n_animals: int,
    n_snps: int = 50000,
    seed: int = 42,
    genotyped_fraction: float = 0.05,
) -> BenchmarkRecord:
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    payload = execute_smartbeef_pipeline(
        n_animals=n_animals,
        n_snps=n_snps,
        seed=seed,
        genotyped_fraction=genotyped_fraction,
    )
    wall_seconds = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tel = payload["telemetry"]
    pop = payload["population_summary"]
    h_info = payload["genomic_evaluation"]["h_inverse"]

    return BenchmarkRecord(
        n_animals=int(pop["n_animals"]),
        n_genotyped=int(pop["n_genotyped"]),
        n_snps=int(pop["n_snps"]),
        h_inv_nnz=int(h_info["nnz"]),
        data_gen_seconds=float(tel["data_generation_seconds"]),
        h_inv_seconds=float(tel["h_inverse_construction_seconds"]),
        pcg_solver_seconds=float(tel["mme_pcg_solver_seconds"]),
        ml_seconds=float(tel["ml_training_validation_seconds"]),
        bioecon_seconds=float(tel["bioeconomic_simulation_seconds"]),
        total_runtime_seconds=round(wall_seconds, 4),
        peak_memory_mb=round(peak_bytes / (1024.0 * 1024.0), 2),
    )


def format_markdown_table(records: list[BenchmarkRecord]) -> str:
    header = (
        "| Animals (N) | Genotyped (Ng) | SNPs (M) | H^-1 Nonzeros | "
        "Data Gen (s) | H^-1 Build (s) | PCG Solver 3-Trait (s) | "
        "ML + Val (s) | Total Runtime (s) | Peak RAM (MB) |"
    )
    separator = (
        "|------------:|---------------:|---------:|--------------:|"
        "-------------:|---------------:|-----------------------:|"
        "-------------:|------------------:|--------------:|"
    )
    lines = [header, separator]
    for rec in records:
        lines.append(
            f"| {rec.n_animals:,} | {rec.n_genotyped:,} | {rec.n_snps:,} | "
            f"{rec.h_inv_nnz:,} | {rec.data_gen_seconds:.3f} | "
            f"{rec.h_inv_seconds:.3f} | {rec.pcg_solver_seconds:.3f} | "
            f"{rec.ml_seconds:.3f} | {rec.total_runtime_seconds:.3f} | "
            f"{rec.peak_memory_mb:.2f} |"
        )
    return "\n".join(lines)


def run_benchmark_suite(
    scales: tuple[int, ...] = (5000, 20000, 50000),
    n_snps: int = 50000,
    seed: int = 42,
    genotyped_fraction: float = 0.05,
) -> list[BenchmarkRecord]:
    _ = execute_smartbeef_pipeline(
        n_animals=120,
        n_snps=256,
        seed=seed,
        genotyped_fraction=0.25,
    )
    records: list[BenchmarkRecord] = []
    for count in scales:
        rec = profile_single_scale(
            n_animals=count,
            n_snps=n_snps,
            seed=seed,
            genotyped_fraction=genotyped_fraction,
        )
        records.append(rec)
    return records


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="profile_memory_speed",
        description="Benchmark runtime and peak RAM across population scales.",
    )
    parser.add_argument(
        "--scales",
        type=int,
        nargs="+",
        default=[5000, 20000, 50000],
        help="Animal population sizes to benchmark.",
    )
    parser.add_argument(
        "--snps",
        type=int,
        default=50000,
        help="SNP panel marker count.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed.",
    )
    parser.add_argument(
        "--genotyped-fraction",
        type=float,
        default=0.05,
        help="Fraction of animals genotyped.",
    )
    parser.add_argument(
        "--json-output",
        type=str,
        default="",
        help="Optional path to save benchmark metrics as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    records = run_benchmark_suite(
        scales=tuple(int(s) for s in args.scales),
        n_snps=int(args.snps),
        seed=int(args.seed),
        genotyped_fraction=float(args.genotyped_fraction),
    )
    table = format_markdown_table(records)
    print(table)

    if args.json_output:
        out_path = Path(args.json_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps([asdict(r) for r in records], indent=2) + "\n",
            encoding="utf-8",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
