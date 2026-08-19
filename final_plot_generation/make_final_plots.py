"""Generate final story figures from existing UQK notebook and hardware data.

Run from the repository root with:

    MPLCONFIGDIR=final_plot_generation/.mplconfig \
    conda run -n qiskit_env_v1 python final_plot_generation/make_final_plots.py

The script deliberately reuses saved notebook 03 sweeps and assembled hardware
records. It does not launch Qiskit jobs or regenerate UQK overlap matrices.
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
FINAL_ROOT = SCRIPT_PATH.parent
REPO_ROOT = FINAL_ROOT.parent
FIGURES_DIR = FINAL_ROOT / "figures"
TABLES_DIR = FINAL_ROOT / "tables"
DATA_DIR = FINAL_ROOT / "data"
MPLCONFIG_DIR = FINAL_ROOT / ".mplconfig"

for directory in (FIGURES_DIR, TABLES_DIR, DATA_DIR, MPLCONFIG_DIR):
    directory.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

import matplotlib.pyplot as plt  # noqa: E402


HYPER_DATA_DIR = (
    REPO_ROOT
    / "notebooks"
    / "diatomic_h2_sto_3g"
    / "experiments"
    / "uqk_overlap_hyperparameters"
    / "data"
)
REFERENCE_NPZ = (
    REPO_ROOT
    / "notebooks"
    / "diatomic_h2_sto_3g"
    / "experiments"
    / "uqk_overlap_hyperparameters"
    / "S_reference"
    / "diatomic_h2_sto_3g_S_reference_exact_trotter_backend_local_noiseless_statevector_M_4_dt_0p1_uqk_overlap_matrix.npz"
)
MOLECULE_METADATA = (
    REPO_ROOT
    / "notebooks"
    / "diatomic_h2_sto_3g"
    / "metadata"
    / "diatomic_h2_sto_3g_metadata.json"
)

PLOT1_EXACT_STOCHASTIC_CSV = (
    HYPER_DATA_DIR
    / "plot1_exact_stochastic_overlap_error_backend_local_noiseless_statevector_M_4_dt_0p1.csv"
)
PLOT2_STOCHASTIC_CSV = (
    HYPER_DATA_DIR
    / "plot2_stochastic_shot_budget_overlap_error_backend_local_noiseless_statevector_M_4_dt_0p1.csv"
)
PLOT3_STANDARD_CSV = (
    HYPER_DATA_DIR
    / "plot3_standard_nmfe_overlap_error_backend_local_noiseless_statevector_M_4_dt_0p1.csv"
)

FINAL_HARDWARE_PROFILES = {
    "production_run",
    "nd4_only_production_run",
    "nd6_only_reduced_production_run",
    "nd8_only_production_run",
}

PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#222222",
    "gray": "#777777",
}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required input does not exist: {path}")
    return path


def resolve_path(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def maybe_int(value):
    if value in (None, ""):
        return None
    return int(float(value))


def maybe_float(value):
    if value in (None, ""):
        return None
    return float(value)


def clean_json_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, dict):
        return {key: clean_json_value(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json_value(item) for item in value]
    return value


def read_json(path: Path):
    require_file(path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(clean_json_value(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path


def read_csv_records(path: Path) -> list[dict]:
    require_file(path)
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv_records(path: Path, records: list[dict], preferred_columns=None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if preferred_columns is None:
        preferred_columns = []
    all_columns = []
    for column in preferred_columns:
        if column not in all_columns:
            all_columns.append(column)
    for record in records:
        for column in record:
            if column not in all_columns:
                all_columns.append(column)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=all_columns)
        writer.writeheader()
        for record in records:
            writer.writerow({key: clean_json_value(record.get(key)) for key in all_columns})
    return path


def write_table_pair(stem: str, records: list[dict], preferred_columns=None) -> dict:
    csv_path = write_csv_records(TABLES_DIR / f"{stem}.csv", records, preferred_columns)
    json_path = write_json(
        TABLES_DIR / f"{stem}.json",
        {
            "generated_at_utc": now_utc(),
            "num_records": len(records),
            "records": records,
        },
    )
    return {"csv": csv_path, "json": json_path}


def format_number(value, digits=4):
    if value is None:
        return ""
    value = float(value)
    if value == 0.0:
        return "0"
    if abs(value) < 1.0e-3 or abs(value) >= 1.0e4:
        return f"{value:.{digits}e}"
    return f"{value:.{digits}f}"


def load_npz(path: Path) -> dict:
    require_file(path)
    data = np.load(path)
    return {key: np.array(data[key]) for key in data.files}


def load_correlation_by_power(path: Path) -> dict[int, complex]:
    data = load_npz(path)
    correlations = np.asarray(data["correlations"], dtype=np.complex128)
    if "correlation_powers" in data:
        powers = np.asarray(data["correlation_powers"], dtype=int)
    else:
        powers = np.arange(len(correlations), dtype=int)
    return {int(power): complex(value) for power, value in zip(powers, correlations)}


def correlation_at(correlation_by_power: dict[int, complex], power: int) -> complex:
    if power >= 0:
        if power not in correlation_by_power:
            raise KeyError(f"Missing C_{power}.")
        return correlation_by_power[power]
    positive_power = -power
    if positive_power not in correlation_by_power:
        raise KeyError(f"Missing C_{positive_power} for negative-power conjugate.")
    return np.conjugate(correlation_by_power[positive_power])


def assemble_s_and_u(correlation_by_power: dict[int, complex], dimension: int):
    s_matrix = np.empty((dimension, dimension), dtype=np.complex128)
    u_matrix = np.empty((dimension, dimension), dtype=np.complex128)
    for row in range(dimension):
        for col in range(dimension):
            s_matrix[row, col] = correlation_at(correlation_by_power, col - row)
            u_matrix[row, col] = correlation_at(correlation_by_power, col + 1 - row)
    return s_matrix, u_matrix


def solve_projected_unitary_gep(
    correlation_by_power: dict[int, complex],
    *,
    dimension: int,
    dt: float,
    threshold: float = 1.0e-15,
) -> dict:
    s_matrix, u_matrix = assemble_s_and_u(correlation_by_power, dimension)
    s_evals, s_evecs = np.linalg.eigh(s_matrix)
    retained = np.where(s_evals > threshold)[0]
    if len(retained) == 0:
        raise ValueError(f"No overlap eigenvalues survived threshold {threshold:.3e}.")
    x_prime = s_evecs[:, retained] / np.sqrt(s_evals[retained])[None, :]
    u_prime = x_prime.conj().T @ u_matrix @ x_prime
    lambdas, reduced_vectors = np.linalg.eig(u_prime)
    full_vectors = x_prime @ reduced_vectors
    for col in range(full_vectors.shape[1]):
        norm = full_vectors[:, col].conj().T @ s_matrix @ full_vectors[:, col]
        if abs(norm) > 1.0e-14:
            full_vectors[:, col] /= np.sqrt(norm)
    phases = np.angle(lambdas)
    energies = -phases / dt
    order = np.argsort(np.real(energies))
    return {
        "S": s_matrix,
        "U": u_matrix,
        "overlap_eigenvalues": s_evals,
        "retained_rank": int(len(retained)),
        "condition_number": float(np.linalg.cond(s_matrix)),
        "lambdas": lambdas[order],
        "energies": energies[order],
    }


def matrix_error_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict:
    diff = np.asarray(candidate) - np.asarray(reference)
    reference_norm = float(np.linalg.norm(reference))
    absolute = float(np.linalg.norm(diff))
    return {
        "absolute_frobenius_error_recomputed": absolute,
        "relative_frobenius_error_recomputed": absolute / reference_norm,
        "max_abs_entry_error_recomputed": float(np.max(np.abs(diff))),
        "reference_frobenius_norm_recomputed": reference_norm,
    }


def enrich_with_correlation_errors(
    record: dict,
    reference_correlations: dict[int, complex],
    max_power: int,
) -> dict:
    npz_path = resolve_path(record.get("npz_path"))
    if npz_path is None or not npz_path.exists():
        return record
    correlations = load_correlation_by_power(npz_path)
    for power in range(1, max_power + 1):
        key = f"abs_dC{power}"
        if power in correlations and power in reference_correlations:
            record[key] = float(abs(correlations[power] - reference_correlations[power]))
        else:
            record[key] = None
    return record


def normalize_sweep_record(record: dict) -> dict:
    numeric_ints = [
        "Nd",
        "Nmfe",
        "Nw",
        "sipc",
        "krylov_dimension",
        "random_seed",
        "total_shots_per_correlation",
    ]
    numeric_floats = [
        "absolute_frobenius_error",
        "relative_frobenius_error",
        "max_abs_entry_error",
        "reference_frobenius_norm",
        "ratio_nmfe_over_nw",
        "dt",
    ]
    output = dict(record)
    for key in numeric_ints:
        if key in output:
            output[key] = maybe_int(output[key])
    for key in numeric_floats:
        if key in output:
            output[key] = maybe_float(output[key])
    return output


def load_reference_package() -> dict:
    ref_data = load_npz(REFERENCE_NPZ)
    molecule = read_json(MOLECULE_METADATA)
    return {
        "npz_path": REFERENCE_NPZ,
        "S": np.asarray(ref_data["S"], dtype=np.complex128),
        "correlations": load_correlation_by_power(REFERENCE_NPZ),
        "dimension": int(np.asarray(ref_data["krylov_dimension"]).item()),
        "dt": float(np.asarray(ref_data["dt"]).item()),
        "fci_ground_energy": float(molecule["energies_hartree"]["fci_roots"][0]),
        "hf_energy": float(molecule["energies_hartree"]["hf"]),
        "molecule_metadata": molecule,
    }


def enrich_standard_baseline(records: list[dict], reference: dict) -> list[dict]:
    enriched = []
    for raw in records:
        record = normalize_sweep_record(raw)
        record = enrich_with_correlation_errors(record, reference["correlations"], 4)
        npz_path = resolve_path(record["npz_path"])
        data = load_npz(npz_path)
        record.update(matrix_error_metrics(reference["S"], np.asarray(data["S"])))
        try:
            solved = solve_projected_unitary_gep(
                load_correlation_by_power(npz_path),
                dimension=reference["dimension"],
                dt=reference["dt"],
            )
            energies = [float(np.real(energy)) for energy in solved["energies"]]
            closest_energy = min(
                energies,
                key=lambda energy: abs(energy - reference["fci_ground_energy"]),
            )
            lowest_energy = energies[0]
            record.update(
                {
                    # Keep these as diagnostics rather than final plotted values.
                    # The exact H2 S matrix is nearly rank deficient, so small
                    # finite-shot perturbations can create phase-wrapped roots.
                    "diagnostic_lowest_energy_hartree": lowest_energy,
                    "diagnostic_lowest_energy_error_hartree": abs(
                        lowest_energy - reference["fci_ground_energy"]
                    ),
                    "diagnostic_closest_energy_hartree": closest_energy,
                    "diagnostic_closest_energy_error_hartree": abs(
                        closest_energy - reference["fci_ground_energy"]
                    ),
                    "retained_rank": solved["retained_rank"],
                    "S_condition_number": solved["condition_number"],
                    "energy_status": "diagnostic_only_ill_conditioned_finite_shot_gep",
                }
            )
        except Exception as exc:  # Keep plotting overlap even if the GEP is ill-conditioned.
            record.update(
                {
                    "diagnostic_lowest_energy_hartree": None,
                    "diagnostic_lowest_energy_error_hartree": None,
                    "diagnostic_closest_energy_hartree": None,
                    "diagnostic_closest_energy_error_hartree": None,
                    "retained_rank": None,
                    "S_condition_number": None,
                    "energy_status": f"failed: {exc}",
                }
            )
        enriched.append(record)
    return sorted(enriched, key=lambda row: row["Nmfe"])


def enrich_noiseless_stochastic(records: list[dict], reference: dict, max_power=4):
    enriched = []
    for raw in records:
        record = normalize_sweep_record(raw)
        npz_path = resolve_path(record["npz_path"])
        data = load_npz(npz_path)
        record.update(matrix_error_metrics(reference["S"], np.asarray(data["S"])))
        record = enrich_with_correlation_errors(record, reference["correlations"], max_power)
        enriched.append(record)
    return sorted(
        enriched,
        key=lambda row: (
            row.get("total_shots_per_correlation") or 0,
            row.get("ratio_nmfe_over_nw") or 0,
            row.get("Nw") or row.get("sipc") or 0,
            row.get("Nd") or 0,
        ),
    )


def load_hardware_records() -> list[dict]:
    records = []
    for path in sorted((REPO_ROOT / "hardware_runs" / "runs").glob("*/assembled/hardware_overlap_records.json")):
        payload = read_json(path)
        for record in payload.get("records", []):
            if record.get("profile") not in FINAL_HARDWARE_PROFILES:
                continue
            record = dict(record)
            record["hardware_records_json"] = str(path)
            record["plan_metadata_path"] = payload.get("plan_metadata_path")
            records.append(normalize_sweep_record(record))
    return records


def load_depth_summaries() -> dict[tuple[str, str], dict]:
    summaries = {}
    for path in sorted((REPO_ROOT / "hardware_runs" / "runs").glob("*/plan/plan_metadata.json")):
        payload = read_json(path)
        run_id = path.parent.parent.name
        groups = defaultdict(list)
        for circuit in payload.get("circuit_index", []):
            point_id = circuit.get("point_id")
            if point_id:
                groups[point_id].append(circuit)
        for point_id, circuits in groups.items():
            depths = [
                float(circuit["isa_depth"])
                for circuit in circuits
                if circuit.get("isa_depth") is not None
            ]
            cz_counts = [
                float(circuit.get("isa_operation_counts", {}).get("cz", 0))
                for circuit in circuits
            ]
            sizes = [
                float(circuit["isa_size"])
                for circuit in circuits
                if circuit.get("isa_size") is not None
            ]
            if not depths:
                continue
            summaries[(run_id, point_id)] = {
                "transpiled_circuit_count": len(circuits),
                "mean_isa_depth": float(np.mean(depths)),
                "min_isa_depth": float(np.min(depths)),
                "max_isa_depth": float(np.max(depths)),
                "mean_cz_count": float(np.mean(cz_counts)) if cz_counts else None,
                "mean_isa_size": float(np.mean(sizes)) if sizes else None,
            }
    return summaries


def short_run_label(record: dict) -> str:
    profile = record.get("profile")
    if profile == "production_run":
        return "production"
    if profile == "nd4_only_production_run":
        return "nd4_only"
    if profile == "nd6_only_reduced_production_run":
        return "nd6_reduced"
    if profile == "nd8_only_production_run":
        return "nd8_only"
    return str(profile)


def hardware_display_label(record: dict) -> str:
    backend = record.get("hardware_backend") or record.get("resolved_backend_name")
    if record.get("uqk_mode") == "standard":
        return f"Trotter\n{backend}"
    nd = record.get("Nd")
    if record.get("profile") == "nd6_only_reduced_production_run":
        return f"Nd={nd}*\n{backend}"
    return f"Nd={nd}\n{backend}"


def hardware_sort_key(record: dict):
    if record.get("uqk_mode") == "standard":
        return (0, 0, "")
    backend_order = {"ibm_miami": 0, "ibm_berlin": 1}
    backend = record.get("hardware_backend") or record.get("resolved_backend_name")
    return (1, record.get("Nd") or 999, backend_order.get(backend, 9))


def enrich_hardware_records(records: list[dict], reference: dict) -> list[dict]:
    depth_summaries = load_depth_summaries()
    enriched = []
    for record in records:
        npz_path = resolve_path(record["npz_path"])
        data = load_npz(npz_path)
        record.update(matrix_error_metrics(reference["S"], np.asarray(data["S"])))
        record = enrich_with_correlation_errors(record, reference["correlations"], 4)
        record["run_label"] = short_run_label(record)
        record["display_label"] = hardware_display_label(record)
        depth = depth_summaries.get((record.get("run_id"), record.get("point_id")), {})
        record.update(depth)
        enriched.append(record)
    return sorted(enriched, key=hardware_sort_key)


def configure_matplotlib():
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:
        pass
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 260,
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_figure(fig, stem: str) -> dict:
    png_path = FIGURES_DIR / f"{stem}.png"
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    for path in (png_path, pdf_path):
        if path.stat().st_size == 0:
            raise RuntimeError(f"Generated empty figure file: {path}")
    return {"png": png_path, "pdf": pdf_path}


def plot1_standard_baseline(records: list[dict]) -> dict:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    x = [row["Nmfe"] for row in records]
    rel = [row["relative_frobenius_error"] for row in records]
    ax.plot(x, rel, marker="o", color=PALETTE["blue"], linewidth=2.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Shots per MFE experiment, Nmfe")
    ax.set_ylabel("Relative Frobenius error in S")
    ax.set_title("Noiseless standard UQK overlap converges for H2")
    ax.text(
        0.03,
        0.05,
        "Exact statevector correlations give a good UQK energy;\n"
        "finite-shot energy roots need separate stabilization.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cccccc"},
    )
    fig.tight_layout()
    return save_figure(fig, "plot1_noiseless_standard_baseline")


def plot2_noiseless_qdrift(exact_records: list[dict], finite_records: list[dict]) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(13.3, 4.6), sharey=True)
    nw_values = sorted({row["Nw"] for row in exact_records})
    colors = plt.cm.viridis(np.linspace(0.08, 0.88, len(nw_values)))
    for color, nw in zip(colors, nw_values):
        rows = sorted([row for row in exact_records if row["Nw"] == nw], key=lambda r: r["Nd"])
        axes[0].plot(
            [row["Nd"] for row in rows],
            [row["relative_frobenius_error"] for row in rows],
            marker="o",
            linewidth=1.8,
            color=color,
            label=f"Nw={nw}",
        )
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("qDRIFT depth parameter Nd")
    axes[0].set_ylabel("Relative Frobenius error in S")
    axes[0].set_title("Exact MFE: qDRIFT sampling error")
    axes[0].set_xticks([1, 2, 4, 8, 16, 32, 64])
    axes[0].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[0].legend(title="Instances", ncol=2, frameon=True)

    nk_colors = {10000: PALETTE["orange"], 100000: PALETTE["blue"]}
    ratio_markers = {1.0: "o", 4.0: "s", 10.0: "^", 40.0: "D", 100.0: "P", 1000.0: "X"}
    for nk in sorted({row["total_shots_per_correlation"] for row in finite_records}):
        subset = [row for row in finite_records if row["total_shots_per_correlation"] == nk]
        for ratio in sorted({row["ratio_nmfe_over_nw"] for row in subset}, reverse=True):
            rows = sorted([row for row in subset if row["ratio_nmfe_over_nw"] == ratio], key=lambda r: r["Nd"])
            if not rows:
                continue
            label = f"Nk={nk:,}, R={ratio:g}"
            axes[1].plot(
                [row["Nd"] for row in rows],
                [row["relative_frobenius_error"] for row in rows],
                marker=ratio_markers.get(float(ratio), "o"),
                linewidth=1.7,
                color=nk_colors.get(int(nk), PALETTE["black"]),
                alpha=0.72 if nk == 10000 else 0.95,
                label=label,
            )
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("qDRIFT depth parameter Nd")
    axes[1].set_title("Finite MFE: shot allocation matters")
    axes[1].set_xticks([1, 2, 4, 8, 16, 32, 64])
    axes[1].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[1].legend(ncol=1, frameon=True)

    fig.suptitle("Noiseless stochastic UQK maps the Nd, Nw, and shot-budget tradeoff", y=1.03, fontsize=13)
    fig.tight_layout()
    return save_figure(fig, "plot2_noiseless_qdrift_landscape")


def plot3_hardware(records: list[dict]) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8), gridspec_kw={"width_ratios": [1.0, 1.45]})

    backend_colors = {"ibm_miami": PALETTE["blue"], "ibm_berlin": PALETTE["red"]}
    for record in records:
        backend = record.get("hardware_backend") or record.get("resolved_backend_name")
        marker = "s" if record.get("uqk_mode") == "standard" else "o"
        depth = record.get("mean_isa_depth")
        if depth is None:
            depth = 760 if record.get("uqk_mode") == "standard" else record.get("Nd")
        axes[0].scatter(
            depth,
            record["relative_frobenius_error"],
            s=78 if marker == "o" else 92,
            marker=marker,
            color=backend_colors.get(backend, PALETTE["black"]),
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )
        label = "Trotter" if record.get("uqk_mode") == "standard" else f"Nd={record.get('Nd')}"
        axes[0].annotate(
            label,
            (depth, record["relative_frobenius_error"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8.5,
        )
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Mean transpiled circuit depth")
    axes[0].set_ylabel("Relative Frobenius error in S")
    axes[0].set_title("Hardware S error tracks circuit depth")
    axes[0].set_ylim(0.0, max(row["relative_frobenius_error"] for row in records) * 1.14)
    axes[0].scatter([], [], color=PALETTE["blue"], marker="o", label="ibm_miami qDRIFT")
    axes[0].scatter([], [], color=PALETTE["red"], marker="o", label="ibm_berlin qDRIFT")
    axes[0].scatter([], [], color=PALETTE["blue"], marker="s", label="ibm_miami Trotter")
    axes[0].legend(frameon=True, loc="upper left")

    labels = [row["display_label"] for row in records]
    x = np.arange(len(records))
    width = 0.24
    corr_specs = [
        ("abs_dC1", "C1", PALETTE["sky"]),
        ("abs_dC2", "C2", PALETTE["orange"]),
        ("abs_dC3", "C3", PALETTE["purple"]),
    ]
    for offset, (key, label, color) in zip([-width, 0.0, width], corr_specs):
        axes[1].bar(
            x + offset,
            [row.get(key) or 0.0 for row in records],
            width,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.5,
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=0)
    axes[1].set_ylabel("Absolute correlation error")
    axes[1].set_title("qDRIFT preserves more correlation signal")
    axes[1].legend(title="Correlation", frameon=True)
    axes[1].text(
        0.99,
        -0.22,
        "* Nd=6 used reduced Nw=388; other production qDRIFT points used Nw=500. Hardware C4 was not measured.",
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color="#444444",
    )

    fig.suptitle("IBM hardware: full Trotter is too deep; shallow qDRIFT is better but not yet energy-grade", y=1.03, fontsize=13)
    fig.tight_layout()
    return save_figure(fig, "plot3_hardware_trotter_vs_qdrift")


def write_hardware_markdown_summary(records: list[dict]) -> Path:
    path = TABLES_DIR / "plot3_hardware_summary.md"
    columns = [
        "run_label",
        "hardware_backend",
        "uqk_mode",
        "Nd",
        "Nw",
        "Nmfe",
        "mean_isa_depth",
        "relative_frobenius_error",
        "abs_dC1",
        "abs_dC2",
        "abs_dC3",
    ]
    lines = [
        "| Run | Backend | Mode | Nd | Nw | Nmfe | Mean depth | rel dS_F | abs dC1 | abs dC2 | abs dC3 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in records:
        values = [
            row.get("run_label"),
            row.get("hardware_backend"),
            row.get("uqk_mode"),
            row.get("Nd"),
            row.get("Nw"),
            row.get("Nmfe"),
            format_number(row.get("mean_isa_depth"), 1),
            format_number(row.get("relative_frobenius_error"), 4),
            format_number(row.get("abs_dC1"), 4),
            format_number(row.get("abs_dC2"), 4),
            format_number(row.get("abs_dC3"), 4),
        ]
        lines.append("| " + " | ".join("" if value is None else str(value) for value in values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_plot1_energy_followup_notes(records: list[dict], reference: dict) -> Path:
    path = TABLES_DIR / "plot1_energy_followup_notes.md"
    try:
        exact_solution = solve_projected_unitary_gep(
            reference["correlations"],
            dimension=reference["dimension"],
            dt=reference["dt"],
            threshold=1.0e-5,
        )
        exact_energies = [float(np.real(energy)) for energy in exact_solution["energies"]]
        exact_best = min(
            exact_energies,
            key=lambda energy: abs(energy - reference["fci_ground_energy"]),
        )
        exact_error = abs(exact_best - reference["fci_ground_energy"])
        exact_summary = (
            f"The exact-trotter statevector correlations give a projected UQK "
            f"energy of {exact_best:.8f} hartree, compared with FCI "
            f"{reference['fci_ground_energy']:.8f} hartree "
            f"(absolute error {exact_error:.3e} hartree)."
        )
    except Exception as exc:
        exact_summary = f"Exact-reference GEP solve failed unexpectedly: {exc}"

    lines = [
        "# Plot 1 Energy Follow-Up Notes",
        "",
        exact_summary,
        "",
        "The finite-shot standard-overlap files are intentionally not plotted as an energy convergence panel here. The exact H2 overlap matrix is almost rank deficient, with the physically useful subspace sitting next to very small overlap eigenvalues. Small MFE shot noise therefore produces phase-wrapped or spurious roots in the naive 4D projected unitary GEP unless a stabilization or root-selection protocol is chosen deliberately.",
        "",
        "Plot 1 therefore shows the robust intermediate quantity, the overlap-matrix error. The diagnostic roots below are retained in the table to make the issue transparent.",
        "",
        "| Nmfe | rel dS_F | retained rank | S condition | closest-root error | lowest-root error |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in records:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("Nmfe")),
                    format_number(row.get("relative_frobenius_error"), 4),
                    "" if row.get("retained_rank") is None else str(row.get("retained_rank")),
                    format_number(row.get("S_condition_number"), 3),
                    format_number(row.get("diagnostic_closest_energy_error_hartree"), 4),
                    format_number(row.get("diagnostic_lowest_energy_error_hartree"), 4),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_caveats() -> Path:
    path = TABLES_DIR / "final_figure_caveats.md"
    path.write_text(
        "\n".join(
            [
                "# Final Figure Caveats",
                "",
                "- All final figures reuse existing notebook 03 and assembled hardware data; no sweeps or QPU jobs are rerun.",
                "- Hardware jobs measured C0 through C3, so hardware C4 errors are not plotted.",
                "- The Nd=6 hardware point used a reduced stochastic allocation, Nw=388 and Nmfe=200; Nd=1,2,4,8 production qDRIFT points used Nw=500 and Nmfe=200.",
                "- The hardware qDRIFT points have lower overlap and correlation error than the full Trotter hardware point, but these correlations are still not accurate enough to claim robust final UQK energies.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def main():
    configure_matplotlib()

    reference = load_reference_package()

    standard_records = enrich_standard_baseline(
        read_csv_records(PLOT3_STANDARD_CSV),
        reference,
    )
    exact_stochastic_records = enrich_noiseless_stochastic(
        read_csv_records(PLOT1_EXACT_STOCHASTIC_CSV),
        reference,
        max_power=4,
    )
    finite_stochastic_records = enrich_noiseless_stochastic(
        read_csv_records(PLOT2_STOCHASTIC_CSV),
        reference,
        max_power=4,
    )
    hardware_records = enrich_hardware_records(load_hardware_records(), reference)

    outputs = []
    outputs.extend(
        write_table_pair(
            "plot1_noiseless_standard_baseline_data",
            standard_records,
            [
                "Nmfe",
                "relative_frobenius_error",
                "absolute_frobenius_error",
                "energy_status",
                "diagnostic_closest_energy_error_hartree",
                "diagnostic_closest_energy_hartree",
                "diagnostic_lowest_energy_error_hartree",
                "diagnostic_lowest_energy_hartree",
                "abs_dC1",
                "abs_dC2",
                "abs_dC3",
                "abs_dC4",
                "npz_path",
            ],
        ).values()
    )
    outputs.extend(
        write_table_pair(
            "plot2_exact_stochastic_enriched_errors",
            exact_stochastic_records,
            [
                "Nd",
                "Nw",
                "relative_frobenius_error",
                "absolute_frobenius_error",
                "abs_dC1",
                "abs_dC2",
                "abs_dC3",
                "abs_dC4",
                "npz_path",
            ],
        ).values()
    )
    outputs.extend(
        write_table_pair(
            "plot2_finite_stochastic_enriched_errors",
            finite_stochastic_records,
            [
                "Nd",
                "Nw",
                "Nmfe",
                "total_shots_per_correlation",
                "ratio_nmfe_over_nw",
                "relative_frobenius_error",
                "absolute_frobenius_error",
                "abs_dC1",
                "abs_dC2",
                "abs_dC3",
                "abs_dC4",
                "npz_path",
            ],
        ).values()
    )
    outputs.extend(
        write_table_pair(
            "plot3_hardware_enriched_errors",
            hardware_records,
            [
                "run_label",
                "hardware_backend",
                "uqk_mode",
                "Nd",
                "Nw",
                "Nmfe",
                "total_shots_per_correlation",
                "mean_isa_depth",
                "min_isa_depth",
                "max_isa_depth",
                "mean_cz_count",
                "relative_frobenius_error",
                "absolute_frobenius_error",
                "abs_dC1",
                "abs_dC2",
                "abs_dC3",
                "npz_path",
            ],
        ).values()
    )

    figure_paths = {}
    figure_paths["plot1"] = plot1_standard_baseline(standard_records)
    figure_paths["plot2"] = plot2_noiseless_qdrift(
        exact_stochastic_records,
        finite_stochastic_records,
    )
    figure_paths["plot3"] = plot3_hardware(hardware_records)
    for paths in figure_paths.values():
        outputs.extend(paths.values())

    outputs.append(write_hardware_markdown_summary(hardware_records))
    outputs.append(write_plot1_energy_followup_notes(standard_records, reference))
    outputs.append(write_caveats())
    outputs.append(
        write_json(
            DATA_DIR / "final_plot_generation_manifest.json",
            {
                "generated_at_utc": now_utc(),
                "script": str(SCRIPT_PATH.relative_to(REPO_ROOT)),
                "reference_npz": str(REFERENCE_NPZ),
                "inputs": {
                    "plot1_exact_stochastic_csv": str(PLOT1_EXACT_STOCHASTIC_CSV),
                    "plot2_stochastic_csv": str(PLOT2_STOCHASTIC_CSV),
                    "plot3_standard_csv": str(PLOT3_STANDARD_CSV),
                    "hardware_record_count": len(hardware_records),
                },
                "figures": figure_paths,
                "outputs": [str(path) for path in outputs],
                "caveats": [
                    "Hardware C4 was not measured.",
                    "Nd=6 used Nw=388; Nd=1,2,4,8 production qDRIFT points used Nw=500.",
                    "Hardware qDRIFT improves correlation estimates relative to full Trotter, but does not yet produce robust final energies.",
                ],
            },
        )
    )

    print("Generated final figure package:")
    for path in outputs:
        print(f"  {path.relative_to(REPO_ROOT)}")
    print("\nKey summary:")
    best_hardware = min(
        [row for row in hardware_records if row.get("uqk_mode") == "stochastic"],
        key=lambda row: row["relative_frobenius_error"],
    )
    standard = next(row for row in hardware_records if row.get("uqk_mode") == "standard")
    print(
        "  Hardware full Trotter relative S error: "
        f"{standard['relative_frobenius_error']:.4f}"
    )
    print(
        "  Best hardware qDRIFT relative S error: "
        f"{best_hardware['relative_frobenius_error']:.4f} "
        f"({best_hardware['run_label']}, Nd={best_hardware['Nd']}, "
        f"{best_hardware['hardware_backend']})"
    )
    print("  Hardware C4 was not measured; see final_figure_caveats.md.")


if __name__ == "__main__":
    main()
