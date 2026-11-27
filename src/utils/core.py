import argparse
import os

import torch
import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from src.models.residual_model import ResidualMLP


CONSTRAINED_BEST = "constrained_best"
MIN_COST_AT_50PCT = "min_cost_at_50pct"
OPTIMIZATION_CASES = {CONSTRAINED_BEST, MIN_COST_AT_50PCT}

AL_DENSITY_G_CM3 = 2.7
B4C_DENSITY_G_CM3 = 2.52
W_DENSITY_G_CM3 = 19.35
ZNO_DENSITY_G_CM3 = 5.61
UM_TO_CM = 0.0001
BASELINE_AL_THICKNESS_UM = 300.0
BASELINE_ZNO_THICKNESS_UM = 100.0
BASELINE_B4C_THICKNESS_UM = 0.0
BASELINE_W_THICKNESS_UM = 0.0

SUITE_MODELS = [
    {
        "name": "electron_spectrum",
        "model_path": (
            "experiments/surrogate_mlp_electron_spectrum/models/"
            "electron_spectrum_improvement_surrogate.pth"
        ),
        "training_domain_path": "experiments/surrogate_mlp_electron_spectrum/used_dataset.csv",
    },
    {
        "name": "proton_spectrum",
        "model_path": (
            "experiments/surrogate_mlp_proton_spectrum/models/"
            "proton_spectrum_improvement_surrogate.pth"
        ),
        "training_domain_path": "experiments/surrogate_mlp_proton_spectrum/used_dataset.csv",
    },
]

EMPTY_RESULT_COLUMNS = [
    "optimization_case",
    "energy_target",
    "energy_index",
    "Al_thickness_um",
    "B4C_thickness_um",
    "W_thickness_um",
    "ZnO_thickness_um",
    "coating_thickness_um",
    "base_areal_density_g_cm2",
    "added_coating_areal_density_g_cm2",
    "total_areal_density_g_cm2",
    "coating_mass_increase_ratio",
    "selected_energy_column",
    "selected_energy_improvement",
    "pass_coating_thickness",
    "pass_coating_mass",
    "pass_selected_energy",
    "is_feasible",
    "hard_constraints_enforced",
    "recommendation_type",
]

REPORT_COLUMNS = [
    "ZnO_um",
    "energy",
    "Al_um",
    "B4C_um",
    "W_um",
    "B4C_plus_W_um",
    "total_thickness_um",
    "added_areal_density_g_cm2",
    "total_areal_density_g_cm2",
    "mass_increase_pct",
    "selected_improvement",
]


def parse_float_values(values_str: str):
    return [float(item.strip()) for item in values_str.split(",") if item.strip()]


def parse_bounds(value: str):
    values = parse_float_values(value)
    if len(values) != 2:
        raise argparse.ArgumentTypeError(f"Expected two comma-separated values, got {value}")
    if values[0] > values[1]:
        raise argparse.ArgumentTypeError(f"Lower bound must be <= upper bound, got {value}")
    return tuple(values)


def calc_areal_density(
    al_thickness_um: float,
    b4c_thickness_um: float,
    w_thickness_um: float,
    zno_thickness_um: float,
):
    al_areal_density = AL_DENSITY_G_CM3 * UM_TO_CM * al_thickness_um
    b4c_areal_density = B4C_DENSITY_G_CM3 * UM_TO_CM * b4c_thickness_um
    w_areal_density = W_DENSITY_G_CM3 * UM_TO_CM * w_thickness_um
    zno_areal_density = ZNO_DENSITY_G_CM3 * UM_TO_CM * zno_thickness_um
    structural_areal_density = al_areal_density + zno_areal_density
    coating_areal_density = b4c_areal_density + w_areal_density
    total_areal_density = structural_areal_density + coating_areal_density
    baseline_areal_density = (
        AL_DENSITY_G_CM3 * UM_TO_CM * BASELINE_AL_THICKNESS_UM
        + B4C_DENSITY_G_CM3 * UM_TO_CM * BASELINE_B4C_THICKNESS_UM
        + W_DENSITY_G_CM3 * UM_TO_CM * BASELINE_W_THICKNESS_UM
        + ZNO_DENSITY_G_CM3 * UM_TO_CM * BASELINE_ZNO_THICKNESS_UM
    )
    added_areal_density = total_areal_density - baseline_areal_density
    return {
        "Al_areal_density_g_cm2": al_areal_density,
        "B4C_areal_density_g_cm2": b4c_areal_density,
        "W_areal_density_g_cm2": w_areal_density,
        "ZnO_areal_density_g_cm2": zno_areal_density,
        "base_areal_density_g_cm2": baseline_areal_density,
        "structural_areal_density_g_cm2": structural_areal_density,
        "added_coating_areal_density_g_cm2": added_areal_density,
        "total_areal_density_g_cm2": total_areal_density,
        "coating_mass_increase_ratio": added_areal_density / baseline_areal_density,
    }


def load_residual_mlp_model(model_path: str):
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    params = checkpoint["params"]
    model = ResidualMLP(
        input_dim=checkpoint["input_dim"],
        output_dim=checkpoint["output_dim"],
        hidden_dim=params["hidden_dim"],
        num_blocks=params["num_blocks"],
        dropout=params["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def build_model_input(
    checkpoint,
    al_thickness_um: float,
    b4c_thickness_um: float,
    w_thickness_um: float,
    zno_thickness_um: float,
):
    values = {
        "Al_thickness_um": al_thickness_um,
        "B4C_thickness_um": b4c_thickness_um,
        "W_thickness_um": w_thickness_um,
        "ZnO_thickness_um": zno_thickness_um,
    }
    input_cols = checkpoint.get("input_cols") or [
        "Al_thickness_um",
        "B4C_thickness_um",
        "W_thickness_um",
        "ZnO_thickness_um",
    ][: checkpoint["input_dim"]]
    missing_cols = [col for col in input_cols if col not in values]
    if missing_cols:
        raise KeyError(f"Model input columns are not supported: {missing_cols}")
    return np.array([[values[col] for col in input_cols]], dtype=float)


def predict_improvement(model, checkpoint, X: np.ndarray):
    X_scaled = checkpoint["x_scaler"].transform(X)
    with torch.no_grad():
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        y_scaled = model(X_tensor).numpy()
    return checkpoint["y_scaler"].inverse_transform(y_scaled)


def load_training_domain_bounds(
    training_domain_path: str,
    margin_um: float = 0.0,
):
    if not training_domain_path:
        return None
    if not os.path.exists(training_domain_path):
        print(f"Training domain file not found, fallback to default bounds: {training_domain_path}")
        return None

    df = pd.read_csv(training_domain_path)
    df.columns = [str(col).strip() for col in df.columns]
    required_cols = ["B4C_thickness_um", "W_thickness_um", "ZnO_thickness_um"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"Training domain file misses columns {missing_cols}, fallback to default bounds.")
        return None

    for col in required_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=required_cols)

    def make_bounds(domain_df):
        return {
            "b4c_bounds": (
                max(0.0, float(domain_df["B4C_thickness_um"].min()) - margin_um),
                float(domain_df["B4C_thickness_um"].max()) + margin_um,
            ),
            "w_bounds": (
                max(0.0, float(domain_df["W_thickness_um"].min()) - margin_um),
                float(domain_df["W_thickness_um"].max()) + margin_um,
            ),
        }

    bounds = make_bounds(df)
    print("\n====== Training-domain bounds, global ======")
    print(f"B4C={bounds['b4c_bounds']} | W={bounds['w_bounds']}")
    return bounds


def constrain_bounds_by_hard_limits(
    b4c_bounds,
    w_bounds,
    al_thickness_um: float,
    zno_thickness_um: float,
    max_coating_thickness_um: float,
    max_coating_mass_increase_ratio: float,
):
    thickness_room = max(0.0, max_coating_thickness_um - zno_thickness_um)
    baseline_areal_density = (
        AL_DENSITY_G_CM3 * UM_TO_CM * BASELINE_AL_THICKNESS_UM
        + ZNO_DENSITY_G_CM3 * UM_TO_CM * BASELINE_ZNO_THICKNESS_UM
    )
    structural_areal_density = (
        AL_DENSITY_G_CM3 * UM_TO_CM * al_thickness_um
        + ZNO_DENSITY_G_CM3 * UM_TO_CM * zno_thickness_um
    )
    max_total_areal_density = baseline_areal_density * (
        1.0 + max_coating_mass_increase_ratio
    )
    added_mass_room = max_total_areal_density - structural_areal_density
    constrained_b4c = (
        max(0.0, b4c_bounds[0]),
        min(
            b4c_bounds[1],
            thickness_room,
            added_mass_room / (B4C_DENSITY_G_CM3 * UM_TO_CM),
        ),
    )
    constrained_w = (
        max(0.0, w_bounds[0]),
        min(
            w_bounds[1],
            thickness_room,
            added_mass_room / (W_DENSITY_G_CM3 * UM_TO_CM),
        ),
    )
    if constrained_b4c[0] > constrained_b4c[1] or constrained_w[0] > constrained_w[1]:
        raise ValueError(
            "No feasible search bounds remain after applying thickness/mass constraints: "
            f"ZnO={zno_thickness_um}, B4C={constrained_b4c}, W={constrained_w}"
        )
    return constrained_b4c, constrained_w


class FixedZnOEnergyProblem(ElementwiseProblem):
    def __init__(
        self,
        model,
        checkpoint,
        fixed_zno_thickness_um: float,
        energy_index: int,
        al_thickness_um: float = 300.0,
        b4c_bounds=(0.0, 450.0),
        w_bounds=(0.0, 60.0),
        max_coating_thickness_um: float = 500.0,
        max_coating_mass_increase_ratio: float = 0.15,
        min_required_improvement: float | None = None,
        enforce_hard_constraints: bool = True,
    ):
        n_ieq_constr = int(enforce_hard_constraints) * 2
        if min_required_improvement is not None:
            n_ieq_constr += 1
        super().__init__(
            n_var=2,
            n_obj=3,
            n_ieq_constr=n_ieq_constr,
            xl=np.array([b4c_bounds[0], w_bounds[0]], dtype=float),
            xu=np.array([b4c_bounds[1], w_bounds[1]], dtype=float),
        )
        self.model = model
        self.checkpoint = checkpoint
        self.fixed_zno_thickness_um = fixed_zno_thickness_um
        self.energy_index = energy_index
        self.al_thickness_um = al_thickness_um
        self.max_coating_thickness_um = max_coating_thickness_um
        self.max_coating_mass_increase_ratio = max_coating_mass_increase_ratio
        self.min_required_improvement = min_required_improvement
        self.enforce_hard_constraints = enforce_hard_constraints

    def _evaluate(self, x, out, *args, **kwargs):
        b4c = float(x[0])
        w = float(x[1])
        zno = self.fixed_zno_thickness_um
        coating_thickness = b4c + w + zno
        X_model = build_model_input(self.checkpoint, self.al_thickness_um, b4c, w, zno)
        y_pred = predict_improvement(self.model, self.checkpoint, X_model)[0]
        selected_improvement = float(y_pred[self.energy_index])
        density = calc_areal_density(self.al_thickness_um, b4c, w, zno)

        out["F"] = [
            density["total_areal_density_g_cm2"],
            coating_thickness,
            -selected_improvement,
        ]

        constraints = []
        if self.enforce_hard_constraints:
            constraints.extend(
                [
                    coating_thickness - self.max_coating_thickness_um,
                    density["coating_mass_increase_ratio"]
                    - self.max_coating_mass_increase_ratio,
                ]
            )
        if self.min_required_improvement is not None:
            constraints.append(self.min_required_improvement - selected_improvement)
        out["G"] = constraints


def case_sort_spec(optimization_case: str):
    if optimization_case == MIN_COST_AT_50PCT:
        return (
            [
                "is_feasible",
                "total_areal_density_g_cm2",
                "coating_thickness_um",
                "selected_energy_improvement",
            ],
            [False, True, True, False],
        )
    return (
        [
            "is_feasible",
            "selected_energy_improvement",
            "total_areal_density_g_cm2",
            "coating_thickness_um",
        ],
        [False, False, True, True],
    )


def build_readable_recommendation_df(recommendation_df: pd.DataFrame):
    if len(recommendation_df) == 0:
        return pd.DataFrame(columns=REPORT_COLUMNS)

    df = recommendation_df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    readable = pd.DataFrame(
        {
            "ZnO_um": df["ZnO_thickness_um"],
            "energy": df["energy_target"],
            "Al_um": df["Al_thickness_um"],
            "B4C_um": df["B4C_thickness_um"],
            "W_um": df["W_thickness_um"],
            "B4C_plus_W_um": df["B4C_thickness_um"] + df["W_thickness_um"],
            "total_thickness_um": df["coating_thickness_um"],
            "added_areal_density_g_cm2": df["added_coating_areal_density_g_cm2"],
            "total_areal_density_g_cm2": df["total_areal_density_g_cm2"],
            "mass_increase_pct": df["coating_mass_increase_ratio"] * 100.0,
            "selected_improvement": df["selected_energy_improvement"],
        }
    )
    round_map = {
        "ZnO_um": 0,
        "Al_um": 0,
        "B4C_um": 3,
        "W_um": 3,
        "B4C_plus_W_um": 3,
        "total_thickness_um": 3,
        "added_areal_density_g_cm2": 6,
        "total_areal_density_g_cm2": 6,
        "mass_increase_pct": 2,
        "selected_improvement": 4,
    }
    for col in readable.columns:
        if col.startswith("pred_"):
            round_map[col] = 4
    return readable.round(round_map)


def build_output_targets(output_cols):
    return [
        (output_col.replace("improvement_", ""), index, f"pred_{output_col}")
        for index, output_col in enumerate(output_cols)
    ]


def build_result_row(
    model,
    checkpoint,
    x_opt,
    f_opt,
    fixed_zno_thickness_um: float,
    energy_label: str,
    energy_index: int,
    energy_column: str,
    output_cols,
    al_thickness_um: float,
    max_coating_thickness_um: float,
    max_coating_mass_increase_ratio: float,
    min_required_improvement: float | None,
    enforce_hard_constraints: bool,
    optimization_case: str,
):
    b4c = float(x_opt[0])
    w = float(x_opt[1])
    zno = float(fixed_zno_thickness_um)
    coating_thickness = b4c + w + zno
    X_model = build_model_input(checkpoint, al_thickness_um, b4c, w, zno)
    improvements = [float(value) for value in predict_improvement(model, checkpoint, X_model)[0]]
    selected_improvement = float(improvements[energy_index])
    density = calc_areal_density(al_thickness_um, b4c, w, zno)

    pass_coating_thickness = coating_thickness <= max_coating_thickness_um
    pass_coating_mass = density["coating_mass_increase_ratio"] <= max_coating_mass_increase_ratio
    pass_selected_energy = (
        True if min_required_improvement is None else selected_improvement >= min_required_improvement
    )
    hard_constraints_pass = (
        pass_coating_thickness and pass_coating_mass if enforce_hard_constraints else True
    )
    row = {
        "energy_target": energy_label,
        "energy_index": energy_index,
        "Al_thickness_um": al_thickness_um,
        "B4C_thickness_um": b4c,
        "W_thickness_um": w,
        "ZnO_thickness_um": zno,
        "coating_thickness_um": coating_thickness,
        **density,
        "selected_energy_column": energy_column,
        "selected_energy_improvement": selected_improvement,
        "pred_min_improvement": min(improvements),
        "pred_mean_improvement": float(np.mean(improvements)),
        "pass_coating_thickness": pass_coating_thickness,
        "pass_coating_mass": pass_coating_mass,
        "pass_selected_energy": pass_selected_energy,
        "is_feasible": hard_constraints_pass and pass_selected_energy,
        "hard_constraints_enforced": enforce_hard_constraints,
        "optimization_case": optimization_case,
        "objective_1_total_areal_density": float(f_opt[0]),
        "objective_2_coating_thickness": float(f_opt[1]),
        "objective_3_neg_selected_improvement": float(f_opt[2]),
    }
    for output_col, value in zip(output_cols, improvements):
        row[f"pred_{output_col}"] = value
    return row


def run_nsga2_for_fixed_zno_energy(
    model,
    checkpoint,
    fixed_zno_thickness_um: float,
    energy_label: str,
    energy_index: int,
    energy_column: str,
    output_cols,
    al_thickness_um: float = 300.0,
    max_coating_thickness_um: float = 500.0,
    max_coating_mass_increase_ratio: float = 0.15,
    min_required_improvement: float | None = None,
    b4c_bounds=(0.0, 450.0),
    w_bounds=(0.0, 60.0),
    enforce_hard_constraints: bool = True,
    optimization_case: str = CONSTRAINED_BEST,
    pop_size: int = 100,
    n_gen: int = 200,
    seed: int = 42,
):
    problem = FixedZnOEnergyProblem(
        model=model,
        checkpoint=checkpoint,
        fixed_zno_thickness_um=fixed_zno_thickness_um,
        energy_index=energy_index,
        al_thickness_um=al_thickness_um,
        b4c_bounds=b4c_bounds,
        w_bounds=w_bounds,
        max_coating_thickness_um=max_coating_thickness_um,
        max_coating_mass_increase_ratio=max_coating_mass_increase_ratio,
        min_required_improvement=min_required_improvement,
        enforce_hard_constraints=enforce_hard_constraints,
    )
    result = minimize(
        problem,
        NSGA2(pop_size=pop_size, eliminate_duplicates=True),
        get_termination("n_gen", n_gen),
        seed=seed,
        verbose=False,
    )
    if result.X is None or len(result.X) == 0:
        print(f"ZnO={fixed_zno_thickness_um:.0f} um | {energy_label} | no candidates")
        return pd.DataFrame()

    rows = [
        build_result_row(
            model=model,
            checkpoint=checkpoint,
            x_opt=result.X[i],
            f_opt=result.F[i],
            fixed_zno_thickness_um=fixed_zno_thickness_um,
            energy_label=energy_label,
            energy_index=energy_index,
            energy_column=energy_column,
            output_cols=output_cols,
            al_thickness_um=al_thickness_um,
            max_coating_thickness_um=max_coating_thickness_um,
            max_coating_mass_increase_ratio=max_coating_mass_increase_ratio,
            min_required_improvement=min_required_improvement,
            enforce_hard_constraints=enforce_hard_constraints,
            optimization_case=optimization_case,
        )
        for i in range(len(result.X))
    ]

    sort_cols, ascending = case_sort_spec(optimization_case)
    df_sorted = (
        pd.DataFrame(rows)
        .sort_values(by=sort_cols, ascending=ascending)
        .reset_index(drop=True)
    )
    feasible_df = df_sorted[df_sorted["is_feasible"]].copy()
    print(
        f"ZnO={fixed_zno_thickness_um:.0f} um | {energy_label} | "
        f"Pareto={len(df_sorted)} | Feasible={len(feasible_df)}"
    )
    return df_sorted


def write_empty_result_files(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    pd.DataFrame(columns=REPORT_COLUMNS).to_csv(
        os.path.join(output_dir, "recommended_candidate_overall.csv"),
        index=False,
        encoding="utf-8-sig",
    )


def write_merged_outputs(
    output_dir: str,
    merged_df: pd.DataFrame,
    optimization_case: str,
    save_all_candidates: bool = False,
):
    merged_path = os.path.join(output_dir, "all_zno_energy_pareto_candidates.csv")
    feasible_path = os.path.join(output_dir, "all_zno_energy_feasible_candidates.csv")
    feasible_df = merged_df[merged_df["is_feasible"]].copy()
    if save_all_candidates:
        merged_df.to_csv(merged_path, index=False, encoding="utf-8-sig")
        feasible_df.to_csv(feasible_path, index=False, encoding="utf-8-sig")

    if len(feasible_df) > 0:
        overall_sort = case_sort_spec(optimization_case)
        overall_recommendation_df = feasible_df.sort_values(
            by=overall_sort[0],
            ascending=overall_sort[1],
        ).reset_index(drop=True)
        overall_recommendation_df["recommendation_type"] = "overall_ranked"
    else:
        overall_recommendation_df = pd.DataFrame(columns=EMPTY_RESULT_COLUMNS)

    build_readable_recommendation_df(overall_recommendation_df).to_csv(
        os.path.join(output_dir, "recommended_candidate_overall.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    return feasible_df, merged_path, feasible_path


def run_nsga2_search(
    model_path: str,
    output_dir: str,
    zno_values,
    al_thickness_um: float = 300.0,
    max_coating_thickness_um: float = 500.0,
    max_coating_mass_increase_ratio: float = 0.15,
    min_required_improvement: float | None = None,
    b4c_bounds=(0.0, 450.0),
    w_bounds=(0.0, 60.0),
    training_domain_bounds=None,
    enforce_hard_constraints: bool = True,
    optimization_case: str = CONSTRAINED_BEST,
    pop_size: int = 100,
    n_gen: int = 200,
    seed: int = 42,
    save_all_candidates: bool = False,
):
    os.makedirs(output_dir, exist_ok=True)
    model, checkpoint = load_residual_mlp_model(model_path)
    output_cols = checkpoint.get("output_cols") or [
        f"output_{i}" for i in range(checkpoint["output_dim"])
    ]
    energy_targets = build_output_targets(output_cols)
    all_results = []

    for zno in zno_values:
        search_b4c_bounds = (
            training_domain_bounds["b4c_bounds"] if training_domain_bounds else b4c_bounds
        )
        search_w_bounds = (
            training_domain_bounds["w_bounds"] if training_domain_bounds else w_bounds
        )
        if enforce_hard_constraints:
            try:
                search_b4c_bounds, search_w_bounds = constrain_bounds_by_hard_limits(
                    b4c_bounds=search_b4c_bounds,
                    w_bounds=search_w_bounds,
                    al_thickness_um=al_thickness_um,
                    zno_thickness_um=float(zno),
                    max_coating_thickness_um=max_coating_thickness_um,
                    max_coating_mass_increase_ratio=max_coating_mass_increase_ratio,
                )
            except ValueError as exc:
                print(f"ZnO={float(zno):.0f} um | skipped: {exc}")
                continue

        for energy_label, energy_index, energy_column in energy_targets:
            df_result = run_nsga2_for_fixed_zno_energy(
                model=model,
                checkpoint=checkpoint,
                fixed_zno_thickness_um=float(zno),
                energy_label=energy_label,
                energy_index=energy_index,
                energy_column=energy_column,
                output_cols=output_cols,
                al_thickness_um=al_thickness_um,
                max_coating_thickness_um=max_coating_thickness_um,
                max_coating_mass_increase_ratio=max_coating_mass_increase_ratio,
                min_required_improvement=min_required_improvement,
                b4c_bounds=search_b4c_bounds,
                w_bounds=search_w_bounds,
                enforce_hard_constraints=enforce_hard_constraints,
                optimization_case=optimization_case,
                pop_size=pop_size,
                n_gen=n_gen,
                seed=seed,
            )
            if len(df_result) > 0:
                all_results.append(df_result)

    if len(all_results) == 0:
        write_empty_result_files(output_dir)
        print("No candidates were found for any ZnO/energy combination.")
        return None, None

    sort_cols, ascending = case_sort_spec(optimization_case)
    merged_df = (
        pd.concat(all_results, axis=0, ignore_index=True)
        .sort_values(by=sort_cols, ascending=ascending)
        .reset_index(drop=True)
    )
    feasible_df, merged_path, feasible_path = write_merged_outputs(
        output_dir,
        merged_df,
        optimization_case,
        save_all_candidates=save_all_candidates,
    )
    print("\n====== NSGA-II optimization complete ======")
    print("ZnO values:", zno_values)
    print("Energy targets:", [item[0] for item in energy_targets])
    print("Merged Pareto candidates:", len(merged_df))
    print("Merged feasible candidates:", len(feasible_df))
    if save_all_candidates:
        print("Merged Pareto file:", merged_path)
        print("Merged feasible file:", feasible_path)
    print("Recommended overall file:", os.path.join(output_dir, "recommended_candidate_overall.csv"))
    return merged_df, feasible_df


def normalize_optimization_cases(value: str):
    value = str(value).strip().lower()
    if value == "both":
        return [CONSTRAINED_BEST, MIN_COST_AT_50PCT]
    if value not in OPTIMIZATION_CASES:
        valid = ", ".join(sorted([*OPTIMIZATION_CASES, "both"]))
        raise ValueError(f"Unknown optimization case: {value}. Valid: {valid}")
    return [value]


def prepare_training_domain_bounds(
    training_domain_path: str,
    b4c_bounds,
    w_bounds,
    domain_margin_um: float,
):
    if b4c_bounds is not None and w_bounds is not None:
        print("\n====== Manual bounds ======")
        print(f"B4C={b4c_bounds} | W={w_bounds}")
        return None

    training_domain_bounds = load_training_domain_bounds(
        training_domain_path,
        margin_um=domain_margin_um,
    )
    if training_domain_bounds:
        if b4c_bounds is not None:
            training_domain_bounds["b4c_bounds"] = b4c_bounds
        if w_bounds is not None:
            training_domain_bounds["w_bounds"] = w_bounds
    return training_domain_bounds


def run_single_model_cases(
    model_path: str,
    output_dir: str,
    training_domain_path: str,
    optimization_cases,
    zno_values,
    al_thickness_um: float,
    max_coating_thickness_um: float,
    max_coating_mass_increase_ratio: float,
    target_improvement: float,
    constrained_min_required_improvement: float | None,
    b4c_bounds,
    w_bounds,
    domain_margin_um: float,
    pop_size: int,
    n_gen: int,
    seed: int,
    save_all_candidates: bool,
):
    default_b4c_bounds = b4c_bounds if b4c_bounds is not None else (0.0, 450.0)
    default_w_bounds = w_bounds if w_bounds is not None else (0.0, 60.0)
    training_domain_bounds = prepare_training_domain_bounds(
        training_domain_path,
        b4c_bounds,
        w_bounds,
        domain_margin_um,
    )

    outputs = []
    for optimization_case in optimization_cases:
        case_output_dir = (
            output_dir
            if len(optimization_cases) == 1
            else os.path.join(output_dir, optimization_case)
        )
        enforce_hard_constraints = optimization_case == CONSTRAINED_BEST
        min_required_improvement = (
            target_improvement
            if optimization_case == MIN_COST_AT_50PCT
            else constrained_min_required_improvement
        )
        print(f"\n====== Running optimization case: {optimization_case} ======")
        outputs.append(
            (
                optimization_case,
                *run_nsga2_search(
                    model_path=model_path,
                    output_dir=case_output_dir,
                    zno_values=zno_values,
                    al_thickness_um=al_thickness_um,
                    max_coating_thickness_um=max_coating_thickness_um,
                    max_coating_mass_increase_ratio=max_coating_mass_increase_ratio,
                    min_required_improvement=min_required_improvement,
                    b4c_bounds=default_b4c_bounds,
                    w_bounds=default_w_bounds,
                    training_domain_bounds=training_domain_bounds,
                    enforce_hard_constraints=enforce_hard_constraints,
                    optimization_case=optimization_case,
                    pop_size=pop_size,
                    n_gen=n_gen,
                    seed=seed,
                    save_all_candidates=save_all_candidates,
                ),
            )
        )
    return outputs


def run_suite(args, optimization_cases):
    zno_values = parse_float_values(args.zno_values)
    for suite_model in SUITE_MODELS:
        print(f"\n====== Running suite model: {suite_model['name']} ======")
        run_single_model_cases(
            model_path=suite_model["model_path"],
            output_dir=os.path.join(args.output_dir, suite_model["name"]),
            training_domain_path=suite_model["training_domain_path"],
            optimization_cases=optimization_cases,
            zno_values=zno_values,
            al_thickness_um=args.al_thickness_um,
            max_coating_thickness_um=args.max_coating_thickness_um,
            max_coating_mass_increase_ratio=args.max_coating_mass_increase_ratio,
            target_improvement=args.target_improvement,
            constrained_min_required_improvement=args.min_required_improvement,
            b4c_bounds=args.b4c_bounds,
            w_bounds=args.w_bounds,
            domain_margin_um=args.domain_margin_um,
            pop_size=args.pop_size,
            n_gen=args.n_gen,
            seed=args.seed,
            save_all_candidates=args.save_all_candidates,
        )


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_suite", action="store_true")
    parser.add_argument("--model_path", type=str, default=SUITE_MODELS[1]["model_path"])
    parser.add_argument(
        "--output_dir",
        type=str,
        default="experiments/nsga2_spectrum_optimization",
    )
    parser.add_argument("--zno_values", type=str, default="50,100,150,200")
    parser.add_argument(
        "--optimization_case",
        type=str,
        default="both",
        choices=[CONSTRAINED_BEST, MIN_COST_AT_50PCT, "both"],
    )
    parser.add_argument("--target_improvement", type=float, default=0.5)
    parser.add_argument("--al_thickness_um", type=float, default=300.0)
    parser.add_argument("--max_coating_thickness_um", type=float, default=500.0)
    parser.add_argument("--max_coating_mass_increase_ratio", type=float, default=0.15)
    parser.add_argument("--min_required_improvement", type=float, default=None)
    parser.add_argument("--b4c_bounds", type=parse_bounds, default=None)
    parser.add_argument("--w_bounds", type=parse_bounds, default=None)
    parser.add_argument(
        "--training_domain_path",
        type=str,
        default=SUITE_MODELS[1]["training_domain_path"],
    )
    parser.add_argument("--domain_margin_um", type=float, default=0.0)
    parser.add_argument("--pop_size", type=int, default=100)
    parser.add_argument("--n_gen", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save_all_candidates",
        action="store_true",
        help="Save full Pareto and feasible candidate CSVs.",
    )
    return parser


def main():
    args = build_parser().parse_args()
    optimization_cases = normalize_optimization_cases(args.optimization_case)
    if args.run_suite:
        run_suite(args, optimization_cases)
        return

    run_single_model_cases(
        model_path=args.model_path,
        output_dir=args.output_dir,
        training_domain_path=args.training_domain_path,
        optimization_cases=optimization_cases,
        zno_values=parse_float_values(args.zno_values),
        al_thickness_um=args.al_thickness_um,
        max_coating_thickness_um=args.max_coating_thickness_um,
        max_coating_mass_increase_ratio=args.max_coating_mass_increase_ratio,
        target_improvement=(
            args.min_required_improvement
            if args.min_required_improvement is not None
            else args.target_improvement
        ),
        constrained_min_required_improvement=args.min_required_improvement,
        b4c_bounds=args.b4c_bounds,
        w_bounds=args.w_bounds,
        domain_margin_um=args.domain_margin_um,
        pop_size=args.pop_size,
        n_gen=args.n_gen,
        seed=args.seed,
        save_all_candidates=args.save_all_candidates,
    )
