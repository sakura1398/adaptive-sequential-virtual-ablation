import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from DataSet import generate_dataset_nonlinear
from StateSpaceModel import (
    ensure_dir,
    build_region_coordinates,
    build_sensor_coordinates,
    build_initial_hidden_state,
    build_observation_matrix,
    build_coupling_matrix,
    build_state_transition_matrix,
    build_noise_covariances,
    simulate_hidden_trajectory,
    simulate_observation_sequence,
    initialize_kalman_prior,
    plot_region_map,
    plot_sensor_output
)

from AdaptiveKalmanModelV2 import run_adaptive_kalman_filter_over_sequence_v2

from VirtualAblationLoopV1 import (
    plot_region_score_heatmap,
    plot_sorted_candidate_scores,
    plot_random_baseline_hist
)

from SequentialGreedyAblationV2 import (
    run_sequential_greedy_ablation_v2
)

from LesionOperatorV2 import hidden_disorder_metric


# =========================================================
# Helper plots
# =========================================================
def plot_lesion_sequence_map(region_coords, lesion_history, title, save_path=None):
    grid_size = int(np.sqrt(len(region_coords)))
    Z = np.zeros((grid_size, grid_size), dtype=float)

    for _, row in lesion_history.iterrows():
        step_id = int(row["step_id"])
        idx = int(row["selected_lesion_idx"])
        _, x, y = region_coords[idx]
        Z[int(y), int(x)] = step_id

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(Z, annot=True, fmt=".0f", cmap="mako", cbar=True, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Region x")
    ax.set_ylabel("Region y")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_burden_over_steps(history, initial_true_burden, initial_est_burden, save_path=None):
    x = [0] + list(history["step_id"].values)
    true_vals = [initial_true_burden] + list(history["post_true_final_burden"].values)
    est_vals = [initial_est_burden] + list(history["post_est_final_burden"].values)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, true_vals, marker="o", label="True burden")
    ax.plot(x, est_vals, marker="s", label="Estimated burden")
    ax.set_title("Sequential Hidden Burden Over Selected Lesions")
    ax.set_xlabel("Lesion step")
    ax.set_ylabel("Mean hidden abnormal burden")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


# =========================================================
# 1. Setup
# =========================================================
output_dir = "results/sequential_greedy_ablation_v2"
ensure_dir(output_dir)

# =========================================================
# 2. Data
# =========================================================
df = generate_dataset_nonlinear(n_samples=100, grid_size=5)
sample_id = 0
df_sample = df[df["sample_id"] == sample_id].copy().reset_index(drop=True)

region_coords = build_region_coordinates(grid_size=5)
sensor_coords = build_sensor_coordinates(df_sample)

# =========================================================
# 3. Initial model
# =========================================================
x0_true = build_initial_hidden_state(df_sample)

C = build_observation_matrix(
    sensor_coords=sensor_coords,
    region_coords=region_coords,
    alpha=1.0
)

A_before = build_coupling_matrix(
    region_coords=region_coords,
    df_sample=df_sample,
    beta=1.0,
    tau=1.0
)

F_before = build_state_transition_matrix(
    A=A_before,
    rho=0.90,
    eta=0.10
)

Q_before, R_before = build_noise_covariances(
    n_regions=len(region_coords),
    n_sensors=len(sensor_coords),
    q=1e-3,
    r=(0.02 ** 2)
)

# =========================================================
# 4. Pre-lesion phase
# =========================================================
n_steps_pre = 8

X_true_pre = simulate_hidden_trajectory(
    F=F_before,
    x0_true=x0_true,
    Q=Q_before,
    n_steps=n_steps_pre,
    seed=42,
    clip_state=True
)

Y_pre = simulate_observation_sequence(
    C=C,
    X_true=X_true_pre,
    R=R_before,
    seed=42
)

x_init_pre, P_init_pre = initialize_kalman_prior(
    n_regions=len(region_coords),
    prior_value=0.20,
    prior_var=0.25
)

pre_boost_schedule = np.ones(n_steps_pre)

akf_pre = run_adaptive_kalman_filter_over_sequence_v2(
    F=F_before,
    C=C,
    Q_init=Q_before,
    R_init=R_before,
    Y=Y_pre,
    x_init=x_init_pre,
    P_init=P_init_pre,
    project_state=True,
    alpha_q=0.08,
    alpha_r=0.08,
    q_min=1e-5,
    q_max=1e-2,
    r_min=1e-5,
    r_max=5e-2,
    lesion_boost_schedule=pre_boost_schedule,
    clamp_indices=None,
    clamp_values=None,
    clamp_variance=1e-5
)

X_upd_pre = akf_pre["X_upd"]
P_list_pre = akf_pre["P_list"]

x_true_pre_final = X_true_pre[-1]
x_est_pre_final = X_upd_pre[-1]
P_pre_final = P_list_pre[-1]
y_pre_final = Y_pre[-1]

initial_true_burden = hidden_disorder_metric(x_true_pre_final)
initial_est_burden = hidden_disorder_metric(x_est_pre_final)

# =========================================================
# 5. Run sequential greedy ablation
# =========================================================
result = run_sequential_greedy_ablation_v2(
    x_true_pre0=x_true_pre_final,
    x_est_pre0=x_est_pre_final,
    P_pre0=P_pre_final,
    A_pre0=A_before,
    Q_pre0=Q_before,
    R_pre0=R_before,
    C=C,
    n_regions=len(region_coords),
    max_lesions=3,
    n_repeats=10,
    n_steps_post=8,
    eps_stop=0.005,
    burden_target=None,   # اگر خواستی می‌توانی مثلاً 0.20 بگذاری
    base_seed=1000
)

history = result["history"]
step_outputs = result["step_outputs"]
stop_reason = result["stop_reason"]

history.to_csv(f"{output_dir}/selected_lesions_history.csv", index=False)

# =========================================================
# 6. Save per-step candidate summaries
# =========================================================
for step_obj in step_outputs:
    step_id = step_obj["step_id"]
    df_trials = step_obj["df_trials"]
    df_summary = step_obj["df_summary"]
    random_scores = step_obj["random_scores"]

    step_dir = os.path.join(output_dir, f"step_{step_id}")
    ensure_dir(step_dir)

    df_trials.to_csv(os.path.join(step_dir, "all_trials.csv"), index=False)
    df_summary.to_csv(os.path.join(step_dir, "candidate_summary.csv"), index=False)

    score_array = np.full(len(region_coords), -1e9, dtype=float)
    for _, row in df_summary.iterrows():
        score_array[int(row["lesion_idx"])] = float(row["ranking_score"])

    plot_region_score_heatmap(
        region_coords=region_coords,
        score_values=score_array,
        title=f"Candidate score map at step {step_id}",
        save_path=os.path.join(step_dir, "candidate_score_map.png"),
        cmap="viridis"
    )

    plot_sorted_candidate_scores(
        df_summary,
        save_path=os.path.join(step_dir, "sorted_candidate_scores.png")
    )

    if len(df_summary[df_summary["is_viable"]]) > 0:
        best_score = float(df_summary[df_summary["is_viable"]].iloc[0]["mean_delta_final_est"])
    else:
        best_score = 0.0

    plot_random_baseline_hist(
        random_scores=random_scores,
        best_score=best_score,
        save_path=os.path.join(step_dir, "random_baseline_hist.png")
    )

# =========================================================
# 7. Global summary plots
# =========================================================
plot_region_map(
    region_coords,
    x_true_pre_final,
    title="True Hidden State Before Sequential Ablation",
    save_path=f"{output_dir}/01_true_hidden_state_before_sequential_ablation.png",
    cmap="magma"
)

plot_region_map(
    region_coords,
    x_est_pre_final,
    title="Estimated Hidden State Before Sequential Ablation",
    save_path=f"{output_dir}/02_estimated_hidden_state_before_sequential_ablation.png",
    cmap="magma"
)

plot_sensor_output(
    df_sample,
    y_pre_final,
    title="Observed Sensor Output Before Sequential Ablation",
    save_path=f"{output_dir}/03_observed_sensor_output_before_sequential_ablation.png"
)

if len(history) > 0:
    plot_lesion_sequence_map(
        region_coords=region_coords,
        lesion_history=history,
        title="Selected lesion sequence map",
        save_path=f"{output_dir}/04_selected_lesion_sequence_map.png"
    )

plot_burden_over_steps(
    history=history,
    initial_true_burden=initial_true_burden,
    initial_est_burden=initial_est_burden,
    save_path=f"{output_dir}/05_burden_over_selected_steps.png"
)

# final states
plot_region_map(
    region_coords,
    result["final_x_true"],
    title="Final True Hidden State After Sequential Ablation",
    save_path=f"{output_dir}/06_final_true_hidden_state.png",
    cmap="magma"
)

plot_region_map(
    region_coords,
    result["final_x_est"],
    title="Final Estimated Hidden State After Sequential Ablation",
    save_path=f"{output_dir}/07_final_estimated_hidden_state.png",
    cmap="magma"
)

# =========================================================
# 8. Console summary
# =========================================================
print("====================================")
print("Sequential Greedy Ablation V2 finished")
print("Stop reason:", stop_reason)
print("Selected lesions:", list(history["selected_lesion_idx"].values) if len(history) > 0 else [])
print()
print("History:")
print(history)
print()
print("Initial true burden:", initial_true_burden)
print("Initial est burden :", initial_est_burden)
print("Final true burden  :", hidden_disorder_metric(result["final_x_true"]))
print("Final est burden   :", hidden_disorder_metric(result["final_x_est"]))
print("Results saved in:", output_dir)
print("====================================")

plt.show()