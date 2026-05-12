import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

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
    plot_matrix,
    plot_sensor_output,
    plot_mean_state_trajectory,
    plot_uncertainty_trace,
    plot_innovation_norm
)

from AdaptiveKalmanModelV2 import (
    run_adaptive_kalman_filter_over_sequence_v2,
    plot_adaptive_noise_levels,
    plot_qr_ratio
)

from LesionOperatorV2 import hidden_disorder_metric

from VirtualAblationLoopV1 import (
    evaluate_all_candidates_v1,
    sample_random_baseline_v1,
    run_single_candidate_trial_v1,
    plot_region_score_heatmap,
    plot_region_viability_heatmap,
    plot_sorted_candidate_scores,
    plot_random_baseline_hist
)


def plot_before_after_disorder(
    pre_true_final,
    pre_est_final,
    post_true_initial,
    post_true_final,
    post_est_final,
    save_path=None
):
    labels = [
        "Pre true final",
        "Pre est final",
        "Post true initial",
        "Post true final",
        "Post est final"
    ]
    values = [
        hidden_disorder_metric(pre_true_final),
        hidden_disorder_metric(pre_est_final),
        hidden_disorder_metric(post_true_initial),
        hidden_disorder_metric(post_true_final),
        hidden_disorder_metric(post_est_final)
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, values)
    ax.set_title("Hidden Disorder Before and After Lesion")
    ax.set_ylabel("Mean hidden abnormal burden")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


# =========================================================
# 1. Setup
# =========================================================
output_dir = "results/virtual_ablation_loop_v1"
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

# =========================================================
# 5. Evaluate all candidate lesions with repeated runs
# =========================================================
df_trials, df_summary = evaluate_all_candidates_v1(
    x_true_pre_final=x_true_pre_final,
    x_est_pre_final=x_est_pre_final,
    P_pre_final=P_pre_final,
    A_before=A_before,
    Q_before=Q_before,
    R_before=R_before,
    C=C,
    n_regions=len(region_coords),
    n_repeats=10,
    n_steps_post=8,
    base_seed=1000
)

df_trials.to_csv(f"{output_dir}/all_candidate_trials.csv", index=False)
df_summary.to_csv(f"{output_dir}/candidate_summary.csv", index=False)

best_row = df_summary.iloc[0]
best_region_idx = int(best_row["lesion_idx"])
best_score = float(best_row["mean_delta_final_est"])

# =========================================================
# 6. Random baseline
# =========================================================
random_scores = sample_random_baseline_v1(df_summary, n_samples=1000, seed=123)

# =========================================================
# 7. Run one detailed representative experiment for the best candidate
# =========================================================
best_detailed = run_single_candidate_trial_v1(
    lesion_idx=best_region_idx,
    x_true_pre_final=x_true_pre_final,
    x_est_pre_final=x_est_pre_final,
    P_pre_final=P_pre_final,
    A_before=A_before,
    Q_before=Q_before,
    R_before=R_before,
    C=C,
    n_steps_post=8,
    post_boost_schedule=np.array([5.0, 3.0, 2.0, 1.5, 1.2, 1.1, 1.0, 1.0], dtype=float),
    seed_dyn=2024,
    seed_obs=2025,
    return_detailed=True
)

det = best_detailed["detailed"]

x_true_post0 = det["x_true_post0"]
A_after = det["A_after"]
F_after = det["F_after"]
X_true_post = det["X_true_post"]
X_upd_post = det["X_upd_post"]
P_list_post = det["P_list_post"]
innovation_list_post = det["innovation_list_post"]
q_post = det["q_post"]
r_post = det["r_post"]
y_post_initial = det["y_post_initial"]
y_post_final = det["y_post_final"]
P_post_final = det["P_post_final"]

x_true_post_final = X_true_post[-1]
x_est_post_final = X_upd_post[-1]

# =========================================================
# 8. Console summary
# =========================================================
print("====================================")
print("Virtual Ablation Loop V1 finished")
print("Best first lesion region index:", best_region_idx)
print("Best ranking score (mean delta_final_est):", best_score)
print()
print("Top 5 candidates:")
print(df_summary.head(5)[[
    "lesion_idx",
    "is_viable",
    "mean_delta_final_est",
    "std_delta_final_est",
    "mean_delta_final_true",
    "std_delta_final_true"
]])
print()
if len(random_scores) > 0:
    print("Random baseline mean score:", float(np.mean(random_scores)))
    print("Random baseline std score :", float(np.std(random_scores, ddof=1)))
print("Results saved in:", output_dir)
print("====================================")

# =========================================================
# 9. Summary plots for ranking
# =========================================================
score_array = np.full(len(region_coords), -1e9, dtype=float)
viable_array = np.zeros(len(region_coords), dtype=float)

for _, row in df_summary.iterrows():
    idx = int(row["lesion_idx"])
    score_array[idx] = float(row["ranking_score"])
    viable_array[idx] = 1.0 if bool(row["is_viable"]) else 0.0

plot_region_map(
    region_coords,
    x_true_pre_final,
    title="True Hidden State Before Lesion (final pre-lesion step)",
    save_path=f"{output_dir}/01_true_hidden_state_before_lesion.png",
    cmap="magma"
)

plot_region_map(
    region_coords,
    x_est_pre_final,
    title="Estimated Hidden State Before Lesion",
    save_path=f"{output_dir}/02_estimated_hidden_state_before_lesion.png",
    cmap="magma"
)

plot_region_score_heatmap(
    region_coords,
    score_array,
    title="Candidate Score Map (mean final estimated disorder reduction)",
    save_path=f"{output_dir}/03_candidate_score_map.png",
    cmap="viridis"
)

plot_region_viability_heatmap(
    region_coords,
    viable_array,
    title="Candidate Viability Map",
    save_path=f"{output_dir}/04_candidate_viability_map.png",
    cmap="mako"
)

plot_sorted_candidate_scores(
    df_summary,
    save_path=f"{output_dir}/05_sorted_candidate_scores.png"
)

plot_random_baseline_hist(
    random_scores,
    best_score,
    save_path=f"{output_dir}/06_random_baseline_hist.png"
)

# =========================================================
# 10. Detailed plots for best candidate
# =========================================================
plot_region_map(
    region_coords,
    x_true_post0,
    title=f"Immediate Post-Lesion Hidden State (best region {best_region_idx})",
    save_path=f"{output_dir}/07_best_immediate_post_lesion_hidden_state.png",
    cmap="magma"
)

plot_region_map(
    region_coords,
    x_true_post_final,
    title=f"True Hidden State After Post-Lesion Adaptation (best region {best_region_idx})",
    save_path=f"{output_dir}/08_best_true_hidden_state_post_lesion_final.png",
    cmap="magma"
)

plot_region_map(
    region_coords,
    x_est_post_final,
    title=f"Estimated Hidden State After Post-Lesion Adaptation (best region {best_region_idx})",
    save_path=f"{output_dir}/09_best_estimated_hidden_state_post_lesion_final.png",
    cmap="magma"
)

plot_matrix(
    A_before,
    title="Coupling Matrix Before Lesion",
    save_path=f"{output_dir}/10_coupling_matrix_before_lesion.png",
    cmap="viridis"
)

plot_matrix(
    A_after,
    title=f"Coupling Matrix After Lesion (best region {best_region_idx})",
    save_path=f"{output_dir}/11_coupling_matrix_after_lesion.png",
    cmap="viridis"
)

plot_matrix(
    F_before,
    title="State Transition Matrix Before Lesion",
    save_path=f"{output_dir}/12_state_transition_before_lesion.png",
    cmap="viridis"
)

plot_matrix(
    F_after,
    title=f"State Transition Matrix After Lesion (best region {best_region_idx})",
    save_path=f"{output_dir}/13_state_transition_after_lesion.png",
    cmap="viridis"
)

plot_sensor_output(
    df_sample,
    y_pre_final,
    title="Observed Sensor Output Before Lesion (final pre-lesion step)",
    save_path=f"{output_dir}/14_observed_sensor_output_before_lesion.png"
)

plot_sensor_output(
    df_sample,
    y_post_initial,
    title="Observed Sensor Output Immediately After Lesion",
    save_path=f"{output_dir}/15_observed_sensor_output_immediate_post_lesion.png"
)

plot_sensor_output(
    df_sample,
    y_post_final,
    title="Observed Sensor Output After Post-Lesion Adaptation",
    save_path=f"{output_dir}/16_observed_sensor_output_post_lesion_final.png"
)

plot_matrix(
    P_post_final,
    title="Post-Lesion Updated Covariance P (final step)",
    save_path=f"{output_dir}/17_post_lesion_updated_covariance_P.png",
    cmap="mako"
)

plot_mean_state_trajectory(
    X_true_post,
    X_upd_post,
    save_path=f"{output_dir}/18_post_lesion_mean_hidden_state_trajectory.png"
)

plot_uncertainty_trace(
    P_list_post,
    save_path=f"{output_dir}/19_post_lesion_uncertainty_trace.png"
)

plot_innovation_norm(
    innovation_list_post,
    save_path=f"{output_dir}/20_post_lesion_innovation_norm.png"
)

plot_before_after_disorder(
    pre_true_final=x_true_pre_final,
    pre_est_final=x_est_pre_final,
    post_true_initial=x_true_post0,
    post_true_final=x_true_post_final,
    post_est_final=x_est_post_final,
    save_path=f"{output_dir}/21_before_after_disorder_summary.png"
)

plot_adaptive_noise_levels(
    q_level_list=q_post,
    r_level_list=r_post,
    title="Adaptive Q and R Levels After Lesion",
    save_path=f"{output_dir}/22_adaptive_noise_levels_post_lesion.png"
)

plot_qr_ratio(
    q_level_list=q_post,
    r_level_list=r_post,
    title="Q/R Ratio After Lesion",
    save_path=f"{output_dir}/23_qr_ratio_post_lesion.png"
)

plt.show()