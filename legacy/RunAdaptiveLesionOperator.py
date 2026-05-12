import matplotlib.pyplot as plt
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

from LesionOperator import (
    evaluate_single_lesion,
    transform_prior_after_lesion,
    hidden_disorder_metric
)

from AdaptiveKalmanModel import (
    run_adaptive_kalman_filter_over_sequence,
    plot_adaptive_noise_levels,
    plot_qr_ratio
)


# =========================================================
# Extra helper plot
# =========================================================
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
output_dir = "results/adaptive_lesion_operator"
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
# 3. Build initial model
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
# 4. Pre-lesion true sequence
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

# pre-lesion: adaptive Kalman already active
pre_boost_schedule = np.ones(n_steps_pre)

akf_pre = run_adaptive_kalman_filter_over_sequence(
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
    lesion_boost_schedule=pre_boost_schedule
)

X_pred_pre = akf_pre["X_pred"]
X_upd_pre = akf_pre["X_upd"]
P_list_pre = akf_pre["P_list"]
innovation_list_pre = akf_pre["innovation_list"]
q_pre = akf_pre["q_level_list"]
r_pre = akf_pre["r_level_list"]

x_true_pre_final = X_true_pre[-1]
x_est_pre_final = X_upd_pre[-1]
P_pre_final = P_list_pre[-1]
y_pre_final = Y_pre[-1]

# =========================================================
# 5. Choose lesion target from adaptive estimate
# =========================================================
lesion_idx = int(np.argmax(x_est_pre_final))

# =========================================================
# 6. Apply lesion to the TRUE system
# =========================================================
lesion_result = evaluate_single_lesion(
    x_before=x_true_pre_final,
    A_before=A_before,
    Q_before=Q_before,
    lesion_idx=lesion_idx,
    lambda_lesion=0.0,   # full scar-like suppression
    gamma_lesion=0.0,    # full coupling block
    rho=0.90,
    eta=0.10,
    theta_min=0.05,
    gamma_min=0.5,
    disorder_mode="mean"
)

x_true_post0 = lesion_result["x_after0"]
A_after = lesion_result["A_after"]
F_after = lesion_result["F_after"]
Q_after = lesion_result["Q_after"]
viability = lesion_result["viability"]

# =========================================================
# 7. Post-lesion true sequence
# =========================================================
n_steps_post = 8

X_true_post = simulate_hidden_trajectory(
    F=F_after,
    x0_true=x_true_post0,
    Q=Q_after,
    n_steps=n_steps_post,
    seed=123,
    clip_state=True
)

Y_post = simulate_observation_sequence(
    C=C,       # sensors remain fixed
    X_true=X_true_post,
    R=R_before,
    seed=123
)

# =========================================================
# 8. Post-lesion prior from pre-lesion posterior
# =========================================================
x_init_post, P_init_post, L = transform_prior_after_lesion(
    x_est_before=x_est_pre_final,
    P_before=P_pre_final,
    lesion_idx=lesion_idx,
    lambda_lesion=0.0,
    state_inflation=0.05
)

# lesion shock schedule:
# stronger adaptation in early post-lesion steps
post_boost_schedule = np.array([5.0, 3.0, 2.0, 1.5, 1.2, 1.1, 1.0, 1.0])

R_post_init = np.diag(np.diag(R_before))  # start from same measurement noise model

# =========================================================
# 9. Post-lesion adaptive Kalman
# =========================================================
akf_post = run_adaptive_kalman_filter_over_sequence(
    F=F_after,
    C=C,
    Q_init=Q_after,
    R_init=R_post_init,
    Y=Y_post,
    x_init=x_init_post,
    P_init=P_init_post,
    project_state=True,
    alpha_q=0.12,
    alpha_r=0.10,
    q_min=1e-5,
    q_max=2e-2,
    r_min=1e-5,
    r_max=6e-2,
    lesion_boost_schedule=post_boost_schedule
)

X_pred_post = akf_post["X_pred"]
X_upd_post = akf_post["X_upd"]
P_list_post = akf_post["P_list"]
innovation_list_post = akf_post["innovation_list"]
q_post = akf_post["q_level_list"]
r_post = akf_post["r_level_list"]

x_true_post_final = X_true_post[-1]
x_est_post_final = X_upd_post[-1]
P_post_final = P_list_post[-1]
y_post_initial = Y_post[0]
y_post_final = Y_post[-1]

# =========================================================
# 10. Console summary
# =========================================================
print("====================================")
print("Adaptive lesion experiment finished")
print("Chosen lesion region index:", lesion_idx)
print("Immediate disorder before lesion :", hidden_disorder_metric(x_true_pre_final))
print("Immediate disorder after lesion  :", hidden_disorder_metric(x_true_post0))
print("Final true disorder post lesion  :", hidden_disorder_metric(x_true_post_final))
print("Final est disorder post lesion   :", hidden_disorder_metric(x_est_post_final))
print("Viability:", viability)
print("Final mean diag(Q_post):", q_post[-1])
print("Final mean diag(R_post):", r_post[-1])
print("Results saved in:", output_dir)
print("====================================")

# =========================================================
# 11. Save figures
# =========================================================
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

plot_region_map(
    region_coords,
    x_true_post0,
    title=f"Immediate Post-Lesion Hidden State (region {lesion_idx})",
    save_path=f"{output_dir}/03_immediate_post_lesion_hidden_state.png",
    cmap="magma"
)

plot_region_map(
    region_coords,
    x_true_post_final,
    title="True Hidden State After Post-Lesion Adaptation",
    save_path=f"{output_dir}/04_true_hidden_state_post_lesion_final.png",
    cmap="magma"
)

plot_region_map(
    region_coords,
    x_est_post_final,
    title="Estimated Hidden State After Post-Lesion Adaptation",
    save_path=f"{output_dir}/05_estimated_hidden_state_post_lesion_final.png",
    cmap="magma"
)

plot_matrix(
    A_before,
    title="Coupling Matrix Before Lesion",
    save_path=f"{output_dir}/06_coupling_matrix_before_lesion.png",
    cmap="viridis"
)

plot_matrix(
    A_after,
    title=f"Coupling Matrix After Lesion (region {lesion_idx})",
    save_path=f"{output_dir}/07_coupling_matrix_after_lesion.png",
    cmap="viridis"
)

plot_matrix(
    F_before,
    title="State Transition Matrix Before Lesion",
    save_path=f"{output_dir}/08_state_transition_before_lesion.png",
    cmap="viridis"
)

plot_matrix(
    F_after,
    title=f"State Transition Matrix After Lesion (region {lesion_idx})",
    save_path=f"{output_dir}/09_state_transition_after_lesion.png",
    cmap="viridis"
)

plot_sensor_output(
    df_sample,
    y_pre_final,
    title="Observed Sensor Output Before Lesion (final pre-lesion step)",
    save_path=f"{output_dir}/10_observed_sensor_output_before_lesion.png"
)

plot_sensor_output(
    df_sample,
    y_post_initial,
    title="Observed Sensor Output Immediately After Lesion",
    save_path=f"{output_dir}/11_observed_sensor_output_immediate_post_lesion.png"
)

plot_sensor_output(
    df_sample,
    y_post_final,
    title="Observed Sensor Output After Post-Lesion Adaptation",
    save_path=f"{output_dir}/12_observed_sensor_output_post_lesion_final.png"
)

plot_matrix(
    P_post_final,
    title="Post-Lesion Updated Covariance P (final step)",
    save_path=f"{output_dir}/13_post_lesion_updated_covariance_P.png",
    cmap="mako"
)

plot_mean_state_trajectory(
    X_true_post,
    X_upd_post,
    save_path=f"{output_dir}/14_post_lesion_mean_hidden_state_trajectory.png"
)

plot_uncertainty_trace(
    P_list_post,
    save_path=f"{output_dir}/15_post_lesion_uncertainty_trace.png"
)

plot_innovation_norm(
    innovation_list_post,
    save_path=f"{output_dir}/16_post_lesion_innovation_norm.png"
)

plot_before_after_disorder(
    pre_true_final=x_true_pre_final,
    pre_est_final=x_est_pre_final,
    post_true_initial=x_true_post0,
    post_true_final=x_true_post_final,
    post_est_final=x_est_post_final,
    save_path=f"{output_dir}/17_before_after_disorder_summary.png"
)

plot_adaptive_noise_levels(
    q_level_list=q_post,
    r_level_list=r_post,
    title="Adaptive Q and R Levels After Lesion",
    save_path=f"{output_dir}/18_adaptive_noise_levels_post_lesion.png"
)

plot_qr_ratio(
    q_level_list=q_post,
    r_level_list=r_post,
    title="Q/R Ratio After Lesion",
    save_path=f"{output_dir}/19_qr_ratio_post_lesion.png"
)

# show all figures together
plt.show()