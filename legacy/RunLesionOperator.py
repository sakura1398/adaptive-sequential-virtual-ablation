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
    run_kalman_filter_over_sequence,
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


# =========================================================
# Small helper plots
# =========================================================
def plot_before_after_disorder(pre_true_final, pre_est_final,
                               post_true_initial, post_true_final,
                               post_est_final,
                               save_path=None):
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
output_dir = "results/lesion_operator"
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

Q_before, R = build_noise_covariances(
    n_regions=len(region_coords),
    n_sensors=len(sensor_coords),
    q=1e-3,
    r=(0.02 ** 2)
)

# =========================================================
# 4. Pre-lesion sequence + Kalman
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
    R=R,
    seed=42
)

x_init_pre, P_init_pre = initialize_kalman_prior(
    n_regions=len(region_coords),
    prior_value=0.20,
    prior_var=0.25
)

kf_pre = run_kalman_filter_over_sequence(
    F=F_before,
    C=C,
    Q=Q_before,
    R=R,
    Y=Y_pre,
    x_init=x_init_pre,
    P_init=P_init_pre,
    project_state=True
)

X_pred_pre = kf_pre["X_pred"]
X_upd_pre = kf_pre["X_upd"]
P_list_pre = kf_pre["P_list"]
innovation_list_pre = kf_pre["innovation_list"]

x_true_pre_final = X_true_pre[-1]
x_est_pre_final = X_upd_pre[-1]
P_pre_final = P_list_pre[-1]
y_pre_final = Y_pre[-1]

# =========================================================
# 5. Choose lesion target
# Adaptive choice: lesion highest estimated burden region
# =========================================================
lesion_idx = int(np.argmax(x_est_pre_final))

# =========================================================
# 6. Apply lesion to the TRUE system and rebuild dynamics
# =========================================================
lesion_result = evaluate_single_lesion(
    x_before=x_true_pre_final,
    A_before=A_before,
    Q_before=Q_before,
    lesion_idx=lesion_idx,
    lambda_lesion=0.0,   # full scar-like state suppression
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
    C=C,              # same sensors remain
    X_true=X_true_post,
    R=R,
    seed=123
)

# =========================================================
# 8. Post-lesion estimator initialization
# Use previous posterior, transformed by lesion operator
# =========================================================
x_init_post, P_init_post, L = transform_prior_after_lesion(
    x_est_before=x_est_pre_final,
    P_before=P_pre_final,
    lesion_idx=lesion_idx,
    lambda_lesion=0.0,
    state_inflation=0.05
)

# =========================================================
# 9. Post-lesion Kalman
# =========================================================
kf_post = run_kalman_filter_over_sequence(
    F=F_after,
    C=C,
    Q=Q_after,
    R=R,
    Y=Y_post,
    x_init=x_init_post,
    P_init=P_init_post,
    project_state=True
)

X_pred_post = kf_post["X_pred"]
X_upd_post = kf_post["X_upd"]
P_list_post = kf_post["P_list"]
innovation_list_post = kf_post["innovation_list"]

x_true_post_final = X_true_post[-1]
x_est_post_final = X_upd_post[-1]
P_post_final = P_list_post[-1]
y_post_initial = Y_post[0]
y_post_final = Y_post[-1]

# =========================================================
# 10. Console summary
# =========================================================
print("====================================")
print("Lesion experiment finished")
print("Chosen lesion region index:", lesion_idx)
print("Immediate disorder before lesion :", hidden_disorder_metric(x_true_pre_final))
print("Immediate disorder after lesion  :", hidden_disorder_metric(x_true_post0))
print("Final true disorder post lesion  :", hidden_disorder_metric(x_true_post_final))
print("Final est disorder post lesion   :", hidden_disorder_metric(x_est_post_final))
print("Viability:", viability)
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

# show all figures together
plt.show()