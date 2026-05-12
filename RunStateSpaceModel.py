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

# =========================================================
# 1. Setup
# =========================================================
output_dir = "results/state_space_model"
ensure_dir(output_dir)

# =========================================================
# 2. Data
# =========================================================
df = generate_dataset_nonlinear(n_samples=100, grid_size=5)
sample_id = 0
df_sample = df[df["sample_id"] == sample_id].copy().reset_index(drop=True)

# =========================================================
# 3. Coordinates
# =========================================================
region_coords = build_region_coordinates(grid_size=5)
sensor_coords = build_sensor_coordinates(df_sample)

# =========================================================
# 4. Build model components
# =========================================================
x0_true = build_initial_hidden_state(df_sample)

C = build_observation_matrix(
    sensor_coords=sensor_coords,
    region_coords=region_coords,
    alpha=1.0
)

A = build_coupling_matrix(
    region_coords=region_coords,
    df_sample=df_sample,
    beta=1.0,
    tau=1.0
)

F = build_state_transition_matrix(
    A=A,
    rho=0.90,
    eta=0.10
)

Q, R = build_noise_covariances(
    n_regions=len(region_coords),
    n_sensors=len(sensor_coords),
    q=1e-3,
    r=(0.02 ** 2)
)

# =========================================================
# 5. Simulate a time sequence
# =========================================================
n_steps = 8

X_true = simulate_hidden_trajectory(
    F=F,
    x0_true=x0_true,
    Q=Q,
    n_steps=n_steps,
    seed=42,
    clip_state=True
)

Y = simulate_observation_sequence(
    C=C,
    X_true=X_true,
    R=R,
    seed=42
)

# =========================================================
# 6. Kalman initialization (non-zero prior)
# =========================================================
x_init, P_init = initialize_kalman_prior(
    n_regions=len(region_coords),
    prior_value=0.20,
    prior_var=0.25
)

# =========================================================
# 7. Run recursive Kalman filtering
# =========================================================
kf_result = run_kalman_filter_over_sequence(
    F=F,
    C=C,
    Q=Q,
    R=R,
    Y=Y,
    x_init=x_init,
    P_init=P_init,
    project_state=True
)

X_pred = kf_result["X_pred"]
X_upd = kf_result["X_upd"]
P_list = kf_result["P_list"]
innovation_list = kf_result["innovation_list"]

# pick final step for detailed visualization
k_final = n_steps - 1

x_true_final = X_true[k_final]
x_pred_final = X_pred[k_final]
x_upd_final = X_upd[k_final]
P_final = P_list[k_final]

y_first = Y[0]
y_final = Y[k_final]

# =========================================================
# 8. Console summary
# =========================================================
mae_final = np.mean(np.abs(x_true_final - x_upd_final))
print("State-space model built successfully.")
print("Number of time steps:", n_steps)
print("Final-step MAE between true and estimated state:", mae_final)
print("Final uncertainty trace:", np.trace(P_final))
print("Results saved in:", output_dir)

# =========================================================
# 9. Save figures
# =========================================================
plot_region_map(
    region_coords,
    x0_true,
    title="Initial True Hidden State x0",
    save_path=f"{output_dir}/01_initial_true_hidden_state.png",
    cmap="magma"
)

plot_matrix(
    C,
    title="Observation Matrix C",
    save_path=f"{output_dir}/02_observation_matrix_C.png",
    cmap="viridis"
)

plot_matrix(
    A,
    title="Coupling Matrix A",
    save_path=f"{output_dir}/03_coupling_matrix_A.png",
    cmap="viridis"
)

plot_matrix(
    F,
    title="State Transition Matrix F",
    save_path=f"{output_dir}/04_state_transition_F.png",
    cmap="viridis"
)

plot_sensor_output(
    df_sample,
    y_first,
    title="Observed Sensor Output at First Time Step",
    save_path=f"{output_dir}/05_observed_sensor_output_t0.png"
)

plot_sensor_output(
    df_sample,
    y_final,
    title="Observed Sensor Output at Final Time Step",
    save_path=f"{output_dir}/06_observed_sensor_output_tfinal.png"
)

plot_region_map(
    region_coords,
    x_true_final,
    title=f"True Hidden State at Final Time Step (t={k_final})",
    save_path=f"{output_dir}/07_true_hidden_state_final.png",
    cmap="magma"
)

plot_region_map(
    region_coords,
    x_pred_final,
    title=f"Predicted State Before Update (t={k_final})",
    save_path=f"{output_dir}/08_predicted_state_final.png",
    cmap="magma"
)

plot_region_map(
    region_coords,
    x_upd_final,
    title=f"Updated State After Kalman Update (t={k_final})",
    save_path=f"{output_dir}/09_updated_state_final.png",
    cmap="magma"
)

plot_matrix(
    P_final,
    title=f"Updated Covariance P at Final Time Step (t={k_final})",
    save_path=f"{output_dir}/10_updated_covariance_P_final.png",
    cmap="mako"
)

plot_mean_state_trajectory(
    X_true,
    X_upd,
    save_path=f"{output_dir}/11_mean_hidden_state_trajectory.png"
)

plot_uncertainty_trace(
    P_list,
    save_path=f"{output_dir}/12_uncertainty_trace.png"
)

plot_innovation_norm(
    innovation_list,
    save_path=f"{output_dir}/13_innovation_norm.png"
)

# show all figures together
plt.show()