import numpy as np
import pandas as pd


def create_electrode_grid(grid_size=5):
    electrodes = []
    idx = 0
    for y in range(grid_size):
        for x in range(grid_size):
            electrodes.append((idx, x, y))
            idx += 1
    return electrodes


def get_neighbors(electrodes):
    coord_to_id = {(x, y): idx for idx, x, y in electrodes}
    neighbors = {}

    for idx, x, y in electrodes:
        nbs = []
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx, ny = x + dx, y + dy
            if (nx, ny) in coord_to_id:
                nbs.append(coord_to_id[(nx, ny)])
        neighbors[idx] = nbs

    return neighbors


def in_circle(x, y, cx, cy, r):
    return (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2


def normalize_array(arr):
    arr = np.array(arr, dtype=float)
    return (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)


def generate_sample_nonlinear(sample_id, electrodes, neighbors):
    # two hidden sources
    x1, y1 = np.random.uniform(0.5, 3.5), np.random.uniform(0.5, 3.5)
    x2, y2 = np.random.uniform(0.5, 3.5), np.random.uniform(0.5, 3.5)

    # slow conduction region
    x_slow, y_slow = np.random.uniform(1.0, 3.0), np.random.uniform(1.0, 3.0)
    r_slow = np.random.uniform(0.8, 1.2)

    # scar-like region
    x_scar, y_scar = np.random.uniform(1.0, 3.0), np.random.uniform(1.0, 3.0)
    r_scar = np.random.uniform(0.6, 1.0)

    # parameters
    v1, v2 = np.random.uniform(0.8, 1.2), np.random.uniform(0.8, 1.2)
    A1, A2 = np.random.uniform(0.8, 1.3), np.random.uniform(0.8, 1.3)
    FI0 = np.random.uniform(0.5, 1.0)
    DF0 = np.random.uniform(4.0, 6.0)

    sigma = 1.3
    sigma_I = 1.0

    temp = {}

    # first pass: build raw features
    for idx, x, y in electrodes:
        d1 = np.sqrt((x - x1) ** 2 + (y - y1) ** 2)
        d2 = np.sqrt((x - x2) ** 2 + (y - y2) ** 2)

        interaction = np.exp(-d1 / sigma_I) * np.exp(-d2 / sigma_I)

        # LAT
        LAT = min(d1 / v1, d2 / v2)
        LAT += np.random.normal(0, 0.08 + 0.12 * interaction)

        if in_circle(x, y, x_slow, y_slow, r_slow):
            LAT += np.random.uniform(0.3, 0.8)

        # Amplitude
        A = A1 * np.exp(-d1 / sigma) + A2 * np.exp(-d2 / sigma)
        A += np.random.normal(0, 0.05)

        if in_circle(x, y, x_scar, y_scar, r_scar):
            A -= np.random.uniform(0.3, 0.6)

        # FI
        FI = (
            FI0
            + 1.2 * np.exp(-d1 / sigma)
            + 1.2 * np.exp(-d2 / sigma)
            + 1.5 * interaction
            + np.random.normal(0, 0.1 + 0.15 * interaction)
        )

        if in_circle(x, y, x_scar, y_scar, r_scar):
            FI += np.random.uniform(0.3, 0.8)

        # DF
        DF = (
            DF0
            + 1.2 * np.exp(-d1 / sigma)
            + 1.2 * np.exp(-d2 / sigma)
            + 0.5 * interaction
            + np.random.normal(0, 0.08)
        )

        temp[idx] = {
            "x": x,
            "y": y,
            "d1": d1,
            "d2": d2,
            "interaction": interaction,
            "LAT": LAT,
            "A": A,
            "FI": FI,
            "DF": DF
        }

    # second pass: Disp from neighbors
    for idx, x, y in electrodes:
        nbs = neighbors[idx]

        if len(nbs) > 0:
            lat_var = np.var([temp[j]["LAT"] for j in nbs])
            fi_var = np.var([temp[j]["FI"] for j in nbs])
            a_var = np.var([temp[j]["A"] for j in nbs])

            neighbor_var = 1.0 * lat_var + 0.7 * fi_var + 0.5 * a_var
        else:
            neighbor_var = 0.0

        Disp = 0.7 * neighbor_var + 0.3 * temp[idx]["interaction"] + np.random.normal(0, 0.03)
        temp[idx]["Disp"] = Disp

    # third pass: nonlinear score and label
    LAT_all = normalize_array([temp[i]["LAT"] for i in temp])
    A_all = normalize_array([temp[i]["A"] for i in temp])
    FI_all = normalize_array([temp[i]["FI"] for i in temp])
    DF_all = normalize_array([temp[i]["DF"] for i in temp])
    Disp_all = normalize_array([temp[i]["Disp"] for i in temp])
    Int_all = normalize_array([temp[i]["interaction"] for i in temp])

    rows = []
    for k, idx in enumerate(temp.keys()):
        score = (
            0.35 * FI_all[k]
            + 0.25 * Disp_all[k]
            + 0.20 * Int_all[k]
            + 0.10 * DF_all[k]
            - 0.20 * LAT_all[k]
        )

        label = 1 if score > 0.55 else 0

        rows.append({
            "sample_id": sample_id,
            "electrode_id": idx,
            "x": temp[idx]["x"],
            "y": temp[idx]["y"],

            "source1_x": x1,
            "source1_y": y1,
            "source2_x": x2,
            "source2_y": y2,

            "slow_x": x_slow,
            "slow_y": y_slow,
            "slow_r": r_slow,

            "scar_x": x_scar,
            "scar_y": y_scar,
            "scar_r": r_scar,

            "LAT": temp[idx]["LAT"],
            "A": temp[idx]["A"],
            "FI": temp[idx]["FI"],
            "DF": temp[idx]["DF"],
            "Disp": temp[idx]["Disp"],
            "interaction": temp[idx]["interaction"],
            "score": score,
            "label": label
        })

    return rows


def generate_dataset_nonlinear(n_samples=300, grid_size=5):
    electrodes = create_electrode_grid(grid_size)
    neighbors = get_neighbors(electrodes)

    all_rows = []
    for s in range(n_samples):
        all_rows.extend(generate_sample_nonlinear(s, electrodes, neighbors))

    return pd.DataFrame(all_rows)


if __name__ == "__main__":
    df = generate_dataset_nonlinear(n_samples=10, grid_size=5)
    print(df.head())
    print(df.shape)
    print(df["label"].value_counts())