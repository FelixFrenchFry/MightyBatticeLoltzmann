#!/home/felix/code/MightyBatticeLoltzmann/.venv/bin/python
import os
import numpy as np
import matplotlib
matplotlib.use('Agg') # fast backend
import matplotlib.pyplot as plt
import multiprocessing as mp
import sys
FP = np.float64 if "--FP64" in sys.argv else np.float32



# TODO: use quiver plot or stream plot?
# ----- VISUALIZATION OF THE VELOCITY AS VECTOR STREAMLINES -----
# simulation config
N_X =   12000
N_Y =   12000
omega = 1.2
u_lid = 0.1

# step config
step_start =    25_000
step_end =      12_000_000
step_stride =   25_000
steps = [1] + list(range(step_start, step_end + 1, step_stride))

# output path config
dataType_A =        "velocity_x"
dataType_B =        "velocity_y"
outputDirName =     "output"
versionDirName =    "04"
subDirName =        "K"

# formatting helper
def format_step_suffix(step: int, width: int = 9) -> str:
    return f"_{step:0{width}d}"

# data import file path
def get_file_path(data: str, step: int) -> str:
    return (
        f"../../../exported/"
        f"{versionDirName}/{subDirName}/{data}{format_step_suffix(step)}.bin")

# lazy loading
def load_velocity_component(filename: str, dtype: np.dtype) -> np.ndarray:
    return np.memmap(filename, dtype=dtype, mode='r', shape=(N_Y, N_X))

# misc
outputDir = f"{outputDirName}/{versionDirName}/{subDirName}"
os.makedirs(outputDir, exist_ok=True)
stride_plot = 40

# single step processing function
def plot_step(step: int):
    try:
        u_x = load_velocity_component(get_file_path(dataType_A, step), FP)
        u_y = load_velocity_component(get_file_path(dataType_B, step), FP)

        u_x_ds = u_x[::stride_plot, ::stride_plot]
        u_y_ds = u_y[::stride_plot, ::stride_plot]

        x = np.linspace(0, N_X, u_x_ds.shape[1], endpoint=False)
        y = np.linspace(0, N_Y, u_x_ds.shape[0], endpoint=False)
        X, Y = np.meshgrid(x, y)

        fig, ax = plt.subplots(figsize=(6, 5))
        speed = np.sqrt(u_x_ds**2 + u_y_ds**2)
        strm = ax.streamplot(
            X, Y, u_x_ds, u_y_ds,
            density=1.5, linewidth=1.5, arrowsize=1.0,
            color=speed, cmap='inferno')
        fig.colorbar(strm.lines, ax=ax, label="velocity magnitude")
        ax.set_title(f"step {step}, omega {omega}, u_lid {u_lid}")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_xlim(0, N_X)
        ax.set_ylim(0, N_Y)
        ax.set_aspect("equal")
        ax.grid(True)
        ax.margins(0)

        outputPath = f"{outputDir}/streamlines{format_step_suffix(step)}.png"
        plt.savefig(outputPath, dpi=300)
        plt.close()

        del u_x, u_y, u_x_ds, u_y_ds, X, Y, speed, strm, fig, ax
        import gc; gc.collect()

        print(f"✅  Saved plot: {outputPath}")

    except Exception as e:
        print(f"⚠️ Failed for step {step}: {e}")

# run with multiprocessing
if __name__ == "__main__":
    with mp.Pool(10) as pool:
        pool.map(plot_step, steps)
