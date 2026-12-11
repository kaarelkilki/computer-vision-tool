"""Generate spatial heatmaps for fixed and servo laser measurements."""
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

FIXED_CSV = Path("laser_fixed_tests.csv")
SERVO_CSV = Path("laser_tests.csv")
OUT_DIR = Path("plots")


def load_and_prepare(csv_path: Path, label: str) -> pd.DataFrame:
    """Load CSVs, compute distance errors, and generate spatial heatmaps."""
    df = pd.read_csv(csv_path)
    if "distance_mm" not in df.columns:
        df["distance_mm"] = np.hypot(df["error_x_mm"], df["error_y_mm"])
    df["mode"] = label
    return df


def print_summary(df: pd.DataFrame, name: str) -> None:
    """Print summary statistics for a given DataFrame."""
    d = df["distance_mm"]
    rmse = float(np.sqrt(np.mean(np.square(d))))
    print(f"=== {name} (n={len(df)}) ===")
    print(f"  Keskmine (mean):   {d.mean():.2f} mm")
    print(f"  Mediaan (median):  {d.median():.2f} mm")
    print(f"  Standardhälve (sd):{d.std():.2f} mm")
    print(f"  RMSE:              {rmse:.2f} mm")
    print(f"  Min / Max:         {d.min():.2f} mm / {d.max():.2f} mm")
    print(f"  <= 2.0 mm:         {(d <= 2.0).mean() * 100:.1f}%")
    print(f"  <= 5.0 mm:         {(d <= 5.0).mean() * 100:.1f}%")
    print(
        f"error_x_mm mean: {df['error_x_mm'].mean():.2f} mm (sd {df['error_x_mm'].std():.2f} mm)")
    print(
        f"error_y_mm mean: {df['error_y_mm'].mean():.2f} mm (sd {df['error_y_mm'].std():.2f} mm)\n")


def plot_spatial_heatmap(
    df: pd.DataFrame, title: str, out_file: Path, vmax: float,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
) -> None:
    """Plot a spatial heatmap of distance errors with overlaid error vectors."""
    x = df["target_x_px"].to_numpy(dtype=float)
    y = df["target_y_px"].to_numpy(dtype=float)
    z = df["distance_mm"].to_numpy(dtype=float)
    ex = df["error_x_mm"].to_numpy(dtype=float)
    ey = df["error_y_mm"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=160)

    # Kui punkte on ruumis hajusalt piisavalt, joonista sujuv interpolatsioonipind
    pts = np.column_stack([x, y])
    unique_pts = np.unique(pts, axis=0)
    if len(unique_pts) >= 6 and (x.max() - x.min()) > 10 and (y.max() - y.min()) > 5:
        gx, gy = np.meshgrid(
            np.linspace(x.min() - 10, x.max() + 10, 120),
            np.linspace(y.min() - 5, y.max() + 5, 120),
        )
        gz = griddata(pts, z, (gx, gy), method="linear")
        gz_nearest = griddata(pts, z, (gx, gy), method="nearest")
        gz = np.where(np.isnan(gz), gz_nearest, gz)
        im = ax.pcolormesh(gx, gy, gz, shading="auto",
                           cmap="YlOrRd", vmin=0, vmax=vmax, alpha=0.75)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Sihtimishälve (mm)")

    # Lisa mõõdetud punktid ja hälbevektorid
    sc = ax.scatter(
        x, y, c=z, cmap="YlOrRd", vmin=0, vmax=vmax,
        edgecolors="black", linewidths=0.7, s=55, zorder=4, label="Mõõdupunkt (värv = hälve)"
    )
    if len(unique_pts) < 6 or (x.max() - x.min()) <= 10:
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label("Sihtimishälve (mm)")

    # Skaleeri nooled visuaalselt loetavaks (px ühikus)
    ax.quiver(
        x, y, ex, -ey,
        angles="xy", scale_units="xy", scale=0.35,
        color="#1f4e78", alpha=0.75, width=0.003, zorder=5,
        label="Hälbevektor (error_x, error_y)"
    )

    ax.set_title(title)
    ax.set_xlabel("Sihtmärgi X-koordinaat kaadris (px)")
    ax.set_ylabel("Sihtmärgi Y-koordinaat kaadris (px)")
    ax.set_xlim(*(xlim if xlim is not None else (
        0, df["frame_width"].iloc[0] if "frame_width" in df.columns else 640)))
    ax.set_ylim(*(ylim if ylim is not None else (
        df["frame_height"].iloc[0] if "frame_height" in df.columns else 480, 0)))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_file)
    plt.close(fig)


def main() -> None:
    """Main function to generate heatmaps for fixed and servo laser measurements."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_fixed = load_and_prepare(FIXED_CSV, "Fikseeritud laser")
    df_servo = load_and_prepare(SERVO_CSV, "Tilt-servo laser")

    print_summary(df_fixed, "Fikseeritud laser (laser_fixed_tests.csv)")
    print_summary(df_servo, "Tilt-servo laser (laser_tests.csv)")

    vmax_all = float(
        max(df_fixed["distance_mm"].max(), df_servo["distance_mm"].max()))
    plot_spatial_heatmap(
        df_fixed,
        "Fikseeritud laseri täpsuskaart (n=63)",
        OUT_DIR / "heatmap_fixed.png",
        vmax=vmax_all,
        xlim=(290, 350),
        ylim=(360, 260),
    )
    plot_spatial_heatmap(
        df_servo,
        "Tilt-servo laseri täpsuskaart (n=63)",
        OUT_DIR / "heatmap_servo.png",
        vmax=vmax_all,
    )
    print(f"Salvestatud joonised kausta: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
