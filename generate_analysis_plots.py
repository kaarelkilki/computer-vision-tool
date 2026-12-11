"""Generate comparison plots for fixed and servo laser measurements."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FIXED_CSV = Path("laser_fixed_tests.csv")
SERVO_CSV = Path("laser_tests.csv")
OUT_DIR = Path("plots")


def main() -> None:
    """Read measurement CSVs and save an overview of targeting errors."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_fixed = pd.read_csv(FIXED_CSV)
    df_servo = pd.read_csv(SERVO_CSV)

    for d in (df_fixed, df_servo):
        if "distance_mm" not in d.columns:
            d["distance_mm"] = np.hypot(d["error_x_mm"], d["error_y_mm"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), dpi=160)

    # 1. Boxplot: fikseeritud vs servo
    ax = axes[0, 0]
    data_box = [df_fixed["distance_mm"], df_servo["distance_mm"]]
    bp = ax.boxplot(data_box, patch_artist=True)
    ax.set_xticklabels(["Fikseeritud\n(n=63)", "Tilt-servo\n(n=63)"])
    colors = ["#7fb3d5", "#f5b041"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    ax.axhline(2.0, color="#c0392b", linestyle="--",
               linewidth=1.2, label="Nõue <= 2 mm")
    ax.set_ylabel("Hälve(mm)")
    ax.set_title("Hälbe jaotuse võrdlus")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5)

    # 2. Hälve vs target_x_px
    ax = axes[0, 1]
    ax.scatter(
        df_fixed["target_x_px"], df_fixed["distance_mm"],
        color="#2471a3", alpha=0.8, edgecolors="black", linewidths=0.5, label="Fikseeritud"
    )
    ax.scatter(
        df_servo["target_x_px"], df_servo["distance_mm"],
        color="#d68910", alpha=0.8, edgecolors="black", linewidths=0.5, label="Tilt-servo"
    )
    ax.axhline(2.0, color="#c0392b", linestyle="--",
               linewidth=1.1, label="<= 2 mm")
    ax.set_xlabel("Sihtmärgi X-koordinaat (px)")
    ax.set_ylabel("Hälve (mm)")
    ax.set_title("Hälve sõltuvalt asukohast X-teljel")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5)

    # 3. Hälve vs plant_height_mm (servo)
    ax = axes[1, 0]
    if "plant_height_mm" in df_servo.columns:
        ph = df_servo["plant_height_mm"].to_numpy(dtype=float)
        dm = df_servo["distance_mm"].to_numpy(dtype=float)
        ax.scatter(ph, dm, color="#1e8449", alpha=0.8,
                   edgecolors="black", linewidths=0.5)
        if np.std(ph) > 0:
            m, b = np.polyfit(ph, dm, 1)
            x_line = np.linspace(ph.min(), ph.max(), 100)
            ax.plot(x_line, m * x_line + b, color="#145a32", linestyle="-",
                    linewidth=1.5, label=f"Trend (kalle {m:.3f} mm/mm)")
            ax.legend(loc="upper left", fontsize=8.5)
        ax.set_xlabel("Taime / sihtmärgi kõrgus (mm)")
        ax.set_ylabel("Hälve (mm)")
        ax.set_title("Servo hälve vs. taime kõrgus")
        ax.grid(True, linestyle="--", alpha=0.35)
    else:
        ax.text(0.5, 0.5, "Veerg plant_height_mm puudub",
                ha="center", va="center")

    # 4. Kumulatiivne jaotus (CDF)
    ax = axes[1, 1]
    for d, lbl, col in [
        (df_fixed["distance_mm"], "Fikseeritud laser", "#2471a3"),
        (df_servo["distance_mm"], "Tilt-servo laser", "#d68910"),
    ]:
        s_val = np.sort(d.to_numpy(dtype=float))
        cdf = np.arange(1, len(s_val) + 1) / len(s_val) * 100.0
        ax.plot(s_val, cdf, marker="o", markersize=3,
                linewidth=1.8, color=col, label=lbl)
    ax.axvline(2.0, color="#c0392b", linestyle="--",
               linewidth=1.1, label="2 mm lävend")
    ax.set_xlabel("Hälve (mm)")
    ax.set_ylabel("Mõõtmiste osakaal (%)")
    ax.set_title("Kumulatiivne veajaotus (CDF)")
    ax.set_ylim(0, 102)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "analysis_overview.png")
    plt.close(fig)
    print(
        f"Salvestatud koondgraafik: {(OUT_DIR / 'analysis_overview.png').resolve()}")


if __name__ == "__main__":
    main()
