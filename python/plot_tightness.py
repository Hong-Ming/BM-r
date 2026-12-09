"""Plot average targeted margins from bench_paper.py --mode tightness JSON."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bench_paper import successful


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    curves = defaultdict(dict)
    for path in args.reports:
        report = json.loads(path.read_text())
        if report["config"]["mode"] != "tightness":
            parser.error(f"{path} is not a tightness report")
        for setting in report["settings"]:
            if not setting["complete"]:
                parser.error(f"{path} contains an incomplete setting")
            key = (setting["model"], setting["norm"])
            radius = setting["radius"]
            if radius in curves[key]:
                parser.error(f"duplicate setting for {key} at radius {radius}")
            rows = [row for image in setting["images"] for row in image["classes"]]
            means = {"PGD": np.mean([row["pgd"] for row in rows])}
            for method, label in (("bm", "BM"), ("bm_full", "BM-Full")):
                bounds = [row[method]["lb"] for row in rows if successful(row[method])]
                means[label] = np.mean(bounds) if bounds else np.nan
                if len(bounds) < len(rows):
                    print(f"{key[0]} {key[1]} radius {radius:g} {label}: used {len(bounds)}/{len(rows)} bounds")
            curves[key][radius] = means

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for (model, norm), points in curves.items():
        fig, ax = plt.subplots()
        radii = sorted(points)
        for method, style in (("PGD", "o--"), ("BM-Full", "s-"), ("BM", "^-")):
            ax.plot(radii, [points[r][method] for r in radii], style, label=method)
        ax.axhline(0, color="gray", linewidth=.8)
        ax.set(xlabel="Perturbation radius", ylabel="Mean targeted margin bound", title=f"{model} ({norm})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out_dir / f"{model}_{norm}.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
