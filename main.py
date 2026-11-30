"""Pipeline completo RodoFauna: EDA -> pre-processamento -> classificacao/regressao -> Optuna -> regularizacao."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
import numpy as np  # noqa: E402

from rodofauna import experiments as ex  # noqa: E402
from rodofauna.eda import run_eda  # noqa: E402
from rodofauna.features import build_cell_month  # noqa: E402
from rodofauna.io import clean_dataset, load_raw  # noqa: E402
from rodofauna.report import make_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CSV/XLSX/JSON da camada Rodofauna Atropelada")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trials", type=int, default=30, help="trials do Optuna por problema")
    ap.add_argument("--epochs", type=int, default=60, help="epocas da MLP base")
    ap.add_argument("--splits", default="random,spatial,temporal")
    ap.add_argument("--primary-split", default="spatial", help="split usado em Optuna e regularizacao")
    ap.add_argument("--quick", action="store_true", help="execucao rapida (RF menor, menos epocas)")
    ap.add_argument("--demo", action="store_true", help="marca a saida como SINTETICA")
    ap.add_argument("--skip", default="", help="etapas a pular: optuna,reg,multi")
    a = ap.parse_args()
    np.random.seed(a.seed)
    out = Path(a.out)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    modes = a.splits.split(",")
    skip = set(a.skip.split(","))
    T0 = time.time()

    print("[1/7] leitura e limpeza")
    data = clean_dataset(load_raw(a.data))
    print("   ", data["quality"])
    grid = build_cell_month(data["all"], data["wild"])
    print(f"    celula-mes: {len(grid)} linhas, {grid['cell_id'].nunique()} celulas, positivos={grid['y'].mean():.3f}")

    print("[2/7] EDA")
    R = {"demo": a.demo, "args": vars(a), "eda": run_eda(data, grid, out)}

    print("[3/7] classificacao binaria (hotspot)")
    R["binary"] = ex.run_binary(grid, out, modes, a.seed, a.quick, a.epochs)
    if "multi" not in skip:
        print("[4/7] classificacao multiclasse (grupo taxonomico)")
        R["multiclass"] = ex.run_multiclass(data["wild"], out, modes, a.seed, a.quick, a.epochs)
    print("[5/7] regressao")
    R["regression"] = ex.run_regression(grid, out, modes, a.seed, a.quick, a.epochs)
    R["regression_units"] = ex.run_regression_periods(grid, out, modes=modes, seed=a.seed, quick=a.quick, epochs=a.epochs)
    ex.save_json(R, out / "metrics" / "resultados.json")

    if "optuna" not in skip:
        print(f"[6/7] Optuna ({a.trials} trials/problema, split {a.primary_split})")
        kinds = ("bin", "reg") if "multi" in skip else ("bin", "reg", "multi")
        R["optuna"] = ex.run_optuna(grid, data["wild"], out, a.primary_split, a.seed, a.trials, a.epochs, kinds=kinds)
        ex.save_json(R, out / "metrics" / "resultados.json")
    if "reg" not in skip:
        print("[7/7] regularizacao / overfitting")
        R["regularization"] = ex.run_regularization(grid, out, a.primary_split, a.seed,
                                                    epochs=80 if a.quick else 150)
    R["total_time_s"] = time.time() - T0
    ex.save_json(R, out / "metrics" / "resultados.json")
    make_report(R, out, Path("report") / ("relatorio_DEMO_SINTETICO.md" if a.demo else "relatorio.md"))
    print(f"ok em {R['total_time_s']:.0f}s -> {out}/metrics/resultados.json")


if __name__ == "__main__":
    main()
