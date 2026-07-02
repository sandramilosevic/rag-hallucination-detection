from evaluation.sgi import SGI
from evaluation.nli import Nli
from src.dataset.halueval import HaluEval
from src.dataset.medhallu import MedHallu
from src.dataset.covidqa import CovidQA
from src.dataset.ragbench import RagBench
import pandas as pd
import yaml
import os
from evaluation.metrics import metrics_results, correlation

with open("config/config.yaml") as f:
    config = yaml.safe_load(f)

MODELS = config["models"]

DATASETS = {
    "halueval": HaluEval(),
    "medhallu": MedHallu(),
    "covidqa": CovidQA(),
    "ragbench": RagBench(),
}
results_dir = config["output"]["results_dir"]


def run():
    results = []
    nli = Nli(config)

    print("Computing NLI for all datasets...", flush=True)
    dataset_cache = {}
    for dataset_name, dataset in DATASETS.items():
        df = dataset.load()
        contexts = df["c"].tolist()
        responses = df["r"].tolist()
        print(f"  NLI: {dataset_name}", flush=True)
        df["nli"] = nli.compute_nli(contexts, responses)
        dataset_cache[dataset_name] = df

    for model_name in MODELS:
        print(f"Loading model: {model_name}", flush=True)
        sgi = SGI(model_name, config)
        print(f"Model loaded: {model_name}", flush=True)

        for dataset_name in DATASETS:
            df = dataset_cache[dataset_name].copy()
            print(f"  Processing: {dataset_name}", flush=True)

            questions = df["q"].tolist()
            contexts = df["c"].tolist()
            responses = df["r"].tolist()

            print(f"  Encoding", flush=True)
            q_emb = sgi.model.encode(
                questions,
                normalize_embeddings=True,
                batch_size=64,
                show_progress_bar=True,
            )
            c_emb = sgi.model.encode(
                contexts,
                normalize_embeddings=True,
                batch_size=64,
                show_progress_bar=True,
            )
            r_emb = sgi.model.encode(
                responses,
                normalize_embeddings=True,
                batch_size=64,
                show_progress_bar=True,
            )

            print(f"  Computing SGI", flush=True)
            df["sgi"] = sgi.compute_batch(q_emb, c_emb, r_emb)

            for _, row in df.iterrows():
                results.append(
                    {
                        "dataset": dataset_name,
                        "model": model_name,
                        "sgi": row["sgi"],
                        "label": row["label"],
                        "nli": row["nli"],
                    }
                )

    results_df = pd.DataFrame(results)
    return results_df


if __name__ == "__main__":
    os.makedirs(results_dir, exist_ok=True)

    results_df = run()
    metrics = metrics_results(results_df, config)
    corr = correlation(results_df)

    metrics_df = pd.DataFrame(metrics)
    corr_df = pd.DataFrame(corr)

    results_df.to_csv(f"{results_dir}/SGI.csv", index=False)
    metrics_df.to_csv(f"{results_dir}/metrics.csv", index=False)
    corr_df.to_csv(f"{results_dir}/correlation.csv", index=False)
