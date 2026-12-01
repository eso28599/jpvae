"""Compare resNMTF test reconstructions with jpvae's scMNC evaluation."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import scale


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
R_SCRIPT = Path(__file__).with_name("resnmtf_application.r")
sys.path.insert(0, str(REPOSITORY_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run resNMTF imputations in R and evaluate test reconstruction "
            "loss, classifier coherence, and latent-space accuracy."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "scMNC",
        help="Directory containing expression_data.csv, feature_data.csv, labels.csv.",
    )
    parser.add_argument(
        "--classifier-checkpoint",
        type=Path,
        default=os.environ.get("SCMNC_CLF_CHECKPOINT"),
        help="Trained scMNC classifier checkpoint (or set SCMNC_CLF_CHECKPOINT).",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--k-val", type=int, default=10)
    parser.add_argument(
        "--phi",
        nargs=4,
        type=float,
        metavar=("PHI_11", "PHI_12", "PHI_21", "PHI_22"),
        default=(0.0, 100.0, 0.0, 0.0),
        help=(
            "Four resNMTF phi restriction values in row-major order "
            "(default: 0 100 0 0)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "run_scMNC" / "results" / "resnmtf_comparison_metrics.csv",
        help="Destination for the test-set comparison metrics.",
    )
    return parser.parse_args()


def load_inputs(data_dir):
    expression = pd.read_csv(data_dir / "expression_data.csv")
    features = pd.read_csv(data_dir / "feature_data.csv")
    labels = pd.read_csv(data_dir / "labels.csv").iloc[:, 0].to_numpy(dtype=np.int64)

    if len(expression) != len(features) or len(expression) != len(labels):
        raise ValueError("Expression, feature, and label rows must be aligned.")

    expression_values = expression.to_numpy(dtype=np.float64)
    feature_values = features.to_numpy(dtype=np.float64)
    if not (
        np.isfinite(expression_values).all()
        and np.isfinite(feature_values).all()
    ):
        raise ValueError("The scMNC input matrices contain non-finite values.")

    return expression, features, expression_values, feature_values, labels


def write_partition(path, values, columns, cell_ids):
    frame = pd.DataFrame(values, columns=columns)
    frame.insert(0, "cell_id", cell_ids)
    frame.to_csv(path, index=False)


def run_resnmtf(input_dir, output_dir, k_val, phi):
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("Rscript is required to run the resNMTF comparison.")
    if not R_SCRIPT.is_file():
        raise FileNotFoundError("resNMTF R script not found: {}".format(R_SCRIPT))

    subprocess.run(
        [
            rscript,
            str(R_SCRIPT),
            str(input_dir),
            str(output_dir),
            str(k_val),
            *[str(value) for value in phi],
        ],
        cwd=REPOSITORY_ROOT,
        check=True,
    )


def read_cell_matrix(path):
    frame = pd.read_csv(path)
    if "cell_id" not in frame.columns:
        raise ValueError("Expected a cell_id column in {}".format(path))
    return frame.set_index("cell_id")


def laplace_reconstruction_nll(targets, reconstructions):
    if targets.shape != reconstructions.shape:
        raise ValueError("Reconstruction and target matrices must have matching shapes.")
    target_tensor = torch.as_tensor(targets, dtype=torch.float64)
    reconstruction_tensor = torch.as_tensor(reconstructions, dtype=torch.float64)
    distribution = torch.distributions.Laplace(
        loc=reconstruction_tensor,
        scale=torch.tensor(0.75, dtype=torch.float64),
    )
    return float(-distribution.log_prob(target_tensor).sum(dim=1).mean().item())


def load_scMNC_classifier(checkpoint, test_size):
    from clfs.scMNC_clf import ClfscMNC

    cfg = SimpleNamespace(
        model=SimpleNamespace(device="cpu", batch_size_eval=test_size),
        dataset=SimpleNamespace(num_views=2),
    )
    classifier = ClfscMNC.load_from_checkpoint(
        str(checkpoint),
        cfg=cfg,
        map_location=torch.device("cpu"),
    )
    classifier.eval()
    return classifier


def evaluate_reconstruction_coherence(classifier, view, reconstruction, labels):
    view_index = {"exp": 0, "feat": 1}[view]
    reconstructed_tensor = torch.as_tensor(reconstruction, dtype=torch.float32)
    with torch.inference_mode():
        predictions = classifier.clfs[view_index](reconstructed_tensor)
    return float(accuracy_score(labels, predictions.argmax(dim=1).cpu().numpy()))


def evaluate_latent_accuracy(latent, train_ids, test_ids, labels_by_id):
    if not latent.index.is_unique:
        raise ValueError("Latent cell IDs must be unique.")
    if not labels_by_id.index.is_unique:
        raise ValueError("Label cell IDs must be unique.")
    classifier = LogisticRegression(max_iter=10000)
    classifier.fit(
        10000 *latent.loc[train_ids].to_numpy(),
        labels_by_id.loc[train_ids].to_numpy(),
    )
    predictions = classifier.predict(10000 *latent.loc[test_ids].to_numpy())
    return float(
        accuracy_score(labels_by_id.loc[test_ids].to_numpy(), predictions)
    )


def main():
    args = parse_args()
    if args.classifier_checkpoint is None:
        raise ValueError(
            "Provide --classifier-checkpoint or set SCMNC_CLF_CHECKPOINT."
        )
    checkpoint = args.classifier_checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError("Classifier checkpoint not found: {}".format(checkpoint))
    if args.k_val < 1:
        raise ValueError("--k-val must be positive.")
    if not np.isfinite(args.phi).all() or np.any(np.asarray(args.phi) < 0):
        raise ValueError("--phi values must be finite and non-negative.")
    run_config = {
        "k_val": args.k_val,
        "phi_11": args.phi[0],
        "phi_12": args.phi[1],
        "phi_21": args.phi[2],
        "phi_22": args.phi[3],
    }
    phi_label = "_".join(format(value, "g") for value in args.phi)
    models_dir = REPOSITORY_ROOT / "run_scMNC" / "models"

    (
        expression,
        features,
        expression_values,
        feature_values,
        labels,
    ) = load_inputs(args.data_dir)
    train_indices, test_indices = train_test_split(
        np.arange(len(labels)),
        test_size=0.2,
        random_state=args.seed,
    )

    # scMNC's dataset class preserves source-row order after splitting, then
    # standardizes each partition independently.
    train_indices = np.sort(train_indices)
    test_indices = np.sort(test_indices)
    cell_ids = np.asarray(
        ["cell_{}".format(index + 1) for index in range(len(labels))]
    )
    labels_by_id = pd.Series(labels, index=cell_ids)
    train_ids = cell_ids[train_indices]
    test_ids = cell_ids[test_indices]

    exp_train = scale(expression_values[train_indices], axis=0)
    exp_test = scale(expression_values[test_indices], axis=0)
    feat_train = scale(feature_values[train_indices], axis=0)
    feat_test = scale(feature_values[test_indices], axis=0)
    labels_train = labels[train_indices]
    labels_test = labels[test_indices]

    with tempfile.TemporaryDirectory(prefix="scmnc_resnmtf_") as temporary_dir:
        temporary_path = Path(temporary_dir)
        input_dir = temporary_path / "input"
        result_dir = temporary_path / "results"
        input_dir.mkdir()
        result_dir.mkdir()

        partitions = (
            ("exp_train.csv", exp_train, expression.columns, train_ids),
            ("exp_test.csv", exp_test, expression.columns, test_ids),
            ("feat_train.csv", feat_train, features.columns, train_ids),
            ("feat_test.csv", feat_test, features.columns, test_ids),
        )
        for filename, values, columns, ids in partitions:
            write_partition(input_dir / filename, values, columns, ids)
        run_resnmtf(input_dir, result_dir, args.k_val, args.phi)

        classifier = load_scMNC_classifier(checkpoint, len(test_indices))
        reconstruction_specs = (
            (
                "full_fit_exp_from_exp",
                "exp",
                "exp_test_recon_from_exp.csv",
                exp_test,
            ),
            (
                "full_fit_feat_from_feat",
                "feat",
                "feat_test_recon_from_feat.csv",
                feat_test,
            ),
            (
                "exp_missing_fit_exp_from_feat",
                "exp",
                "exp_test_recon_from_feat.csv",
                exp_test,
            ),
            (
                "feat_missing_fit_feat_from_exp",
                "feat",
                "feat_test_recon_from_exp.csv",
                feat_test,
            ),
        )
        metrics = []
        for name, view, filename, targets in reconstruction_specs:
            reconstruction_frame = read_cell_matrix(result_dir / filename)
            reconstruction = reconstruction_frame.loc[test_ids].to_numpy(
                dtype=np.float64
            )
            if not np.isfinite(reconstruction).all():
                raise ValueError(
                    "resNMTF returned non-finite {} values.".format(name)
                )
            metrics.append(
                {
                    **run_config,
                    "method": name,
                    "view": view,
                    "test_laplace_nll": laplace_reconstruction_nll(
                        targets, reconstruction
                    ),
                    "test_coherence_accuracy": evaluate_reconstruction_coherence(
                        classifier,
                        view,
                        reconstruction,
                        labels_test,
                    ),
                }
            )

        models_dir.mkdir(parents=True, exist_ok=True)
        for view in ("exp", "feat"):
            latent_path = result_dir / "latent_{}.csv".format(view)
            latent = read_cell_matrix(latent_path)
            model_path = models_dir / (
                "resnmtf_latent_{}_k{}_phi{}_seed{}.csv".format(
                    view, args.k_val, phi_label, args.seed
                )
            )
            shutil.copyfile(latent_path, model_path)
            latent_accuracy = evaluate_latent_accuracy(
                latent,
                train_ids,
                test_ids,
                labels_by_id,
            )
            metrics.append(
                {
                    **run_config,
                    "method": "resnmtf_latent_logistic",
                    "view": view,
                    "test_laplace_nll": np.nan,
                    "test_coherence_accuracy": latent_accuracy,
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(metrics)
    results.to_csv(args.output, index=False)
    print(results.to_string(index=False))
    print("Saved comparison metrics to {}".format(args.output))
    print("Saved latent variables to {}".format(models_dir))


if __name__ == "__main__":
    main()
