"""Run the numerical Chronos-3 provider in its pinned Python environment."""

import atexit
import json
import os
import subprocess
import sys
import threading
from argparse import ArgumentParser
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pyarrow as pa

CHRONOS3_PIN = {
    "repo": "amazon/chronos-3-large",
    "revision": "7145d9f8c5e26d06b13dd03a26cb3276e22be9f6",
    "package": "chronos-forecasting",
    "version": "3.0.0",
    "weights": {
        "config.json": (
            "5fab5218412fe4c3bc729e439eac351f3d587a855cd0f614411a0b990f59a818"
        ),
        "model.safetensors": (
            "a99ca9fd8fa07d3ad629a41cd4b462db98ba8142e3514820bb35621f3c1a580a"
        ),
    },
}
BATCH_SIZE = 128
WINDOW_FIELDS = (
    "cutoff",
    "horizon",
    "min_context_length",
    "max_context_length",
    "id_column",
    "timestamp_column",
    "target_columns",
    "known_dynamic_columns",
    "past_dynamic_columns",
    "static_columns",
)


def write_dataset(path, dataset):
    table = dataset.data.table
    with (
        pa.OSFile(str(path), "wb") as stream,
        pa.ipc.new_stream(stream, table.schema) as writer,
    ):
        writer.write_table(table)


class Chronos3Provider:
    """Exchange typed issue inputs with a persistent provider worker."""

    def __init__(self, checkpoint_root, device, python=None):
        python = python or os.environ.get("DWABI_CHRONOS3_PYTHON") or sys.executable
        arguments = [
            str(python),
            "-m",
            "dwabi.fev.chronos3_provider",
            "--device",
            str(device),
        ]
        if checkpoint_root is not None:
            arguments.extend(
                ("--checkpoint-root", str(Path(checkpoint_root).resolve()))
            )
        env = os.environ.copy()
        env.pop("PYTHONHOME", None)
        if Path(python).resolve() != Path(sys.executable).resolve():
            env.pop("PYTHONPATH", None)
        self.lock = threading.Lock()
        self.process = subprocess.Popen(
            arguments,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )
        atexit.register(self.close)
        try:
            self.read_reply()
        except Exception:
            self.close()
            raise

    def read_reply(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(
                "Chronos-3 worker exited. Verify the numerical provider environment."
            )
        result = json.loads(line)
        if not result["ok"]:
            raise RuntimeError(result["error"])

    def __call__(self, task, case):
        with self.lock, TemporaryDirectory(prefix="dwabi-chronos3-") as folder:
            path = Path(folder)
            for dataset, file in zip(
                case[1:3], ("past.arrow", "future.arrow"), strict=True
            ):
                write_dataset(path / file, dataset)
            specification = {
                "task": task.to_dict(),
                "ids": case[3],
                "frequency": task.freq,
                "window": {name: getattr(case[0], name) for name in WINDOW_FIELDS},
            }
            (path / "case.json").write_text(
                json.dumps(specification, allow_nan=False), encoding="utf-8"
            )
            self.process.stdin.write(json.dumps(str(path)) + "\n")
            self.process.stdin.flush()
            self.read_reply()
            return np.load(path / "forecast.npy", allow_pickle=False)

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=5)


def predict_window(pipeline, task, window, ids, dates, *, frequency=None):
    """Check forecast recipients before FEV converts to positional arrays."""
    import fev
    import pandas as pd

    from .providers import native_array

    history, future, _ = fev.convert_input_data(window, adapter="pandas")
    targets = list(window.target_columns)
    id_column = window.id_column
    timestamp_column = window.timestamp_column
    horizon = window.horizon
    variates = (
        len(targets)
        + len(window.known_dynamic_columns)
        + len(window.past_dynamic_columns)
    )
    settings = dict(
        future_df=future if window.known_dynamic_columns else None,
        id_column=id_column,
        timestamp_column=timestamp_column,
        target=targets,
        prediction_length=horizon,
        quantile_levels=task.quantile_levels,
        batch_size=max(BATCH_SIZE, variates),
        cross_learning=True,
    )
    try:
        forecasts = pipeline.predict_df(history, **settings)
    except ValueError as error:
        if not str(error).startswith("Could not infer frequency:"):
            raise
        # Some registered issue histories have fewer than three observations.
        # FEV supplies their time grid, and the key check below confirms it.
        forecasts = pipeline.predict_df(history, freq=frequency or task.freq, **settings)
    keys = [id_column, "target_name", timestamp_column]
    actual = pd.MultiIndex.from_frame(forecasts[keys])
    expected = pd.MultiIndex.from_arrays(
        (
            np.repeat(ids, len(targets) * horizon),
            np.tile(np.repeat(targets, horizon), len(ids)),
            np.tile(dates, (1, len(targets))).reshape(-1),
        )
    )
    if len(actual) != len(expected) or actual.has_duplicates or expected.has_duplicates:
        raise ValueError("Chronos-3 returned a different set of unique FEV recipients")
    order = actual.get_indexer(expected)
    if (order < 0).any():
        raise ValueError("Chronos-3 forecast recipients or timestamps differ from the FEV issue")
    predictions = fev.utils.convert_forecast_df_to_predictions(
        forecasts.iloc[order], horizon, task.quantile_levels, targets
    )
    return native_array(task, predictions, len(ids))


def predict_case(pipeline, path):
    import pyarrow.compute as pc
    from datasets import Dataset
    from fev import Task

    spec = json.loads((path / "case.json").read_bytes())
    task = Task(**spec["task"])
    datasets = tuple(
        Dataset.from_file(str(path / file)) for file in ("past.arrow", "future.arrow")
    )
    window = SimpleNamespace(**spec["window"], get_input_data=lambda **_: datasets)
    ids = spec["ids"]
    timestamps = datasets[1].data.table[window.timestamp_column]
    dates = pc.list_flatten(timestamps).to_numpy(zero_copy_only=False)
    dates = dates.astype("datetime64[ns]").reshape(len(ids), window.horizon)
    np.save(
        path / "forecast.npy",
        predict_window(pipeline, task, window, ids, dates, frequency=spec["frequency"]),
        allow_pickle=False,
    )


def serve(args):
    import torch
    from chronos import Chronos3Pipeline

    from .providers import checkpoint

    with redirect_stdout(sys.stderr):
        torch.set_num_threads(5)
        torch.manual_seed(1937)
        model_path = checkpoint(CHRONOS3_PIN, args.checkpoint_root, "chronos3")
        pipeline = Chronos3Pipeline.from_pretrained(
            str(model_path), device_map=args.device, local_files_only=True
        )
        if args.device.startswith("cuda"):
            pipeline.compile()
    print('{"ok":true}', flush=True)
    for request in sys.stdin:
        try:
            with redirect_stdout(sys.stderr):
                predict_case(pipeline, Path(json.loads(request)))
        except (ValueError, RuntimeError, OSError) as error:
            print(json.dumps({"ok": False, "error": str(error)}), flush=True)
        else:
            print('{"ok":true}', flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--device", required=True)
    cli.add_argument("--checkpoint-root", type=Path)
    serve(cli.parse_args())
