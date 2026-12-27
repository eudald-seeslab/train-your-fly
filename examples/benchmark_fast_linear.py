"""Time one training step of FullGraphModel and FastLinearModel on random images.

    python examples/benchmark_fast_linear.py --connectome-dir connectome_data --passes 3
"""

import argparse
import time

import numpy as np
import torch
from torch import nn

from trainyourfly import Config
from trainyourfly.connectome_models.fast_linear import FastLinearModel
from trainyourfly.connectome_models.graph_models import FullGraphModel
from trainyourfly.data.data_processing import DataProcessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connectome-dir", default="connectome_data")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()

    config = Config(
        connectome_data_dir=args.connectome_dir,
        NUM_CONNECTOME_PASSES=args.passes,
        batch_size=args.batch_size,
    )
    config.CLASSES = ["a", "b"]
    data_processor = DataProcessor(config)
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, (args.batch_size, 512, 512, 3), dtype=np.uint8)
    labels = [i % 2 for i in range(args.batch_size)]
    labels_t = torch.tensor(labels, device=config.DEVICE)

    for model_class in (FastLinearModel, FullGraphModel):
        torch.manual_seed(0)
        model = model_class(data_processor, config).to(config.DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.base_lr)
        activations = data_processor.get_activations(images)
        times = []
        for step in range(args.steps + 1):
            if config.DEVICE.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            if model_class is FastLinearModel:
                inputs = activations[torch.as_tensor(model.input_nodes, device=config.DEVICE)].t()
            else:
                inputs, _ = data_processor.process_batch(images, labels)
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(inputs), labels_t)
            loss.backward()
            optimizer.step()
            value = loss.item()  # waits for the device
            times.append(time.perf_counter() - start)
        trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"{model_class.__name__}: {1000 * np.median(times[1:]):.1f} ms/step, "
            f"{trained:,} parameters, final loss {value:.6f}"
        )
        del model, optimizer


if __name__ == "__main__":
    main()
