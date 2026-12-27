import numpy as np
import pytest
import torch

from trainyourfly.eye_models.voronoi_cells import VoronoiCells
from trainyourfly.utils.image_processor import ImageProcessor


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("level", [255, 128])
def test_means_of_large_cells_are_exact(device, level):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    device = torch.device(device)
    # one cell with 100 pixels and one with all the others
    cells = torch.ones(512 * 512, dtype=torch.long, device=device)
    cells[:100] = 0
    image = np.full((1, 512, 512, 3), level, dtype=np.uint8)

    processed = ImageProcessor(device).process(image, cells)
    means = VoronoiCells.compute_voronoi_means(processed, device, torch.bincount(cells))

    assert processed.dtype == torch.float32
    torch.testing.assert_close(means, torch.full_like(means, level / 255), atol=1e-3, rtol=0)
