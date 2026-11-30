import pytest
import torch

from stanza.models.depparse.transition.model import long_tensor

pytestmark = [pytest.mark.travis, pytest.mark.pipeline]

def test_long_tensor_cpu():
    values = [3, 1, 4, 1, 5]
    tensor = long_tensor(values, torch.device("cpu"))
    assert tensor.dtype == torch.long
    assert tensor.device.type == "cpu"
    assert tensor.tolist() == values

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_long_tensor_cuda():
    """
    The CUDA version uses a non-blocking copy from pinned memory
    """
    values = list(range(1000))
    tensor = long_tensor(values, torch.device("cuda"))
    assert tensor.dtype == torch.long
    assert tensor.device.type == "cuda"
    # using the tensor right away on the GPU should see the copied values
    assert (tensor * 2).tolist() == [x * 2 for x in values]

    nested = [[1, 2, 3], [4, 5, 6]]
    tensor = long_tensor(nested, torch.device("cuda"))
    assert tensor.tolist() == nested
