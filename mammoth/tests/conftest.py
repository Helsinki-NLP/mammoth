import pytest
import torch


@pytest.fixture(autouse=True)
def restore_default_dtype():
    """build_model sets the process-wide default dtype from model_dtype (bf16 by default)
    and leaves it set. Restore it after each test so later tests are not run in bf16."""
    dtype = torch.get_default_dtype()
    yield
    torch.set_default_dtype(dtype)
