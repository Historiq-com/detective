from types import SimpleNamespace
from unittest.mock import Mock
from sam_residency import park,restore


def test_phase_switch_retains_exact_verified_model_and_processor_without_reload():
    model=Mock();model.to.return_value=model;processor=object()
    state=SimpleNamespace(sam3_model=model,sam3_processor=processor,sam3_ready=True)
    park(state)
    assert state.sam3_model is model and state.sam3_processor is processor
    assert state.sam3_ready is False
    model.to.assert_called_once_with(device='cpu')
    assert restore(state,device='cuda',dtype='unchanged-dtype')
    model.to.assert_called_with(device='cuda',dtype='unchanged-dtype')
    assert state.sam3_ready is True
    calls=model.to.call_count
    assert restore(state,device='cuda',dtype='unchanged-dtype')
    assert model.to.call_count==calls


def test_first_load_still_requires_verified_artifacts():
    state=SimpleNamespace(sam3_model=None,sam3_processor=None,sam3_ready=False)
    park(state)
    assert restore(state,device='cuda',dtype='unchanged-dtype') is False


def test_failed_transfer_does_not_leave_a_ready_partially_moved_model():
    import pytest
    model=Mock();model.to.side_effect=RuntimeError('transfer failed')
    state=SimpleNamespace(sam3_model=model,sam3_processor=object(),sam3_ready=True)
    with pytest.raises(RuntimeError):park(state)
    assert state.sam3_ready is False
