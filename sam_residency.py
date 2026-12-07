"""Keep verified SAM weights in CPU RAM between serialized visual turns.

Caller owns the service GPU lock. No image features or request data are cached.
"""


def restore(state, *, device, dtype):
    if state.sam3_model is None or state.sam3_processor is None:
        return False
    if not state.sam3_ready:
        state.sam3_model = state.sam3_model.to(device=device, dtype=dtype)
        state.sam3_ready = True
    return True


def park(state):
    state.sam3_ready = False
    if state.sam3_model is not None:
        state.sam3_model = state.sam3_model.to(device='cpu')
