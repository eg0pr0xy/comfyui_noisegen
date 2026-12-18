"""
ComfyUI-NoiseGen: Professional noise generation nodes for ComfyUI
"""

__version__ = "1.1.0"
__author__ = "eg0pr0xy"

import functools

try:
    from .noise_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    from .process_nodes import PROCESS_NODE_CLASS_MAPPINGS, PROCESS_NODE_DISPLAY_NAME_MAPPINGS
except ImportError:
    # Fallback for direct execution
    from noise_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    from process_nodes import PROCESS_NODE_CLASS_MAPPINGS, PROCESS_NODE_DISPLAY_NAME_MAPPINGS

NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **PROCESS_NODE_CLASS_MAPPINGS}
NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS, **PROCESS_NODE_DISPLAY_NAME_MAPPINGS}


# ComfyUI's AUDIO is {"waveform": [batch, channels, samples], "sample_rate": int}.
# These nodes were written for [channels, samples]. Instead of touching every node,
# each node function is wrapped: audio coming in loses its batch dimension (first
# item of the batch), audio going out gets one, so the nodes connect to ComfyUI's own
# audio nodes (SaveAudio, PreviewAudio, CreateVideo ...) in both directions.

def _is_audio(value):
    return isinstance(value, dict) and "waveform" in value and "sample_rate" in value


def _incoming(value):
    if not _is_audio(value):
        return value
    wave = value["waveform"]
    if hasattr(wave, "ndim") and wave.ndim == 3:
        value = {**value, "waveform": wave[0]}
    return value


def _outgoing(value):
    if not _is_audio(value):
        return value
    import torch
    wave = value["waveform"]
    if not torch.is_tensor(wave):
        wave = torch.as_tensor(wave)
    wave = wave.detach().float().cpu()
    if wave.ndim == 1:
        wave = wave[None, None, :]
    elif wave.ndim == 2:
        wave = wave[None, :, :]
    return {"waveform": wave, "sample_rate": int(value["sample_rate"])}


def _adapt(function):
    @functools.wraps(function)
    def wrapper(self, *args, **kwargs):
        args = [_incoming(a) for a in args]
        kwargs = {k: _incoming(v) for k, v in kwargs.items()}
        result = function(self, *args, **kwargs)
        if isinstance(result, tuple):
            return tuple(_outgoing(r) for r in result)
        if isinstance(result, dict) and "result" in result:
            return {**result, "result": tuple(_outgoing(r) for r in result["result"])}
        return result
    return wrapper


for _cls in NODE_CLASS_MAPPINGS.values():
    _name = getattr(_cls, "FUNCTION", None)
    _fn = _cls.__dict__.get(_name) if _name else None
    if callable(_fn) and not getattr(_fn, "_noisegen_adapted", False):
        _wrapped = _adapt(_fn)
        _wrapped._noisegen_adapted = True
        setattr(_cls, _name, _wrapped)

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']

# ComfyUI will look for these variables
WEB_DIRECTORY = "./web"
