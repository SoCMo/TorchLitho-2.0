"""One immutable optical tensor set per simulator. Never retain mask graphs."""
import torch


class OpticalCache:
    def __init__(self):
        self.entry = None

    def clear(self):
        self.entry = None

    def get(self, mask, parameters, build):
        if not mask.is_cuda:
            return build()
        key = (mask.device, mask.dtype, torch.cuda.current_stream(mask.device).cuda_stream,
               parameters)
        entry = self.entry
        if entry is not None and entry[0] == key:
            return entry[1]
        self.clear()
        del entry
        # Constants created during inference must remain usable by later backward passes.
        with torch.inference_mode(False), torch.no_grad():
            value = build()
        self.entry = key, value
        return value
