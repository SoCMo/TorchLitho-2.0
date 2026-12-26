from abc import ABC, abstractmethod
import torch
from .sim.abbe.func import AbbeFunc
from .sim.hopkins.func import HopkinsFunc
from .sim.hopkins.tcc import genTCC
from typing import Union, List
from .utils.interpolate import getInterpolateAerialImageNCHW
from .utils.interpolate import getInterpolateAerialImageCHW
from .utils.interpolate import getInterpolateAerialImage

from functools import lru_cache
from copy import deepcopy


@lru_cache(maxsize=1)
def _cached_tcc(pixel, canvas, na, wavelength, focus):
    return genTCC(pixel, canvas, na, wavelength, focus)


class Simulator(ABC):
    def __init__(self, 
                canvas : int,
                pixel : int,
                sigma : float =0.05, 
                NA : float =1.35, 
                wavelength : int =193,
                defocus : Union[None, List[int], str] = None,  
                batch : bool =False,
                **kwargs) -> None:
        super().__init__()
        assert canvas % pixel == 0, "Canvas size must be divisible by pixel size"
        from .sim.device_cache import OpticalCache
        self._device_cache = OpticalCache() if kwargs.get("cache_device", False) else None
        self.canvas = canvas
        self.pixel = pixel
        self.sigma = sigma
        self.NA = NA
        self.wavelength = wavelength
        self.defocus = defocus
        self.batch = batch
        if "parallel" in kwargs: 
            self.parallel = kwargs["parallel"]
        else:
            self.parallel = False
            
        self.defocus = [0, 30, 60] if defocus == "default" else defocus
        
    def clear_device_cache(self):
        if self._device_cache is not None:
            self._device_cache.clear()

    def __interpolate(self, mask : torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def __call__(self, mask : torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Simulator subclass must implement __call__ method")
        

class Abbe(Simulator):
    def __init__(self, 
                 canvas : int,
                 pixel : int, 
                 sigma : float = 0.05, 
                 NA : float = 1.35, 
                 wavelength : int = 193, 
                 defocus : Union[None, List[int], str] = None, 
                 batch : bool = False, 
                 **kwargs):
        super().__init__(
                        canvas,
                        pixel, 
                        sigma, 
                        NA, 
                        wavelength, 
                        defocus, 
                        batch, 
                        **kwargs)
        self.source_chunk = kwargs.get("source_chunk")
        self.recompute = kwargs.get("recompute", False)
        self.compact_fft = kwargs.get("compact_fft", False)
        if self.compact_fft and self.source_chunk is None:
            raise ValueError("Abbe compact_fft requires source_chunk")
        if self.recompute and self.source_chunk is None:
            raise ValueError("Abbe recompute requires source_chunk")

    def __call__(self, mask : torch.Tensor):

        
        image = AbbeFunc.apply(mask, 
                              self.pixel, 
                              self.sigma, 
                              self.NA, 
                              self.wavelength, 
                              self.defocus, 
                              self.parallel,
                              self.batch, self.source_chunk, self.recompute, self._device_cache, self.compact_fft)
        if image.dim() == 2:
            return getInterpolateAerialImage(image, self.pixel)
        elif image.dim() == 3:
            scaled = getInterpolateAerialImageCHW(image, self.pixel)
            if self.source_chunk is not None and mask.ndim == 2:
                return scaled[0]
            return scaled
        return getInterpolateAerialImageNCHW(image, self.pixel)
        
class Hopkins(Simulator):
    def __init__(self, 
                canvas : int,
                pixel : int, 
                sigma : float = 0.05, 
                NA : float = 1.35, 
                wavelength : int = 193, 
                defocus : Union[None, List[int], str] = None, 
                batch : bool = False, 
                **kwargs):
        super().__init__(
                        canvas,
                        pixel, 
                        sigma, 
                        NA, 
                        wavelength, 
                        defocus, 
                        batch, 
                        **kwargs)
        
        self.recompute = kwargs.get("recompute", False)
        if self.recompute and not kwargs.get("circular_source"):
            raise ValueError("Hopkins recompute requires circular_source=True")
        self.circular = None
        if kwargs.get("compact_fft") and not kwargs.get("circular_source"):
            raise ValueError("compact_fft requires circular_source=True")
        if kwargs.get("circular_source", False):
            from .sim.hopkins.circular import CircularModes
            self.circular = CircularModes(self, kwargs.get("mode_chunk", 1),
                                          kwargs.get("tcc_dir"), kwargs.get("compact_fft", False))
            return
        if kwargs.get("cache_tcc", False):
            focus = None if self.defocus is None else tuple(self.defocus)
            # The public tcc arrays are mutable. Never expose the cache entry.
            self.tcc = deepcopy(_cached_tcc(self.pixel, self.canvas, self.NA,
                                             self.wavelength, focus))
        else:
            self.tcc = genTCC(self.pixel, self.canvas, self.NA,
                              self.wavelength, self.defocus)

    @staticmethod
    def clear_tcc_cache():
        _cached_tcc.cache_clear()

    def __call__(self, mask : torch.Tensor):
        if self.circular is not None:
            image = self.circular(mask)
            if self.pixel == 1:
                return image
            if image.ndim == 3:
                return getInterpolateAerialImageCHW(image, self.pixel)[0]
        else:
            image = HopkinsFunc(
                self.tcc,
                defocus=self.defocus is not None,
                device=mask.device,
            )(mask)

        if image.dim() == 2:
            return getInterpolateAerialImage(image, self.pixel)
        elif image.dim() == 3:
            return getInterpolateAerialImageCHW(image, self.pixel)
        return getInterpolateAerialImageNCHW(image, self.pixel)
