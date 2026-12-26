
import math
import torch
from ..compact import compact_side, restore
from torch import fft
from .source import getSourcePoints
from .source import getFreqCut
from .source import getFreqSupport
from .source import getGridSize
from .source import getDeltaFreq
from .source import getDefocus
from ...utils.func import getMaskFFT
from ...utils.geo import BBox, Point

class AbbeSim:
    def __init__(self, 
                 pixel : int, 
                 sigma=0.05, 
                 NA=1.35, 
                 wavelength=193,
                 batch=False, 
                 defocus=0, 
                 par=False, source_chunk=None, recompute=False, device_cache=None, compact_fft=False
                 ) -> None:
        self.sigma = sigma
        self.NA = NA
        self.wavelength = wavelength
        self.pixel = pixel
        
        self.batch = batch

        self.defocus = defocus
        
        self.par = par
        self.source_chunk = source_chunk
        self.recompute = recompute
        self.device_cache = device_cache
        self.compact_fft = compact_fft
    
    def __compute_source(self):
        # Define the effective source points of the circular source
        return getSourcePoints(self.freq, getFreqCut(self.sigma, self.NA, self.wavelength))
        
    def __compute_freq(self, bbox, device):
        return getFreqSupport(getGridSize(bbox, pixel=self.pixel), self.pixel, device)
    
    def __compute_abbe(self, mask_fft):
        bbox = BBox(Point(0, 0), Point(mask_fft.shape[-2] * self.pixel, mask_fft.shape[-1] * self.pixel))
        self.freq = self.__compute_freq(bbox, mask_fft.device)
        self.source_points = self.__compute_source()
        
        # Initialisation of the aerial image as single precision
        aerial_image = torch.zeros_like(mask_fft, dtype=torch.float)
        # Compute all source points contribution to the aerial image
        if self.par: 
            pupils = []
            for freq_src in self.source_points:
                # Shift of the frequency support relative to the current source point frequency
                freq_msk_shft = self.freq - freq_src
                # Shifted transfer function of the projection lens.
                pupil_shifted = torch.where(freq_msk_shft < getDeltaFreq(self.NA, self.wavelength), 
                                            torch.ones_like(freq_msk_shft, device=freq_msk_shft.device), 
                                            torch.zeros_like(freq_msk_shft, device=freq_msk_shft.device))
                pupil_shifted = getDefocus(pupil_shifted, freq_msk_shft, self.wavelength, self.defocus)
                pupils.append(pupil_shifted[None, ...])
            pupils = torch.cat(pupils, dim=0)
            mask_lpfs = mask_fft[None, ...] * pupils
            aerials = torch.pow(torch.abs(fft.ifft2(fft.ifftshift(mask_lpfs))), 2)
            aerial_image = aerials.mean(dim=0)
        else: 
            for freq_src in self.source_points:
                # Shift of the frequency support relative to the current source point frequency
                freq_msk_shft = self.freq - freq_src
                # Shifted transfer function of the projection lens.
                pupil_shifted = torch.where(freq_msk_shft < getDeltaFreq(self.NA, self.wavelength), 
                                            torch.ones_like(freq_msk_shft, device=freq_msk_shft.device), 
                                            torch.zeros_like(freq_msk_shft, device=freq_msk_shft.device))
                pupil_shifted = getDefocus(pupil_shifted, freq_msk_shft, self.wavelength, self.defocus)
                # The shifted transfer function of the projection lens is applied to the mask spectrum
                
                mask_lpf = torch.multiply(mask_fft, pupil_shifted)
            
                # Add the contribution of the current src point to the overall aerial image
                aerial_image += torch.pow(torch.abs(fft.ifft2(fft.ifftshift(mask_lpf))), 2)
            # Normalisation with number of source points
            aerial_image /= self.source_points.shape[0]
        return aerial_image
    
    def __compute_abbe_batch(self, mask_fft):
        batch_size = mask_fft.shape[0]
        mask_shape = [mask_fft.shape[-2], mask_fft.shape[-1]]
        bbox = BBox(Point(0, 0), Point(mask_shape[0] * self.pixel, mask_shape[1] * self.pixel))
        self.freq = self.__compute_freq(bbox, mask_fft.device)
        self.source_points = self.__compute_source()
        
        # Initialisation of the aerial image as single precision
        aerial_image = torch.zeros_like(mask_fft, dtype=torch.float)
        # Compute all source points contribution to the aerial image
        freq = self.freq.expand(batch_size, *mask_shape)

        # Compute all source points contribution to the aerial image
        if self.par: 
            pupils = []
            for freq_src in self.source_points:
                # Shift of the frequency support relative to the current source point frequency
                freq_msk_shft = freq - freq_src
                # Shifted transfer function of the projection lens.
                pupil_shifted = torch.where(freq_msk_shft < getDeltaFreq(self.NA, self.wavelength), 
                                            torch.ones_like(freq_msk_shft, device=freq_msk_shft.device), 
                                            torch.zeros_like(freq_msk_shft, device=freq_msk_shft.device))
                pupil_shifted = getDefocus(pupil_shifted, freq_msk_shft, self.wavelength, self.defocus)
                pupils.append(pupil_shifted[:, None, ...])
            pupils = torch.cat(pupils, dim=1)
            mask_lpfs = mask_fft[:, None, ...] * pupils
            aerials = torch.pow(torch.abs(fft.ifft2(fft.ifftshift(mask_lpfs))), 2)
            aerial_image = aerials.mean(dim=1)

        else: 
            for freq_src in self.source_points:
                # Shift of the frequency support relative to the current source point frequency
                freq_msk_shft = freq - freq_src
                # Shifted transfer function of the projection lens.
                pupil_shifted = torch.where(freq_msk_shft < getDeltaFreq(self.NA, self.wavelength), 
                                            torch.ones_like(freq_msk_shft, device=freq_msk_shft.device), 
                                            torch.zeros_like(freq_msk_shft, device=freq_msk_shft.device))
                pupil_shifted = getDefocus(pupil_shifted, freq_msk_shft, self.wavelength, self.defocus)
                # The shifted transfer function of the projection lens is applied to the mask spectrum
                
                mask_lpf = torch.multiply(mask_fft, pupil_shifted)
            
                # Add the contribution of the current src point to the overall aerial image
                aerial_image += torch.pow(torch.abs(fft.ifft2(fft.ifftshift(mask_lpf))), 2)
            # Normalisation with number of source points
            aerial_image /= self.source_points.shape[0]
        return aerial_image
    
    def __call__(self, mask) -> torch.Tensor:
        if self.source_chunk is not None:
            return self._vector_image(mask)
        mask_fft = getMaskFFT(mask)
        if not self.batch:
            return self.__compute_abbe(mask_fft)
        return self.__compute_abbe_batch(mask_fft)

    def _vector_image(self, mask, sources=None, source_shape=None):
        """Uniform circular source with two-dimensional pupil translations."""
        chunk = self.source_chunk
        if type(chunk) is not int or chunk < 1:
            raise ValueError("source_chunk must be a positive integer")
        h, w = mask.shape[-2:]
        from ..grid import grid_scale, illumination, pupil_limit
        sh, sw = source_shape or (h, w)
        scale = grid_scale(h, w, sh, sw)
        dtype = torch.int32 if scale <= 32768 else torch.int64

        def prepare():
            def axis(n):
                i = torch.arange(n, device=mask.device, dtype=dtype)
                return ((i + n//2) % n - n//2) * (scale//n)
            coords = sources
            if coords is None:
                coords = illumination(sh, sw, self.pixel, self.sigma, self.NA, self.wavelength)
            sy, sx = (torch.as_tensor(v, device=mask.device, dtype=dtype) * (scale//n)
                      for v,n in zip(coords, (sh,sw)))
            limit = pupil_limit(scale, self.pixel, self.NA, self.wavelength)
            if self.compact_fft and h == w and sources is None:
                # Each shifted pupil extends by at most its strict radius
                # plus the largest actual source offset on either axis.
                shift = max(int(abs(v).max()) for v in coords)
                k = compact_side(h, math.isqrt(limit-1) + shift)
                if k < h:
                    f = torch.arange(k, device=mask.device, dtype=dtype)
                    f = (f + k//2) % k - k//2
                    return f, f, sy, sx, limit
            return axis(h), axis(w), sy, sx, limit

        if self.device_cache is not None and sources is None:
            key = (self.compact_fft, h, w, sh, sw, self.pixel, self.sigma, self.NA, self.wavelength)
            fy, fx, sy, sx, limit = self.device_cache.get(mask, key, prepare)
        else:
            fy, fx, sy, sx, limit = prepare()
        spectrum = fft.fft2(mask)
        if len(fy) < h:
            spectrum = spectrum[..., fy.long()[:, None], fx.long()]
        spectrum = spectrum.unsqueeze(-3)

        def intensity(spec, rows, cols):
            dy = fy[:, None] - rows[:, None, None]
            dx = fx - cols[:, None, None]
            dist = dy.square() + dx.square()
            pupil = (dist < limit).to(mask.dtype)
            if self.defocus:
                radius = dist.to(mask.dtype).sqrt() / (scale * self.pixel)
                pupil = getDefocus(pupil, radius, self.wavelength, self.defocus)
            field = fft.ifft2(spec * pupil)
            return field.abs().square().sum(dim=-3)

        from ..recompute import accumulate
        total = accumulate(intensity, spectrum, zip(sy.split(chunk), sx.split(chunk)),
                           self.recompute)
        image = total / sy.numel()
        return restore(image, h) if len(fy) < h else image
