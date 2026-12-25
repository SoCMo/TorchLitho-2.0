
import torch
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
                 par=False, source_chunk=None, recompute=False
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

    def _vector_image(self, mask, sources=None):
        """Uniform circular source with two-dimensional pupil translations."""
        chunk = self.source_chunk
        if type(chunk) is not int or chunk < 1:
            raise ValueError("source_chunk must be a positive integer")
        h, w = mask.shape[-2:]
        from ..grid import illumination, pupil_limit
        if sources is None:
            sources = illumination(h, w, self.pixel, self.sigma, self.NA, self.wavelength)
            sources = tuple(torch.as_tensor(v, device=mask.device) for v in sources)
        sy, sx = sources
        exact = h == w and not sy.is_floating_point()
        dtype = (torch.int32 if h <= 32768 else torch.int64) if exact else torch.float64
        def axis(n):
            return ((torch.arange(n, device=mask.device, dtype=dtype) + n//2) % n - n//2)
        fy, fx = axis(h), axis(w)
        sy, sx = sy.to(dtype), sx.to(dtype)
        limit = (pupil_limit(h, self.pixel, self.NA, self.wavelength) if exact
                 else (h * self.pixel * self.NA / self.wavelength)**2)
        spectrum = fft.fft2(mask).unsqueeze(-3)

        def intensity(spec, rows, cols):
            dy = fy[:, None] - rows[:, None, None]
            dx = fx - cols[:, None, None]
            dist = dy.square() + (dx if exact else dx * (h/w)).square()
            pupil = (dist < limit).to(mask.dtype)
            if self.defocus:
                radius = dist.to(mask.dtype).sqrt() / (h * self.pixel)
                pupil = getDefocus(pupil, radius, self.wavelength, self.defocus)
            field = fft.ifft2(spec * pupil)
            return field.abs().square().sum(dim=-3)

        from ..recompute import accumulate
        total = accumulate(intensity, spectrum, zip(sy.split(chunk), sx.split(chunk)),
                           self.recompute)
        return total / sy.numel()
