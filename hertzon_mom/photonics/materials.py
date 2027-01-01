"""Refractive indices over the wavelength in um, for Layer.index and the cladding."""
import numpy as np


def _sellmeier(*terms):
    return lambda lam: float(np.sqrt(1 + sum(b * lam ** 2 / (lam ** 2 - c ** 2) for b, c in terms)))


silicon = _sellmeier((10.6684293, 0.301516485), (0.0030434748, 1.13475115), (1.54133408, 1104.0))      # Salzberg, Villa 1957
silica = _sellmeier((0.6961663, 0.0684043), (0.4079426, 0.1162414), (0.8974794, 9.896161))             # Malitson 1965
silicon_nitride = _sellmeier((3.0249, 0.1353406), (40314.0, 1239.842))                                 # Luke et al. 2015
