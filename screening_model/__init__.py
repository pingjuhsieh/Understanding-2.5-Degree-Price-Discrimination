"""
Screening with imperfect signals (2.5-degree price discrimination).

Quick start
-----------
    from screening_model import ModelSettings, analyze

    result = analyze(
        prior="uniform",
        signal="gaussian",
        settings=ModelSettings(k=1.0, tau=0.5),
    )
    print(result.summary())

Custom utility and cost
-----------------------
    from screening_model import LinearQuadraticPreferences, run_model

    prefs = LinearQuadraticPreferences(k=0.8)  # or implement Preferences yourself
    result = run_model(
        prior=uniform_prior,
        signal=gaussian_signal,
        preferences=prefs,
        settings=ModelSettings(tau=0.5),
    )

Runnable demo: python3 demo.py
"""

from .preferences import LinearQuadraticPreferences, Preferences
from .priors import beta_prior, uniform_prior
from .results import ModelResults
from .settings import ModelSettings
from .signals import binary_signal, gaussian_signal
from .solver import analyze, run_model

__all__ = [
    "LinearQuadraticPreferences",
    "ModelResults",
    "ModelSettings",
    "Preferences",
    "analyze",
    "beta_prior",
    "binary_signal",
    "gaussian_signal",
    "run_model",
    "uniform_prior",
]

__version__ = "0.2.0"
