"""pinn: physics-informed neural networks from scratch, scored against independent reference solvers."""
from .nets import MLP, ModifiedMLP, FourierFeatures, PeriodicEmbedding, build
from .pdes import AllenCahn, Burgers, Helmholtz, MultiScalePoisson
from .train import fit, inverse_burgers

__all__ = ["MLP", "ModifiedMLP", "FourierFeatures", "PeriodicEmbedding", "build", "AllenCahn", "Burgers", "Helmholtz",
           "MultiScalePoisson", "fit", "inverse_burgers"]
__version__ = "0.1.0"
