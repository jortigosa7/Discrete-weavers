from .erdos_renyi import generate as erdos_renyi
from .watts_strogatz import generate as watts_strogatz
from .barabasi_albert import generate as barabasi_albert

__all__ = ["erdos_renyi", "watts_strogatz", "barabasi_albert"]
