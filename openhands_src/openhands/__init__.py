import sys
try:
    import torchvision.transforms.functional as _F
    if "torchvision.transforms.functional_tensor" not in sys.modules:
        sys.modules["torchvision.transforms.functional_tensor"] = _F
except Exception:
    pass

from .__version import __version__
