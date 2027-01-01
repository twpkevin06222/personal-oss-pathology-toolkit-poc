import sys
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import flop_registry
from pathotrain.pathovlm import train as t

class Lean(TorchDispatchMode):
    def __init__(self, display=False):
        super().__init__(); self.total = 0
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        count = flop_registry.get(func._overloadpacket)
        if count is not None:
            self.total += count(*args, **kwargs, out_val=out)
        return out
    def get_total_flops(self):
        return self.total

if __name__ == '__main__':
    t.FlopCounterMode = Lean
    t.main([sys.argv[1]])
