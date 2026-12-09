from typing import Any
from flax import linen as nn
from .attention import HybridAttention, get_attention


class SubdomainNetwork(nn.Module):
    layers: list
    out_transform: callable = None
    attention_cls: Any = HybridAttention

    def setup(self):
        hidden_widths = self.layers[1:-1]
        if hidden_widths and len(set(hidden_widths)) != 1:
            raise ValueError(
                f"SubdomainNetwork requires uniform hidden layer widths; got {self.layers}"
            )
        self.linears = [nn.Dense(d) for d in self.layers[1:]]
        if len(self.layers) > 2:
            self.hidden = self.layers[1]
            self.encU = nn.Dense(self.hidden)
            self.encV = nn.Dense(self.hidden)
            attn_cls = get_attention(self.attention_cls)
            self.attns = [attn_cls(self.hidden) for _ in range(len(self.layers) - 2)]
        else:
            self.hidden = None
            self.attns = []

    def __call__(self, x):
        h = x
        if self.attns:
            U = nn.tanh(self.encU(x))
            V = nn.tanh(self.encV(x))
            for lin, attn in zip(self.linears[:-1], self.attns):
                h = attn(nn.tanh(lin(h)), U, V)

        out = self.linears[-1](h)

        if self.out_transform is not None:
            out = self.out_transform(out)

        return out
