"""Model-layer initialization helpers."""

from torch import nn


def initialize_recurrent_layers(module: nn.Module) -> None:
    """Initialize recurrent parameters consistently across model variants."""
    for name, parameter in module.named_parameters():
        if "weight_ih" in name:
            # У GRU три группы весов, инициализируем каждую отдельно.
            for gate_weights in parameter.chunk(3, dim=0):
                nn.init.xavier_uniform_(gate_weights)
        elif "weight_hh" in name:
            for gate_weights in parameter.chunk(3, dim=0):
                nn.init.orthogonal_(gate_weights)
        elif "weight" in name:
            nn.init.xavier_uniform_(parameter)
        elif "bias" in name:
            nn.init.zeros_(parameter)

    # padding не должен добавлять модели лишний сигнал
    for layer in module.modules():
        if isinstance(layer, nn.Embedding) and layer.padding_idx is not None:
            nn.init.zeros_(layer.weight[layer.padding_idx])
