from dataclasses import dataclass


@dataclass
class GPT_S:
    hidden_dim: int = 192
    mlp_dim: int = 768
    num_heads: int = 3
    num_layers: int = 12
    conv_channels: tuple[int, ...] = (64,)


@dataclass
class GPT_M:
    hidden_dim: int = 768
    mlp_dim: int = 3072
    num_heads: int = 12
    num_layers: int = 12
    conv_channels: tuple[int, ...] = (128, 256)


@dataclass
class GPT_L:
    hidden_dim: int = 1024
    mlp_dim: int = 4096
    num_heads: int = 16
    num_layers: int = 24
    conv_channels: tuple[int, ...] = (128, 256, 512)


@dataclass
class GPT_XL:
    hidden_dim: int = 1280
    mlp_dim: int = 5120
    num_heads: int = 16
    num_layers: int = 32
    conv_channels: tuple[int, ...] = (128, 256, 512)




def get_model(model_config: dict):
    """
    Returns the correct model
    """
    model_type = model_config.get("architecture")
    if model_type == "gphyt":
        from transformer.model import get_model as get_gpt_model

        model = get_gpt_model(model_config)
    else:
        raise ValueError(f"Invalid model type: {model_type}")
    return model
