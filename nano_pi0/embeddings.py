# Sinusoidal embedding: value p, pair index i in [0, d_model/2),
# theta_{p,i} = p / 10000^(2i/d_model).
# Layout is "two halves" (GPT-2 style): entries 0..d_model/2-1 are
# sin(theta) for i = 0..d_model/2-1, and entries d_model/2..d_model-1 are
# cos(theta) for the same i.

import torch

# from notebooks.test import noisy_actions


def sinusoidal_embed_tau(
    *,
    tau: torch.Tensor, # (B,)
    d_model: int,
    base: float = 1e-3):
    """ encodes each tau value as sinusoidal vector """
    
    if tau.ndim != 1: 
        raise ValueError(f"tau must be a 1D tensor, got {tau.shape}")

    B = tau.shape[0]

    # embeddings => (B, d_model)

    # theta_{p,i}
    tau_column = tau.unsqueeze(1)
    
    b = torch.arange(d_model // 2, device=tau.device)

    c = torch.pow(base, (2 * b / d_model))
    
    # d = torch.stack([c,c], dim=1).reshape(-1)
    
    d1 = torch.sin(tau_column / c)
    d2 = torch.cos(tau_column / c)

    PE = torch.stack([d1,d2], dim=1).reshape(B,-1)
    
    return PE



def sinusodial_embed_noisy_actions(
    *, 
    projected_noisy_actions: torch.Tensor, # (B, chunk_size, d_model)
    d_model:int, 
    base:float = 10):

    """ encodes noisy actions tokens with sinusoidal positional embeddings """

    if projected_noisy_actions.ndim != 3: 
        raise ValueError(f"noisy_actions must be a 3D tensor, got {projected_noisy_actions.shape}")

    # generate embeddings for one batch, then broadcast across batches
    B = projected_noisy_actions.shape[0]
    chunk_size = projected_noisy_actions.shape[1]

    p = torch.arange(chunk_size, device=projected_noisy_actions.device).unsqueeze(1)

    indexes = torch.arange(d_model // 2, device=projected_noisy_actions.device)
    
    theta_p_i = torch.pow(base, (2 * indexes / d_model))
   
    sin_theta_p_i = torch.sin(p / theta_p_i)
    cos_theta_p_i = torch.cos(p / theta_p_i)

    embedding = torch.concat([sin_theta_p_i, cos_theta_p_i], dim=1)

    embedded_noisy_actions = projected_noisy_actions + embedding

    return embedded_noisy_actions



