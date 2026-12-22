import torch 
import torch.nn as nn 

from nano_pi0.config import (
        ACTION_CHUNK_SIZE,
        ROBOT_STATE_DIM,
        ACTION_DIM,
        D_VLM,
        D_MODEL,
        DECODER_NHEAD,
        DECODER_LAYERS,
    )

from nano_pi0.embeddings import pos_embed_actions, pos_embed_tau

class ActionExpert(nn.Module):

    
    def __init__(self,
                *,
                nhead: int = DECODER_NHEAD,
                d_model: int = D_MODEL,
                d_vlm: int = D_VLM,
                robot_state_dim: int = ROBOT_STATE_DIM,
                action_dim: int = ACTION_DIM,
                num_layers: int = DECODER_LAYERS):
        
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead

        decoder_layer = nn.TransformerDecoderLayer(d_model=self.d_model,
                                                    dim_feedforward=4 * self.d_model,
                                                    nhead=self.nhead,
                                                    dropout=0.1,
                                                    batch_first=True,
                                                    norm_first=True,
                                                    )
        self.num_layers = num_layers
        self.decoder =  nn.TransformerDecoder(decoder_layer= decoder_layer, 
                                            num_layers = self.num_layers,
                                            norm=nn.LayerNorm(self.d_model))


        self.d_vlm = d_vlm
        self.robot_state_dim = robot_state_dim
        self.action_dim = action_dim

        self.vlm_projection = nn.Linear(self.d_vlm, self.d_model)
        self.robot_state_projection = nn.Linear(self.robot_state_dim, self.d_model)
        self.noisy_action_projection = nn.Linear(self.action_dim, self.d_model)        
        self.velocity_head = nn.Linear(self.d_model, self.action_dim    )


    def forward(self, 
                *,
                vlm_tokens: torch.Tensor,  # (B, num_tokens, d_vlm)
                vlm_attention_mask: torch.Tensor, # (B, num_tokens)
                robot_state: torch.Tensor, # (B, robot_state_dim)
                noisy_actions: torch.Tensor, # (B, action_chunk_size, action_dim)
                tau: torch.Tensor): # (B,)
    
        # [vlm tokens] reproject            
        vlm_tokens_projected = self.vlm_projection(vlm_tokens)
        
        # print(f"vlm_tokens_projected.shape => {vlm_tokens_projected.shape}")
        
        # [proprioception] project to d_model + add token dimension
        proprio_projected = self.robot_state_projection(robot_state)
        proprio_tokens = proprio_projected.unsqueeze(1)
        # print(f"proprio_tokens.shape => {proprio_tokens.shape}")

        # [tau] generate positional embeddings
        tau_embedded = pos_embed_tau(tau = tau, d_model = self.d_model)
        tau_embedded = tau_embedded.unsqueeze(1)
        # print(f"tau_embedded.shape => {tau_embedded.shape}")

        # # [noisy actions] reproject + pos-embed + tau-embeddings
        noisy_actions_tokens = self.noisy_action_projection(noisy_actions)
        noisy_actions_tokens = pos_embed_actions(actions=noisy_actions_tokens, d_model=self.d_model)
        noisy_action_tokens = noisy_actions_tokens + tau_embedded
        # print(f"noisy_actions_tokens.shape => {noisy_actions_tokens.shape}")

        # memory
        memory = torch.concat([vlm_tokens_projected, proprio_tokens], dim=1)
        
        # append proprioception mask
        vlm_attention_mask = ~vlm_attention_mask.bool()
        proprio_attention_mask = torch.zeros((proprio_tokens.shape[0], proprio_tokens.shape[1]), dtype=torch.bool, device=vlm_attention_mask.device)
        memory_attention_mask = torch.concat([vlm_attention_mask, proprio_attention_mask], dim=1)
        # print(f"vlm_attention_mask.shape => [{vlm_attention_mask.shape}] | memory_attention_mask.shape => [{memory_attention_mask.shape}]")
        out = self.decoder(tgt=noisy_action_tokens, memory=memory, memory_key_padding_mask=memory_attention_mask)

        velocity = self.velocity_head(out)

        return velocity
