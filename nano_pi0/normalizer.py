from typing import Self

import torch
from nano_pi0.constants import EPS

class Normalizer:
    def __init__(self, 
            *,
            actions_mean: torch.Tensor,
            actions_std: torch.Tensor,
            robot_states_mean: torch.Tensor,
            robot_states_std: torch.Tensor,
            eps: float = EPS):
        """Keep the fitted per-dimension statistics and numerical offset together."""
        self.actions_mean = actions_mean
        self.actions_std = actions_std
        self.robot_states_mean = robot_states_mean
        self.robot_states_std = robot_states_std
        self.eps = eps

    def to(self, device: torch.device) -> Self:
        self.actions_mean = self.actions_mean.to(device)
        self.actions_std = self.actions_std.to(device)
        self.robot_states_mean = self.robot_states_mean.to(device)
        self.robot_states_std = self.robot_states_std.to(device)
        return self

    def state_dict(self):
        """Export only tensors and scalars, not the normalizer object."""
        return {
            "actions_mean": self.actions_mean,
            "actions_std": self.actions_std,
            "robot_states_mean": self.robot_states_mean,
            "robot_states_std": self.robot_states_std,
            "eps": self.eps,
        }

    @classmethod
    def from_state_dict(cls, state) -> Self:
        """Reconstruct the original transform without refitting on the dataset."""
        return cls(**state)
        
    @classmethod
    def fit(cls, 
            *,
            actions_padded: torch.Tensor,
            robot_states: torch.Tensor,
            is_padded: torch.Tensor) -> Self:
        """ derive the normalization stats """
    
        # exclude paddded sample
        pad_mask = (is_padded == True)
        unpadded_actions = actions_padded[~pad_mask]

        # print(f"action_padded.shape: [{actions_padded.shape}] | unpadded_actions.shape: [{unpadded_actions.shape}]")        

        actions_mean = unpadded_actions.mean(dim=0)
        actions_std = unpadded_actions.std(dim=0)
        robot_states_mean = robot_states.mean(dim=0)
        robot_states_std = robot_states.std(dim=0)

        # print(f"actions_mean.shape: [{actions_mean.shape}] | actions_std.shape: [{actions_std.shape}]")
        # print(f"robot_states_mean.shape: [{robot_states_mean.shape}] | robot_states_std.shape: [{robot_states_std.shape}]")

        return cls(actions_mean=actions_mean, actions_std=actions_std, robot_states_mean=robot_states_mean, robot_states_std=robot_states_std)

    def normalize_robot_states(self, *, robot_states: torch.Tensor) -> torch.Tensor:
        """Normalize the robot states."""
        return (robot_states - self.robot_states_mean) / (self.robot_states_std + self.eps)
    
    def normalize_actions(self, *, actions_padded: torch.Tensor) -> torch.Tensor:
        """Normalize the actions."""
        return (actions_padded - self.actions_mean) / (self.actions_std + self.eps)

    def denormalize_actions(self, *, actions: torch.Tensor) -> torch.Tensor:
        """Denormalize the actions."""
        return actions * (self.actions_std + self.eps) + self.actions_mean

    def normalize(self, 
                *, 
                actions_padded: torch.Tensor,
                robot_states: torch.Tensor): 
                
        # need to filter out padded actions in loss computation
        # print(f"---------[normalize]---------\n")
        
        # print(f"actions_padded.shape => [{actions_padded.shape}]")
        # print(f"robot_states.shape => [{robot_states.shape}]")
        # print(f"-----------\n")
        
        norm_actions_padded = self.normalize_actions(actions_padded=actions_padded)
        norm_robot_states = self.normalize_robot_states(robot_states=robot_states)
        
        # print(f"norm_actions_padded.shape => [{norm_actions_padded.shape}]")  
        # print(f"norm_robot_states.shape => [{norm_robot_states.shape}]")
        # print(f"--------------------------------\n")
        return norm_actions_padded, norm_robot_states
        