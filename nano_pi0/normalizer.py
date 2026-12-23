import torch
from nano_pi0.constants import EPS

class Normalizer:
    def __init__(self, 
            *,
            actions_mean: torch.Tensor,
            actions_std: torch.Tensor,
            robot_states_mean: torch.Tensor,
            robot_states_std: torch.Tensor):
     
        self.actions_mean = actions_mean
        self.actions_std = actions_std
        self.robot_states_mean = robot_states_mean
        self.robot_states_std = robot_states_std
        self.eps = EPS
        
    @classmethod
    def fit(cls, 
            *,
            actions_padded: torch.Tensor,
            robot_states: torch.Tensor,
            is_padded: torch.Tensor):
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

    def normalize(self, 
                *, 
                actions_padded: torch.Tensor,
                robot_states: torch.Tensor): 
                
        # need to filter out padded actions in loss computation
        # print(f"---------[normalize]---------\n")
        
        # print(f"actions_padded.shape => [{actions_padded.shape}]")
        # print(f"robot_states.shape => [{robot_states.shape}]")
        # print(f"-----------\n")
        
        norm_actions_padded = (actions_padded - self.actions_mean) / (self.actions_std + self.eps)
        norm_robot_states = (robot_states - self.robot_states_mean) / (self.robot_states_std + self.eps)
        
        # print(f"norm_actions_padded.shape => [{norm_actions_padded.shape}]")
        # print(f"norm_robot_states.shape => [{norm_robot_states.shape}]")
        # print(f"--------------------------------\n")
        return norm_actions_padded, norm_robot_states
        