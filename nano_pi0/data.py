from torch.utils.data import Dataset
import h5py
import torch

from nano_pi0.config import ACTION_CHUNK_SIZE

class LiberoSpatialDataset(Dataset): 

    def __init__(self, 
                hdf5_file="../datasets/libero_spatial/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5",
                H=ACTION_CHUNK_SIZE): 
        
        # action chunks
        self.H = H

        file = h5py.File(hdf5_file, mode="r")
        data = file["data"] 
        
        
        # if not isinstance(data, h5py.Group):
        #     raise TypeError("Expected an HDF5 group at 'data'")
        
        action_dim      = data["demo_0/actions"].shape[1]
        # print(f"action_dim => {action_dim}")
        
        actions             = torch.zeros(0, action_dim)
        self.actions_padded = torch.zeros(0, action_dim)
        is_padded           = torch.zeros(0)

        # offset for the actions tensor
        self.actions_offset = torch.zeros(0, dtype=torch.int64)

        offset  = 0   
        self.cum_size  = []
        
        for idx, key in enumerate(data.keys()):

            demo_action         = torch.from_numpy(data[f"{key}/actions"][:]).to(torch.float32)
                
            prev_sz_actions     = actions.shape[0]
            actions             = torch.concat([actions, demo_action], dim=0)
            new_sz_actions      = actions.shape[0]

            demo_action_padded  = torch.concat([demo_action, torch.zeros(H - 1, action_dim)], dim=0) 
            self.actions_padded = torch.concat([self.actions_padded, demo_action_padded], dim=0)

            is_padded           = torch.concat([is_padded, torch.zeros(demo_action_padded.shape[0])])
            
            # update is_padded
            if H < 1: 
                raise ValueError(f"H should be greater than 1, H={H}")
            is_padded[-H + 1:] = 1

            # actions_0.shape => (98, 7)
            # cum_size[0] = (0, 98)
            self.cum_size.append((prev_sz_actions, new_sz_actions))
            
            # calculating offset
            offset = idx * (self.H - 1)
            
            # update self.actions_offset
            self.actions_offset = torch.concat([self.actions_offset, torch.zeros(demo_action.shape[0], dtype=torch.int64)])
            self.actions_offset[self.cum_size[idx][0]:self.cum_size[idx][1]] = offset


    def __getitem__(self, idx):

        offset = self.actions_offset[idx]
        # print(f"idx => {idx} offset => {offset}")
        action_chunks = self.actions_padded[idx + offset: idx + offset + self.H]
        return action_chunks

    def __len__(self):
        return self.cum_size[-1][1]