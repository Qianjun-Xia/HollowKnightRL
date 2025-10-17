import os
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

class ResnetBlock(nn.Module):
    def __init__(self, in_ch:int, out_ch:int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=in_ch, out_channels=out_ch,
                               kernel_size=3, stride=stride, padding = 1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels=out_ch, out_channels=out_ch,
                               kernel_size=3, stride=1, padding=1, bias=True)
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Conv2d(in_channels=in_ch, out_channels=out_ch, kernel_size=1, stride = stride, bias=True)
        else:
            self.downsample = nn.Identity()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x)
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        out = out + identity
        return self.relu(out)

class ResBlockStack(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, n_blocks: int, stride_first: int = 1):
        super.__init__()
        layers = []
        layers.append(ResnetBlock(in_ch=in_ch, out_ch = out_ch, stride = stride_first))
        for _ in range(1, n_blocks):
            layers.append(ResnetBlock(in_ch=out_ch, out_ch=out_ch, stride=1))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class PrivateBranch(nn.Module):
    def __init__(self, in_ch_3d: int, out_dim: int):
        super().__init__()
        self.front_3d = nn.Sequential(
            nn.Conv3d(in_channels = in_ch_3d, out_channels = 32, kernel_size=(2, 3, 3), stride = (1, 2, 2),
                      padding=(0, 1, 1), bias=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels = 32, out_channels = 48, kernel_size = (2, 3, 3), stride = (1, 1, 1),
                      padding=(0,1,1), bias=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels = 48, out_channels = 64, kernel_size = (2, 3, 3), stride = (1, 1, 1),
                      padding=(0,1,1), bias=True),
            nn.ReLU(inplace=True)
            )
        
        self.resnet2d = nn.Sequential(
            ResBlockStack(64,  64,  blocks=2, stride_first=1),
            ResBlockStack(64,  96,  blocks=2, stride_first=2),
            ResBlockStack(96,  128, blocks=2, stride_first=2),
            ResBlockStack(128, 256, blocks=2, stride_first=2),
        )


        self.gap = nn.AdaptiveAvgPool2d(output_size=1)
        self.fc  = nn.Linear(256, out_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.front_3d(x)
        x = x.sum(dim=2)
        x = self.resnet2d(x)
        x = self.gap(x).flatten(1)
        x = self.fc(x)

class Model(nn.Module):
    def __init__(self, in_ch_3d: int, act_dim: int, move_dim: int = 4):
        super().__init__()
        self.act_dim = act_dim
        self.move_dim = move_dim
        self.act_branch = PrivateBranch(in_ch_3d=in_ch_3d, out_dim=act_dim)
        self.move_branch = PrivateBranch(in_ch_3d=in_ch_3d, out_dim=move_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pred_act = self.act_branch(x)
        pred_move = self.move_branch(x)
        return pred_move, pred_act
    
    def save_model(self, path: str = "./model", act_model_name: str = "act_model.pth", move_model_name: str = "move_model.pth") -> None:
        if not os.path.exists(path):
            os.makedirs(path)
        torch.save(self.act_branch.state_dict(), os.path.join(path, act_model_name))
        torch.save(self.move_branch.state_dict(), os.path.join(path, move_model_name))

    def load_model(self, path: str = "./model", act_model_name: str = "act_model.pth", move_model_name: str = "move_model.pth") -> None:
        act_path = os.path.join(path, act_model_name)
        move_path = os.path.join(path, move_model_name)
        if os.path.exists(act_path):
            self.act_branch.load_state_dict(torch.load(act_path))
        else:
            print(f"Warning: {act_path} does not exist. Act branch not loaded.")
        if os.path.exists(move_path):
            self.move_branch.load_state_dict(torch.load(move_path))
        else:
            print(f"Warning: {move_path} does not exist. Move branch not loaded.")

    @torch.no_grad()
    def predict(self, x:torch.Tensor, device: torch.device = torch.device("cpu")) -> Tuple[torch.Tensor, torch.Tensor]:
        self.eval().to(device)
        assert x.dim() == 4, "expect x_single as (C,T,H,W) or (T,H,W,C)"
        x = x.unsqueeze(0).to(device)
        pred_move, pred_act = self.forward(x)
        return pred_move.cpu().squeeze(0), pred_act.cpu().squeeze(0)
        