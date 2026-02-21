# model.py
import torch
import torch.nn as nn
import numpy as np

ACTION_TO_CLASS = {
    (1, 0, 0): 0,
    (0, 1, 0): 1,
    (0, 0, 1): 2,
    (1, 1, 0): 3,
    (1, 0, 1): 4,
    (0, 1, 1): 5,
    (1, 1, 1): 6,
}
CLASS_TO_ACTION = {v: np.array(k) for k, v in ACTION_TO_CLASS.items()}

class ImitationModel(nn.Module):
    def __init__(self, input_size, hidden_sizes=[512, 256]):
        super().__init__()
        layers = []
        prev_size = input_size
        for hidden in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev_size = hidden
        layers.append(nn.Linear(prev_size, 7))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)
    
    def predict_action(self, state_numpy):
        self.eval()
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state_numpy).unsqueeze(0)
            logits = self.forward(state_tensor).squeeze().numpy()
            class_idx = np.argmax(logits)
            return CLASS_TO_ACTION[class_idx].copy()