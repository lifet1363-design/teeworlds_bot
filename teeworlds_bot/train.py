# train.py
import os
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from model import ImitationModel, ACTION_TO_CLASS

def train_model(data_file="training_data.h5", model_save_path="models/imitation_model.pth", 
                epochs=100, batch_size=64, lr=0.001):
    if not os.path.exists(data_file):
        print(f"❌ Ошибка: файл данных {data_file} не найден.")
        return
    
    os.makedirs(os.path.dirname(model_save_path) or '.', exist_ok=True)
    
    print(f"📂 Загрузка данных из {data_file}...")
    with h5py.File(data_file, 'r') as f:
        states = f['states'][:]
        actions = f['actions'][:]
    
    print(f"✅ Загружено {len(states)} кадров. Размер состояния: {states.shape[1]}")
    
    nonzero_mask = np.sum(actions, axis=1) > 0
    states = states[nonzero_mask]
    actions = actions[nonzero_mask]
    print(f"После удаления пустых действий осталось {len(states)} кадров")
    
    action_classes = []
    for a in actions:
        key = tuple(a.astype(int))
        if key in ACTION_TO_CLASS:
            action_classes.append(ACTION_TO_CLASS[key])
    action_classes = np.array(action_classes, dtype=np.int64)
    
    X = torch.FloatTensor(states)
    y = torch.LongTensor(action_classes)
    
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model = ImitationModel(input_size=states.shape[1])
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    print("🚀 Начало обучения...")
    for epoch in range(epochs):
        total_loss = 0
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(loader)
        print(f"📊 Эпоха {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        
        if (epoch+1) % 10 == 0:
            torch.save(model.state_dict(), f"models/imitation_epoch_{epoch+1}.pth")
    
    torch.save(model.state_dict(), model_save_path)
    print(f"💾 Модель сохранена в {model_save_path}")

if __name__ == "__main__":
    train_model()