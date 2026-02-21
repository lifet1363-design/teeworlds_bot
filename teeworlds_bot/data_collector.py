# data_collector.py
# Модуль для сбора данных (состояние, действие) и сохранения в файл.

import numpy as np
import h5py
import time
from collections import deque

class DataCollector:
    def __init__(self, buffer_size=5000):
        """
        buffer_size: максимальное количество хранимых кадров
        """
        self.buffer = deque(maxlen=buffer_size)
        self.recording = False
        self.start_time = None
        
    def start_recording(self):
        """Начать запись"""
        self.recording = True
        self.buffer.clear()
        self.start_time = time.time()
        print("📹 Запись начата")
        
    def stop_recording(self):
        """Остановить запись и сохранить данные"""
        self.recording = False
        elapsed = time.time() - self.start_time if self.start_time else 0
        print(f"📹 Запись остановлена. Собрано {len(self.buffer)} кадров за {elapsed:.1f} сек")
        
    def add_frame(self, state, action):
        """
        Добавить кадр в буфер.
        
        Параметры:
            state (numpy.ndarray): вектор состояния
            action (int): битовая маска действий (0-15)
        """
        if self.recording:
            self.buffer.append((state.copy(), action))
            
    def save_to_file(self, filename="training_data.h5"):
        """Сохранить буфер в HDF5 файл"""
        if len(self.buffer) == 0:
            print("Нет данных для сохранения")
            return
        
        states = np.array([item[0] for item in self.buffer])
        actions = np.array([item[1] for item in self.buffer])
        
        with h5py.File(filename, 'w') as f:
            f.create_dataset('states', data=states, compression='gzip')
            f.create_dataset('actions', data=actions, compression='gzip')
        
        print(f"✅ Данные сохранены в {filename}: {len(states)} кадров")