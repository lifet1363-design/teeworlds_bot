# detector.py
# Модуль для выделения блоков по цвету. Использует цветовое пространство HSV.
# Диапазоны настроены на основе предоставленных значений.

import cv2
import numpy as np

class ColorSegmenter:
    """
    Класс для сегментации игрового поля на:
    - hookable_walls: серые стены (можно хукать)
    - unhookable_walls: голубые стены (нельзя хукать)
    - freeze_blocks: тёмно-серые блоки заморозки
    """
    def __init__(self):
        # Точные диапазоны HSV
        self.color_ranges = {
            'hookable_walls': [
                (np.array([0, 0, 40]), np.array([180, 30, 60]))  # серые стены
            ],
            'unhookable_walls': [
                (np.array([90, 200, 100]), np.array([100, 255, 150]))  # голубые стены (HSV: 189°,100%,49%)
            ],
            'freeze_blocks': [
                (np.array([97, 20, 20]), np.array([107, 60, 45]))  # фриз (HSV: 204°,16%,12%)
            ]
        }

    def get_masks(self, image):
        """
        Возвращает словарь с бинарными масками для каждого типа.
        Маски имеют размер исходного изображения, значения 0 или 255.
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        masks = {}
        for name, ranges in self.color_ranges.items():
            combined = np.zeros(image.shape[:2], dtype=np.uint8)
            for lower, upper in ranges:
                mask = cv2.inRange(hsv, lower, upper)
                combined = cv2.bitwise_or(combined, mask)
            masks[name] = combined
        return masks