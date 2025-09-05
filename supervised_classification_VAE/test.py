import torch
from graphs import VAEVisualizer  # שים לב שהשם צריך להיות זהה לשם הקובץ שלך
import os

# הגדרה של תיקיית בדיקה
visualizer = VAEVisualizer(run_name="test_run", base_dir="test_reconstructions")

# יצירת 10 תמונות אקראיות
fake_images = torch.randn(10, 1, 28, 28)

# בדיקה שהקובץ נוצר בפועל
epoch = 1
visualizer.update_cumulative_grid(fake_images, epoch, set_name="train")
expected_path = os.path.join("test_reconstructions", "test_run", f"cumulative_train_epoch_{epoch}.png")

print("נוצר קובץ:", os.path.exists(expected_path))