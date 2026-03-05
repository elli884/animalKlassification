import os
import shutil
from sklearn.model_selection import train_test_split

base_dir = os.path.dirname(os.path.abspath(__file__))
animals_dir = os.path.join(base_dir, "archive", "animals")
train_dir = os.path.join(base_dir, "archive", "train")
test_dir = os.path.join(base_dir, "archive", "test")

# Create train and test directories
os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

# Loop through each category
for category in os.listdir(animals_dir):
    category_path = os.path.join(animals_dir, category)

    if not os.path.isdir(category_path):
        continue  # skip files if any

    # Get all images in this category
    images = os.listdir(category_path)

    # Split into train/test (80% train, 20% test)
    train_files, test_files = train_test_split(images, test_size=0.2, random_state=42)

    # Create category folders in train/test
    os.makedirs(os.path.join(train_dir, category), exist_ok=True)
    os.makedirs(os.path.join(test_dir, category), exist_ok=True)

    # Move or copy files
    for file in train_files:
        shutil.copy(
            os.path.join(category_path, file),
            os.path.join(train_dir, category, file)
        )

    for file in test_files:
        shutil.copy(
            os.path.join(category_path, file),
            os.path.join(test_dir, category, file)
        )

print("Split finished")
