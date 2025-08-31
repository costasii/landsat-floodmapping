import os
import random

def split_dataset_fixed_structure(base_dir, seed=42, test_prefix="boris24"):
    random.seed(seed)
    train_folders = []
    val_folders = []
    test_folders = []

    for data_folder in os.listdir(base_dir):
        full_data_path = os.path.join(base_dir, data_folder)
        if not os.path.isdir(full_data_path):
            continue

        informative_folders = [
            os.path.join(full_data_path, d)
            for d in os.listdir(full_data_path)
            if os.path.isdir(os.path.join(full_data_path, d))
        ]

        if test_prefix in data_folder:
            test_folders.extend(informative_folders)
            continue

        if not informative_folders:
            continue

        # Select one folder for validation
        val_folder = random.choice(informative_folders)
        val_folders.append(val_folder)

        # Remaining go to training
        for folder in informative_folders:
            if folder != val_folder:
                train_folders.append(folder)

    print(f"✅ Training folders: {len(train_folders)}")
    print(f"✅ Validation folders: {len(val_folders)}")
    print(f"✅ Test folders: {len(test_folders)}")
    
    return train_folders, val_folders, test_folders
