import os
import requests
import zipfile
import shutil
from tqdm import tqdm
import tensorflow as tf
import pandas as pd
from sklearn.model_selection import train_test_split

def download_and_extract_trashnet(data_dir='data', url='https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip'):
    zip_file_path = os.path.join(data_dir, os.path.basename(url))
    extracted_dir_name = os.path.basename(url).replace('.zip', '')
    extracted_path = os.path.join(data_dir, extracted_dir_name)

    os.makedirs(data_dir, exist_ok=True)

    if os.path.exists(extracted_path) and any(os.path.isdir(os.path.join(extracted_path, d)) for d in os.listdir(extracted_path) if not d.startswith('.')):
        print(f"Dataset already extracted to {extracted_path}. Skipping download.")
        return extracted_path

    print(f"Downloading dataset from {url}...")
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()

        total_size = int(response.headers.get('content-length', 0))
        block_size = 1024
        tqdm_bar = tqdm(total=total_size, unit='iB', unit_scale=True, desc=os.path.basename(zip_file_path))

        with open(zip_file_path, 'wb') as file:
            for data_chunk in response.iter_content(block_size):
                tqdm_bar.update(len(data_chunk))
                file.write(data_chunk)
        tqdm_bar.close()

        print(f"Extracting {zip_file_path} to {data_dir}...")
        with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        os.remove(zip_file_path)

        if os.path.exists(os.path.join(extracted_path, extracted_dir_name)):
            print(f"Adjusting nested directory structure...")
            temp_move_dir = os.path.join(data_dir, "temp_extracted_contents")
            os.rename(os.path.join(extracted_path, extracted_dir_name), temp_move_dir)
            shutil.rmtree(extracted_path)
            os.rename(temp_move_dir, extracted_path)

        return extracted_path

    except Exception as e:
        print(f"Download or extraction failed: {e}")
        if os.path.exists(zip_file_path):
            os.remove(zip_file_path)
        return None


def prepare_dataset_for_training(raw_dataset_path, img_height=128, img_width=128, batch_size=32, val_split=0.1, test_split=0.1):
    if not os.path.exists(raw_dataset_path):
        print(f"Error: Raw dataset path '{raw_dataset_path}' does not exist.")
        return None, None, None, None

    print(f"Preparing dataset from {raw_dataset_path}...")
    base_split_dir = os.path.join(os.path.dirname(raw_dataset_path), "split_dataset")
    train_dir = os.path.join(base_split_dir, 'train')
    val_dir = os.path.join(base_split_dir, 'validation')
    test_dir = os.path.join(base_split_dir, 'test')

    class_names = sorted([d for d in os.listdir(raw_dataset_path) if os.path.isdir(os.path.join(raw_dataset_path, d)) and not d.startswith('.')])

    if not class_names:
        print(f"No class directories found in {raw_dataset_path}")
        return None, None, None, None

    if os.path.exists(train_dir) and os.path.exists(val_dir) and os.path.exists(test_dir) and \
       all(os.path.exists(os.path.join(train_dir, c)) for c in class_names):
        print("Dataset already split. Skipping splitting.")
    else:
        if os.path.exists(base_split_dir):
            shutil.rmtree(base_split_dir)
        os.makedirs(train_dir)
        os.makedirs(val_dir)
        os.makedirs(test_dir)

        for class_name in class_names:
            class_path = os.path.join(raw_dataset_path, class_name)
            images = [os.path.join(class_path, img) for img in os.listdir(class_path) if not img.startswith('.')]

            train_files, test_val_files = train_test_split(images, test_size=(val_split + test_split), random_state=42)
            val_files, test_files = train_test_split(test_val_files, test_size=test_split / (val_split + test_split), random_state=42)

            for split, split_files in zip(['train', 'validation', 'test'], [train_files, val_files, test_files]):
                split_class_dir = os.path.join(base_split_dir, split, class_name)
                os.makedirs(split_class_dir, exist_ok=True)
                for f in tqdm(split_files, desc=f"Copying {class_name} to {split}"):
                    shutil.copy(f, split_class_dir)

    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    val_test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)

    train_ds = train_datagen.flow_from_directory(train_dir, target_size=(img_height, img_width), batch_size=batch_size, class_mode='categorical', seed=42)
    val_ds = val_test_datagen.flow_from_directory(val_dir, target_size=(img_height, img_width), batch_size=batch_size, class_mode='categorical', seed=42)
    test_ds = val_test_datagen.flow_from_directory(test_dir, target_size=(img_height, img_width), batch_size=batch_size, class_mode='categorical', shuffle=False, seed=42)

    return train_ds, val_ds, test_ds, class_names
