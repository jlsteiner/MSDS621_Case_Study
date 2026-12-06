#!/usr/bin/env python
# coding: utf-8

# <b>Brain Tumor Case Study</b>
# <p><b>Priyanka Saha, Jennifer Steiner</p>
# <p>MSDS621</p>

# This notebook is for the Case Study chosen by Priyanka Saha and Jennifer Steiner for Regis University, MSDS 621, Fall 8 week 2.
# <p>The code will process a UNet LLM, then accept outside images to determine if a tumor is present</p>
# <p>Data set images were taken from https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation/data</p>

# In[1]:


#bring in packages needed 
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from tensorflow.keras import backend as K
from tensorflow.keras.applications import MobileNetV2
import shutil
from pathlib import Path
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
#set the images size and the path where the images live
import warnings
warnings.filterwarnings('ignore')

img_size=(256,256)
im_width=256 
im_height=256
dataset_root='C:/Users/jenni/Documents/MSDS/MSDS621/'
dataset_path = dataset_root+'lgg-mri-segmentation/'
dataset_new_path=dataset_root+'new_image'


# 
# Review the data csv that was present with the images
# 

# In[2]:


df_braindata = pd.read_csv(dataset_path+'kaggle_3m/data.csv')
print(df_braindata.head()) 


# In[3]:


df_braindata.info()


# The data file confirms that there are 110 patient entries.  The images files have been named with the following convention:
# `TCGA_<institution-code>_<patient-id>_<slice-number>.tif` 
# <br>  The images already have a corresponding _mask file, so it is not necessary to create new ones.
# 

# In[4]:


#establish a list for the image and mask path
image_paths = []
mask_paths = []

#add the image paths to the correct list.  Accommodate for tif, jpg, png
for dirpath, dirnames, filenames in os.walk(dataset_path):
    for filename in filenames:
        if 'mask' not in filename and filename.endswith('.tif'):
            image_paths.append(os.path.join(dirpath, filename))
            mask_paths.append(os.path.join(dirpath, filename.replace('.tif', '_mask.tif')))
        if 'mask' not in filename and filename.endswith('.jpg'):
            image_paths.append(os.path.join(dirpath, filename))
            mask_paths.append(os.path.join(dirpath, filename.replace('.jpg', '_mask.jpg')))
        if 'mask' not in filename and filename.endswith('.png'):
            image_paths.append(os.path.join(dirpath, filename))
            mask_paths.append(os.path.join(dirpath, filename.replace('.png', '_mask.png')))

#set up dataframe with the image paths
#add patient to the dataframe so it can be matched to the data.csv

df = pd.DataFrame(data={'image_path': image_paths, 'mask_path': mask_paths})
#create a csv for the path of each image
df['Patient'] = df['image_path'].apply(lambda x: Path(x).stem)
df['Patient']=df['Patient'].str[0:12]
df.to_csv(dataset_path+"brain_images.csv", index=False)

# Train, Validation, Test
train_df, test_df = train_test_split(df, test_size=0.1)
train_df, val_df = train_test_split(train_df, test_size=0.15)

print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")


# In[5]:


df_brainpath = pd.read_csv(dataset_path+'/brain_images.csv')
df_brainpath.head()


# In[6]:


df_brainpath.info()


# The path csv confirms there are 3929 images that will be used in the train, test, validation process

# In[7]:


#create the data generator for the model
#include the resizing of images
def data_generator(data_frame, batch_size=16):
    while True:
        for i in range(0, len(data_frame), batch_size):
            batch_df = data_frame[i:i+batch_size]
            images = []
            masks = []

            for index, row in batch_df.iterrows():

                img = cv2.imread(row['image_path'])
                img = cv2.resize(img, (im_width, im_height))
                img = img / 255.0  # Normalization


                mask = cv2.imread(row['mask_path'], cv2.IMREAD_GRAYSCALE)
                mask = cv2.resize(mask, (im_width, im_height))
                mask = mask / 255.0
                mask = np.expand_dims(mask, axis=-1) # (256, 256, 1)

                images.append(img)
                masks.append(mask)

            yield np.array(images), np.array(masks)


# In[8]:


# Same metrics as before
def dice_coef(y_true, y_pred, smooth=1):
    y_true = K.cast(y_true, 'float32')
    y_pred = K.cast(y_pred, 'float32')
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)


def iou_coef(y_true, y_pred, smooth=1):
    y_true = K.cast(y_true, 'float32')
    y_pred = K.cast(y_pred, 'float32')
    intersection = K.sum(K.abs(y_true * y_pred), axis=[1, 2, 3])
    union = K.sum(y_true, [1, 2, 3]) + K.sum(y_pred, [1, 2, 3]) - intersection
    return K.mean((intersection + smooth) / (union + smooth), axis=0)


def pretrained_unet(input_size=(256, 256, 3)):
    inputs = layers.Input(input_size)

    # Our generator gives pixels in [0, 1]. MobileNetV2 wants [-1, 1].
    x = layers.Rescaling(2.0, offset=-1.0)(inputs)

    # Encoder: MobileNetV2 already trained on ImageNet (downloads once, ~9 MB)
    encoder = MobileNetV2(input_tensor=x, include_top=False, weights='imagenet')
    skip_names = [
        'block_1_expand_relu',   # 128x128
        'block_3_expand_relu',   # 64x64
        'block_6_expand_relu',   # 32x32
        'block_13_expand_relu',  # 16x16
        'block_16_project',      # 8x8 (bottom)
    ]
    *skips, x = [encoder.get_layer(n).output for n in skip_names]

    # Decoder: go back up and join the skip connections (the "U")
    for filters, skip in zip([256, 128, 64, 32], reversed(skips)):
        x = layers.Conv2DTranspose(filters, 3, strides=2, padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Concatenate()([x, skip])
        x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)

    x = layers.Conv2DTranspose(16, 3, strides=2, padding='same', activation='relu')(x)  # 256x256
    outputs = layers.Conv2D(1, 1, activation='sigmoid')(x)

    return Model(inputs, outputs, name='pretrained_unet'), encoder


model, encoder = pretrained_unet()
model.summary()


# In[9]:


BATCH_SIZE = 32
SPE = len(train_df) // BATCH_SIZE
VAL_STEPS = len(val_df) // BATCH_SIZE


def make_callbacks():
    return [
        ModelCheckpoint('unet_brain_mri_pretrained.keras', verbose=1, save_best_only=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=3, verbose=1),
        EarlyStopping(monitor='val_loss', patience=5, verbose=1, restore_best_weights=True),
    ]


# Step 1: freeze the pre-trained encoder. Only the decoder learns. (fast)
encoder.trainable = False
model.compile(optimizer=Adam(1e-3), loss='binary_crossentropy',
              metrics=[dice_coef, iou_coef])

history1 = model.fit(
    data_generator(train_df, BATCH_SIZE),
    validation_data=data_generator(val_df, BATCH_SIZE),
    steps_per_epoch=SPE,
    validation_steps=VAL_STEPS,
    epochs=5,
    callbacks=make_callbacks(),
)

# Step 2: unfreeze everything. Fine-tune with a small learning rate.
encoder.trainable = True
model.compile(optimizer=Adam(1e-5), loss='binary_crossentropy',
              metrics=[dice_coef, iou_coef])

history2 = model.fit(
    data_generator(train_df, BATCH_SIZE),
    validation_data=data_generator(val_df, BATCH_SIZE),
    steps_per_epoch=SPE,
    validation_steps=VAL_STEPS,
    epochs=5,
    callbacks=make_callbacks(),
)

# Join both histories so the old plot cell still works
history = history1
for k in history.history:
    history.history[k] += history2.history[k]


# In[10]:


test_scores = model.evaluate(
    data_generator(test_df, BATCH_SIZE),
    steps=len(test_df) // BATCH_SIZE,
    return_dict=True,
)
print(test_scores)


# In[11]:


# Smaller file for the inference API: a clean copy without the optimizer
# (the optimizer state makes the file about 3x bigger and is not needed to predict)
clean = Model(model.inputs, model.outputs)   # same layers and weights, no optimizer
clean.save('unet_brain_mri.keras')


# In[12]:


#model.save("unet_brain_mri_small.keras", include_optimizer=False)


# In[13]:


plt.figure(figsize=(20, 5))

# Plot Loss
plt.subplot(1, 3, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss Function')
plt.legend()

# Plot Dice Coefficient
plt.subplot(1, 3, 2)
plt.plot(history.history['dice_coef'], label='Train Dice')
plt.plot(history.history['val_dice_coef'], label='Val Dice')
plt.title('Dice Coefficient')
plt.legend()

# Plot IOU
plt.subplot(1, 3, 3)
plt.plot(history.history['iou_coef'], label='Train IOU')
plt.plot(history.history['val_iou_coef'], label='Val IOU')
plt.title('IOU Coefficient')
plt.legend()

plt.show()


# In[14]:


def predict_and_draw_bbox(row):
    img_path = row['image_path']
    img = cv2.imread(img_path)
    img = cv2.resize(img, (im_width, im_height))
    img_norm = img / 255.0
    img_input = np.expand_dims(img_norm, axis=0)

    # Segmentation)
    pred_mask = model.predict(img_input)
    pred_mask = (pred_mask > 0.5).astype(np.uint8)[0, :, :, 0] # Binary

    # إContours
    contours, _ = cv2.findContours(pred_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)


    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) 

    # (Bounding Box)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 5 and h > 5: 
            cv2.rectangle(img_rgb, (x, y), (x+w, y+h), (255, 0, 0), 2) # RGB)

    return img_rgb, pred_mask

# Test Set
samples = test_df.sample(3)
plt.figure(figsize=(15, 10))

for i, (_, row) in enumerate(samples.iterrows()):
    result_img, result_mask = predict_and_draw_bbox(row)

    plt.subplot(3, 2, 2*i + 1)
    plt.imshow(result_img)
    plt.title("Detected Tumor (Red Box)")
    plt.axis('off')

    plt.subplot(3, 2, 2*i + 2)
    plt.imshow(result_mask, cmap='gray')
    plt.title("Predicted Mask")
    plt.axis('off')

plt.show()


# In[15]:


image_path = []
mask_path = []

source_folder = Path(dataset_new_path)
dest_folder = Path(dataset_new_path)
#dest_folder.mkdir(exist_ok=True)  # Creates destination folder if it doesn't exist

suffix_to_append = "_mask"
valid_extensions = {".jpg", ".jpeg", ".png", ".webp",".tif"}

for file_path in source_folder.iterdir():
    if file_path.is_file() and 'mask' not in filename and  file_path.suffix.lower() in valid_extensions:
        new_name = f"{file_path.stem}{suffix_to_append}{file_path.suffix}"
        shutil.copy2(file_path, dest_folder / new_name)

for dirpath, dirnames, filenames in os.walk(dataset_new_path):
    for filename in filenames:
        if 'mask' not in filename and filename.endswith('.tif'):
            image_path.append(os.path.join(dirpath, filename))
            mask_path.append(os.path.join(dirpath, filename.replace('.tif', '_mask.tif')))
        if 'mask' not in filename and filename.endswith('.jpg'):
            image_path.append(os.path.join(dirpath, filename))
            mask_path.append(os.path.join(dirpath, filename.replace('.jpg', '_mask.jpg')))
        if 'mask' not in filename and filename.endswith('.png'):
            image_path.append(os.path.join(dirpath, filename))
            mask_path.append(os.path.join(dirpath, filename.replace('.png', '_mask.png')))

df1 = pd.DataFrame(data={'image_path': image_path, 'mask_path': mask_path})
df1.head()


# In[16]:


samples1 = df1.sample(4)
plt.figure(figsize=(15, 10))

for i, (_, row) in enumerate(samples1.iterrows()):
    result_img, result_mask = predict_and_draw_bbox(row)

    plt.subplot(4, 2, 2*i + 1)
    plt.imshow(result_img)
    plt.title("Detected Tumor (Red Box)")
    plt.axis('off')

    plt.subplot(4, 2, 2*i + 2)
    plt.imshow(result_mask, cmap='gray')
    plt.title("Predicted Mask")
    plt.axis('off')

plt.show()


# In[ ]:




