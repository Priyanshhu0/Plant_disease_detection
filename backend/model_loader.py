
import os
import tensorflow as tf
from huggingface_hub import hf_hub_download

REPO_ID = "iondnjnf/Plant_Disease_Detection"
MODEL_FILENAME = "plant_disease_model.keras"

CLASS_LABELS = [
    "Pepper - Bacterial Spot",  
    "Pepper - Healthy",         
    "Potato - Early Blight",    
    "Potato - Healthy",        
    "Potato - Late Blight",     
    "Tomato - Bacterial Spot"  
]

IMAGE_SIZE = (128, 128)

trained_model = None


def load_model():
    global trained_model

    try:
        print("Downloading model from Hugging Face...")

        model_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=MODEL_FILENAME
        )

        trained_model = tf.keras.models.load_model(model_path)

        print("Plant disease model loaded successfully!")
        print("Model output classes:", trained_model.output_shape[-1])

        if trained_model.output_shape[-1] != len(CLASS_LABELS):
            raise ValueError(
                "Model output classes do not match CLASS_LABELS"
            )

    except Exception as e:
        print("ERROR loading model:", str(e))
        trained_model = None


def get_model():
    return trained_model


def get_class_labels():
    return CLASS_LABELS


def get_image_size():
    return IMAGE_SIZE
