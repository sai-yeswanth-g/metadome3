import os
import sys

# Disable TF warnings and force memory growth BEFORE importing TF/Keras
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf

# Check and configure GPU devices
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[eDOCr] GPU active: {gpus[0].name}")
    except RuntimeError as e:
        print(f"[eDOCr] GPU setup failed: {e}")
else:
    print("[eDOCr] Warning: No GPU detected by TensorFlow. Running on CPU.")

import string
import cv2
import numpy as np

# 1. Patch Keras Dense layer BEFORE eDOCr imports
import keras.layers

_original_dense_init = keras.layers.Dense.__init__

def _patched_dense_init(self, *args, **kwargs):
    kwargs.pop("weights", None)
    _original_dense_init(self, *args, **kwargs)

keras.layers.Dense.__init__ = _patched_dense_init

# 2. Import eDOCr tools
from eDOCr import tools

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "deps", "eDOCr", "eDOCr", "keras_ocr_models", "models")

MODEL_DIMENSIONS = os.path.join(MODEL_DIR, "recognizer_dimensions.h5")
MODEL_INFOBLOCK = os.path.join(MODEL_DIR, "recognizer_infoblock.h5")
MODEL_GDTS = os.path.join(MODEL_DIR, "recognizer_gdts.h5")

GDT_SYMBOLS = '⏤⏥○⌭⌒⌓⏊∠⫽⌯⌖◎↗⌰'
EXTRA_SYMBOLS = '(),.+-±:/°"⌀'

ALPHABET_DIMENSIONS = string.digits + 'AaBCDRGHhMmnx' + EXTRA_SYMBOLS
ALPHABET_INFOBLOCK = string.digits + string.ascii_letters + ',.:-/'
ALPHABET_GDTS = string.digits + ',.⌀ABCD' + GDT_SYMBOLS

from diskcache import Cache

cache = Cache('./cache')

@cache.memoize()
def extract_ocr_data(
    image_input: str | np.ndarray,
    cluster_t: int = 7,
    temp_dir: str = "."
) -> dict:
    if isinstance(image_input, str):
        img = cv2.imread(image_input)
        if img is None:
            raise FileNotFoundError(f"Could not load image at path: {image_input}")
    elif isinstance(image_input, np.ndarray):
        img = image_input.copy()
    else:
        raise TypeError("image_input must be a file path string or a numpy ndarray")

    class_list, img_boxes = tools.box_tree.findrect(img)
    boxes_infoblock, gdt_boxes, cl_frame, process_img = tools.img_process.process_rect(class_list, img)

    os.makedirs(temp_dir, exist_ok=True)
    process_img_path = os.path.join(temp_dir, "_temp_process_edocr.jpg")
    cv2.imwrite(process_img_path, process_img)

    try:
        infoblock_dict = tools.pipeline_infoblock.read_infoblocks(
            boxes_infoblock, img, ALPHABET_INFOBLOCK, MODEL_INFOBLOCK
        )

        gdt_dict = tools.pipeline_gdts.read_gdtbox1(
            gdt_boxes, ALPHABET_GDTS, MODEL_GDTS, ALPHABET_DIMENSIONS, MODEL_DIMENSIONS
        )

        try:
            dimension_dict = tools.pipeline_dimensions.read_dimensions(
                process_img_path, ALPHABET_DIMENSIONS, MODEL_DIMENSIONS, cluster_t
            )
        except Exception as e:
            print(f"  [eDOCr Warning] Dimension extraction failed on patch cropping: {e}")
            dimension_dict = []
    finally:
        if os.path.exists(process_img_path):
            os.remove(process_img_path)

    frame_box = cl_frame.tolist() if isinstance(cl_frame, np.ndarray) else cl_frame
    raw_infoblock_boxes = [b.tolist() if isinstance(b, np.ndarray) else b for b in boxes_infoblock]
    raw_gdt_boxes = [b.tolist() if isinstance(b, np.ndarray) else b for b in gdt_boxes]

    # return {
    #     "metadata": {
    #         "cluster_t": cluster_t,
    #         "frame_box": frame_box,
    #     },
    #     "infoblock": infoblock_dict,
    #     "gdts": gdt_dict,
    #     "dimensions": dimension_dict,
    #     "raw_boxes": {
    #         "infoblock_boxes": raw_infoblock_boxes,
    #         "gdt_boxes": raw_gdt_boxes,
    #     }
    # }
    
    return dimension_dict

if __name__ == "__main__":
    sample_img_path = "./data/chess_piece.jpeg"
    if os.path.exists(sample_img_path):
        results = extract_ocr_data(image_input=sample_img_path, cluster_t=7)
        print(results)