import torch
from molscribe import MolScribe
import base64
import cv2
import numpy as np
import os
import threading
from synai_core.paths import DEFAULT_MOLSCRIBE_CKPT_PATH


MOLSCRIBE_CKPT_PATH = str(DEFAULT_MOLSCRIBE_CKPT_PATH)
MOLSCRIBE_DEVICE = torch.device(os.getenv('SYNAI_MOLSCRIBE_DEVICE', 'cuda'))
MOLSCRIBE_MAX_CONCURRENCY = max(1, int(os.getenv('SYNAI_MOLSCRIBE_MAX_CONCURRENCY', '1')))

_MODEL_LOCK = threading.Lock()
_PREDICT_SEM = threading.Semaphore(MOLSCRIBE_MAX_CONCURRENCY)
_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                _MODEL = MolScribe(MOLSCRIBE_CKPT_PATH, device=MOLSCRIBE_DEVICE)
    return _MODEL


def base64_to_cv2_image(base64_string):
    """
    Convert a base64 encoded string to a cv2 format numpy.ndarray image (RGB format).
    
    Args:
        base64_string: base64 encoded image string
    
    Returns:
        numpy.ndarray: cv2 format image array (RGB format)
    """
    if ',' in base64_string:
        base64_string = base64_string.split(',')[1]
    
    img_data = base64.b64decode(base64_string)
    
    nparr = np.frombuffer(img_data, np.uint8)
    
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def cv2_image_to_base64(img, image_format='PNG'):
    """
    Convert a cv2 format numpy.ndarray image (RGB format) to a base64 encoded string.
    
    Args:
        img: numpy.ndarray - cv2 format image array (RGB format)
        image_format: str - output image format (e.g., 'PNG', 'JPEG', 'JPG')
    
    Returns:
        str: base64 encoded image string with data URI prefix
    """
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    
    success, encoded_img = cv2.imencode(f'.{image_format.lower()}', img_bgr)
    
    if not success:
        raise ValueError(f"Failed to encode image to {image_format} format")
    
    img_bytes = encoded_img.tobytes()
    base64_string = base64.b64encode(img_bytes).decode('utf-8')
    
    mime_type = 'image/jpeg' if image_format.upper() in ['JPEG', 'JPG'] else f'image/{image_format.lower()}'
    base64_with_prefix = f"data:{mime_type};base64,{base64_string}"
    
    return base64_with_prefix

def predict_mol_from_img_b64(base64_string):
    """
    Predict molecular SMILES and confidence from base64-encoded image.
    
    Args:
        base64_string (str): Base64-encoded molecular structure image.
    
    Returns:
        Tuple[str, float]: (SMILES string, confidence score)
    """   
    image = base64_to_cv2_image(base64_string)
    with _PREDICT_SEM:
        output = _get_model().predict_image(image, return_confidence=True)
    return output['smiles'], output['confidence']

def predict_mol_from_img_path(img_path):
    """
    Predict molecular SMILES and confidence from image file path.
    
    Args:
        img_path (str): Path to the molecular structure image file.
    Returns:
        Tuple[str, float]: (SMILES string, confidence score)
    """   
    with _PREDICT_SEM:
        output = _get_model().predict_image_file(img_path, return_confidence=True)
    return output['smiles'], output['confidence']
