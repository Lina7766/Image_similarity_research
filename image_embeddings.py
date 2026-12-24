from hashlib import sha256
from shutil import copyfileobj
from urllib.request import urlopen
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps


MODEL_FILENAME = "mobileclip_s0_vision_fp32.onnx"
SEMANTIC_INDEX_FILENAME = "index_semantique.npz"
MODEL_REVISION = "f13557b"
MODEL_SHA256 = "17d3c037b1d488c10c50e09f6009ea5a198caef4e0e8f4ea5617b7cb2d067ac0"
MODEL_URL = f"https://huggingface.co/Xenova/mobileclip_s0/resolve/{MODEL_REVISION}/onnx/vision_model.onnx"
EMBEDDING_SIZE = 512


def model_digest(path):
    digest = sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(path):
    if path.is_file() and model_digest(path) == MODEL_SHA256:
        return

    temporary = path.with_suffix(f".{uuid4().hex}.onnx")
    try:
        with urlopen(MODEL_URL, timeout=60) as response, temporary.open("wb") as file:
            copyfileobj(response, file)
        if model_digest(temporary) != MODEL_SHA256:
            raise ValueError("Le fichier téléchargé ne correspond pas au modèle attendu.")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_encoder(path, *, threads=2):
    import onnxruntime as ort

    if model_digest(path) != MODEL_SHA256:
        raise ValueError("Le fichier MobileCLIP ne correspond pas à la version de l’index.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def embedding_input(image):
    size = (256, 256)
    crop = ImageOps.fit(image.convert("RGB"), size, Image.Resampling.BILINEAR)
    return np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) / 255


def encode(encoder, inputs):
    batch = np.stack(inputs)
    vectors, = encoder.run(["image_embeds"], {"pixel_values": batch})
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or np.any(lengths == 0):
        raise ValueError("MobileCLIP n’a pas produit de signature valide.")
    return vectors / lengths


def load_semantic_index(path):
    with np.load(path, allow_pickle=False) as archive:
        paths = archive["chemins"]
        categories = archive["categories"]
        embeddings = archive["signatures"]
        model = archive["modele"]

    if (
        paths.ndim != 1 or not paths.size or categories.shape != paths.shape
        or embeddings.shape != (len(paths), EMBEDDING_SIZE)
        or embeddings.dtype != np.float32 or not np.isfinite(embeddings).all()
        or model.ndim != 0 or model.item() != MODEL_SHA256
    ):
        raise ValueError("L’index sémantique ne correspond pas au format MobileCLIP du projet.")
    return paths, categories, embeddings


def search_semantic(image, encoder, embeddings):
    query, = encode(encoder, [embedding_input(image)])
    distances = 1 - np.clip(embeddings @ query, -1, 1)
    return np.argsort(distances, kind="stable")[:3], distances
