from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from os import cpu_count
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps

from image_embeddings import (
    MODEL_FILENAME,
    MODEL_SHA256,
    SEMANTIC_INDEX_FILENAME,
    embedding_input,
    encode,
    ensure_model,
    load_encoder,
    load_semantic_index,
)
from image_search import load_index, shape_signature, signatures

DATA_DIR = Path(__file__).resolve().parent / "data"


def gallery_images(data_dir):
    base = data_dir / "101_ObjectCategories"
    paths = sorted(p for p in base.glob("*/*.jpg") if p.parent.name != "BACKGROUND_Google")
    if not paths:
        raise SystemExit(f"Aucun JPEG trouvé dans {base}. Extrais Caltech-101 à cet emplacement.")
    return base, paths


def build_index(data_dir):
    base, paths = gallery_images(data_dir)

    start = perf_counter()
    paths_kept, categories, colors, textures, shapes = [], [], [], [], []
    for i, path in enumerate(paths, 1):
        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source)
                hsv, lbp = signatures(image)
                contours = shape_signature(image)
        except (OSError, ValueError) as error:
            print(f"Image ignorée : {path} ({error})")
        else:
            paths_kept.append(path.relative_to(base).as_posix())
            categories.append(path.parent.name)
            colors.append(hsv)
            textures.append(lbp)
            shapes.append(contours)
        if i % 1000 == 0:
            print(f"{i}/{len(paths)} images examinées", flush=True)

    if not paths_kept:
        raise SystemExit("Aucune image lisible. L’index existant a été conservé.")

    output = data_dir / "index_caltech101.npz"
    temp = output.with_suffix(f".{uuid4().hex}.npz")
    arrays = {
        "chemins": np.asarray(paths_kept),
        "categories": np.asarray(categories),
        "couleurs": np.asarray(colors, dtype=np.float32),
        "textures": np.asarray(textures, dtype=np.float32),
        "formes": np.asarray(shapes, dtype=np.float32),
    }
    try:
        np.savez_compressed(temp, **arrays)
        saved_arrays = load_index(temp, include_shapes=True)
        if not all(np.array_equal(saved, expected) for saved, expected in zip(saved_arrays, arrays.values())):
            raise OSError("La vérification de l’index temporaire a échoué.")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)

    count = len(paths_kept)
    print(f"{count} images indexées, {len(paths) - count} ignorées, {perf_counter() - start:.1f} s sur CPU.")
    print(output)


def semantic_batch(encoder, paths):
    readable, inputs = [], []
    for path in paths:
        try:
            with Image.open(path) as source:
                inputs.append(embedding_input(ImageOps.exif_transpose(source)))
        except (OSError, ValueError) as error:
            print(f"Image ignorée : {path} ({error})")
        else:
            readable.append(path)
    return readable, encode(encoder, inputs) if inputs else None


def build_semantic_index(data_dir):
    base, paths = gallery_images(data_dir)
    model_path = data_dir / MODEL_FILENAME
    ensure_model(model_path)
    encoder = load_encoder(model_path, threads=1)

    start = perf_counter()
    saved_paths, categories, vectors = [], [], []
    workers = min(4, cpu_count() or 1)
    batch_size = 4
    group_size = batch_size * workers
    with ThreadPoolExecutor(max_workers=workers) as executor:
        infer = partial(semantic_batch, encoder)
        for offset in range(0, len(paths), group_size):
            end = min(offset + group_size, len(paths))
            batches = [paths[i:i + batch_size] for i in range(offset, end, batch_size)]
            for readable, embeddings in executor.map(infer, batches):
                if embeddings is not None:
                    saved_paths.extend(path.relative_to(base).as_posix() for path in readable)
                    categories.extend(path.parent.name for path in readable)
                    vectors.append(embeddings)
            if end // 400 > offset // 400:
                print(f"{end}/{len(paths)} images examinées", flush=True)

    if not saved_paths:
        raise SystemExit("Aucune image lisible. L’index sémantique existant a été conservé.")

    embeddings = np.concatenate(vectors)
    output = data_dir / SEMANTIC_INDEX_FILENAME
    temp = output.with_suffix(f".{uuid4().hex}.npz")
    try:
        np.savez_compressed(
            temp, chemins=saved_paths, categories=categories,
            signatures=embeddings, modele=MODEL_SHA256,
        )
        load_semantic_index(temp)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)

    print(f"{len(saved_paths)} images indexées en {perf_counter() - start:.1f} s sur CPU.")
    print(output)


if __name__ == "__main__":
    parser = ArgumentParser(description="Construit l’index Caltech-101.")
    parser.add_argument("--semantic", action="store_true", help="Construit l’index MobileCLIP.")
    if parser.parse_args().semantic:
        build_semantic_index(DATA_DIR)
    else:
        build_index(DATA_DIR)
