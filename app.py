from pathlib import Path
from zipfile import BadZipFile

import streamlit as st
from PIL import Image

from image_embeddings import (
    MODEL_FILENAME,
    SEMANTIC_INDEX_FILENAME,
    load_encoder,
    load_semantic_index,
    search_semantic,
)
from image_search import load_index, prepare_query, search

DATA_DIR = Path(__file__).resolve().parent / "data"
GALLERY = DATA_DIR / "101_ObjectCategories"
INDEX = DATA_DIR / "index_caltech101.npz"
SEMANTIC_INDEX = DATA_DIR / SEMANTIC_INDEX_FILENAME
MODEL = DATA_DIR / MODEL_FILENAME


@st.cache_resource
def cached_index(path, modified_ns):
    # Le temps de modification invalide le cache après une réindexation.
    return load_index(path, include_shapes=True)


@st.cache_resource
def cached_semantic_search(index_path, index_modified_ns, model_path, model_modified_ns):
    paths, categories, embeddings = load_semantic_index(index_path)
    return paths, categories, embeddings, load_encoder(model_path)


st.set_page_config(page_title="Recherche par image", layout="centered")
st.title("Recherche par image")
st.write("Importe une photo pour retrouver les trois images les plus proches dans Caltech-101.")

if not GALLERY.is_dir():
    st.warning("Extrais Caltech-101 dans data/101_ObjectCategories.")
    st.stop()

semantic_ready = SEMANTIC_INDEX.is_file() and MODEL.is_file()
classic_ready = INDEX.is_file()
if not (semantic_ready or classic_ready):
    st.warning("Construis l’index avec python build_index.py --semantic.")
    st.stop()

use_semantic = semantic_ready
if semantic_ready and classic_ready:
    method = st.radio(
        "Mode de recherche", ["Par sujet", "Couleur, texture et contours"], horizontal=True,
    )
    use_semantic = method == "Par sujet"
elif not semantic_ready:
    st.info("Pour rechercher par sujet, lance python build_index.py --semantic.")

upload = st.file_uploader(
    "Image de requête", type=["jpg", "jpeg", "png", "webp"], max_upload_size=10
)

if upload is None:
    st.stop()

try:
    with Image.open(upload, formats=["JPEG", "PNG", "WEBP"]) as source:
        if source.width * source.height > 24_000_000:
            st.error("Cette photo dépasse 24 mégapixels. Réduis sa résolution et réessaie.")
            st.stop()
        query = prepare_query(source)
except (OSError, ValueError, Image.DecompressionBombError):
    st.error("L’image est illisible. Choisis un fichier JPEG, PNG ou WebP valide.")
    st.stop()

if query is None:
    st.error("L’image est entièrement transparente.")
    st.stop()

try:
    if use_semantic:
        paths, categories, embeddings, encoder = cached_semantic_search(
            SEMANTIC_INDEX, SEMANTIC_INDEX.stat().st_mtime_ns, MODEL, MODEL.stat().st_mtime_ns,
        )
        ranks, scores = search_semantic(query, encoder, embeddings)
        comparison = "Le classement compare le sujet et l’apparence des photos."
    else:
        paths, categories, colors, textures, shapes = cached_index(INDEX, INDEX.stat().st_mtime_ns)
        ranks, scores = search(query, colors, textures, shapes)
        comparison = "Le classement compare la couleur et la texture."
        if shapes is not None:
            comparison = "Le classement combine les contours, la couleur et la texture."
except ImportError:
    st.error("Installe les dépendances listées dans requirements.txt pour utiliser la recherche par sujet.")
    st.stop()
except (OSError, ValueError, KeyError, RuntimeError, BadZipFile):
    command = "python build_index.py --semantic" if use_semantic else "python build_index.py"
    st.error(f"La recherche a échoué. Reconstruis l’index avec {command}.")
    st.stop()

preview = query.copy()
preview.thumbnail((400, 300))
st.image(preview, caption="Image de requête")
st.subheader("Images les plus proches")
st.caption(comparison)
for rank, (column, index) in enumerate(zip(st.columns(3), ranks), 1):
    path = (GALLERY / paths[index]).resolve()
    if not path.is_relative_to(GALLERY.resolve()) or not path.is_file():
        column.warning("Image introuvable. Reconstruis l’index.")
        continue
    column.image(str(path), caption=f"{rank}. {categories[index]}", width="stretch")
    column.caption(f"Distance : {scores[index]:.3f}")
