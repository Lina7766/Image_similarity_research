from pathlib import Path
from zipfile import BadZipFile

import streamlit as st
from PIL import Image, ImageOps

from image_embeddings import (
    MODEL_FILENAME,
    SEMANTIC_INDEX_FILENAME,
    load_encoder,
    load_semantic_index,
    search_semantic,
)
from image_search import prepare_query

DATA_DIR = Path(__file__).resolve().parent / "data"
GALLERY = DATA_DIR / "101_ObjectCategories"
SEMANTIC_INDEX = DATA_DIR / SEMANTIC_INDEX_FILENAME
MODEL = DATA_DIR / MODEL_FILENAME


@st.cache_resource
def cached_semantic_search(index_path, index_modified_ns, model_path, model_modified_ns):
    paths, categories, embeddings = load_semantic_index(index_path)
    return paths, categories, embeddings, load_encoder(model_path)


st.set_page_config(page_title="Recherche par image", page_icon=":material/image_search:", layout="wide")
st.title("Recherche par image")
st.write("Retrouve les trois images de Caltech-101 qui ressemblent le plus à ta photo.")

if not GALLERY.is_dir():
    st.warning("Extrais Caltech-101 dans data/101_ObjectCategories.")
    st.stop()

if not (SEMANTIC_INDEX.is_file() and MODEL.is_file()):
    st.warning("Construis l’index avec python build_index.py --semantic.")
    st.stop()

query_column, results_column = st.columns([1, 3], gap="large")
with query_column.container(border=True):
    st.subheader("Ta photo")
    upload = st.file_uploader(
        "Importer une photo", type=["jpg", "jpeg", "png", "webp"], max_upload_size=10
    )
    preview_slot = st.container()

results_column.subheader("Images similaires")
if upload is None:
    results_column.info("Choisis une photo pour afficher les résultats ici.")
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

preview = query.copy()
preview.thumbnail((480, 400))
with preview_slot:
    st.image(preview, alt="Aperçu de la photo importée", width="stretch")

try:
    with results_column:
        with st.spinner("Recherche des images similaires…"):
            paths, categories, embeddings, encoder = cached_semantic_search(
                SEMANTIC_INDEX, SEMANTIC_INDEX.stat().st_mtime_ns, MODEL, MODEL.stat().st_mtime_ns,
            )
            ranks, scores = search_semantic(query, encoder, embeddings)
except ImportError:
    st.error("Installe les dépendances listées dans requirements.txt pour utiliser la recherche par sujet.")
    st.stop()
except (OSError, ValueError, KeyError, RuntimeError, BadZipFile):
    st.error("La recherche a échoué. Reconstruis l’index avec python build_index.py --semantic.")
    st.stop()

for rank, (column, index) in enumerate(zip(results_column.columns(3), ranks), 1):
    with column.container(border=True):
        path = (GALLERY / paths[index]).resolve()
        if not path.is_relative_to(GALLERY.resolve()) or not path.is_file():
            st.warning("Image introuvable. Reconstruis l’index.")
            continue
        try:
            with Image.open(path) as source:
                thumbnail = ImageOps.pad(
                    ImageOps.exif_transpose(source).convert("RGB"), (360, 270),
                    method=Image.Resampling.LANCZOS, color="#EEF4F0",
                )
        except OSError:
            st.warning("Impossible d’afficher cette image.")
            continue
        category = str(categories[index]).replace("_", " ")
        st.image(thumbnail, alt=f"Résultat {rank}, catégorie {category}", width="stretch")
        st.markdown(f"**{rank}. {category}**")
        st.caption(f"Distance · {scores[index]:.3f}")
