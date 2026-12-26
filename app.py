from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

import streamlit as st
from PIL import Image, ImageOps

from crop_selector import crop_bounds, select_crop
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
EXAMPLE = GALLERY / "airplanes" / "image_0001.jpg"
INDEX_COMMAND = r".\.venv\Scripts\python.exe build_index.py --semantic"
UPLOAD_FORMATS = ["JPEG", "PNG", "WEBP"]


@st.cache_resource
def cached_semantic_search(index_path, index_modified_ns, model_path, model_modified_ns):
    paths, categories, embeddings = load_semantic_index(index_path)
    return paths, categories, embeddings, load_encoder(model_path)


def select_example():
    st.session_state.upload_revision = st.session_state.get("upload_revision", 0) + 1
    st.session_state.example_selected = True


st.set_page_config(page_title="Recherche par image", page_icon=":material/image_search:", layout="wide")
with st.container(horizontal_alignment="center"):
    page = st.container(width=1100)
page.title(":green[Recherche par image]")
page.write(
    "Importe une photo ou lance l’exemple. Le modèle MobileCLIP compare le contenu visuel "
    "de la photo aux images de la galerie Caltech-101. L’application affiche les trois "
    "images les plus proches, classées par distance croissante."
)

if not GALLERY.is_dir():
    page.warning("Galerie introuvable. Télécharge Caltech-101 et extrais les images dans `data/101_ObjectCategories/`.")
    page.link_button("Télécharger Caltech-101", "https://data.caltech.edu/records/mzrjq-6wc02")
    st.stop()

missing = [
    name
    for path, name in ((MODEL, "modèle MobileCLIP"), (SEMANTIC_INDEX, "index Caltech-101"))
    if not path.is_file()
]
if missing:
    page.warning(f"Éléments manquants — {', '.join(missing)}. Lance cette commande dans le dossier du projet.")
    page.code(INDEX_COMMAND, language="powershell")
    st.stop()

with page.container(horizontal=True, gap="medium"):
    query_panel = st.container(width=280, border=True)
    results_column = st.container(width=760)

with query_panel:
    st.subheader("Ta photo")
    upload = st.file_uploader(
        "Importer une photo",
        type=["jpg", "jpeg", "png", "webp"],
        max_upload_size=10,
        key=f"photo_{st.session_state.get('upload_revision', 0)}",
    )
    st.caption("JPEG, PNG ou WebP · 10 Mo maximum")
    import_feedback = st.container()
    st.button(
        "Essayer avec une image", icon=":material/image_search:",
        type="primary", on_click=select_example, disabled=not EXAMPLE.is_file(),
    )
    if not EXAMPLE.is_file():
        st.caption("Image d’exemple indisponible. Tu peux importer ta photo.")
    preview_slot = st.container()

results_column.subheader(":green[Images similaires]")
results_column.caption("Plus la distance est faible, plus les images sont proches pour le modèle.")
if upload is not None:
    st.session_state.example_selected = False
using_example = st.session_state.get("example_selected", False)
source_file = EXAMPLE if using_example else upload
if source_file is None:
    st.session_state.pop("crop_source", None)
    with results_column.container(border=True):
        st.write("Importe une photo ou essaie l’image d’exemple pour lancer la recherche.")
    st.stop()

source_key = (
    f"example_{st.session_state.upload_revision}"
    if using_example else sha256(upload.getbuffer()).hexdigest()
)
if st.session_state.get("crop_source") != source_key:
    st.session_state.crop_source = source_key
    st.session_state.active_crop = None

try:
    with Image.open(source_file, formats=UPLOAD_FORMATS) as source:
        if source.width * source.height > 24_000_000:
            import_feedback.error("Cette photo dépasse 24 mégapixels. Réduis sa résolution et réessaie.")
            st.stop()
        query = prepare_query(source)
except (OSError, ValueError, Image.DecompressionBombError):
    import_feedback.error("L’image est illisible. Choisis un fichier JPEG, PNG ou WebP valide.")
    st.stop()

if query is None:
    import_feedback.error("L’image est entièrement transparente. Choisis une autre photo.")
    st.stop()

preview = query.copy()
preview.thumbnail((480, 400))
with preview_slot:
    if using_example:
        st.caption("Exemple Caltech-101 · Cette image peut aussi apparaître dans les résultats.")
    editing = st.toggle("Sélectionner une zone", key=f"crop_edit_{source_key}")
    if editing:
        box = crop_bounds(select_crop(preview, key=f"crop_box_{source_key}"), query.size)
        if st.button("Rechercher dans cette zone", disabled=box is None, width="stretch"):
            st.session_state.active_crop = box
    if st.session_state.active_crop and st.button("Revenir à la photo entière", width="stretch"):
        st.session_state.active_crop = None
    if not editing:
        shown = query.crop(st.session_state.active_crop) if st.session_state.active_crop else preview
        shown.thumbnail((480, 400))
        st.image(shown, alt="Photo utilisée pour la recherche", width="stretch")

active_crop = st.session_state.active_crop
if active_crop:
    query = query.crop(active_crop)
results_column.caption("Recherche dans la zone sélectionnée" if active_crop else "Recherche sur la photo entière")

try:
    with results_column:
        with st.spinner("Recherche des images similaires…"):
            paths, categories, embeddings, encoder = cached_semantic_search(
                SEMANTIC_INDEX, SEMANTIC_INDEX.stat().st_mtime_ns, MODEL, MODEL.stat().st_mtime_ns,
            )
            ranks, scores = search_semantic(query, encoder, embeddings)
except ImportError:
    results_column.error("Installe les dépendances indiquées dans requirements.txt, puis relance l’application.")
    st.stop()
except (OSError, ValueError, KeyError, RuntimeError, BadZipFile):
    results_column.error("La recherche a échoué. Reconstruis l’index et réessaie.")
    results_column.code(INDEX_COMMAND, language="powershell")
    st.stop()

cards = results_column.container(horizontal=True, gap="small")
for rank, index in enumerate(ranks, 1):
    with cards.container(width=240, border=True):
        path = (GALLERY / paths[index]).resolve()
        if not path.is_relative_to(GALLERY.resolve()) or not path.is_file():
            st.warning("Image introuvable. Reconstruis l’index.")
            continue
        try:
            with Image.open(path) as source:
                thumbnail = ImageOps.pad(
                    ImageOps.exif_transpose(source).convert("RGB"), (360, 270),
                    method=Image.Resampling.LANCZOS, color="#E6EFE5",
                )
        except OSError:
            st.warning("Impossible d’afficher cette image.")
            continue
        category = str(categories[index]).replace("_", " ")
        st.image(thumbnail, alt=f"Résultat {rank}, catégorie {category}", width="stretch")
        st.markdown(f":green-background[**{rank}**] **{category}**")
        st.caption(f"Distance {scores[index]:.4f}")
