import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog, local_binary_pattern


SHAPE_FEATURES = 900
SHAPE_WEIGHT = 0.85


def prepare_query(source):
    """Retire les marges transparentes, ou renvoie None si tout est transparent."""
    image = ImageOps.exif_transpose(source)
    if "A" not in image.getbands() and "transparency" not in image.info:
        return image.convert("RGB")

    rgba = image.convert("RGBA")
    alpha = rgba.getchannel("A")
    if alpha.getextrema() == (255, 255):
        return rgba.convert("RGB")
    bounds = alpha.getbbox()
    if bounds is None:
        return None

    cropped = rgba.crop(bounds)
    background = Image.new("RGB", cropped.size, (128, 128, 128))
    background.paste(cropped, mask=alpha.crop(bounds))
    return background


def signatures(image):
    """Calcule les histogrammes HSV et LBP utilisés dans les notebooks."""
    rgb = image.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    hsv = np.asarray(rgb.convert("HSV"))
    gris = np.asarray(rgb.convert("L"))
    couleur, _ = np.histogramdd(
        hsv.reshape(-1, 3), bins=(8, 8, 8), range=((0, 256), (0, 256), (0, 256))
    )
    lbp = local_binary_pattern(gris, 8, 1, method="uniform")
    texture, _ = np.histogram(lbp, bins=np.arange(11))
    return (couleur / couleur.sum()).ravel(), texture / texture.sum()


def shape_signature(image):
    """Décrit la répartition et l’orientation des contours dans l’image."""
    gray = np.asarray(image.convert("L").resize((96, 96), Image.Resampling.LANCZOS))
    features = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    norm = np.linalg.norm(features)
    return (features / norm if norm else features).astype(np.float32)


def load_index(path, *, include_shapes=False):
    with np.load(path, allow_pickle=False) as index:
        paths = index["chemins"]
        categories = index["categories"]
        colors = index["couleurs"]
        textures = index["textures"]
        shapes = index["formes"] if include_shapes and "formes" in index else None

    n = len(paths)
    if not n or paths.shape != (n,) or categories.shape != (n,) or (
        colors.shape != (n, 512) or textures.shape != (n, 10)
    ):
        raise ValueError("L’index ne correspond pas au format HSV et LBP du projet.")
    if include_shapes:
        if shapes is not None and shapes.shape != (n, SHAPE_FEATURES):
            raise ValueError("L’index ne correspond pas au format HOG du projet.")
        return paths, categories, colors, textures, shapes
    return paths, categories, colors, textures


def distances(histograms, signature):
    overlap = np.sqrt(histograms * signature).sum(axis=1)
    return np.sqrt(np.clip(1 - overlap, 0, 1))


def search(image, colors, textures, shapes=None):
    """Renvoie les trois premiers indices et les distances de fusion."""
    hsv, lbp = signatures(image)
    scores = 0.5 * (distances(colors, hsv) + distances(textures, lbp))
    if shapes is not None:
        contour_distance = np.sqrt(np.clip(1 - shapes @ shape_signature(image), 0, 1))
        scores = (1 - SHAPE_WEIGHT) * scores + SHAPE_WEIGHT * contour_distance
    return np.argsort(scores, kind="stable")[:3], scores
