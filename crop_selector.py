from base64 import b64encode
from io import BytesIO
from math import ceil, floor

import streamlit as st


_selector = st.components.v2.component(
    "image_crop_selector",
    html="""
    <div class="editor" tabindex="0" role="group" aria-label="Zone à rechercher"
         aria-describedby="instructions">
        <img alt="Photo à recadrer" draggable="false">
        <div class="selection" aria-hidden="true" hidden></div>
    </div>
    <p id="instructions">Trace un rectangle. Au clavier, utilise les flèches pour
        déplacer la zone, Maj + flèches pour la redimensionner et Échap pour l’effacer.</p>
    """,
    css="""
    .editor { position: relative; cursor: crosshair; touch-action: none; }
    .editor img { display: block; width: 100%; pointer-events: none; }
    .selection {
        position: absolute; box-sizing: border-box; pointer-events: none;
        border: 2px solid white; box-shadow: 0 0 0 1px var(--st-primary-color, #235c49);
        background: rgb(35 92 73 / 22%);
    }
    #instructions { margin: 0.45rem 0 0; font-size: 0.8rem; }
    """,
    js="""
    export default function ({data, parentElement, setStateValue}) {
        const editor = parentElement.querySelector(".editor");
        const image = editor.querySelector("img");
        const outline = editor.querySelector(".selection");
        if (image.getAttribute("src") !== data.image) image.src = data.image;
        let box = data.box;
        let drag = null;

        function draw(bounds) {
            outline.hidden = !bounds;
            if (!bounds) return;
            const [left, top, right, bottom] = bounds;
            outline.style.left = `${left * 100}%`;
            outline.style.top = `${top * 100}%`;
            outline.style.width = `${(right - left) * 100}%`;
            outline.style.height = `${(bottom - top) * 100}%`;
        }

        function publish(bounds) {
            box = bounds;
            draw(box);
            setStateValue("box", box);
        }

        const clamp = (n, min, max) => Math.max(min, Math.min(max, n));
        function position(event) {
            const rect = editor.getBoundingClientRect();
            return [
                clamp((event.clientX - rect.left) / rect.width, 0, 1),
                clamp((event.clientY - rect.top) / rect.height, 0, 1),
            ];
        }
        function boundsAt(event) {
            const [x, y] = position(event);
            const [startX, startY] = drag.start;
            return [Math.min(x, startX), Math.min(y, startY), Math.max(x, startX), Math.max(y, startY)];
        }
        draw(box);
        editor.onpointerdown = event => {
            if (event.button !== 0 || drag || !image.naturalWidth) return;
            editor.focus();
            editor.setPointerCapture(event.pointerId);
            drag = { id: event.pointerId, start: position(event) };
        };
        editor.onpointermove = event => {
            if (drag?.id === event.pointerId) draw(boundsAt(event));
        };
        editor.onpointerup = event => {
            if (drag?.id !== event.pointerId) return;
            const bounds = boundsAt(event);
            drag = null;
            if (bounds[2] - bounds[0] >= 0.02 && bounds[3] - bounds[1] >= 0.02) publish(bounds);
            else draw(box);
        };
        editor.onlostpointercapture = () => {
            drag = null;
            draw(box);
        };
        editor.onkeydown = event => {
            if (event.key === "Escape") {
                event.preventDefault();
                publish(null);
                return;
            }
            const arrows = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
            if (!Object.hasOwn(arrows, event.key) || drag) return;
            event.preventDefault();
            const [x, y] = arrows[event.key];
            const [left, top, right, bottom] = box ?? [0.25, 0.25, 0.75, 0.75];
            if (event.shiftKey) {
                publish([left, top, clamp(right + x * 0.05, left + 0.02, 1),
                    clamp(bottom + y * 0.05, top + 0.02, 1)]);
            } else {
                const dx = clamp(x * 0.05, -left, 1 - right);
                const dy = clamp(y * 0.05, -top, 1 - bottom);
                publish([left + dx, top + dy, right + dx, bottom + dy]);
            }
        };
    }
    """,
)


def select_crop(preview, key):
    buffer = BytesIO()
    preview.save(buffer, format="JPEG", quality=88)
    result = _selector(
        key=key,
        data={
            "image": "data:image/jpeg;base64," + b64encode(buffer.getvalue()).decode("ascii"),
            "box": st.session_state.get(key, {}).get("box"),
        },
        on_box_change=lambda: None,
    )
    return result.box


def crop_bounds(box, size):
    """Convertit un rectangle relatif en pixels de l’image préparée."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    if not all(isinstance(value, (int, float)) and 0 <= value <= 1 for value in box):
        return None
    left, top, right, bottom = box
    if left >= right or top >= bottom:
        return None
    width, height = size
    return floor(left * width), floor(top * height), ceil(right * width), ceil(bottom * height)
