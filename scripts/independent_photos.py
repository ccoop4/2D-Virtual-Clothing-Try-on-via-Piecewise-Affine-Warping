"""Optional batch evaluation on user-supplied photos."""
import csv
from tempfile import NamedTemporaryFile

import gradio as gr
from PIL import Image

from tryon.data import load_garment
from tryon.sleeves import require_match

if __package__:
    from .pose_input import prepare
    from .pose_ui import render_row
else:
    from pose_input import prepare
    from pose_ui import render_row


def evaluate_photos(files, sleeve, shirt, annotations, cloth_root):
    if not files or not shirt:
        raise gr.Error("Upload at least one photo and select a shirt.")
    garment = load_garment(cloth_root, shirt, annotations)
    if garment.sleeve != sleeve:
        raise gr.Error("Select a matching shirt.")
    gallery, rows = [], []
    for index, path in enumerate(files, 1):
        try:
            with Image.open(path) as photo:
                _, person = prepare(None, None, photo)
            require_match(person, garment, annotations, upload=True)
            outputs, note = render_row(person, garment)
        except (OSError, ValueError, RuntimeError) as exc:
            message = "Could not read image or model files." if isinstance(exc, OSError) else str(exc)
            rows.append([index, sleeve, shirt, "Skipped", message])
            continue
        gallery.append((person.image[:, :, ::-1].copy(), f"{index} · Original"))
        for image, label in zip(outputs, ("Global affine", "Piecewise affine", "Adaptive")):
            gallery.append((image, f"{index} · {label}"))
        rows.append([index, sleeve, shirt, "Rendered", note])
    with NamedTemporaryFile(mode="w", suffix=".csv", newline="", delete=False) as report:
        writer = csv.writer(report)
        writer.writerow(HEADERS)
        writer.writerows(rows)
    return gallery, rows, report.name


HEADERS = ["Photo #", "Sleeves", "Shirt", "Status", "Fit details"]


def add_tab(cloth_root, annotations, annotated_cloths):
    def refresh(sleeve):
        shirts = annotated_cloths(annotations, sleeve)
        return gr.update(choices=shirts, value=next(iter(shirts), None))

    def run(files, sleeve, shirt):
        return evaluate_photos(files, sleeve, shirt, annotations, cloth_root)

    with gr.Tab("Independent photos"):
        gr.Markdown("Upload front-facing photos **outside VITON-HD** with arms and hips visible. "
                    "Use one sleeve length per batch. Photo numbers follow upload order. "
                    "Gradio may cache images locally.")
        files = gr.File(label="Photos", file_count="multiple", file_types=["image"])
        with gr.Row():
            sleeve = gr.Radio(["short", "long"], value="short", label="Sleeves worn in photos")
            items = annotated_cloths(annotations, "short")
            shirt = gr.Dropdown(items, value=next(iter(items), None), label="Matching shirt")
        sleeve.change(refresh, sleeve, shirt)
        button = gr.Button("Test photos", variant="primary")
        gallery = gr.Gallery(columns=4, height="auto", label="Original and three warps")
        gr.Markdown("Check collars, cuffs and prints visually. The report records rendering and "
                    "fallbacks. No ground-truth mask is available to score accuracy.")
        table = gr.Dataframe(headers=HEADERS, interactive=False)
        report = gr.File(label="Download run log")
        button.click(run, [files, sleeve, shirt], [gallery, table, report])
        gr.on([files.change, sleeve.change, shirt.change], lambda: ([], [], None),
              outputs=[gallery, table, report], queue=False, api_name=False)
