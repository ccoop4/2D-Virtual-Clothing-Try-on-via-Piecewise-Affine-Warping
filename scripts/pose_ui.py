"""Gradio comparison UI. MediaPipe is only loaded when a comparison runs."""

import gradio as gr

from tryon.sleeves import dataset_sleeve, require_match
from tryon.baseline import global_affine
from tryon.data import load_garment
from tryon.pipeline import try_on

if __package__:
    from .pose_input import prepare
else:
    from pose_input import prepare


def render_row(person, garment):
    single, _ = global_affine(person, garment)
    mesh = try_on(person, garment, fit_outline=False)
    adaptive = try_on(person, garment)
    return [img[:, :, ::-1].copy() for img in (single, mesh.output, adaptive.output)], adaptive.note


def compare(root, cloth_root, person_name, shirt, annotations, upload, sleeve, others=()):
    if not shirt:
        raise ValueError("Choose a matching shirt.")
    reference, predicted = prepare(root, person_name, upload)
    gallery = []
    for name in dict.fromkeys([shirt, *others]):
        item = load_garment(cloth_root, name, annotations)
        if item.sleeve != sleeve:
            raise ValueError("Choose a shirt matching the selected sleeve length.")
        require_match(reference or predicted, item, annotations, root.resolve() == cloth_root.resolve(),
                      upload=reference is None)
        if name == shirt:
            garment = item
            media, note = render_row(predicted, garment)
            original, ref_note = render_row(reference, garment) if reference else ([], "")
        else:
            result = try_on(predicted, item)
            gallery.append((result.output[:, :, ::-1].copy(), f"{name} · {result.note}"))
    source = f"Dataset **{person_name}** · {ref_note}" if reference else "Upload · no dataset reference"
    return (predicted.image[:, :, ::-1].copy(), garment.image[:, :, ::-1].copy(),
            gr.update(visible=reference is not None), *(original or [None]*3), *media,
            f"{source}  \nShirt **{shirt}** · MediaPipe · {note}", gallery)


def add_pose_tab(root, cloth_root, stats, ann_dir, default_ann, annotated_cloths):
    def choices(sleeve, annotations):
        paired = root.resolve() == cloth_root.resolve()
        names = sorted(n for n, info in stats.items() if info["arms_at_sides"] and
                       dataset_sleeve(n, info["arm_fraction"], annotations, paired) == sleeve)
        return names, annotated_cloths(annotations, sleeve)

    def refresh(sleeve, annotations):
        return [gr.update(choices=items, value=next(iter(items), None))
                for items in choices(sleeve, annotations)]

    def run_comparison(name, shirt, annotations, upload, sleeve, batch):
        try:
            others = annotated_cloths(annotations, sleeve) if batch else []
            return compare(root, cloth_root, name, shirt, annotations, upload, sleeve, others)
        except ImportError as exc:
            raise gr.Error("Install the pose extra with pip install -e '.[ui,pose]'") from exc
        except (ValueError, OSError, RuntimeError) as exc:
            raise gr.Error(str(exc)) from exc

    def outputs():
        with gr.Row():
            return [gr.Image(label=label, interactive=False, height=360)
                    for label in ("Global affine", "Piecewise affine", "Adaptive piecewise affine")]

    with gr.Tab("MediaPipe comparison"):
        gr.Markdown("Select the sleeve length worn in your photo. Only matching shirts are tested. "
                    "An upload replaces the dataset person. Clear it to compare both pose sources.")
        names, shirts = choices("short", default_ann)
        with gr.Row():
            sleeve = gr.Radio(["short", "long"], value="short", label="Sleeves worn by person")
            person = gr.Dropdown(names, value=next(iter(names), None), label="Dataset person")
            cloth = gr.Dropdown(shirts, value=next(iter(shirts), None), label="Matching shirt")
        batch = gr.Checkbox(label="Also test every other matching shirt with MediaPipe", value=False)
        sleeve.change(refresh, [sleeve, ann_dir], [person, cloth])
        ann_dir.change(refresh, [sleeve, ann_dir], [person, cloth])
        with gr.Row():
            upload = gr.Image(label="Optional front-facing photo", type="pil", sources=["upload"], height=230)
            source = gr.Image(label="Person used", interactive=False, height=230)
            product = gr.Image(label="Shirt used", interactive=False, height=230)
        button = gr.Button("Compare methods", variant="primary")
        status = gr.Markdown()
        with gr.Column(visible=False) as dataset:
            gr.Markdown("### Dataset OpenPose and parsing")
            row1 = outputs()
        gr.Markdown("### MediaPipe pose and segmentation")
        row2 = outputs()
        gallery = gr.Gallery(label="More matching shirts · MediaPipe adaptive", columns=4, height="auto")
        inputs = [person, cloth, ann_dir, upload, sleeve, batch]
        results = [source, product, dataset, *row1, *row2, status, gallery]
        gr.on([control.change for control in inputs],
              lambda: [None, None, gr.update(visible=False), *([None] * 6), "", []],
              outputs=results, queue=False, api_name=False)
        button.click(run_comparison, inputs, results)
