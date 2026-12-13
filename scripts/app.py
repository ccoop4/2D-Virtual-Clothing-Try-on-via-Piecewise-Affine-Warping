import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import cv2
import gradio as gr
import numpy as np

from tryon.annotation import hint

if __package__:
    from .pose_ui import add_pose_tab
else:
    from pose_ui import add_pose_tab
from tryon.candidates import GROUPS, compute_stats, group_members
from tryon.data import GARMENT_LANDMARKS, annotation_path, load_garment, load_person, read_image, write_annotation
from tryon.debug import draw_points
from tryon.fit import neckline_curve
from tryon.landmarks import RATIOS
from tryon.pipeline import try_on
from tryon.stages import STAGES, render_stage

SLIDERS = {
    "shoulder_out": (-0.2, 0.5, 0.01, "× shoulder width, outward from the shoulder joint"),
    "shoulder_up": (-0.2, 0.3, 0.01, "× torso length, upward"),
    "neck_along": (0.0, 0.8, 0.01, "fraction of the way from neck to shoulder"),
    "neck_up": (-0.2, 0.4, 0.01, "× torso length, upward"),
    "neck_front_down": (-0.1, 0.4, 0.01, "× torso length, downward from the neck keypoint"),
    "armpit_out": (-0.3, 0.3, 0.01, "× shoulder width, outward from the shoulder joint"),
    "armpit_down": (0.0, 0.6, 0.01, "× torso length, downward"),
    "hem_out": (-0.2, 0.4, 0.01, "× shoulder width, outward from the hip"),
    "hem_down": (-0.4, 0.5, 0.01, "× torso length, downward from the hip"),
    "min_sleeve_angle_deg": (0.0, 45.0, 1.0, "short sleeves: minimum angle out from the torso"),
    "long_sleeve_half_width": (0.02, 0.25, 0.01, "long sleeves: half cuff width × shoulder width"),
}
GROUP_CHOICES = list(GROUPS) + ["all"]
COMPONENT_KEYS = {
    "Outline fit": "fit_outline",
    "Neck opening cut": "neck_cut",
    "Occlusion (hair, face, neck, arms in front)": "occlusion",
    "Trim to the person's shirt region": "trim",
    "Edge feathering": "feather",
}
COMPONENTS = list(COMPONENT_KEYS)
DEV_ANNOTATIONS = "results/dev_annotations"


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def annotated_cloths(ann_dir, group):
    d = Path(ann_dir)
    if not d.is_dir():
        return []
    names = []
    for p in sorted(d.glob("*.json")):
        try:
            sleeve = json.loads(p.read_text()).get("sleeve")
        except ValueError:
            continue
        if group == "all" or sleeve == group:
            names.append(p.stem)
    return names


def first(items):
    return items[0] if items else None


def build(args):
    root = Path(args.root)
    cloth_root = Path(args.cloth_root)
    stats = compute_stats(root)
    cloth_stats = stats if cloth_root.resolve() == root.resolve() else compute_stats(cloth_root)
    all_people = sorted(p.stem for p in (root / "image").iterdir())
    all_cloths = sorted(p.stem for p in (cloth_root / "cloth").iterdir())
    ratio_keys = list(RATIOS)

    ann_dirs = [args.annotations] + ([DEV_ANNOTATIONS] if Path(DEV_ANNOTATIONS).is_dir() else [])
    default_ann = next((d for d in ann_dirs if annotated_cloths(d, "all")), args.annotations)

    def people_for(group):
        return all_people if group == "all" else group_members(stats, group)

    def guess_sleeve(cloth_name):
        s = cloth_stats.get(cloth_name)
        return "long" if s and s["arm_fraction"] < GROUPS["long"][1] else "short"

    def refresh_lists(group, ann_dir):
        people = people_for(group)
        cloths = annotated_cloths(ann_dir, group)
        return gr.update(choices=people, value=first(people)), gr.update(choices=cloths, value=first(cloths))

    def refresh_cloths(group, ann_dir):
        cloths = annotated_cloths(ann_dir, group)
        return gr.update(choices=cloths, value=first(cloths))

    def run(person_name, cloth_name, ann_dir, fit_outline, sigma, cleanup, *ratio_values):
        ratios = dict(zip(ratio_keys, ratio_values))
        ratios_text = json.dumps(ratios, indent=2)
        if not person_name:
            return None, None, None, "Pick a person.", ratios_text
        try:
            if not cloth_name:
                preview = read_image(root / "image" / f"{person_name}.jpg")
                return rgb(preview), None, None, "Select a shirt. If the list is empty, choose **all** sleeves or save a shirt in **Annotate**.", ratios_text
            person = load_person(root, person_name)
            garment = load_garment(cloth_root, cloth_name, ann_dir)
            result = try_on(person, garment, ratios, sigma, fit_outline, cleanup=cleanup)
        except (ValueError, FileNotFoundError) as e:
            return None, None, None, f"**Error:** {e}", ratios_text
        status = f"**{person_name}** wearing **{cloth_name}** ({garment.sleeve} sleeve): {result.note}."
        return rgb(person.image), rgb(garment.image), rgb(result.output), status, ratios_text

    def reset_ratios():
        return [RATIOS[k] for k in ratio_keys]

    def ablate(person_name, cloth_name, ann_dir, sigma, enabled, stage_name, *ratio_values):
        if not person_name or not cloth_name:
            return None, None, None, "Pick a person and an annotated shirt in the **Try on** tab."
        ratios = dict(zip(ratio_keys, ratio_values))
        settings = {key: label in enabled for label, key in COMPONENT_KEYS.items()}
        try:
            person = load_person(root, person_name)
            garment = load_garment(cloth_root, cloth_name, ann_dir)
            ablated = try_on(person, garment, ratios, sigma if settings["feather"] else 0.0,
                             settings["fit_outline"], settings["neck_cut"], settings["occlusion"], settings["trim"])
            full = try_on(person, garment, ratios, sigma)
            img, note = render_stage(stage_name, person, garment, ablated, settings)
        except (ValueError, FileNotFoundError) as e:
            return None, None, None, f"**Error:** {e}"
        off = [label for label in COMPONENTS if label not in enabled]
        status = (
            f"**{person_name}** wearing **{cloth_name}**\n\n"
            f"**Switched off:** {', '.join(off) if off else 'nothing (full pipeline)'}\n\n"
            f"**Pipeline:** {ablated.note}.\n\n**{stage_name}:** {note}"
        )
        return rgb(img), rgb(ablated.output), rgb(full.output), status

    def annotation_view(cloth_name, points, sleeve):
        if not cloth_name:
            return None, "Pick a shirt to annotate."
        img = read_image(cloth_root / "cloth" / f"{cloth_name}.jpg")
        mask = cv2.imread(str(cloth_root / "cloth-mask" / f"{cloth_name}.jpg"), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            contours, _ = cv2.findContours((mask >= 128).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, contours, -1, (255, 160, 0), 2)
        named = dict(zip(GARMENT_LANDMARKS, np.array(points, dtype=float).reshape(-1, 2)))
        if all(k in named for k in ("neck_r", "neck_front", "neck_l")):
            curve = neckline_curve(named["neck_r"], named["neck_front"], named["neck_l"])
            cv2.polylines(img, [np.round(curve).astype(np.int32)], False, (255, 0, 255), 2, cv2.LINE_AA)
        if points:
            img = draw_points(img, np.array(points), GARMENT_LANDMARKS[:len(points)], (0, 0, 255), radius=6, font_scale=0.6)
        n = len(GARMENT_LANDMARKS)
        if len(points) < n:
            msg = f"**{len(points) + 1}/{n}** Click **{hint(GARMENT_LANDMARKS[len(points)], sleeve)}**"
        else:
            msg = f"All {n} points placed. Press **Save**."
        if "neck_front" in named:
            msg += "\n\nThe pink curve is the neckline cut: everything above it, between the neck points, is removed."
        return rgb(img), msg

    def load_annotation(cloth_name):
        if not cloth_name:
            return [], "short", None, "Pick a shirt to annotate."
        path = annotation_path(args.annotations, cloth_name)
        points, sleeve = [], guess_sleeve(cloth_name)
        if path.exists():
            ann = json.loads(path.read_text())
            points = [ann["points"][n] for n in GARMENT_LANDMARKS if n in ann["points"]]
            sleeve = ann.get("sleeve", sleeve)
        img, msg = annotation_view(cloth_name, points, sleeve)
        if path.exists():
            msg = f"Loaded existing annotation from `{path}`. Use Undo or Clear to change it.\n\n" + msg
        return points, sleeve, img, msg

    def click(cloth_name, points, sleeve, evt: gr.SelectData):
        if cloth_name and evt.index is not None and len(points) < len(GARMENT_LANDMARKS):
            x, y = evt.index
            points = points + [[float(x), float(y)]]
        img, msg = annotation_view(cloth_name, points, sleeve)
        return points, img, msg

    def undo(cloth_name, points, sleeve):
        points = points[:-1]
        img, msg = annotation_view(cloth_name, points, sleeve)
        return points, img, msg

    def clear(cloth_name, sleeve):
        img, msg = annotation_view(cloth_name, [], sleeve)
        return [], img, msg

    def redraw(cloth_name, points, sleeve):
        return annotation_view(cloth_name, points, sleeve)

    def save(cloth_name, points, sleeve, group, ann_dir):
        if not cloth_name or len(points) != len(GARMENT_LANDMARKS):
            return f"Place all {len(GARMENT_LANDMARKS)} points before saving.", gr.update()
        h, w = read_image(cloth_root / "cloth" / f"{cloth_name}.jpg").shape[:2]
        path = annotation_path(args.annotations, cloth_name)
        write_annotation(path, cloth_name, sleeve, (w, h), points)
        return f"Saved `{path}` ({sleeve} sleeve).", refresh_cloths(group, ann_dir)

    with gr.Blocks(title="2D virtual try-on") as demo:
        gr.Markdown("# 2D virtual try-on: proof of concept")
        with gr.Tab("Try on"):
            with gr.Row():
                with gr.Column(scale=1, min_width=320):
                    group = gr.Radio(GROUP_CHOICES, value="short", label="Sleeve type",
                                     info="People wearing this sleeve type, and shirts annotated with it")
                    people0 = people_for("short")
                    person = gr.Dropdown(people0, value=first(people0), label=f"Person ({args.root})", filterable=True)
                    ann_dir = gr.Radio(ann_dirs, value=default_ann, label="Annotations folder")
                    cloths0 = annotated_cloths(default_ann, "short")
                    cloth = gr.Dropdown(cloths0, value=first(cloths0), label="Shirt (annotated only)", filterable=True)
                    run_btn = gr.Button("Run", variant="primary")
                    fit_outline = gr.Checkbox(value=True, label="Fit to the person's shirt outline",
                                              info="Off = place the shirt from body keypoints only")
                    cleanup = gr.Checkbox(value=False, label="Fill original shirt gaps up to 6 px")
                    sigma = gr.Slider(0, 8, value=2.0, step=0.5, label="Edge feather (sigma, px)")
                    with gr.Accordion("Target ratios", open=False):
                        sliders = []
                        for k in ratio_keys:
                            lo, hi, step, info = SLIDERS.get(k, (0.0, 1.0, 0.01, ""))
                            sliders.append(gr.Slider(lo, hi, value=RATIOS[k], step=step, label=k, info=info))
                        reset_btn = gr.Button("Reset to defaults")
                        ratios_out = gr.Code(language="json", label="Current ratios (copy into RATIOS in landmarks.py)")
                with gr.Column(scale=3):
                    status = gr.Markdown()
                    with gr.Row():
                        original = gr.Image(label="Original", type="numpy", interactive=False)
                        clothes = gr.Image(label="Shirt", type="numpy", interactive=False)
                        output = gr.Image(label="Try-on", type="numpy", interactive=False)

        add_pose_tab(root, cloth_root, stats, ann_dir, default_ann, annotated_cloths)

        # Optional independent photo evaluation
        if os.getenv("TRYON_INDEPENDENT", "1") != "0":
            if __package__:
                from .independent_photos import add_tab
            else:
                from independent_photos import add_tab
            add_tab(cloth_root, default_ann, annotated_cloths)

        with gr.Tab("Ablation") as ablation_tab:
            gr.Markdown(
                "Uses the person, shirt, feather and ratio settings from the **Try on** tab. "
                "Untick a component to switch it off, and pick a stage to see that step's intermediate result."
            )
            with gr.Row():
                with gr.Column(scale=1, min_width=320):
                    components = gr.CheckboxGroup(COMPONENTS, value=COMPONENTS, label="Pipeline components")
                    stage = gr.Dropdown(list(STAGES), value=first(list(STAGES)), label="Stage to view")
                    ablate_btn = gr.Button("Update", variant="primary")
                    ablate_status = gr.Markdown()
                with gr.Column(scale=3):
                    with gr.Row():
                        stage_img = gr.Image(label="Selected stage", type="numpy", interactive=False)
                        ablated_out = gr.Image(label="Output (these components)", type="numpy", interactive=False)
                        full_out = gr.Image(label="Output (full pipeline)", type="numpy", interactive=False)

        with gr.Tab("Annotate"):
            gr.Markdown(
                f"Click the {len(GARMENT_LANDMARKS)} landmarks in order. **r** means the wearer's right, which is on the **image's left**. "
                f"Annotations are saved to `{args.annotations}/`. The orange line is the cloth-mask outline."
            )
            points_state = gr.State([])
            with gr.Row():
                with gr.Column(scale=1, min_width=300):
                    ann_cloth = gr.Dropdown(all_cloths, value=None, label="Shirt", filterable=True)
                    ann_sleeve = gr.Radio(["short", "long"], value="short", label="Sleeve type",
                                          info="Pre-filled from the person who wears this shirt; check it")
                    ann_msg = gr.Markdown("Pick a shirt to annotate.")
                    with gr.Row():
                        undo_btn = gr.Button("Undo")
                        clear_btn = gr.Button("Clear")
                    save_btn = gr.Button("Save", variant="primary")
                    save_msg = gr.Markdown()
                with gr.Column(scale=2):
                    ann_img = gr.Image(label="Click to place the next point", type="numpy", interactive=False)

        with gr.Tab("Candidates"):
            gr.Markdown("Contact sheets from `scripts/pick_candidates.py`. Each tile shows a person (top) and the shirt they wear (bottom).")
            for g in GROUPS:
                sheet = Path("results/candidates") / f"{g}.jpg"
                if sheet.exists():
                    gr.Image(value=str(sheet), label=f"{g} sleeve", interactive=False)
                else:
                    gr.Markdown(f"`{sheet}` not found. Run `python scripts/pick_candidates.py`.")

        run_inputs = [person, cloth, ann_dir, fit_outline, sigma, cleanup] + sliders
        run_outputs = [original, clothes, output, status, ratios_out]
        run_btn.click(run, run_inputs, run_outputs)
        person.change(run, run_inputs, run_outputs)
        cloth.change(run, run_inputs, run_outputs)
        cleanup.change(run, run_inputs, run_outputs)
        fit_outline.change(run, run_inputs, run_outputs)
        sigma.release(run, run_inputs, run_outputs)
        for s in sliders:
            s.release(run, run_inputs, run_outputs)
        reset_btn.click(reset_ratios, None, sliders).then(run, run_inputs, run_outputs)
        group.change(refresh_lists, [group, ann_dir], [person, cloth])
        ann_dir.change(refresh_cloths, [group, ann_dir], [cloth])

        ablate_inputs = [person, cloth, ann_dir, sigma, components, stage] + sliders
        ablate_outputs = [stage_img, ablated_out, full_out, ablate_status]
        ablate_btn.click(ablate, ablate_inputs, ablate_outputs)
        stage.change(ablate, ablate_inputs, ablate_outputs)
        components.change(ablate, ablate_inputs, ablate_outputs)
        ablation_tab.select(ablate, ablate_inputs, ablate_outputs)

        ann_cloth.change(load_annotation, [ann_cloth], [points_state, ann_sleeve, ann_img, ann_msg])
        ann_sleeve.change(redraw, [ann_cloth, points_state, ann_sleeve], [ann_img, ann_msg])
        ann_img.select(click, [ann_cloth, points_state, ann_sleeve], [points_state, ann_img, ann_msg])
        undo_btn.click(undo, [ann_cloth, points_state, ann_sleeve], [points_state, ann_img, ann_msg])
        clear_btn.click(clear, [ann_cloth, ann_sleeve], [points_state, ann_img, ann_msg])
        save_btn.click(save, [ann_cloth, points_state, ann_sleeve, group, ann_dir], [save_msg, cloth])

        demo.load(run, run_inputs, run_outputs)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/viton/test", help="folder with the people's image/, openpose_json/, image-parse-v3/")
    ap.add_argument("--cloth-root", default="data/viton/test", help="folder with cloth/ and cloth-mask/")
    ap.add_argument("--annotations", default="data/annotations")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build(args).launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
