"""Use the standalone converter without coupling it to Gradio or the warp."""
from tempfile import TemporaryDirectory

from PIL import Image

from tryon.data import load_person


def prepare(root, person_name, upload):
    from mediapipe_converter.convert import Converter

    if upload is None and not person_name:
        raise ValueError("Choose a person or upload a photo.")
    reference = None if upload is not None else load_person(root, person_name)
    photo = upload if upload is not None else Image.fromarray(reference.image[:, :, ::-1])
    with TemporaryDirectory() as folder, Converter() as converter:
        converter.convert(photo, folder, "input")
        predicted = load_person(folder, "input")
    if reference is not None:
        predicted.image = reference.image
    return reference, predicted
