"""Browse rendered try-on results on a local loopback server."""
import argparse
import csv
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

ROOT = Path(__file__).resolve().parent
PAIR = re.compile(r"(train|test)_([\w-]+)__([\w-]+)")
VARIANT = re.compile(
    r"(openpose|mediapipe)_(adaptive|fixed)_(piecewise|global)_"
    r"(parsing|geometric|none)_(feather|alpha|hard)_(original|agnostic)"
)
VIEWS = ("result", "silhouette_preview", "warped", "warped_mask", "composite_mask",
         "occlusion_mask", "pose", "target_mesh")
ASSETS = {"/": ("index.html", "text/html"), "/gallery.css": ("gallery.css", "text/css"),
          "/gallery.js": ("gallery.js", "text/javascript")}


def available_images(directory, base_url, views):
    return {view: f"{base_url}/{view}.png" for view in views
            if (directory / f"{view}.png").is_file()}


def list_results(dataset, results):
    metrics = {}
    csv_path = results / "metrics.csv"
    if csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                key = (Path(row.get("person") or "").stem, Path(row.get("garment") or "").stem,
                       row.get("variant"))
                metrics[key] = row
    pairs = []
    for directory in sorted(results.iterdir()) if results.is_dir() else ():
        match = PAIR.fullmatch(directory.name)
        if not match or not directory.is_dir():
            continue
        split, person, garment = match.groups()
        base = f"/result/{quote(directory.name)}"
        variants = []
        for variant in sorted(directory.iterdir()):
            method = VARIANT.fullmatch(variant.name)
            if not method or not variant.is_dir():
                continue
            images = available_images(variant, f"{base}/{quote(variant.name)}", VIEWS)
            if "result" in images:
                variants.append({"id": variant.name, "settings": method.groups(), "images": images,
                                 "metrics": metrics.get((person, garment, variant.name), {})})
        if not variants:
            continue
        inputs = available_images(directory, base, ("source_mask", "source_mesh"))
        for name, folder, stem in (("person", "image", person), ("garment", "cloth", garment)):
            for extension in (".jpg", ".jpeg", ".png"):
                filename = stem + extension
                if (dataset / split / folder / filename).is_file():
                    inputs[name] = f"/input/{split}/{folder}/{quote(filename)}"
                    break
        pairs.append({"id": directory.name, "split": split, "person": person, "garment": garment,
                      "inputs": inputs, "variants": variants})
    return pairs


def handler(dataset, results):
    class GalleryHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = unquote(urlsplit(self.path).path)
            try:
                if path == "/api/results":
                    self.respond(json.dumps(list_results(dataset, results)).encode(), "application/json")
                elif path in ASSETS:
                    filename, kind = ASSETS[path]
                    self.respond((ROOT / "gallery" / filename).read_bytes(), kind)
                else:
                    self.send_image(path.split("/"))
            except (OSError, ValueError):
                self.send_error(404, "File unavailable")

        def send_image(self, parts):
            if len(parts) == 5 and parts[1] == "input":
                _, _, split, folder, filename = parts
                if (split in ("test", "train") and folder in ("image", "cloth")
                        and re.fullmatch(r"[\w-]+\.(jpg|jpeg|png)", filename)):
                    kind = "image/png" if filename.endswith(".png") else "image/jpeg"
                    self.respond((dataset / split / folder / filename).read_bytes(), kind)
                    return
            if len(parts) in (4, 5) and parts[1] == "result" and PAIR.fullmatch(parts[2]):
                directory = results / parts[2]
                filename = parts[-1]
                if len(parts) == 4:
                    allowed = ("source_mask.png", "source_mesh.png")
                elif VARIANT.fullmatch(parts[3]):
                    directory /= parts[3]
                    allowed = tuple(f"{view}.png" for view in VIEWS)
                else:
                    allowed = ()
                if filename in allowed:
                    self.respond((directory / filename).read_bytes(), "image/png")
                    return
            self.send_error(404)

        def respond(self, data, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

    return GalleryHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "archive-2")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(args.dataset, args.results)) as server:
        print(f"Try-on gallery at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
