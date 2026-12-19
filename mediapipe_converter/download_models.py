from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

MODELS = Path(__file__).parent / "models"
BASE = "https://storage.googleapis.com/mediapipe-models/"
FILES = {
    "heavy.task": ("pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
                   "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b"),
    "segment.tflite": ("image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite",
                       "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"),
}

if __name__ == "__main__":
    MODELS.mkdir(exist_ok=True)
    for name, (url, checksum) in FILES.items():
        path = MODELS / name
        if path.exists() and sha256(path.read_bytes()).hexdigest() == checksum:
            continue
        with urlopen(BASE + url, timeout=90) as response:
            data = response.read()
        if sha256(data).hexdigest() != checksum:
            raise ValueError(f"Invalid checksum for {name}")
        path.write_bytes(data)
