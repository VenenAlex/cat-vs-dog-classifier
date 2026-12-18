"""Web app that serves the cat vs dog CNN: a single page plus one prediction endpoint."""
from io import BytesIO
from pathlib import Path

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

BASE_DIR = Path(__file__).parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

model = tf.keras.models.load_model(BASE_DIR / "cat_dog_cnn.keras")
app = FastAPI(title="Cat vs Dog Classifier")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the single-page frontend.

    Returns
    -------
    FileResponse
        The ``static/index.html`` page.
    """
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.post("/api/v1/predictions")
async def create_prediction(file: UploadFile) -> dict[str, str | float]:
    """Classify an uploaded image as a cat or a dog.

    Parameters
    ----------
    file : UploadFile
        The uploaded image (JPEG, PNG, WebP, BMP or any format Pillow reads).

    Returns
    -------
    dict[str, str | float]
        ``label`` is ``"CAT"`` or ``"DOG"``; ``confidence`` is the model's
        probability for that label, between 0.5 and 1.

    Raises
    ------
    HTTPException
        413 if the file is larger than 10 MB, 400 if it is not a readable image.
    """
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")
    try:
        img = Image.open(BytesIO(data)).convert("RGB")
    except OSError:
        raise HTTPException(status_code=400, detail="That file is not an image Pillow can read. Try a JPG or PNG.")

    # same preprocessing as training: 64x64 nearest-neighbour resize (Keras default), pixels scaled to [0, 1]
    pixels = np.asarray(img.resize((64, 64), Image.NEAREST), dtype=np.float32) / 255.0
    dog_probability = float(model.predict(pixels[np.newaxis], verbose=0)[0][0])
    is_dog = dog_probability > 0.5  # class_indices: cats=0, dogs=1
    return {
        "label": "DOG" if is_dog else "CAT",
        "confidence": dog_probability if is_dog else 1 - dog_probability,
    }
