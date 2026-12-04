import base64
import binascii
import io
import json
import logging
import os
import uuid

from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf

from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.utils import secure_filename


# ==========================================================
# 1. APPLICATION CONFIGURATION
# ==========================================================

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "plant_disease_model.keras"

CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

STATIC_DIR = BASE_DIR / "static"

UPLOAD_FOLDER = STATIC_DIR / "uploads"

HISTORY_PATH = BASE_DIR / "analysis_history.json"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

app.config["JSON_SORT_KEYS"] = False

IMAGE_SIZE = (224, 224)

MAX_IMAGE_SIZE = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}

ALLOWED_CAMERA_TYPES = {
    "data:image/jpeg;base64",
    "data:image/png;base64",
    "data:image/webp;base64",
}

CONFIDENCE_THRESHOLD = 0.60

MAX_HISTORY_RECORDS = 50

logging.basicConfig(level=logging.INFO)

app.logger.setLevel(logging.INFO)


# ==========================================================
# 2. MODEL VARIABLES
# ==========================================================

model = None

class_names = []

model_error = None


# ==========================================================
# 3. LOAD AND VALIDATE THE CNN MODEL
# ==========================================================

def load_model_and_labels():
    global model
    global class_names
    global model_error

    model = None
    class_names = []
    model_error = None

    try:
        # Check that the trained model exists.
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                "The trained model was not found at: "
                + str(MODEL_PATH)
            )

        # Check that the model file is not empty.
        if MODEL_PATH.stat().st_size == 0:
            raise ValueError(
                "The model file is empty. "
                "Run train_model.py to create a valid model."
            )

        # Check that the class labels file exists.
        if not CLASS_NAMES_PATH.is_file():
            raise FileNotFoundError(
                "The class_names.json file was not found at: "
                + str(CLASS_NAMES_PATH)
            )

        # Load the class labels.
        with open(
            CLASS_NAMES_PATH,
            "r",
            encoding="utf-8"
        ) as label_file:

            labels = json.load(label_file)

        # Validate the class labels.
        if not isinstance(labels, list):
            raise ValueError(
                "class_names.json must contain a JSON list."
            )

        if len(labels) < 2:
            raise ValueError(
                "At least two class names are required."
            )

        if not all(
            isinstance(label, str) and label.strip()
            for label in labels
        ):
            raise ValueError(
                "Every class name must be a non-empty string."
            )

        if len(set(labels)) != len(labels):
            raise ValueError(
                "Duplicate class names were found."
            )

        # Load the trained TensorFlow model.
        loaded_model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        # Validate the model output shape.
        output_shape = loaded_model.output_shape

        if isinstance(output_shape, list):
            raise ValueError(
                "Only models with one classification output "
                "are supported."
            )

        if len(output_shape) != 2:
            raise ValueError(
                "The model must return output shaped like "
                "(batch_size, number_of_classes)."
            )

        if output_shape[-1] != len(labels):
            raise ValueError(
                "The model output count does not match "
                "the number of labels in class_names.json."
            )

        # Store the model and labels after validation.
        model = loaded_model

        class_names = labels

        app.logger.info(
            "CNN model loaded successfully."
        )

        app.logger.info(
            "Number of classes: %s",
            len(class_names)
        )

        app.logger.info(
            "Available classes: %s",
            class_names
        )

    except Exception as exc:
        model = None

        class_names = []

        model_error = str(exc)

        app.logger.exception(
            "CNN MODEL LOADING FAILED."
        )


# Load the model when the application starts.
load_model_and_labels()
# ==========================================================
# 4. IMAGE VALIDATION
# ==========================================================

def validate_image_extension(filename):
    extension = Path(filename).suffix.lower()
    return extension in ALLOWED_EXTENSIONS


def decode_uploaded_image():
    uploaded_file = request.files.get("leaf_image")

    captured_image = request.form.get(
        "captured_image",
        ""
    ).strip()

    image_data = None
    original_name = "leaf_image"

    if uploaded_file and uploaded_file.filename:

        original_name = secure_filename(
            uploaded_file.filename
        )

        if not original_name:
            raise ValueError(
                "The uploaded filename is invalid."
            )

        if not validate_image_extension(original_name):
            raise ValueError(
                "Please upload a JPG, JPEG, PNG, or WEBP image."
            )

        image_data = uploaded_file.stream.read(
            MAX_IMAGE_SIZE + 1
        )

    elif captured_image:

        if "," not in captured_image:
            raise ValueError(
                "Invalid camera image data."
            )

        header, encoded_data = captured_image.split(
            ",",
            1
        )

        if header not in ALLOWED_CAMERA_TYPES:
            raise ValueError(
                "Unsupported camera image format."
            )

        max_encoded_length = (
            4 * ((MAX_IMAGE_SIZE + 2) // 3) + 4
        )

        if len(encoded_data) > max_encoded_length:
            raise ValueError(
                "Image size must not exceed 10 MB."
            )

        try:
            image_data = base64.b64decode(
                encoded_data,
                validate=True
            )
        except (binascii.Error, ValueError) as exc:
            raise ValueError(
                "The camera image data is malformed."
            ) from exc

        original_name = "camera_capture"

    else:
        raise ValueError(
            "Please upload a leaf image or capture a photo."
        )

    if not image_data:
        raise ValueError(
            "The selected image is empty."
        )

    if len(image_data) > MAX_IMAGE_SIZE:
        raise ValueError(
            "Image size must not exceed 10 MB."
        )

    try:
        with Image.open(
            io.BytesIO(image_data)
        ) as check_image:

            if check_image.format not in {
                "JPEG",
                "PNG",
                "WEBP"
            }:
                raise ValueError(
                    "The image must be in JPG, PNG, or WEBP format."
                )

            check_image.verify()

    except ValueError:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ) as exc:
        raise ValueError(
            "The uploaded file is not a valid supported image."
        ) from exc

    try:
        with Image.open(
            io.BytesIO(image_data)
        ) as opened_image:

            image = ImageOps.exif_transpose(
                opened_image
            ).convert("RGB")

            image.load()

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ) as exc:
        raise ValueError(
            "The image could not be opened or decoded."
        ) from exc

    return image, original_name


# ==========================================================
# 5. SAVE A COPY OF THE IMAGE
# ==========================================================

def save_uploaded_image(image):
    filename = uuid.uuid4().hex + ".jpg"

    save_path = UPLOAD_FOLDER / filename

    image.convert("RGB").save(
        save_path,
        format="JPEG",
        quality=90,
        optimize=True
    )

    return "uploads/" + filename


# ==========================================================
# 6. PREPARE IMAGE FOR CNN PREDICTION
# ==========================================================

def preprocess_image(image):
    image = ImageOps.exif_transpose(
        image
    ).convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # MobileNetV2 preprocessing: pixel values are
    # scaled from 0-255 to approximately -1 to 1.

    image_array = (
        tf.keras.applications.mobilenet_v2.preprocess_input(
            image_array
        )
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ==========================================================
# 7. DISEASE INFORMATION
# ==========================================================

def get_disease_information(class_name):
    normalized = (
        class_name.lower()
        .replace("__", " ")
        .replace("_", " ")
        .replace("-", " ")
    )

    # ------------------------------------------------------
    # HEALTHY PLANT
    # ------------------------------------------------------

    if "healthy" in normalized:
        return {
            "status": "Healthy class predicted",

            "description": (
                "The model classified the image as belonging "
                "to a healthy plant class. This does not "
                "guarantee that the plant is completely "
                "free of disease or pests."
            ),

            "symptoms": (
                "Healthy leaves often show relatively uniform "
                "coloration without obvious spreading lesions. "
                "Natural leaf variation is normal."
            ),

            "treatment": (
                "Maintain suitable watering, lighting, soil "
                "drainage, nutrition, and ventilation. "
                "Continue monitoring new growth."
            ),
        }

    # ------------------------------------------------------
    # EARLY BLIGHT
    # ------------------------------------------------------

    if "early blight" in normalized:
        return {
            "status": "Early blight class predicted",

            "description": (
                "Early blight is commonly associated with "
                "fungal pathogens and can affect susceptible "
                "crops such as tomatoes and potatoes."
            ),

            "symptoms": (
                "Possible symptoms include brown leaf spots, "
                "concentric ring patterns, yellowing around "
                "lesions, and progressive leaf damage."
            ),

            "treatment": (
                "Avoid prolonged leaf wetness, improve air "
                "circulation, water near the soil, and remove "
                "severely affected foliage when appropriate. "
                "Confirm the condition before treatment."
            ),
        }

    # ------------------------------------------------------
    # LATE BLIGHT
    # ------------------------------------------------------

    if "late blight" in normalized:
        return {
            "status": "Late blight class predicted",

            "description": (
                "Late blight can cause rapidly spreading "
                "damage in susceptible crops under favorable "
                "environmental conditions."
            ),

            "symptoms": (
                "Possible signs include expanding dark or "
                "water-soaked lesions, leaf collapse, and "
                "damage that progresses quickly in humid "
                "conditions."
            ),

            "treatment": (
                "Avoid overhead watering, limit prolonged "
                "leaf wetness, and separate affected plants "
                "when practical. Seek local agricultural "
                "guidance promptly if late blight is suspected."
            ),
        }

    # ------------------------------------------------------
    # BACTERIAL SPOT
    # ------------------------------------------------------

    if "bacterial spot" in normalized:
        return {
            "status": "Bacterial spot class predicted",

            "description": (
                "Bacterial spot can affect leaves and other "
                "plant tissues in susceptible crops."
            ),

            "symptoms": (
                "Possible signs include small dark or "
                "water-soaked spots, sometimes with yellow "
                "areas around the lesions."
            ),

            "treatment": (
                "Avoid handling plants while they are wet, "
                "reduce prolonged leaf wetness, sanitize "
                "tools, and seek crop-specific guidance "
                "before applying treatments."
            ),
        }

    # ------------------------------------------------------
    # LEAF MOLD
    # ------------------------------------------------------

    if "leaf mold" in normalized:
        return {
            "status": "Leaf mold class predicted",

            "description": (
                "Leaf mold is associated with fungal growth "
                "and humid conditions in susceptible crops, "
                "particularly tomatoes."
            ),

            "symptoms": (
                "Possible symptoms include pale yellow "
                "patches on the upper leaf surface and "
                "olive-green or grayish growth on the "
                "underside of leaves."
            ),

            "treatment": (
                "Improve ventilation, reduce excessive "
                "humidity, avoid prolonged leaf wetness, "
                "and follow crop-specific disease-management "
                "advice."
            ),
        }

    # ------------------------------------------------------
    # MOSAIC
    # ------------------------------------------------------

    if "mosaic" in normalized:
        return {
            "status": "Mosaic class predicted",

            "description": (
                "Mosaic-like leaf patterns can be associated "
                "with viral diseases, but nutrient problems "
                "and other conditions can produce similar "
                "visual symptoms."
            ),

            "symptoms": (
                "Possible signs include irregular light and "
                "dark green patterns, leaf distortion, "
                "reduced growth, or malformed new leaves."
            ),

            "treatment": (
                "Inspect nearby plants, clean tools, seek "
                "expert guidance, and manage potential insect "
                "vectors when appropriate. Confirm the cause "
                "before removing plants."
            ),
        }

    # ------------------------------------------------------
    # GENERIC FALLBACK
    # ------------------------------------------------------

    return {
        "status": "Plant condition class predicted",

        "description": (
            "The model predicted the class: "
            + normalized
            + ". This is an image classification result, "
            "not a confirmed plant disease diagnosis."
        ),

        "symptoms": (
            "Symptoms depend on the plant species and "
            "condition. Compare visible symptoms with "
            "reliable crop-specific references."
        ),

        "treatment": (
            "Confirm the suspected condition before "
            "treatment. Follow local agricultural guidance "
            "and avoid applying pesticides without "
            "appropriate identification."
        ),
    }
# ==========================================================
# 8. CNN PREDICTION
# ==========================================================
def estimate_severity(image):
    """
    Rough visual estimate of leaf symptom severity.
    This is a heuristic, not a validated diagnosis.
    """
    try:
        sample = image.convert("RGB").resize((224, 224))
        pixels = np.asarray(sample, dtype=np.uint8)

        red = pixels[:, :, 0].astype(np.int16)
        green = pixels[:, :, 1].astype(np.int16)
        blue = pixels[:, :, 2].astype(np.int16)

        # Approximate green leaf pixels.
        green_leaf = (
            (green > red * 1.05) &
            (green > blue * 1.05) &
            (green > 35)
        )

        # Approximate yellow, brown, and dark symptom pixels.
        yellow = (
            (red > green) &
            (green > blue) &
            ((red - green) > 10)
        )

        brown = (
            (red > blue * 1.2) &
            (green > blue * 1.1) &
            (red < 180)
        )

        dark = (
            (red < 65) &
            (green < 65) &
            (blue < 65)
        )

        symptoms = yellow | brown | dark
        leaf_pixels = green_leaf | symptoms

        total = np.count_nonzero(leaf_pixels)

        if total < 500:
            return {
                "severity": "Unable to estimate",
                "affected_area": None
            }

        affected = np.count_nonzero(symptoms & leaf_pixels)
        percentage = round(affected / total * 100, 2)

        if percentage < 5:
            severity = "Mild"
        elif percentage < 20:
            severity = "Moderate"
        else:
            severity = "Severe"

        return {
            "severity": severity,
            "affected_area": percentage
        }

    except Exception:
        app.logger.exception("Severity estimation failed.")
        return {
            "severity": "Unable to estimate",
            "affected_area": None
        }
def predict_leaf(image):
    """
    Predict the plant condition from a leaf image.

    Returns:
        disease: Predicted class label.
        confidence: Confidence percentage.
        status: prediction or uncertain.
        top_predictions: Top three predicted classes.
        info: Disease information and care guidance.

    Important:
        Confidence is not disease severity or proof
        of a medically or agriculturally confirmed diagnosis.
    """

    # ------------------------------------------------------
    # CHECK MODEL AVAILABILITY
    # ------------------------------------------------------

    if model is None:
        raise RuntimeError(
            model_error or "The CNN model is unavailable."
        )

    if not class_names:
        raise RuntimeError(
            "No class labels are available."
        )

    # ------------------------------------------------------
    # PREPROCESS THE IMAGE
    # ------------------------------------------------------

    processed_image = preprocess_image(image)

    # ------------------------------------------------------
    # RUN THE MODEL
    # ------------------------------------------------------

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    predictions = np.asarray(
        predictions,
        dtype=np.float64
    )

    # ------------------------------------------------------
    # VALIDATE OUTPUT SHAPE
    # ------------------------------------------------------

    if predictions.ndim != 2:
        raise ValueError(
            "The model returned an unexpected output shape."
        )

    if predictions.shape[0] != 1:
        raise ValueError(
            "The model returned an unexpected batch size."
        )

    predictions = predictions[0]

    if len(predictions) != len(class_names):
        raise ValueError(
            "The prediction count does not match "
            "the labels in class_names.json."
        )

    # ------------------------------------------------------
    # VALIDATE NUMERICAL OUTPUT
    # ------------------------------------------------------

    if not np.all(np.isfinite(predictions)):
        raise ValueError(
            "The model returned invalid numerical values."
        )

    # This application expects a multiclass classifier
    # that returns probabilities, normally through softmax.
    #
    # Do not silently normalize arbitrary model outputs:
    # the model architecture and training configuration
    # must be checked if the outputs are not probabilities.

    if np.any(predictions < 0) or np.any(predictions > 1):
        raise ValueError(
            "The model output is outside the probability range. "
            "Check the model's final activation and training setup."
        )

    probability_sum = float(np.sum(predictions))

    if not np.isclose(
        probability_sum,
        1.0,
        atol=0.02
    ):
        raise ValueError(
            "The model outputs do not appear to be class "
            "probabilities. Check the final activation."
        )

    # ------------------------------------------------------
    # GET THE MOST LIKELY CLASS
    # ------------------------------------------------------

    predicted_index = int(
        np.argmax(predictions)
    )

    predicted_label = class_names[
        predicted_index
    ]

    confidence = float(
        predictions[predicted_index]
    )

    # ------------------------------------------------------
    # GET TOP THREE PREDICTIONS
    # ------------------------------------------------------

    top_indices = np.argsort(
        predictions
    )[::-1][:min(3, len(class_names))]

    top_predictions = []

    for index in top_indices:
        index = int(index)

        top_predictions.append({
            "label": class_names[index],

            "confidence": round(
                float(predictions[index]) * 100,
                2
            ),
        })

    # ------------------------------------------------------
    # DETERMINE CONFIDENCE STATUS
    # ------------------------------------------------------

    if confidence < CONFIDENCE_THRESHOLD:
        status = "uncertain"
    else:
        status = "prediction"

    # ------------------------------------------------------
    # GET DISEASE INFORMATION
    # ------------------------------------------------------

    info = get_disease_information(
        predicted_label
    )

    # ------------------------------------------------------
    # RETURN RESULTS
    # ------------------------------------------------------

    return {
        "disease": predicted_label,

        "confidence": round(
            confidence * 100,
            2
        ),

        "status": status,

        "top_predictions": top_predictions,

        "info": info,
    }
# ==========================================================
# 9. ANALYSIS HISTORY
# ==========================================================

def load_analysis_history():
    """
    Load previous plant analysis records from JSON.

    Returns:
        A list of analysis records.
        An empty list if the history file does not exist
        or cannot be read safely.
    """

    if not HISTORY_PATH.is_file():
        return []

    try:
        with open(
            HISTORY_PATH,
            "r",
            encoding="utf-8"
        ) as history_file:

            history = json.load(history_file)

        if not isinstance(history, list):
            app.logger.warning(
                "Analysis history must be a JSON list."
            )
            return []

        # Keep only dictionary records.
        valid_records = [
            record
            for record in history
            if isinstance(record, dict)
        ]

        # Return the most recent records first.
        return valid_records[:MAX_HISTORY_RECORDS]

    except (
        json.JSONDecodeError,
        OSError
    ):
        app.logger.warning(
            "Could not read analysis history."
        )
        return []


def save_analysis_history(record):
    """
    Add a new analysis record and save the history safely.

    The newest record is inserted first.
    Only MAX_HISTORY_RECORDS records are retained.
    """

    if not isinstance(record, dict):
        raise ValueError(
            "The analysis history record must be a dictionary."
        )

    history = load_analysis_history()

    # Add the latest analysis at the beginning.
    history.insert(0, record)

    # Limit the number of stored records.
    history = history[:MAX_HISTORY_RECORDS]

    temporary_path = HISTORY_PATH.with_name(
        HISTORY_PATH.name + ".tmp"
    )

    try:
        with open(
            temporary_path,
            "w",
            encoding="utf-8"
        ) as history_file:

            json.dump(
                history,
                history_file,
                indent=2,
                ensure_ascii=False
            )

            history_file.flush()
            os.fsync(history_file.fileno())

        # Replace the previous history file only after
        # the new JSON file has been written successfully.
        os.replace(
            temporary_path,
            HISTORY_PATH
        )

    finally:
        # Remove a leftover temporary file if saving failed.
        try:
            if temporary_path.exists():
                temporary_path.unlink()
        except OSError:
            app.logger.warning(
                "Could not remove the temporary history file."
            )
# ==========================================================
# 10. ERROR PAGE RENDERING
# ==========================================================
def render_analysis_error(
    message,
    status_code=400,
    image_url=None
):
    """
    Render the result page when an analysis fails.
    """

    return render_template(
        "result.html",
    image_url=image_url,
    image_path=saved_image_path,
    original_name=original_name,
    model_ready=True,
    model_error=None,
    disease=result["disease"],
    disease_type=result["disease_type"],
    confidence=result["confidence"],
    status=result["status"],
    top_predictions=result["top_predictions"],
    info=result["info"],
    severity=severity_result["severity"],
    affected_area=severity_result["affected_area"],
    error=None
    )


# ==========================================================
# 11. HOMEPAGE
# ==========================================================

@app.route("/")
def home():
    """
    Display the PlantCare AI homepage.
    """
    return render_template(
    "index.html",

    model_available=model is not None,

    model_ready=model is not None,

    number_of_classes=len(class_names),

    model_error=model_error
)
# 12. ANALYZE UPLOADED OR CAPTURED LEAF IMAGE

@app.route("/analyze", methods=["POST"])
def analyze():
    image_url = None

    try:
        # Read and validate the uploaded or camera-captured image.
        image, original_name = decode_uploaded_image()

        # Save the image so it can be displayed on the result page.
        saved_image_path = save_uploaded_image(image)
        image_url = "/static/" + saved_image_path

        # Check whether the trained CNN model is available.
        if model is None:
            message = (
                "The disease detection model is not available. "
                "Check model/plant_disease_model.keras and "
                "model/class_names.json, then restart the application."
            )
            return render_analysis_error(
                message,
                status_code=503,
                image_url=image_url
            )

        # Run disease prediction.
        result = predict_leaf(image)
        severity_result = estimate_severity(image)

        # Create a record for the analysis history.
        record = {
            "id": uuid.uuid4().hex,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "filename": original_name,
            "prediction": result["disease"],
            "confidence": result["confidence"],
            "status": result["status"]
        }

        # Save the history record without losing the prediction
        # if history storage happens to fail.
        try:
            save_analysis_history(record)
        except OSError:
            app.logger.exception(
                "Could not save the analysis history record."
            )

        app.logger.info(
            "Analysis completed: %s (%.2f%% confidence)",
            result["disease"],
            result["confidence"]
        )

        # Display the result page.
        return render_template(
            "result.html",
            image_url=image_url,
            image_path=saved_image_path,
            original_name=original_name,
            model_ready=True,
            model_error=None,
            disease=result["disease"],
            confidence=result["confidence"],
            status=result["status"],
            top_predictions=result["top_predictions"],
            info=result["info"],
            error=None
        )

    except ValueError as exc:
        # Invalid image or invalid input.
        app.logger.warning("Image analysis rejected: %s", exc)

        return render_analysis_error(
            str(exc),
            status_code=400,
            image_url=image_url
        )

    except RuntimeError as exc:
        # Model inference failed.
        app.logger.exception("CNN prediction failed.")

        return render_analysis_error(
            "The CNN could not analyze this image. "
            "Please try another clear leaf image.",
            status_code=503,
            image_url=image_url
        )

    except Exception:
        # Catch unexpected errors and log their details in the terminal.
        app.logger.exception("Unexpected error during image analysis.")

        return render_analysis_error(
            "An unexpected error occurred while analyzing the image. "
            "Check the VS Code terminal for details.",
            status_code=500,
            image_url=image_url
        )
# 13. ANALYSIS HISTORY PAGE

@app.route("/history", methods=["GET"])
def history():
    records = load_analysis_history()

    return render_template(
        "history.html",
        history=records,
        model_ready=model is not None
    )


# 14. MODEL HEALTH CHECK

@app.route("/health", methods=["GET"])
def health():
    if model is None:
        return jsonify({
            "status": "error",
            "model_loaded": False,
            "error": model_error
        }), 503

    return jsonify({
        "status": "ok",
        "model_loaded": True,
        "number_of_classes": len(class_names),
        "classes": class_names
    }), 200


# 15. PAGE NOT FOUND HANDLER

@app.errorhandler(404)
def page_not_found(error):
    return (
        "Page not found. Please return to the homepage.",
        404
    )


# 16. FILE TOO LARGE HANDLER

@app.errorhandler(413)
def file_too_large(error):
    return render_analysis_error(
        "The uploaded image is too large. Please choose an image "
        "smaller than 10 MB.",
        status_code=413
    )


# 17. START THE FLASK APPLICATION

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )