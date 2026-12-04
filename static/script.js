const uploadForm = document.getElementById("upload-form");
const fileInput = document.getElementById("leaf_image");
const previewContainer = document.getElementById("preview-container");
const imagePreview = document.getElementById("image-preview");
const cameraButton = document.getElementById("camera-button");
const cameraContainer = document.getElementById("camera-container");
const video = document.getElementById("camera-video");
const captureButton = document.getElementById("capture-button");
const stopCameraButton = document.getElementById("stop-camera");
const cameraForm = document.getElementById("camera-form");
const capturedImageInput = document.getElementById("captured-image");
const statusMessage = document.getElementById("status-message");

let cameraStream = null;
let previewUrl = null;

fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];

    statusMessage.textContent = "";
    previewContainer.style.display = "none";

    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
        previewUrl = null;
    }

    if (!file) return;

    const allowedTypes = ["image/jpeg", "image/png", "image/webp"];

    if (!allowedTypes.includes(file.type)) {
        statusMessage.textContent = "Please choose a JPG, PNG, or WEBP image.";
        fileInput.value = "";
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        statusMessage.textContent = "Please choose an image smaller than 10 MB.";
        fileInput.value = "";
        return;
    }

    previewUrl = URL.createObjectURL(file);
    imagePreview.src = previewUrl;
    previewContainer.style.display = "block";
});

uploadForm.addEventListener("submit", (event) => {
    if (!fileInput.files.length) {
        event.preventDefault();
        statusMessage.textContent = "Please choose a leaf image first.";
    }
});

cameraButton.addEventListener("click", async () => {
    statusMessage.textContent = "";

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        statusMessage.textContent =
            "Camera access is unavailable. Try opening the site on localhost or use image upload.";
        return;
    }

    try {
        await stopCamera();

        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: "environment" },
            audio: false
        });

        video.srcObject = cameraStream;
        cameraContainer.hidden = false;
        cameraButton.hidden = true;
    } catch (error) {
        statusMessage.textContent =
            "Unable to access the camera. Please allow camera permission or upload an image.";
    }
});

captureButton.addEventListener("click", () => {
    if (!video.videoWidth || !video.videoHeight) {
        statusMessage.textContent = "Please wait for the camera to start.";
        return;
    }

    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const context = canvas.getContext("2d");
    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    capturedImageInput.value = canvas.toDataURL("image/jpeg", 0.9);

    stopCamera();
    cameraContainer.hidden = true;
    cameraButton.hidden = false;

    cameraForm.requestSubmit();
});

stopCameraButton.addEventListener("click", async () => {
    await stopCamera();
    cameraContainer.hidden = true;
    cameraButton.hidden = false;
    statusMessage.textContent = "Camera stopped.";
});

async function stopCamera() {
    if (cameraStream) {
        cameraStream.getTracks().forEach((track) => track.stop());
        cameraStream = null;
    }

    video.srcObject = null;
}

window.addEventListener("pagehide", () => {
    if (cameraStream) {
        cameraStream.getTracks().forEach((track) => track.stop());
    }

    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
    }
});