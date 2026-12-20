"use strict";

let cameraStream = null;
let capturedSamples = [];
let adminUserPhotoData = "";
let cameraStartingPromise = null;

const MAX_SAMPLES = 5;
const MIN_SAMPLES = 3;

document.addEventListener("DOMContentLoaded", () => {
    bindIdentityEvents();
    bindAdminPhotoNamePreview();
    renderAdminPhotoPreview("", "");
    refreshUsers();
    addLog("Identity Center ready.");
});

function bindIdentityEvents() {
    bind("startCameraBtn", startCamera);
    bind("stopCameraBtn", stopCamera);
    bind("captureSampleBtn", captureSample);
    bind("testRecognitionBtn", testRecognition);
    bind("saveIdentityBtn", saveIdentity);
    bind("resetSamplesBtn", resetSamples);
    bind("refreshUsersBtn", refreshUsers);
    bind("refreshUsersBtn2", refreshUsers);
    bind("clearLogBtn", clearLog);
}

function bind(id, handler) {
    const el = document.getElementById(id);
    if (el) {
        el.addEventListener("click", handler);
    }
}

/* =========================================================
   Profile Photo Upload / Preview
   ========================================================= */

function openAdminPhotoPicker() {
    const input = document.getElementById("adminUserPhotoInput");

    if (!input) {
        console.error("adminUserPhotoInput was not found.");
        showToast("Photo input was not found.", "error");
        return;
    }

    input.click();
}

function uploadAdminUserPhoto(event) {
    const input = event.target;
    const file = input.files && input.files[0];

    if (!file) {
        return;
    }

    if (!file.type || !file.type.startsWith("image/")) {
        showToast("Please select a valid image file.", "error");
        input.value = "";
        return;
    }

    const maxSizeMb = 4;
    const maxSizeBytes = maxSizeMb * 1024 * 1024;

    if (file.size > maxSizeBytes) {
        showToast(`Image is too large. Maximum size is ${maxSizeMb} MB.`, "error");
        input.value = "";
        return;
    }

    const reader = new FileReader();

    reader.onload = function (e) {
        adminUserPhotoData = e.target.result || "";
        renderAdminPhotoPreview(adminUserPhotoData, valueOf("personNameInput"));
        showToast("Profile photo selected.", "success");
        addLog("Profile photo selected for the new user.");
    };

    reader.onerror = function () {
        showToast("Could not read selected image.", "error");
        input.value = "";
    };

    reader.readAsDataURL(file);
}

function renderAdminPhotoPreview(photoData, userName = "") {
    const previewImg = document.getElementById("adminUserPhotoPreview");
    const initialSpan = document.getElementById("adminUserPhotoInitial");

    if (!previewImg || !initialSpan) {
        return;
    }

    if (photoData) {
        previewImg.src = photoData;
        previewImg.style.display = "block";
        initialSpan.style.display = "none";
    } else {
        previewImg.removeAttribute("src");
        previewImg.style.display = "none";
        initialSpan.style.display = "grid";
        initialSpan.textContent = getInitialLetter(userName);
    }
}

function clearAdminUserPhoto() {
    adminUserPhotoData = "";

    const input = document.getElementById("adminUserPhotoInput");
    if (input) {
        input.value = "";
    }

    renderAdminPhotoPreview("", valueOf("personNameInput"));
    showToast("Profile photo cleared.", "success");
}

function getInitialLetter(name = "") {
    const cleanName = String(name || "").trim();
    return cleanName ? cleanName.charAt(0).toUpperCase() : "?";
}

function bindAdminPhotoNamePreview() {
    const nameInput = document.getElementById("personNameInput");

    if (!nameInput) {
        return;
    }

    nameInput.addEventListener("input", function () {
        if (!adminUserPhotoData) {
            renderAdminPhotoPreview("", nameInput.value);
        }
    });
}

window.openAdminPhotoPicker = openAdminPhotoPicker;
window.uploadAdminUserPhoto = uploadAdminUserPhoto;
window.clearAdminUserPhoto = clearAdminUserPhoto;

/* =========================================================
   Camera
   ========================================================= */

async function startCamera() {
    const video = document.getElementById("identityVideo");
    const box = document.getElementById("cameraBox");

    if (!video) {
        return false;
    }

    if (cameraStartingPromise) {
        return cameraStartingPromise;
    }

    cameraStartingPromise = (async () => {
        try {
            if (!cameraStream) {
                cameraStream = await navigator.mediaDevices.getUserMedia({
                    video: {
                        width: { ideal: 960 },
                        height: { ideal: 540 },
                        facingMode: "user"
                    },
                    audio: false
                });
            }

            if (video.srcObject !== cameraStream) {
                video.srcObject = cameraStream;
            }

            if (video.paused || video.readyState < 2) {
                await video.play();
            }

            await waitForVideoReady(video, 3000);

            if (box) {
                box.classList.add("camera-on");
            }

            setText("cameraStateText", "Camera active");
            showToast("Camera started.", "success");
            addLog("Camera started.");

            return true;
        } catch (error) {
            console.error("Camera start error:", error);
            showToast(`Camera error: ${error.message}`, "error");
            addLog(`Camera error: ${error.message}`);
            return false;
        } finally {
            cameraStartingPromise = null;
        }
    })();

    return cameraStartingPromise;
}

function waitForVideoReady(video, timeoutMs = 3000) {
    return new Promise((resolve, reject) => {
        if (video && video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0) {
            resolve(true);
            return;
        }

        const startedAt = Date.now();

        const timer = setInterval(() => {
            if (video && video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0) {
                clearInterval(timer);
                resolve(true);
                return;
            }

            if (Date.now() - startedAt > timeoutMs) {
                clearInterval(timer);
                reject(new Error("Camera video frame is not ready yet."));
            }
        }, 80);
    });
}

function stopCamera(show = true) {
    if (cameraStartingPromise) {
        cameraStartingPromise = null;
    }

    if (cameraStream) {
        cameraStream.getTracks().forEach((track) => track.stop());
        cameraStream = null;
    }

    const video = document.getElementById("identityVideo");
    const box = document.getElementById("cameraBox");

    if (video) {
        video.pause();
        video.srcObject = null;
    }

    if (box) {
        box.classList.remove("camera-on");
    }

    setText("cameraStateText", "Camera idle");

    if (show) {
        showToast("Camera stopped.", "success");
        addLog("Camera stopped.");
    }
}

async function ensureCameraReady() {
    const video = document.getElementById("identityVideo");

    if (!video) {
        return false;
    }

    if (!cameraStream || !video.srcObject) {
        const started = await startCamera();

        if (!started) {
            return false;
        }
    }

    try {
        if (video.paused || video.readyState < 2) {
            await video.play();
        }

        await waitForVideoReady(video, 3000);
        return true;
    } catch (error) {
        console.error("Camera readiness error:", error);
        return false;
    }
}

/* =========================================================
   Samples
   ========================================================= */

async function captureSample() {
    try {
        if (capturedSamples.length >= MAX_SAMPLES) {
            showToast(`Maximum ${MAX_SAMPLES} samples already captured.`, "error");
            return;
        }

        const ready = await ensureCameraReady();

        if (!ready) {
            showToast("Camera is not ready.", "error");
            return;
        }

        const blob = await captureCurrentFrameBlob();

        capturedSamples.push(blob);
        renderSamples();
        updateCapturedCount();

        showToast(`Sample ${capturedSamples.length} captured.`, "success");
        addLog(`Sample ${capturedSamples.length} captured.`);
    } catch (error) {
        console.error(error);
        showToast(`Capture failed: ${error.message}`, "error");
    }
}

function captureCurrentFrameBlob() {
    return new Promise((resolve, reject) => {
        const video = document.getElementById("identityVideo");
        const canvas = document.getElementById("captureCanvas");

        if (!video || !canvas) {
            reject(new Error("Video or canvas is missing."));
            return;
        }

        if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
            reject(new Error("No camera frame is available."));
            return;
        }

        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        const context = canvas.getContext("2d");

        if (!context) {
            reject(new Error("Canvas context is missing."));
            return;
        }

        context.drawImage(video, 0, 0, canvas.width, canvas.height);

        canvas.toBlob(
            (blob) => {
                if (!blob) {
                    reject(new Error("Could not create image sample."));
                    return;
                }

                resolve(blob);
            },
            "image/jpeg",
            0.92
        );
    });
}

function renderSamples() {
    const grid = document.getElementById("sampleGrid");

    if (!grid) {
        return;
    }

    const slots = grid.querySelectorAll(".sample-slot");

    slots.forEach((slot, index) => {
        slot.innerHTML = `<span>Sample ${index + 1}</span>`;
        slot.classList.remove("filled");

        if (capturedSamples[index]) {
            const img = document.createElement("img");
            img.src = URL.createObjectURL(capturedSamples[index]);
            img.alt = `Sample ${index + 1}`;

            slot.innerHTML = "";
            slot.appendChild(img);
            slot.classList.add("filled");
        }
    });
}

function updateCapturedCount() {
    setText("capturedCount", String(capturedSamples.length));
}

function resetSamples() {
    capturedSamples = [];
    renderSamples();
    updateCapturedCount();

    clearInput("personNameInput");
    clearInput("userIdInput");
    clearInput("passwordInput");
    clearInput("notesInput");
    clearAdminUserPhoto();

    showToast("Samples, photo, and form reset.", "success");
    addLog("Registration form reset.");
}

/* =========================================================
   Save Identity
   ========================================================= */

async function saveIdentity() {
    const name = valueOf("personNameInput");
    const userId = valueOf("userIdInput").toLowerCase();
    const password = valueOf("passwordInput");
    const accessLevel = valueOf("accessLevelSelect") || "user";
    const notes = valueOf("notesInput");

    if (!name) {
        showToast("Please enter the person name.", "error");
        return;
    }

    if (!userId) {
        showToast("Please enter a User ID.", "error");
        return;
    }

    if (!password) {
        showToast("Please enter a password.", "error");
        return;
    }

    if (capturedSamples.length < MIN_SAMPLES) {
        showToast(`Please capture at least ${MIN_SAMPLES} samples.`, "error");
        return;
    }

    const formData = new FormData();

    formData.append("name", name);
    formData.append("user_id", userId);
    formData.append("password", password);
    formData.append("access_level", accessLevel);
    formData.append("notes", notes);
    formData.append("profile_photo", adminUserPhotoData || "");

    capturedSamples.forEach((blob, index) => {
        formData.append("samples", blob, `sample_${index + 1}.jpg`);
    });

    setButtonBusy("saveIdentityBtn", true, "Saving...");

    try {
        const response = await fetch("/identity/register", {
            method: "POST",
            body: formData
        });

        const data = await safeJson(response);

        if (!response.ok || data.success === false) {
            throw new Error(data.error || data.message || "Registration failed.");
        }

        showToast(data.message || "Identity saved successfully.", "success");
        addLog(`Identity saved: ${name} | User ID: ${userId} | Access: ${accessLevel}`);

        resetSamples();
        await refreshUsers();
    } catch (error) {
        console.error(error);
        showToast(error.message, "error");
        addLog(`Save failed: ${error.message}`);
    } finally {
        setButtonBusy("saveIdentityBtn", false, "💾 Save Identity");
    }
}

/* =========================================================
   Recognition Test
   ========================================================= */

async function testRecognition() {
    try {
        const ready = await ensureCameraReady();

        if (!ready) {
            throw new Error("Camera is not ready.");
        }

        const blob = await captureCurrentFrameBlob();
        const formData = new FormData();

        formData.append("frame", blob, "test_face.jpg");
        formData.append("image", blob, "test_face.jpg");
        formData.append("file", blob, "test_face.jpg");

        setResult("Testing...", "Checking current face against SARAS identity memory.", "normal");

        const response = await fetch("/identity/test", {
            method: "POST",
            body: formData
        });

        const data = await safeJson(response);
        console.log("SARAS identity test response:", JSON.stringify(data, null, 2));

        if (!response.ok || data.success === false) {
            throw new Error(data.error || data.message || "Recognition test failed.");
        }

        if (data.known || data.granted) {
            const name = data.name || data.current_user || "Known user";
            const access = data.access_level || "user";

            setResult(
                `Recognized: ${name}`,
                `Access level: ${access}. Confidence: ${formatConfidence(data.confidence)}.`,
                "success"
            );

            addLog(`Recognition success: ${name}.`);
        } else {
            const confidenceText = data.confidence !== undefined
                ? ` Confidence: ${formatConfidence(data.confidence)}.`
                : "";

            setResult(
                "Unknown Person",
                `${data.message || "No known face matched."}${confidenceText}`,
                "error"
            );

            addLog("Recognition test returned unknown person.");
        }
    } catch (error) {
        console.error(error);
        setResult("Recognition failed", error.message, "error");
        addLog(`Recognition test failed: ${error.message}`);
    }
}

/* =========================================================
   Users Table
   ========================================================= */

async function refreshUsers() {
    try {
        const response = await fetch("/identity/users");
        const data = await safeJson(response);

        if (!response.ok || data.success === false) {
            throw new Error(data.error || "Could not load users.");
        }

        renderUsers(data.users || []);
        setText("registeredCount", String(data.count || (data.users || []).length));
        setText("systemStatusText", "Ready");
    } catch (error) {
        console.error(error);
        showToast(error.message, "error");
        setText("systemStatusText", "Error");
    }
}

function renderUsers(users) {
    const body = document.getElementById("usersTableBody");

    if (!body) {
        return;
    }

    if (!users.length) {
        body.innerHTML = `<tr><td colspan="7" class="empty-row">No registered users yet.</td></tr>`;
        return;
    }

    body.innerHTML = users.map((user) => {
        const name = escapeHtml(user.name || "Unknown");
        const userId = escapeHtml(user.user_id || "-");
        const access = escapeHtml(user.access_level || "user");
        const samples = escapeHtml(String(user.samples || 0));
        const status = escapeHtml(user.status || "Active");
        const updated = escapeHtml(user.updated_at || "-");

        return `
            <tr>
                <td>${name}</td>
                <td>${userId}</td>
                <td><span class="role-badge">${access}</span></td>
                <td>${samples}</td>
                <td>${status}</td>
                <td>${updated}</td>
                <td>
                    <button class="delete-btn" type="button" onclick="deleteUser('${escapeJs(name)}')">
                        Delete
                    </button>
                </td>
            </tr>
        `;
    }).join("");
}

async function deleteUser(name) {
    if (!confirm(`Delete ${name}?`)) {
        return;
    }

    try {
        const response = await fetch("/identity/delete", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ name })
        });

        const data = await safeJson(response);

        if (!response.ok || data.success === false) {
            throw new Error(data.error || data.message || "Delete failed.");
        }

        showToast(data.message || `${name} deleted.`, "success");
        addLog(`Deleted user: ${name}.`);
        await refreshUsers();
    } catch (error) {
        showToast(error.message, "error");
        addLog(`Delete failed: ${error.message}`);
    }
}

/* =========================================================
   UI Helpers
   ========================================================= */

function setResult(title, message, mode) {
    const box = document.getElementById("testResultBox");

    if (!box) {
        return;
    }

    box.classList.remove("success", "error");

    if (mode === "success") {
        box.classList.add("success");
    }

    if (mode === "error") {
        box.classList.add("error");
    }

    box.innerHTML = `
        <span>${mode === "success" ? "✅" : mode === "error" ? "⚠️" : "🔎"}</span>
        <div>
            <strong>${escapeHtml(title)}</strong>
            <p>${escapeHtml(message)}</p>
        </div>
    `;
}

function setButtonBusy(id, busy, text) {
    const btn = document.getElementById(id);

    if (!btn) {
        return;
    }

    btn.disabled = busy;
    btn.textContent = text;
}

function setText(id, text) {
    const el = document.getElementById(id);

    if (el) {
        el.textContent = text;
    }
}

function valueOf(id) {
    const el = document.getElementById(id);
    return el ? String(el.value || "").trim() : "";
}

function clearInput(id) {
    const el = document.getElementById(id);

    if (el) {
        el.value = "";
    }
}

async function safeJson(response) {
    const text = await response.text();

    if (!text) {
        return {};
    }

    try {
        return JSON.parse(text);
    } catch {
        return {
            raw: text
        };
    }
}

function formatConfidence(value) {
    const number = Number(value || 0);

    if (!Number.isFinite(number)) {
        return "0.00";
    }

    return number.toFixed(2);
}

function showToast(message, type = "normal") {
    const toastBox = document.getElementById("toastBox");

    if (!toastBox) {
        return;
    }

    const item = document.createElement("div");
    item.className = `toast-message ${type}`;
    item.textContent = message;

    toastBox.appendChild(item);

    setTimeout(() => {
        item.remove();
    }, 3600);
}

function addLog(message) {
    const log = document.getElementById("activityLog");

    if (!log) {
        return;
    }

    const item = document.createElement("div");
    item.className = "log-item";
    item.textContent = `${new Date().toLocaleTimeString()} - ${message}`;

    log.prepend(item);
}

function clearLog() {
    const log = document.getElementById("activityLog");

    if (log) {
        log.innerHTML = "";
    }
}

function escapeHtml(value) {
    return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}

function escapeJs(value) {
    return String(value)
        .replaceAll("\\", "\\\\")
        .replaceAll("'", "\\'")
        .replaceAll('"', '\\"');
}