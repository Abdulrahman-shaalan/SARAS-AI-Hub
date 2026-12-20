"use strict";

let loginStream = null;
let loginAttempts = 0;
let isLoginBusy = false;

const MAX_LOGIN_ATTEMPTS = 3;

document.addEventListener("DOMContentLoaded", () => {
    setLoginStatus(
        "Identity check in progress",
        "Use face recognition or choose another method.",
        "normal"
    );

    updateAttemptCounter();
});

/* =========================================================
   Tabs
   ========================================================= */

function switchLoginTab(tab) {
    const tabs = {
        face: document.getElementById("faceTab"),
        pin: document.getElementById("pinTab"),
        user: document.getElementById("userTab")
    };

    const panels = {
        face: document.getElementById("facePanel"),
        pin: document.getElementById("pinPanel"),
        user: document.getElementById("userPanel")
    };

    Object.values(tabs).forEach((el) => {
        if (el) {
            el.classList.remove("active");
        }
    });

    Object.values(panels).forEach((el) => {
        if (el) {
            el.classList.remove("active");
        }
    });

    if (tabs[tab]) {
        tabs[tab].classList.add("active");
    }

    if (panels[tab]) {
        panels[tab].classList.add("active");
    }

    if (tab === "face") {
        setLoginStatus(
            "Face recognition ready",
            "Position your face within the frame.",
            "normal"
        );
    }

    if (tab === "pin") {
        stopLoginCamera(false);
        setLoginStatus(
            "PIN mode active",
            "Enter your secure PIN to continue.",
            "normal"
        );
    }

    if (tab === "user") {
        stopLoginCamera(false);
        setLoginStatus(
            "User ID mode active",
            "Enter your user ID and password.",
            "normal"
        );
    }
}

/* =========================================================
   UI Status
   ========================================================= */

function setLoginStatus(title, text, mode = "normal") {
    const box = document.getElementById("loginStatusBox");
    const titleEl = document.getElementById("loginStatusTitle");
    const textEl = document.getElementById("loginStatusText");

    if (titleEl) {
        titleEl.textContent = title;
    }

    if (textEl) {
        textEl.textContent = text;
    }

    if (box) {
        box.classList.remove("success", "error");

        if (mode === "success") {
            box.classList.add("success");
        }

        if (mode === "error") {
            box.classList.add("error");
        }
    }
}

function updateAttemptCounter() {
    const attemptCounter = document.getElementById("attemptCounter");

    if (attemptCounter) {
        attemptCounter.textContent = `${loginAttempts}/${MAX_LOGIN_ATTEMPTS}`;
    }
}

/* =========================================================
   Camera
   ========================================================= */

async function startLoginCamera() {
    const video = document.getElementById("loginVideo");

    if (!video) {
        throw new Error("Login video element not found.");
    }

    if (loginStream && video.readyState >= 2 && video.videoWidth > 0) {
        video.style.display = "block";
        return;
    }

    stopLoginCamera(false);

    setLoginStatus(
        "Camera initializing",
        "Opening secure local camera...",
        "normal"
    );

    loginStream = await navigator.mediaDevices.getUserMedia({
        video: {
            width: { ideal: 720 },
            height: { ideal: 720 },
            facingMode: "user"
        },
        audio: false
    });

    video.srcObject = loginStream;
    video.style.display = "block";

    await waitForVideoReady(video);
    await video.play();
    await waitForVideoReady(video);
}

function stopLoginCamera(clearVideo = true) {
    if (loginStream) {
        loginStream.getTracks().forEach((track) => track.stop());
        loginStream = null;
    }

    const video = document.getElementById("loginVideo");

    if (video && clearVideo) {
        video.srcObject = null;
        video.style.display = "none";
    }
}

function waitForVideoReady(video) {
    return new Promise((resolve, reject) => {
        const startedAt = Date.now();

        function check() {
            const isReady =
                video &&
                video.readyState >= 2 &&
                video.videoWidth > 0 &&
                video.videoHeight > 0;

            if (isReady) {
                resolve();
                return;
            }

            if (Date.now() - startedAt > 5000) {
                reject(new Error("Camera frame is not ready. Please try again."));
                return;
            }

            requestAnimationFrame(check);
        }

        check();
    });
}

function captureLoginFrameBlob(maxSize = 0, quality = 0.92) {
    return new Promise((resolve, reject) => {
        const video = document.getElementById("loginVideo");
        const canvas = document.getElementById("loginCanvas");

        if (!video || !canvas) {
            reject(new Error("Video or canvas missing."));
            return;
        }

        if (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) {
            reject(new Error("No camera frame is available yet."));
            return;
        }

        const videoWidth = video.videoWidth;
        const videoHeight = video.videoHeight;
        const size = Math.min(videoWidth, videoHeight);

        const outSize = maxSize > 0 ? Math.min(size, maxSize) : size;

        canvas.width = outSize;
        canvas.height = outSize;

        const ctx = canvas.getContext("2d");

        if (!ctx) {
            reject(new Error("Canvas context missing."));
            return;
        }

        const sx = Math.floor((videoWidth - size) / 2);
        const sy = Math.floor((videoHeight - size) / 2);

        ctx.drawImage(video, sx, sy, size, size, 0, 0, outSize, outSize);

        canvas.toBlob(
            (blob) => {
                if (!blob) {
                    reject(new Error("Could not capture login frame."));
                    return;
                }

                resolve(blob);
            },
            "image/jpeg",
            quality
        );
    });
}

function buildFaceFormData(blob) {
    const formData = new FormData();

    formData.append("frame", blob, "login_face.jpg");
    formData.append("image", blob, "login_face.jpg");
    formData.append("file", blob, "login_face.jpg");
    formData.append("source", "login");

    return formData;
}

/* =========================================================
   Face Login
   ========================================================= */

/* Liveness burst: ~3 s of small frames so a blink (100-300 ms) is caught. */
const LIVENESS_BURST_FRAMES = 24;
const LIVENESS_FRAME_INTERVAL_MS = 125;
const LIVENESS_FRAME_SIZE = 360;
const LIVENESS_TRIES_PER_ATTEMPT = 3;

async function captureLivenessBurst() {
    const video = document.getElementById("loginVideo");
    const frames = [];

    for (let i = 0; i < LIVENESS_BURST_FRAMES; i++) {
        await waitForVideoReady(video);
        const blob = await captureLoginFrameBlob(LIVENESS_FRAME_SIZE, 0.8);

        if (blob && blob.size > 1000) {
            frames.push(blob);
        }

        await wait(LIVENESS_FRAME_INTERVAL_MS);
    }

    return frames;
}

async function sendLivenessBurst(frames) {
    const formData = new FormData();

    frames.forEach((blob, index) => {
        formData.append("frames", blob, `live_${index}.jpg`);
    });
    formData.append("source", "login_liveness");

    const response = await fetch("/login_face_live", {
        method: "POST",
        body: formData
    });

    const data = await safeJson(response);

    if (!response.ok) {
        throw new Error(data.message || data.error || `Liveness HTTP ${response.status}`);
    }

    return data;
}

async function startFaceRecognitionLogin() {
    if (isLoginBusy) {
        return;
    }

    try {
        isLoginBusy = true;

        if (loginAttempts >= MAX_LOGIN_ATTEMPTS) {
            setLoginStatus(
                "Maximum attempts reached",
                "Use PIN login or contact admin.",
                "error"
            );
            return;
        }

        await startLoginCamera();

        let lastMessage = "";

        for (let attempt = 0; attempt < LIVENESS_TRIES_PER_ATTEMPT; attempt++) {
            setLoginStatus(
                "Look at the camera and blink",
                "SARAS checks that a real person is present (anti-photo).",
                "normal"
            );

            const frames = await captureLivenessBurst();

            if (frames.length < 5) {
                throw new Error("Camera frames are empty. Please try again.");
            }

            setLoginStatus(
                "Verifying",
                "Checking blink and matching identity...",
                "normal"
            );

            const data = await sendLivenessBurst(frames);

            if (data.granted === true && data.success === true) {
                const name = data.name || data.current_user || "Verified User";
                const access = data.access_level || "user";

                saveSessionIdentity(name, access, "face");

                setLoginStatus(
                    `Welcome, ${name}`,
                    `Liveness confirmed. Access level: ${access}. Redirecting...`,
                    "success"
                );

                await wait(1200);

                window.location.href = "/";
                return;
            }

            lastMessage = data.message || "Verification failed.";

            // Recognition said "not a known person": stop, no point retrying.
            if (data.status === "denied") {
                break;
            }

            setLoginStatus("Try again", lastMessage, "normal");
            await wait(900);
        }

        loginAttempts += 1;
        updateAttemptCounter();

        setLoginStatus(
            "Access denied",
            lastMessage || "Could not verify a live, known face. Try again or use PIN.",
            "error"
        );
    } catch (error) {
        console.error("Face login error:", error);

        loginAttempts += 1;
        updateAttemptCounter();

        setLoginStatus(
            "Face recognition failed",
            error.message || "Camera or recognition error.",
            "error"
        );
    } finally {
        isLoginBusy = false;
    }
}

async function uploadLoginFrame(frameBlob) {
    const response = await fetch("/upload_frame", {
        method: "POST",
        body: buildFaceFormData(frameBlob)
    });

    if (!response.ok) {
        console.warn("Upload frame failed, continuing to login_recognize.");
    }
}

async function recognizeLoginFace(frameBlob) {
    const response = await fetch("/login_recognize", {
        method: "POST",
        body: buildFaceFormData(frameBlob)
    });

    const data = await safeJson(response);

    if (!response.ok) {
        throw new Error(data.message || data.error || `Recognition HTTP ${response.status}`);
    }

    return data;
}

/* =========================================================
   PIN Login
   ========================================================= */

async function submitPinLogin() {
    const pinInput = document.getElementById("pinInput");
    const pin = pinInput ? pinInput.value.trim() : "";

    if (!pin) {
        setLoginStatus("PIN required", "Please enter your PIN.", "error");
        return;
    }

    try {
        setLoginStatus("Verifying PIN", "Checking secure PIN access...", "normal");

        const response = await fetch("/login_pin", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                pin,
                remember: isRememberChecked()
            })
        });

        const data = await safeJson(response);

        if (!response.ok || data.success === false) {
            loginAttempts += 1;
            updateAttemptCounter();

            setLoginStatus(
                "PIN login failed",
                data.message || data.error || "Invalid PIN.",
                "error"
            );

            return;
        }

        const name = data.name || "PIN User";
        const access = data.access_level || "admin";

        saveSessionIdentity(name, access, "pin");

        setLoginStatus(
            `Welcome, ${name}`,
            `PIN verified. Access level: ${access}.`,
            "success"
        );

        await wait(900);

        window.location.href = "/";
    } catch (error) {
        setLoginStatus("PIN login error", error.message, "error");
    }
}

/* =========================================================
   User ID Login
   ========================================================= */

async function submitUserIdLogin() {
    const userInput = document.getElementById("userIdInput");
    const passInput = document.getElementById("userPassInput");

    const userId = userInput ? userInput.value.trim() : "";
    const password = passInput ? passInput.value.trim() : "";

    if (!userId || !password) {
        setLoginStatus(
            "Missing credentials",
            "Please enter User ID and password.",
            "error"
        );

        return;
    }

    try {
        setLoginStatus(
            "Verifying user",
            "Checking registered identity credentials...",
            "normal"
        );

        const response = await fetch("/login_user_id", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                user_id: userId,
                password,
                remember: isRememberChecked()
            })
        });

        const data = await safeJson(response);

        if (!response.ok || data.success === false) {
            loginAttempts += 1;
            updateAttemptCounter();

            setLoginStatus(
                "User ID login failed",
                data.message || data.error || "Invalid User ID or password.",
                "error"
            );

            return;
        }

        const name = data.name || userId;
        const access = data.access_level || "user";

        saveSessionIdentity(name, access, "user_id");

        setLoginStatus(
            `Welcome, ${name}`,
            `User verified. Access level: ${access}.`,
            "success"
        );

        await wait(900);

        window.location.href = "/";
    } catch (error) {
        setLoginStatus("User ID login error", error.message, "error");
    }
}

/* =========================================================
   Demo Access
   ========================================================= */

async function demoAccess() {
    try {
        const response = await fetch("/login_demo", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                remember: isRememberChecked()
            })
        });

        const data = await safeJson(response);

        if (!response.ok || data.success === false) {
            saveSessionIdentity("Demo User", "guest", "demo");
        } else {
            saveSessionIdentity(
                data.name || "Demo User",
                data.access_level || "guest",
                "demo"
            );
        }

        setLoginStatus(
            "Demo access enabled",
            "Redirecting to SARAS Brain...",
            "success"
        );

        await wait(700);

        window.location.href = "/";
    } catch {
        saveSessionIdentity("Demo User", "guest", "demo");
        window.location.href = "/";
    }
}

/* =========================================================
   Helpers
   ========================================================= */

function isRememberChecked() {
    const remember = document.getElementById("rememberSession");
    return Boolean(remember && remember.checked);
}

function saveSessionIdentity(name, accessLevel, method) {
    const payload = {
        name,
        access_level: accessLevel,
        login_method: method,
        privacy_mode: false,
        logged_in_at: new Date().toISOString()
    };

    if (isRememberChecked()) {
        localStorage.setItem("saras_current_identity", JSON.stringify(payload));
        localStorage.setItem("saras_logged_in_name", name);
        localStorage.setItem("saras_access_level", accessLevel);
        localStorage.setItem("saras_known_user", "true");
        localStorage.setItem("saras_login_method", method);
    } else {
        sessionStorage.setItem("saras_current_identity", JSON.stringify(payload));
        sessionStorage.setItem("saras_logged_in_name", name);
        sessionStorage.setItem("saras_access_level", accessLevel);
        sessionStorage.setItem("saras_known_user", "true");
        sessionStorage.setItem("saras_login_method", method);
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

function wait(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
}

function speakLogin(text) {
    if (!("speechSynthesis" in window)) {
        return;
    }

    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(text);

    utterance.lang = "en-US";
    utterance.rate = 0.95;
    utterance.pitch = 1;
    utterance.volume = 1;

    window.speechSynthesis.speak(utterance);
}