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

function captureLoginFrameBlob() {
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

        canvas.width = size;
        canvas.height = size;

        const ctx = canvas.getContext("2d");

        if (!ctx) {
            reject(new Error("Canvas context missing."));
            return;
        }

        const sx = Math.floor((videoWidth - size) / 2);
        const sy = Math.floor((videoHeight - size) / 2);

        ctx.drawImage(video, sx, sy, size, size, 0, 0, size, size);

        canvas.toBlob(
            (blob) => {
                if (!blob) {
                    reject(new Error("Could not capture login frame."));
                    return;
                }

                resolve(blob);
            },
            "image/jpeg",
            0.92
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

let consecutiveFaceRecognitions = 0;
let lastDetectedFaceName = null;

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

        setLoginStatus(
            "Scanning face",
            "Please look directly at the camera.",
            "normal"
        );

        consecutiveFaceRecognitions = 0;
        lastDetectedFaceName = null;

        for (let attempt = 0; attempt < 8; attempt++) {
            await wait(900);
            await waitForVideoReady(document.getElementById("loginVideo"));

            const frameBlob = await captureLoginFrameBlob();

            if (!frameBlob || frameBlob.size < 1000) {
                throw new Error("Captured frame is empty. Please try again.");
            }

            setLoginStatus(
                "Matching identity",
                "Sending face frame to SARAS identity engine.",
                "normal"
            );

            await uploadLoginFrame(frameBlob);

            const data = await recognizeLoginFace(frameBlob);

            const granted =
                data.success === true ||
                data.granted === true ||
                data.known === true ||
                data.status === "success";

            const denied =
                data.success === false ||
                data.granted === false ||
                data.known === false ||
                data.status === "error";

            if (granted && !denied) {
                const name =
                    data.name ||
                    data.current_user ||
                    data.user ||
                    data.identity_name ||
                    "Verified User";

                if (lastDetectedFaceName === name) {
                    consecutiveFaceRecognitions++;
                } else {
                    lastDetectedFaceName = name;
                    consecutiveFaceRecognitions = 1;
                }

                if (consecutiveFaceRecognitions >= 2) {
                    const access =
                        data.access_level ||
                        data.access ||
                        data.role ||
                        "user";

                    saveSessionIdentity(name, access, "face");

                    setLoginStatus(
                        `Welcome, ${name}`,
                        `Access level: ${access}. Redirecting to SARAS Brain...`,
                        "success"
                    );

                    await wait(1200);

                    window.location.href = "/";
                    return;
                } else {
                    setLoginStatus(
                        "Verifying identity",
                        `Hold still. Confirming ${name}...`,
                        "normal"
                    );
                }
            } else {
                lastDetectedFaceName = null;
                consecutiveFaceRecognitions = 0;
                setLoginStatus(
                    "Verifying...",
                    data.message || data.error || "Analyzing face features...",
                    "normal"
                );
            }
        }

        loginAttempts += 1;
        updateAttemptCounter();

        setLoginStatus(
            "Access denied",
            "Unknown person detected or failed to verify. Try again or use PIN.",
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