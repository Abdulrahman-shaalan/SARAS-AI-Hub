"use strict";

/*
    SARAS AI Hub - Dashboard Controller
    Developed by Abdulrahman Shaalan

    Version:
    - Live Vision
    - Compact stats
    - AI Chat as main panel
    - Brain / Memory / Identity tabs
    - 2D Digital Twin map using Canvas
    - Camera actions
    - Live Boxes
    - Identity sync
    - Demo Mode
    - Dashboard identity uses /identity/test
    - Unknown stabilizer prevents flickering
*/

let cameraStream = null;

let liveBoxesEnabled = false;
let liveBoxesLoopId = null;
let liveBoxesIsScanning = false;

let lastValidPersonBox = null;
let lastValidPersonBoxTime = 0;
const PERSON_BOX_JUMP_LIMIT = 0.32;
const PERSON_BOX_KEEP_MS = 1800;

let safeLastPersonDetection = null;
let safeLastPersonBox = null;
let safeLastPersonTime = 0;

const SAFE_PERSON_MIN_CONFIDENCE = 0.70;
const SAFE_PERSON_MIN_WIDTH_RATIO = 0.10;
const SAFE_PERSON_MIN_HEIGHT_RATIO = 0.14;
const SAFE_PERSON_MAX_JUMP_RATIO = 0.30;
const SAFE_PERSON_KEEP_MS = 1200;

let sessionStartedAt = Date.now();
let sessionTimer = null;

let lastDetections = [];
let isMuted = false;

let speechRecognition = null;
let isListening = false;
let speechRecognitionSupported = false;

let cameraMirrorEnabled = false;

let demoModeIsRunning = false;

let digitalTwinObjects = [];
let selectedTwinObject = null;
let digitalTwinZoom = 1;

let cameraRequestBusy = false;
let currentIdentityPayload = null;
let identityUnknownStreak = 0;
const IDENTITY_UNKNOWN_CONFIRM_COUNT = 5;

let pendingIdentityName = "";
let pendingIdentityCount = 0;
let lastStableIdentityName = "";
let lastStableIdentityTime = 0;

const IDENTITY_SWITCH_CONFIRM_COUNT = 2;
const IDENTITY_STABLE_HOLD_MS = 900;

let lastKnownIdentity = {
    name: "",
    accessLevel: "limited",
    privacyMode: true,
    fullControl: false,
    lastCheck: ""
};

let lastLoggedIdentityEvent = "";
let lastWelcomedIdentityName = "";

const LIVE_BOX_INTERVAL_MS = 900;
const IDENTITY_INTERVAL_MS = 700;
let identityLoopId = null;
let identityLoopRunning = false;

let identityFailCount = 0;
let lastIdentitySuccessTime = 0;
let lastIdentityRequestTime = 0;
const IDENTITY_MAX_FAILS_BEFORE_REFRESH = 8;
const IDENTITY_REQUEST_TIMEOUT_MS = 4500;
const IDENTITY_MIN_GAP_MS = 650;

const SNAPSHOT_STORAGE_KEY = "saras_saved_snapshots";
const MAX_SAVED_SNAPSHOTS = 6;

document.addEventListener("DOMContentLoaded", () => {
    initializeDashboard();
});

/* =========================================================
   Initialize
   ========================================================= */

function initializeDashboard() {
    updateClock();
    startSessionTimer();

    // Do not show an old Flask session immediately.
    // The top bar starts with Checking... until the live camera identity check runs.
    showCheckingIdentityState();
    initializeThemeMode();

    updateAudioStatus();
    updateLiveBoxesVisual();
    setupSpeechRecognition();
    initializeDigitalTwin();
    updateCameraMirrorView();
    loadSavedSnapshots();

    startIdentityLoop();

    updateRobotBriefing();
    setInterval(updateRobotBriefing, 2000);

    // System Health Monitor — poll every 5 seconds.
    fetchSystemHealth();
    setInterval(fetchSystemHealth, 5000);

    window.addEventListener("resize", () => {
        prepareOverlayCanvasSize();

        if (liveBoxesEnabled && lastDetections.length > 0) {
            drawLiveBoxes(lastDetections);
        }

        drawDigitalTwinMap();
    });

    document.addEventListener("visibilitychange", () => {
        if (document.hidden && "speechSynthesis" in window) {
            window.speechSynthesis.cancel();
        }

        if (document.hidden && isListening) {
            stopVoiceListening();
        }
    });
}

/* =========================================================
   Tabs
   ========================================================= */

function switchPanelTab(tabName) {
    const tabs = document.querySelectorAll(".panel-tab");
    const views = document.querySelectorAll(".panel-view");

    tabs.forEach((tab) => tab.classList.remove("active"));
    views.forEach((view) => view.classList.remove("active"));

    const targetTab = Array.from(tabs).find((tab) =>
        tab.textContent.toLowerCase().includes(tabName.toLowerCase())
    );

    const targetView = document.getElementById(`tab-${tabName}`);

    if (targetTab) {
        targetTab.classList.add("active");
    }

    if (targetView) {
        targetView.classList.add("active");
    }

    if (tabName === "memory") {
        drawDigitalTwinMap();
    }
}

/* =========================================================
   Clock / Brain State
   ========================================================= */

function updateClock() {
    const summaryClock = document.getElementById("summaryClock");
    const brainUpdateValue = document.getElementById("brainUpdateValue");

    const now = new Date();
    const timeText = now.toLocaleTimeString();

    if (summaryClock) {
        summaryClock.textContent = timeText;
    }

    if (brainUpdateValue) {
        brainUpdateValue.textContent = timeText;
    }

    setTimeout(updateClock, 1000);
}

function startSessionTimer() {
    if (sessionTimer) {
        clearInterval(sessionTimer);
    }

    sessionTimer = setInterval(() => {
        const sessionDuration = document.getElementById("sessionDuration");

        if (!sessionDuration) {
            return;
        }

        const diff = Math.floor((Date.now() - sessionStartedAt) / 1000);
        const hours = String(Math.floor(diff / 3600)).padStart(2, "0");
        const minutes = String(Math.floor((diff % 3600) / 60)).padStart(2, "0");
        const seconds = String(diff % 60).padStart(2, "0");

        sessionDuration.textContent = `${hours}:${minutes}:${seconds}`;
    }, 1000);
}

function updateBrainState(state) {
    const brainStateTop = document.getElementById("brainStateTop");
    const brainStateValue = document.getElementById("brainStateValue");

    if (brainStateTop) {
        brainStateTop.textContent = state;
    }

    if (brainStateValue) {
        brainStateValue.textContent = state;
    }
}

function showCheckingIdentityState() {
    const identityTopName = document.getElementById("identityTopName");
    const identityTopAccess = document.getElementById("identityTopAccess");
    const identityTopPrivacy = document.getElementById("identityTopPrivacy");

    const currentUserName = document.getElementById("currentUserName");
    const currentUserStatus = document.getElementById("currentUserStatus");
    const currentAccessLevel = document.getElementById("currentAccessLevel");
    const currentPrivacyMode = document.getElementById("currentPrivacyMode");
    const currentFullControl = document.getElementById("currentFullControl");
    const currentIdentityTime = document.getElementById("currentIdentityTime");
    const identityMessage = document.getElementById("identityMessage");

    if (identityTopName) {
        identityTopName.textContent = "Checking...";
    }

    if (identityTopAccess) {
        identityTopAccess.textContent = "limited";
    }

    if (identityTopPrivacy) {
        identityTopPrivacy.textContent = "On";
    }

    if (currentUserName) {
        currentUserName.textContent = "Checking...";
    }

    if (currentUserStatus) {
        currentUserStatus.textContent = "Waiting for camera identity check";
    }

    if (currentAccessLevel) {
        currentAccessLevel.textContent = "limited";
    }

    if (currentPrivacyMode) {
        currentPrivacyMode.textContent = "On";
    }

    if (currentFullControl) {
        currentFullControl.textContent = "No";
    }

    if (currentIdentityTime) {
        currentIdentityTime.textContent = new Date().toLocaleTimeString();
    }

    if (identityMessage) {
        identityMessage.textContent = "Waiting for live camera identity check.";
    }

    updateBrainState("Checking Identity");

    document.body.classList.add("access-locked");
    document.body.classList.remove("access-full", "access-limited");

    identityUnknownStreak = 0;

    lastKnownIdentity = {
        name: "",
        accessLevel: "limited",
        privacyMode: true,
        fullControl: false,
        lastCheck: new Date().toLocaleTimeString()
    };

    currentIdentityPayload = {
        name: "Unknown",
        known: false,
        accessLevel: "limited",
        privacyMode: true,
        fullControl: false,
        full_control: false,
        lastCheck: new Date().toLocaleTimeString()
    };
}

function updateLastCommand(command) {
    const lastCommandValue = document.getElementById("lastCommandValue");

    if (lastCommandValue) {
        lastCommandValue.textContent = command;
    }
}

/* =========================================================
   Camera UI
   ========================================================= */


/* =========================================================
   Live Metrics (real FPS, latency and resolution)
   ========================================================= */

const liveMetrics = {
    running: false,
    frameCount: 0,
    windowStart: 0,
    rafId: null,
    usesVideoFrameCallback: false,
    latencySamples: []
};

function setMetricText(ids, text) {
    ids.forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.textContent = text;
    });
}

function resetLiveMetricsDisplay() {
    setMetricText(["fpsTop", "fpsBox", "fpsStat", "latencyValue", "resolutionTop", "resolutionBox"], "—");
}

function countVideoFrame() {
    if (!liveMetrics.running) return;

    const video = document.getElementById("cameraVideo");
    liveMetrics.frameCount += 1;

    const now = performance.now();
    const elapsed = now - liveMetrics.windowStart;

    if (elapsed >= 1000) {
        const fps = Math.round((liveMetrics.frameCount * 1000) / elapsed);
        setMetricText(["fpsTop", "fpsBox", "fpsStat"], String(fps));
        liveMetrics.frameCount = 0;
        liveMetrics.windowStart = now;

        if (video && video.videoWidth && video.videoHeight) {
            setMetricText(["resolutionTop", "resolutionBox"], `${video.videoWidth}×${video.videoHeight}`);
        }
    }

    scheduleNextFrameCount();
}

function scheduleNextFrameCount() {
    const video = document.getElementById("cameraVideo");

    if (video && typeof video.requestVideoFrameCallback === "function") {
        liveMetrics.usesVideoFrameCallback = true;
        liveMetrics.rafId = video.requestVideoFrameCallback(() => countVideoFrame());
    } else {
        liveMetrics.usesVideoFrameCallback = false;
        liveMetrics.rafId = requestAnimationFrame(() => countVideoFrame());
    }
}

function startLiveMetrics() {
    if (liveMetrics.running) return;

    liveMetrics.running = true;
    liveMetrics.frameCount = 0;
    liveMetrics.windowStart = performance.now();
    liveMetrics.latencySamples = [];
    scheduleNextFrameCount();
}

function stopLiveMetrics() {
    liveMetrics.running = false;

    if (liveMetrics.rafId !== null) {
        const video = document.getElementById("cameraVideo");
        if (liveMetrics.usesVideoFrameCallback && video && typeof video.cancelVideoFrameCallback === "function") {
            video.cancelVideoFrameCallback(liveMetrics.rafId);
        } else {
            cancelAnimationFrame(liveMetrics.rafId);
        }
        liveMetrics.rafId = null;
    }

    liveMetrics.latencySamples = [];
    resetLiveMetricsDisplay();
}

function recordAnalysisLatency(milliseconds) {
    if (!Number.isFinite(milliseconds)) return;

    liveMetrics.latencySamples.push(milliseconds);
    if (liveMetrics.latencySamples.length > 5) {
        liveMetrics.latencySamples.shift();
    }

    const avg = liveMetrics.latencySamples.reduce((sum, v) => sum + v, 0) / liveMetrics.latencySamples.length;
    setMetricText(["latencyValue"], `${Math.round(avg)} ms`);
}

function markCameraAsStarted() {
    const cameraWrap = document.getElementById("cameraWrap");
    const cameraPlaceholder = document.getElementById("cameraPlaceholder");

    if (cameraWrap) {
        cameraWrap.classList.add("camera-on");
        cameraWrap.classList.add("video-ready");
        cameraWrap.classList.add("is-active");
    }

    if (cameraPlaceholder) {
        cameraPlaceholder.style.display = "none";
    }

    startLiveMetrics();
}

function markCameraAsStopped() {
    const cameraWrap = document.getElementById("cameraWrap");
    const cameraPlaceholder = document.getElementById("cameraPlaceholder");

    if (cameraWrap) {
        cameraWrap.classList.remove("camera-on");
        cameraWrap.classList.remove("video-ready");
        cameraWrap.classList.remove("is-active");
    }

    if (cameraPlaceholder) {
        cameraPlaceholder.style.display = "grid";
    }

    lastDetections = [];
    updateObjectsCount(0);
    clearLiveBoxesOverlay();
    stopLiveMetrics();

    const summaryBadge = document.getElementById("summaryBadge");

    if (summaryBadge) {
        summaryBadge.textContent = "Ready";
    }

    updateDigitalTwinFromDetections([]);
}

/* =========================================================
   Camera Control
   ========================================================= */

async function startBrowserCamera() {
    const cameraVideo = document.getElementById("cameraVideo");

    if (!cameraVideo) {
        addChatMessage("assistant", "Camera video element was not found.");
        return;
    }

    try {
        updateBrainState("Observing");
        updateLastCommand("Start Camera");

        lastDetections = [];
        updateObjectsCount(0);
        clearLiveBoxesOverlay();

        if (cameraStream) {
            stopBrowserCamera(false);
        }

        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 960 },
                height: { ideal: 540 },
                facingMode: "user"
            },
            audio: false
        });

        cameraVideo.srcObject = cameraStream;

        await new Promise((resolve) => {
            cameraVideo.onloadedmetadata = () => resolve();
        });

        await cameraVideo.play();

        markCameraAsStarted();
        prepareOverlayCanvasSize();

        identityFailCount = 0;
        lastIdentitySuccessTime = Date.now();
        lastIdentityRequestTime = 0;

        if (liveBoxesEnabled) {
            startLiveBoxesLoop();
        }

        addChatMessage("assistant", "Camera started.");
        addSystemLog("Camera started.", "Camera");

        try {
            await runIdentityCheck();
        } catch (identityError) {
            console.warn("Initial identity check failed:", identityError);
        }
    } catch (error) {
        console.error("Camera start error:", error);
        updateBrainState("Camera Error");
        addChatMessage("assistant", `Camera failed to start: ${error.message}`);
    }
}

function stopBrowserCamera(showMessage = true) {
    stopLiveBoxesLoop();

    liveBoxesEnabled = false;
    window.liveBoxesEnabled = false;
    updateLiveBoxesVisual();

    if (cameraStream) {
        cameraStream.getTracks().forEach((track) => track.stop());
        cameraStream = null;
    }

    const cameraVideo = document.getElementById("cameraVideo");

    if (cameraVideo) {
        cameraVideo.srcObject = null;
    }

    markCameraAsStopped();
    showCheckingIdentityState();

    identityFailCount = 0;
    lastIdentitySuccessTime = 0;
    lastIdentityRequestTime = 0;

    if (showMessage) {
        addChatMessage("assistant", "Camera stopped.");
        addSystemLog("Camera stopped.", "Camera");
    }
}

async function ensureCameraReady() {
    const cameraVideo = document.getElementById("cameraVideo");

    if (!cameraStream || !cameraVideo || cameraVideo.readyState < 2) {
        await startBrowserCamera();
    }

    return Boolean(cameraStream && cameraVideo && cameraVideo.readyState >= 2);
}

/* =========================================================
   Frame Capture / Upload
   ========================================================= */

function captureCurrentFrameBlob() {
    return new Promise((resolve, reject) => {
        const cameraVideo = document.getElementById("cameraVideo");
        const captureCanvas = document.getElementById("captureCanvas");

        if (!cameraVideo || !captureCanvas) {
            reject(new Error("Camera or capture canvas is missing."));
            return;
        }

        const width = cameraVideo.videoWidth || 960;
        const height = cameraVideo.videoHeight || 540;

        if (!width || !height) {
            reject(new Error("Video frame is not ready yet."));
            return;
        }

        captureCanvas.width = width;
        captureCanvas.height = height;

        const context = captureCanvas.getContext("2d");

        if (!context) {
            reject(new Error("Canvas context is not available."));
            return;
        }

        context.drawImage(cameraVideo, 0, 0, width, height);

        captureCanvas.toBlob(
            (blob) => {
                if (!blob) {
                    reject(new Error("Could not capture frame."));
                    return;
                }

                resolve(blob);
            },
            "image/jpeg",
            0.9
        );
    });
}

async function uploadCurrentFrame() {
    const isReady = await ensureCameraReady();

    if (!isReady) {
        throw new Error("Camera is not ready.");
    }

    const frameBlob = await captureCurrentFrameBlob();

    const formData = new FormData();
    formData.append("frame", frameBlob, "dashboard_frame.jpg");
    formData.append("image", frameBlob, "dashboard_frame.jpg");
    formData.append("file", frameBlob, "dashboard_frame.jpg");
    formData.append("source", "dashboard");

    const response = await fetch("/upload_frame", {
        method: "POST",
        body: formData
    });

    if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`Upload failed: HTTP ${response.status}: ${errorText}`);
    }

    return safeJson(response);
}

/* =========================================================
   Main Actions
   ========================================================= */

async function analyzeCurrentView() {
    try {
        updateBrainState("Analyzing");
        updateLastCommand("Analyze");
        addChatMessage("assistant", "Analyzing current view...");

        await uploadCurrentFrame();

        const data = await sendCommandToBackend("what do you see");

        handleBackendPayload(data);

        const reply = getReplyFromPayload(data, "Analysis completed.");
        addChatMessage("assistant", reply);

        updateBrainState("Responding");
    } catch (error) {
        console.error("Analyze error:", error);
        updateBrainState("Error");
        addChatMessage("assistant", `Analyze failed: ${error.message}`);
    }
}

async function describeScene() {
    try {
        updateBrainState("Describing");
        updateLastCommand("Describe Scene");
        addChatMessage("assistant", "Describing current scene...");

        await uploadCurrentFrame();

        const data = await sendCommandToBackend("describe the scene");

        handleBackendPayload(data);

        const reply = getReplyFromPayload(data, "Scene description completed.");
        addChatMessage("assistant", reply);

        updateBrainState("Responding");
    } catch (error) {
        console.error("Describe error:", error);
        updateBrainState("Error");
        addChatMessage("assistant", `Describe scene failed: ${error.message}`);
    }
}

async function readText() {
    try {
        updateBrainState("Reading Text");
        updateLastCommand("Read Text");
        addChatMessage("assistant", "Trying to read visible text...");

        await uploadCurrentFrame();

        const data = await sendCommandToBackend("read text");

        handleBackendPayload(data);

        const reply = getReplyFromPayload(data, "Text reading completed.");
        addChatMessage("assistant", reply);

        updateBrainState("Responding");
    } catch (error) {
        console.error("Read text error:", error);
        updateBrainState("Error");
        addChatMessage("assistant", `Read text failed: ${error.message}`);
    }
}

async function sendTextMessage(optionalMessage = null) {
    const input = document.getElementById("textInput");

    let message = "";

    if (optionalMessage && typeof optionalMessage === "string") {
        message = optionalMessage.trim();
    } else {
        if (!input) {
            return;
        }

        message = input.value.trim();
        input.value = "";
    }

    if (!message) {
        return;
    }

    addChatMessage("user", message);
    updateLastCommand(message);
    updateBrainState("Thinking");

    try {
        if (looksLikeCameraCommand(message)) {
            await uploadCurrentFrame();
        }

        const localCommandHandled = await handleLocalCommand(message);

        if (localCommandHandled) {
            updateBrainState("Responding");
            return;
        }

        const data = await sendCommandToBackend(message);

        handleBackendPayload(data);

        const reply = getReplyFromPayload(data, "Command completed.");
        addChatMessage("assistant", reply);

        updateBrainState("Responding");
    } catch (error) {
        console.error("Send text error:", error);
        updateBrainState("Error");
        addChatMessage("assistant", `Request failed: ${error.message}`);
    }
}

async function handleLocalCommand(message) {
    const text = String(message || "").toLowerCase().trim();

    if (text.includes("start camera")) {
        await startBrowserCamera();
        return true;
    }

    if (text.includes("stop camera")) {
        stopBrowserCamera();
        return true;
    }

    if (text.includes("live boxes") && text.includes("on")) {
        if (!liveBoxesEnabled) {
            toggleLiveBoxes();
        }
        return true;
    }

    if (text.includes("live boxes") && text.includes("off")) {
        if (liveBoxesEnabled) {
            toggleLiveBoxes();
        }
        return true;
    }

    if (text.includes("snapshot")) {
        await takeSnapshot();
        return true;
    }

    if (text.includes("clear snapshots") || text.includes("delete snapshots")) {
        deleteLatestImage();
        return true;
    }

    if (text.includes("demo")) {
        await startDemoMode();
        return true;
    }

    if (text.includes("who am i") || text.includes("identity")) {
        await runIdentityCheck();
        return false;
    }

    return false;
}

function handleTextEnter(event) {
    if (event.key === "Enter") {
        sendTextMessage();
    }
}

function looksLikeCameraCommand(message) {
    const text = String(message || "").toLowerCase();

    const keywords = [
        "what do you see",
        "describe",
        "scene",
        "camera",
        "vision",
        "read text",
        "object",
        "person",
        "where",
        "count",
        "recognize face",
        "who am i",
        "identify",
        "identity",
        "access status",
        "privacy mode",
        "2d map",
        "digital twin"
    ];

    return keywords.some((keyword) => text.includes(keyword));
}

/* =========================================================
   Backend Requests
   ========================================================= */

async function sendCommandToBackend(message) {
    const response = await fetch("/send_text", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({
            message,
            text: message,
            command: message,
            source: "dashboard"
        })
    });

    if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`Backend request failed: HTTP ${response.status}: ${errorText}`);
    }

    return safeJson(response);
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

function getReplyFromPayload(data, fallback) {
    if (!data || typeof data !== "object") {
        return fallback;
    }

    return (
        data.reply ||
        data.response ||
        data.message ||
        data.result ||
        data.answer ||
        data.raw ||
        fallback
    );
}

/* =========================================================
   Payload Handling
   ========================================================= */

function handleBackendPayload(data) {
    if (!data || typeof data !== "object") {
        return;
    }

    // Only identity-specific payloads should update identity.
    // This prevents vision/chat responses from overwriting the top bar.
    if (
        data.identity_result ||
        data.recognized_identity ||
        data.recognized_user ||
        data.face_identity ||
        data.login_method === "face" ||
        data.raw_result ||
        data.known !== undefined ||
        data.granted !== undefined
    ) {
        updateIdentityFromPayload(data);
    }

    const analysis =
        data.analysis_result ||
        data.analysis ||
        data.vision ||
        data.scene ||
        null;

    const detections = extractDetectionsFromPayload(data);

    if (detections.length > 0) {
        lastDetections = detections;
        updateObjectsCount(detections.length);

        if (liveBoxesEnabled) {
            drawLiveBoxes(detections);
        }
    } else {
        lastDetections = [];
        updateObjectsCount(0);

        if (liveBoxesEnabled) {
            clearLiveBoxesOverlay();
        }
    }

    updateSummaryFromPayload(data, analysis);
    updateMemoryFromPayload(data, analysis);

    updateDigitalTwinFromDetections(detections, data);
}

function extractDetectionsFromPayload(data) {
    if (!data || typeof data !== "object") {
        return [];
    }

    const analysis =
        data.analysis_result ||
        data.analysis ||
        data.vision ||
        data.scene ||
        null;

    if (Array.isArray(data.detections)) {
        return data.detections;
    }

    if (analysis && Array.isArray(analysis.detections)) {
        return analysis.detections;
    }

    if (analysis && Array.isArray(analysis.objects)) {
        return analysis.objects;
    }

    if (Array.isArray(data.objects)) {
        return data.objects;
    }

    return [];
}

function updateObjectsCount(count) {
    const objectsCountValue = document.getElementById("objectsCountValue");

    if (objectsCountValue) {
        objectsCountValue.textContent = String(count);
    }
}

function updateSummaryFromPayload(data, analysis) {
    const summaryText = document.getElementById("aiSummaryText");
    const summaryBadge = document.getElementById("summaryBadge");

    if (!summaryText) {
        return;
    }

    const summary =
        (analysis && analysis.summary) ||
        data.summary ||
        data.reply ||
        data.response ||
        data.message ||
        "Analysis completed.";

    summaryText.textContent = summary;

    if (summaryBadge) {
        summaryBadge.textContent = "Analysis Complete";
    }
}

function updateMemoryFromPayload(data, analysis) {
    const memSceneSummary = document.getElementById("memSceneSummary");
    const memMainObject = document.getElementById("memMainObject");
    const memDetectedObjects = document.getElementById("memDetectedObjects");
    const memAnalysisTime = document.getElementById("memAnalysisTime");

    const sceneMemory = data.scene_memory || data.memory || {};
    const now = new Date().toLocaleTimeString();

    if (memSceneSummary) {
        memSceneSummary.textContent =
            sceneMemory.last_scene_summary ||
            (analysis && analysis.summary) ||
            data.summary ||
            "No scene stored yet.";
    }

    if (memMainObject) {
        memMainObject.textContent =
            sceneMemory.last_primary_object ||
            (analysis && analysis.primary_object) ||
            "None";
    }

    if (memDetectedObjects) {
        const objects =
            sceneMemory.last_detected_objects ||
            (analysis && analysis.detected_objects) ||
            lastDetections.map((det) => det.label || det.name || "object");

        if (Array.isArray(objects) && objects.length > 0) {
            memDetectedObjects.textContent = objects.join(", ");
        } else {
            memDetectedObjects.textContent = "None";
        }
    }

    if (memAnalysisTime) {
        memAnalysisTime.textContent =
            sceneMemory.last_analysis_time ||
            now;
    }
}

/* =========================================================
   Digital Twin
   ========================================================= */

function initializeDigitalTwin() {
    const canvas = document.getElementById("digitalTwinCanvas");

    if (!canvas) {
        return;
    }

    canvas.addEventListener("click", handleDigitalTwinClick);
    updateDigitalTwinFromDetections([]);
}

function updateDigitalTwinFromDetections(detections = [], payload = {}) {
    const canvas = document.getElementById("digitalTwinCanvas");

    if (!canvas) {
        return;
    }

    const frameWidth =
        payload.frame_width ||
        payload.frameWidth ||
        payload.width ||
        960;

    const frameHeight =
        payload.frame_height ||
        payload.frameHeight ||
        payload.height ||
        540;

    const identity =
        extractIdentityPayload(payload) ||
        currentIdentityPayload ||
        null;

    if (!Array.isArray(detections) || detections.length === 0) {
        digitalTwinObjects = getDefaultTwinObjects(identity);
        selectedTwinObject = digitalTwinObjects.find((obj) => obj.label === "person") || null;
        updateDigitalTwinInfo();
        drawDigitalTwinMap();
        return;
    }

    digitalTwinObjects = detections.map((det, index) => {
        const box = getDetectionBoxArray(det);

        let centerX = frameWidth / 2;
        let centerY = frameHeight / 2;

        if (box) {
            centerX = (box.x1 + box.x2) / 2;
            centerY = (box.y1 + box.y2) / 2;
        }

        const label = String(det.label || det.name || det.class_name || "object").toLowerCase();
        const mapped = mapDetectionToRoom(centerX, centerY, frameWidth, frameHeight, label);

        const isPerson = label.includes("person");

        return {
            id: det.id || `${label}_${index + 1}`,
            label: label,
            displayLabel: normalizeTwinLabel(label),
            mapX: mapped.x,
            mapY: mapped.y,
            confidence: Number(det.confidence || det.score || 0.75),
            radius: isPerson ? 18 : 14,
            identity: isPerson ? identity : null,
            lastSeen: new Date().toLocaleTimeString(),
            raw: det
        };
    });

    addMissingRoomReferenceObjects();

    selectedTwinObject =
        digitalTwinObjects.find((obj) => obj.label.includes("person")) ||
        digitalTwinObjects[0] ||
        null;

    updateDigitalTwinInfo();
    drawDigitalTwinMap();
}

function getDefaultTwinObjects(identity) {
    // No detections means an empty map: SARAS only shows what the camera really sees.
    return [];
}

function addMissingRoomReferenceObjects() {
    // Previously added placeholder chair/desk/door objects. Kept as a no-op so
    // older callers keep working, but the map now shows real detections only.
}

function normalizeTwinLabel(label) {
    const text = String(label || "object").replaceAll("_", " ").trim();

    if (!text) {
        return "Object";
    }

    return text.charAt(0).toUpperCase() + text.slice(1);
}

function getDetectionBoxArray(det) {
    if (!det || typeof det !== "object") {
        return null;
    }

    if (Array.isArray(det.bbox) && det.bbox.length >= 4) {
        const x1 = Number(det.bbox[0]);
        const y1 = Number(det.bbox[1]);
        const x2 = Number(det.bbox[2]);
        const y2 = Number(det.bbox[3]);

        return { x1, y1, x2, y2 };
    }

    if (Array.isArray(det.box) && det.box.length >= 4) {
        const a = Number(det.box[0]);
        const b = Number(det.box[1]);
        const c = Number(det.box[2]);
        const d = Number(det.box[3]);

        if (c > a && d > b) {
            return { x1: a, y1: b, x2: c, y2: d };
        }

        return { x1: a, y1: b, x2: a + c, y2: b + d };
    }

    if (
        det.x1 !== undefined &&
        det.y1 !== undefined &&
        det.x2 !== undefined &&
        det.y2 !== undefined
    ) {
        return {
            x1: Number(det.x1),
            y1: Number(det.y1),
            x2: Number(det.x2),
            y2: Number(det.y2)
        };
    }

    if (
        det.x !== undefined &&
        det.y !== undefined &&
        det.width !== undefined &&
        det.height !== undefined
    ) {
        return {
            x1: Number(det.x),
            y1: Number(det.y),
            x2: Number(det.x) + Number(det.width),
            y2: Number(det.y) + Number(det.height)
        };
    }

    return null;
}

function mapDetectionToRoom(centerX, centerY, frameWidth, frameHeight, label) {
    const canvas = document.getElementById("digitalTwinCanvas");

    const width = canvas ? canvas.width : 760;
    const height = canvas ? canvas.height : 360;

    const roomLeft = width * 0.14;
    const roomTop = height * 0.14;
    const roomWidth = width * 0.66;
    const roomHeight = height * 0.70;

    let x = roomLeft + (centerX / frameWidth) * roomWidth;
    let y = roomTop + (centerY / frameHeight) * roomHeight;

    if (label.includes("door")) {
        y = roomTop + roomHeight - 22;
    }

    if (label.includes("chair")) {
        x -= 35;
        y -= 25;
    }

    if (label.includes("desk") || label.includes("table") || label.includes("laptop")) {
        x += 15;
        y += 10;
    }

    return {
        x: clamp(x, roomLeft + 20, roomLeft + roomWidth - 20),
        y: clamp(y, roomTop + 20, roomTop + roomHeight - 20)
    };
}

function clamp(value, min, max) {
    return Math.max(min, Math.min(max, value));
}

function updateTwinLegend() {
    const list = document.getElementById("twinLegendList");

    if (!list) {
        return;
    }

    const counts = new Map();

    (digitalTwinObjects || []).forEach((obj) => {
        const name = obj.displayLabel || obj.label || "Object";
        const entry = counts.get(name) || { count: 0, color: getTwinColor(obj.label) };
        entry.count += 1;
        counts.set(name, entry);
    });

    list.innerHTML = "";

    if (counts.size === 0) {
        const empty = document.createElement("div");
        empty.className = "legend-item legend-empty";
        empty.textContent = "No objects detected";
        list.appendChild(empty);
        return;
    }

    counts.forEach((entry, name) => {
        const row = document.createElement("div");
        row.className = "legend-item";

        const dot = document.createElement("span");
        dot.className = "legend-dot";
        dot.style.background = entry.color;

        row.appendChild(dot);
        row.appendChild(document.createTextNode(` ${name}${entry.count > 1 ? ` ×${entry.count}` : ""}`));
        list.appendChild(row);
    });
}

function updateRobotBriefing() {
    const el = document.getElementById("robotBriefingText");

    if (!el) {
        return;
    }

    const cameraOn = Boolean(cameraStream);
    const identity = currentIdentityPayload || null;

    let identityText = "Identity pending";
    if (identity && identity.known && identity.name) {
        identityText = `Identity: ${identity.name}`;
    } else if (cameraOn && identity && identity.known === false && identity.lastCheck) {
        identityText = "Identity not recognized";
    }

    const parts = [
        "SARAS online",
        cameraOn ? "Camera live" : "Camera off",
        identityText,
        cameraOn && liveBoxesEnabled ? "Live boxes on" : null,
        "Chat ready"
    ].filter(Boolean);

    el.textContent = parts.join(" · ");
}

function drawDigitalTwinMap() {
    const canvas = document.getElementById("digitalTwinCanvas");

    if (!canvas) {
        return;
    }

    updateTwinLegend();

    const ctx = canvas.getContext("2d");

    if (!ctx) {
        return;
    }

    const width = canvas.width;
    const height = canvas.height;

    ctx.clearRect(0, 0, width, height);

    drawTwinGrid(ctx, width, height);
    drawTwinRoom(ctx, width, height);
    drawTwinObjects(ctx);
}

function drawTwinGrid(ctx, width, height) {
    ctx.save();
    ctx.strokeStyle = "rgba(34, 211, 238, 0.11)";
    ctx.lineWidth = 1;

    for (let x = 0; x <= width; x += 34) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();
    }

    for (let y = 0; y <= height; y += 34) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
        ctx.stroke();
    }

    ctx.restore();
}

function drawTwinRoom(ctx, width, height) {
    const roomLeft = width * 0.14;
    const roomTop = height * 0.14;
    const roomWidth = width * 0.66;
    const roomHeight = height * 0.70;

    ctx.save();
    ctx.strokeStyle = "rgba(34, 211, 238, 0.72)";
    ctx.lineWidth = 3;
    ctx.shadowColor = "rgba(34, 211, 238, 0.35)";
    ctx.shadowBlur = 12;

    ctx.strokeRect(roomLeft, roomTop, roomWidth, roomHeight);

    ctx.shadowBlur = 0;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.lineWidth = 2;

    ctx.strokeRect(roomLeft + 40, roomTop + 40, 80, 120);
    ctx.strokeRect(roomLeft + roomWidth - 170, roomTop + 80, 120, 120);
    ctx.strokeRect(roomLeft + roomWidth / 2 - 60, roomTop + roomHeight / 2 - 35, 120, 70);

    ctx.beginPath();
    ctx.moveTo(roomLeft + 170, roomTop + roomHeight);
    ctx.lineTo(roomLeft + 220, roomTop + roomHeight);
    ctx.stroke();

    ctx.restore();
}

function drawTwinObjects(ctx) {
    digitalTwinObjects.forEach((obj) => {
        drawTwinObject(ctx, obj);
    });

    if (selectedTwinObject) {
        drawTwinSelection(ctx, selectedTwinObject);
    }
}

function drawTwinObject(ctx, obj) {
    const color = getTwinColor(obj.label);
    const isSelected = selectedTwinObject && selectedTwinObject.id === obj.id;

    ctx.save();

    if (isSelected) {
        ctx.beginPath();
        ctx.arc(obj.mapX, obj.mapY, obj.radius + 14, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(34, 211, 238, 0.12)";
        ctx.strokeStyle = "rgba(34, 211, 238, 0.7)";
        ctx.lineWidth = 2;
        ctx.fill();
        ctx.stroke();
    }

    ctx.beginPath();
    ctx.arc(obj.mapX, obj.mapY, obj.radius, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.shadowColor = color;
    ctx.shadowBlur = 18;
    ctx.fill();

    ctx.shadowBlur = 0;
    ctx.fillStyle = "#020817";
    ctx.font = "bold 16px Arial";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(getTwinIcon(obj.label), obj.mapX, obj.mapY + 1);

    // Label on a dark pill so it stays readable on the light map.
    const labelText = obj.displayLabel;
    const labelY = obj.mapY + obj.radius + 16;
    ctx.font = "bold 13px Arial";
    const labelWidth = ctx.measureText(labelText).width + 12;
    ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
        ctx.roundRect(obj.mapX - labelWidth / 2, labelY - 10, labelWidth, 20, 6);
    } else {
        ctx.rect(obj.mapX - labelWidth / 2, labelY - 10, labelWidth, 20);
    }
    ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.fillText(labelText, obj.mapX, labelY + 1);

    ctx.restore();
}

function drawTwinSelection(ctx, obj) {
    ctx.save();
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = "rgba(34, 211, 238, 0.7)";
    ctx.lineWidth = 1.5;

    ctx.beginPath();
    ctx.moveTo(obj.mapX + obj.radius + 8, obj.mapY);
    ctx.lineTo(obj.mapX + 95, obj.mapY);
    ctx.stroke();

    ctx.restore();
}

function getTwinColor(label) {
    const text = String(label || "").toLowerCase();

    if (text.includes("person")) return "#22d3ee";
    if (text.includes("chair")) return "#a855f7";
    if (text.includes("door")) return "#f59e0b";
    if (text.includes("desk") || text.includes("table") || text.includes("laptop")) return "#38bdf8";

    return "#22c55e";
}

function getTwinIcon(label) {
    const text = String(label || "").toLowerCase();

    if (text.includes("person")) return "👤";
    if (text.includes("chair")) return "▣";
    if (text.includes("door")) return "▯";
    if (text.includes("desk") || text.includes("table")) return "▤";
    if (text.includes("laptop")) return "⌨";

    return "•";
}

function handleDigitalTwinClick(event) {
    const canvas = document.getElementById("digitalTwinCanvas");

    if (!canvas) {
        return;
    }

    const rect = canvas.getBoundingClientRect();
    const clickX = (event.clientX - rect.left) * (canvas.width / rect.width);
    const clickY = (event.clientY - rect.top) * (canvas.height / rect.height);

    selectedTwinObject =
        digitalTwinObjects.find((obj) => {
            const dx = clickX - obj.mapX;
            const dy = clickY - obj.mapY;
            return Math.sqrt(dx * dx + dy * dy) <= obj.radius + 18;
        }) || null;

    updateDigitalTwinInfo();
    drawDigitalTwinMap();

    if (selectedTwinObject) {
        addChatMessage(
            "assistant",
            `${selectedTwinObject.displayLabel} selected on the 2D Digital Twin map.`
        );
    }
}

function updateDigitalTwinInfo() {
    const titleEl = document.getElementById("dtSelectedTitle");
    const typeEl = document.getElementById("dtType");
    const nameEl = document.getElementById("dtName");
    const accessEl = document.getElementById("dtAccess");
    const knownEl = document.getElementById("dtKnown");
    const confEl = document.getElementById("dtConfidence");
    const lastSeenEl = document.getElementById("dtLastSeen");

    if (!selectedTwinObject) {
        if (titleEl) titleEl.textContent = "Selected: None";
        if (typeEl) typeEl.textContent = "-";
        if (nameEl) nameEl.textContent = "-";
        if (accessEl) accessEl.textContent = "-";
        if (knownEl) knownEl.textContent = "-";
        if (confEl) confEl.textContent = "-";
        if (lastSeenEl) lastSeenEl.textContent = "-";
        return;
    }

    const identity =
        selectedTwinObject.identity ||
        currentIdentityPayload ||
        lastKnownIdentity ||
        {};
    const normalizedIdentity = normalizeIdentityPayload(identity);

    if (
        selectedTwinObject &&
        String(selectedTwinObject.label || "").toLowerCase().includes("person") &&
        currentIdentityPayload &&
        currentIdentityPayload.known
    ) {
        normalizedIdentity.name = currentIdentityPayload.name;
        normalizedIdentity.accessLevel = currentIdentityPayload.accessLevel;
        normalizedIdentity.known = true;
    }

    if (titleEl) titleEl.textContent = `Selected: ${selectedTwinObject.displayLabel}`;
    if (typeEl) typeEl.textContent = selectedTwinObject.displayLabel;

    if (nameEl) {
        nameEl.textContent = normalizedIdentity.known ? normalizedIdentity.name : "Unknown";
    }

    if (accessEl) {
        accessEl.textContent = normalizedIdentity.accessLevel || "limited";
    }

    if (knownEl) {
        knownEl.textContent = normalizedIdentity.known ? "Yes" : "No";
    }

    if (confEl) {
        confEl.textContent = selectedTwinObject.confidence.toFixed(2);
    }

    if (lastSeenEl) {
        lastSeenEl.textContent = selectedTwinObject.lastSeen || "-";
    }
    if (document.getElementById("digitalTwinFullCanvas")) {
        syncDigitalTwinFullInfo();
        drawDigitalTwinFullMap();
    }
}

function zoomDigitalTwin(direction) {
    digitalTwinZoom = clamp(digitalTwinZoom + direction * 0.1, 0.8, 1.4);
    drawDigitalTwinMap();
}

function centerDigitalTwin() {
    digitalTwinZoom = 1;
    drawDigitalTwinMap();
}

/* =========================================================
   Identity
   ========================================================= */

async function loadCurrentIdentityStatus(showMessage = false) {
    try {
        await runIdentityCheck();

        if (showMessage) {
            addChatMessage("assistant", "Identity status refreshed from live camera.");
        }
    } catch (error) {
        console.error("Identity status error:", error);

        updateIdentityUI({
            name: "Unknown",
            known: false,
            accessLevel: "limited",
            privacyMode: true,
            fullControl: false,
            full_control: false,
            lastCheck: new Date().toLocaleTimeString()
        });
    }
}

async function fetchIdentityEndpoint(url) {
    const response = await fetch(url, {
        method: "GET",
        headers: {
            "Accept": "application/json"
        }
    });

    if (!response.ok) {
        return {
            status: "error",
            success: false,
            message: `HTTP ${response.status}`
        };
    }

    return safeJson(response);
}

function cleanLabel(value) {
    if (value === null || value === undefined) {
        return "limited";
    }

    if (typeof value === "object") {
        return cleanLabel(
            value.access_level ||
            value.accessLevel ||
            value.role ||
            value.level ||
            value.name ||
            value.label ||
            "limited"
        );
    }

    return String(value).replaceAll("_", " ").trim() || "limited";
}

function hasRealIdentityPayload(payload) {
    if (!payload || typeof payload !== "object") {
        return false;
    }

    const possibleName =
        payload.current_user ||
        payload.name ||
        payload.user ||
        payload.username ||
        payload.person_name ||
        payload.identity_name ||
        payload.recognized_user ||
        payload.face_name ||
        payload.identity?.current_user ||
        payload.identity?.name ||
        payload.access?.current_user ||
        payload.access?.name ||
        payload.face_identity?.current_user ||
        payload.face_identity?.name;

    const possibleAccess =
        payload.access_level ||
        payload.accessLevel ||
        payload.role ||
        payload.permission ||
        payload.access?.access_level ||
        payload.access?.accessLevel ||
        payload.identity?.access_level ||
        payload.identity?.accessLevel;

    const hasName =
        possibleName &&
        String(possibleName).trim() &&
        String(possibleName).trim().toLowerCase() !== "unknown" &&
        String(possibleName).trim().toLowerCase() !== "unknown person";

    const hasAccess =
        possibleAccess &&
        String(possibleAccess).trim();

    return Boolean(hasName || hasAccess);
}

function extractIdentityPayload(data) {
    if (!data || typeof data !== "object") {
        return null;
    }

    const candidates = [
        data.face_identity,
        data.identity_result,
        data.recognized_identity,
        data.recognized_user,
        data.current_identity,
        data.identity,
        data.access,
        data.user,
        data.face,
        data.person,
        data
    ];

    for (const candidate of candidates) {
        if (candidate && typeof candidate === "object" && hasRealIdentityPayload(candidate)) {
            return candidate;
        }
    }

    return null;
}

function normalizeIdentityPayload(payload) {
    const data = payload && typeof payload === "object" ? payload : {};

    const name =
        data.current_user ||
        data.name ||
        data.user ||
        data.username ||
        data.person_name ||
        data.identity_name ||
        data.recognized_user ||
        data.face_name ||
        data.identity?.current_user ||
        data.identity?.name ||
        data.access?.current_user ||
        data.access?.name ||
        "Unknown";

    const accessLevelRaw =
        data.access_level ||
        data.accessLevel ||
        data.role ||
        data.permission ||
        data.identity?.access_level ||
        data.identity?.accessLevel ||
        data.access?.access_level ||
        data.access?.accessLevel ||
        "limited";

    let privacyMode = data.privacy_mode;

    if (privacyMode === undefined) {
        privacyMode =
            data.privacyMode ??
            data.privacy ??
            data.identity?.privacy_mode ??
            data.identity?.privacyMode ??
            data.access?.privacy_mode ??
            data.access?.privacyMode ??
            true;
    }

    const cleanName = String(name || "Unknown").trim();
    const cleanAccess = cleanLabel(accessLevelRaw);
    const accessLower = cleanAccess.toLowerCase().trim().replaceAll("_", " ");

    const privacyIsOn = !(
        privacyMode === false ||
        String(privacyMode).toLowerCase() === "off" ||
        String(privacyMode).toLowerCase() === "false" ||
        String(privacyMode) === "0"
    );

    const isKnown =
        cleanName &&
        cleanName.toLowerCase() !== "unknown" &&
        cleanName.toLowerCase() !== "unknown person";

    const fullControlFromPayload = Boolean(
        data.fullControl ||
        data.full_control ||
        data.identity?.fullControl ||
        data.identity?.full_control ||
        data.access?.fullControl ||
        data.access?.full_control
    );

    const fullControlFromAccess =
        accessLower === "full control" ||
        accessLower === "full_control";

    const fullControl = Boolean(fullControlFromPayload || fullControlFromAccess);

    return {
        name: isKnown ? cleanName : "Unknown",
        accessLevel: cleanAccess,
        privacyMode: privacyIsOn,
        fullControl: fullControl,
        full_control: fullControl,
        known: Boolean(isKnown),
        lastCheck: new Date().toLocaleTimeString()
    };
}

function updateIdentityUI(identity) {
    if (!identity || typeof identity !== "object") {
        return;
    }

    const identityTopName = document.getElementById("identityTopName");
    const identityTopAccess = document.getElementById("identityTopAccess");
    const identityTopPrivacy = document.getElementById("identityTopPrivacy");

    const identityBlock = document.getElementById("identityBlock");
    const identityAvatar = document.getElementById("identityAvatar");
    const currentUserName = document.getElementById("currentUserName");
    const currentUserStatus = document.getElementById("currentUserStatus");
    const currentAccessLevel = document.getElementById("currentAccessLevel");
    const currentPrivacyMode = document.getElementById("currentPrivacyMode");
    const currentFullControl = document.getElementById("currentFullControl");
    const currentIdentityTime = document.getElementById("currentIdentityTime");
    const identityMessage = document.getElementById("identityMessage");

    const normalizedAccess = String(identity.accessLevel || "limited")
        .toLowerCase()
        .trim()
        .replaceAll("_", " ");

    const isKnown = Boolean(
        identity.known &&
        identity.name &&
        String(identity.name).trim().toLowerCase() !== "unknown" &&
        String(identity.name).trim().toLowerCase() !== "unknown person"
    );

    const privacyMode = Boolean(identity.privacyMode);

    const isFullControl = Boolean(
        identity.fullControl ||
        identity.full_control ||
        normalizedAccess === "full control"
    );

    if (isKnown && typeof addSystemLog === "function") {
        const identityLogKey = `${identity.name}|${identity.accessLevel}`;

        if (identityLogKey !== lastLoggedIdentityEvent) {
            addSystemLog(`Identity recognized: ${identity.name} (${identity.accessLevel}).`, "Identity");
            lastLoggedIdentityEvent = identityLogKey;
        }
    }

    if (isKnown && identity.name !== lastWelcomedIdentityName) {
        lastWelcomedIdentityName = identity.name;

        if (typeof addChatMessage === "function") {
            addChatMessage(
                "assistant",
                `Welcome back, ${identity.name}. Identity verified.`
            );
        }

        if (typeof speakText === "function" && !isMuted) {
            speakText(`Welcome back, ${identity.name}. Identity verified.`);
        }
    }

    if (identityTopName) {
        identityTopName.textContent = isKnown ? identity.name : "Unknown";
    }

    if (identityTopAccess) {
        identityTopAccess.textContent = identity.accessLevel || "limited";
    }

    if (identityTopPrivacy) {
        identityTopPrivacy.textContent = privacyMode ? "On" : "Off";
    }

    if (identityBlock) {
        identityBlock.classList.remove("identity-known", "identity-unknown");
        identityBlock.classList.add(isKnown ? "identity-known" : "identity-unknown");
    }

    if (identityAvatar) {
        identityAvatar.textContent = isKnown
            ? identity.name.charAt(0).toUpperCase()
            : "?";
    }

    if (currentUserName) {
        currentUserName.textContent = isKnown ? identity.name : "Unknown Person";
    }

    if (currentUserStatus) {
        if (isKnown && isFullControl && !privacyMode) {
            currentUserStatus.textContent = "Identity verified - full control";
        } else if (isKnown && !isFullControl && !privacyMode) {
            currentUserStatus.textContent = "Identity verified - limited access";
        } else {
            currentUserStatus.textContent = "Privacy mode active";
        }
    }

    if (currentAccessLevel) {
        currentAccessLevel.textContent = identity.accessLevel || "limited";
    }

    if (currentPrivacyMode) {
        currentPrivacyMode.textContent = privacyMode ? "On" : "Off";
    }

    if (currentFullControl) {
        currentFullControl.textContent = isFullControl && !privacyMode ? "Yes" : "No";
    }

    if (currentIdentityTime) {
        currentIdentityTime.textContent = identity.lastCheck || new Date().toLocaleTimeString();
    }

    if (identityMessage) {
        if (isKnown && isFullControl && !privacyMode) {
            identityMessage.textContent = `Known user detected: ${identity.name}. Access level: full_control.`;
        } else if (isKnown && !isFullControl && !privacyMode) {
            identityMessage.textContent = `Known user detected: ${identity.name}. Access level: ${identity.accessLevel}.`;
        } else {
            identityMessage.textContent = "Unknown person detected. Privacy mode active.";
        }
    }

    lastKnownIdentity = {
        name: isKnown ? identity.name : "",
        accessLevel: identity.accessLevel || "limited",
        privacyMode: privacyMode,
        fullControl: isFullControl,
        lastCheck: identity.lastCheck
    };

    if (isKnown && isFullControl && !privacyMode) {
        updateBrainState("Authorized");
        document.body.classList.add("access-full");
        document.body.classList.remove("access-limited", "access-locked");
    } else if (isKnown && !isFullControl && !privacyMode) {
        updateBrainState("Limited Access");
        document.body.classList.add("access-limited");
        document.body.classList.remove("access-full", "access-locked");
    } else {
        updateBrainState("Access Locked");
        document.body.classList.add("access-locked");
        document.body.classList.remove("access-full", "access-limited");
    }

    currentIdentityPayload = {
        ...identity,
        known: isKnown,
        privacyMode: privacyMode,
        fullControl: isFullControl,
        full_control: isFullControl
    };

    forceSyncPersonIdentity(currentIdentityPayload);

    updateUserManagementButtonVisibility();
    updateDigitalTwinInfo();
    syncIdentityModal();
}

function forceSyncPersonIdentity(identity) {
    if (!identity || typeof identity !== "object") {
        return;
    }

    currentIdentityPayload = {
        ...identity,
        known: Boolean(identity.known),
        privacyMode: Boolean(identity.privacyMode),
        fullControl: Boolean(identity.fullControl || identity.full_control),
        full_control: Boolean(identity.fullControl || identity.full_control)
    };

    if (Array.isArray(digitalTwinObjects)) {
        digitalTwinObjects = digitalTwinObjects.map((obj) => {
            const label = String(obj?.label || "").toLowerCase();

            if (label.includes("person")) {
                return {
                    ...obj,
                    identity: currentIdentityPayload,
                    lastSeen: currentIdentityPayload.lastCheck || new Date().toLocaleTimeString()
                };
            }

            return obj;
        });
    }

    if (
        selectedTwinObject &&
        String(selectedTwinObject.label || "").toLowerCase().includes("person")
    ) {
        selectedTwinObject = {
            ...selectedTwinObject,
            identity: currentIdentityPayload,
            lastSeen: currentIdentityPayload.lastCheck || new Date().toLocaleTimeString()
        };
    }
}

function updateIdentityFromPayload(data) {
    console.log("SARAS updateIdentityFromPayload input:", data);
    const identityPayload = extractIdentityPayload(data);

    if (!identityPayload) {
        return;
    }

    const identity = normalizeIdentityPayload(identityPayload);
    console.log("SARAS normalized identity:", identity);
    const now = Date.now();

    if (!identity.known) {
        identityUnknownStreak += 1;

        const currentName = String(lastKnownIdentity.name || "").trim();

        if (
            currentName &&
            currentName !== "Unknown" &&
            identityUnknownStreak < IDENTITY_UNKNOWN_CONFIRM_COUNT
        ) {
            syncIdentityEverywhere({
                ...lastKnownIdentity,
                name: currentName,
                known: true,
                lastCheck: new Date().toLocaleTimeString()
            });
            return;
        }

        pendingIdentityName = "";
        pendingIdentityCount = 0;

        syncIdentityEverywhere({
            name: "Unknown",
            known: false,
            accessLevel: "limited",
            privacyMode: true,
            fullControl: false,
            full_control: false,
            lastCheck: new Date().toLocaleTimeString()
        });

        return;
    }

    identityUnknownStreak = 0;

    const incomingName = String(identity.name || "").trim();
    const currentName = String(lastKnownIdentity.name || "").trim();

    // First successful recognition should appear immediately.
    if (!currentName || currentName === "Unknown") {
        pendingIdentityName = "";
        pendingIdentityCount = 0;
        lastStableIdentityName = incomingName;
        lastStableIdentityTime = now;
        syncIdentityEverywhere(identity);
        return;
    }

    // Same person: update immediately.
    if (incomingName === currentName) {
        pendingIdentityName = "";
        pendingIdentityCount = 0;
        lastStableIdentityName = incomingName;
        lastStableIdentityTime = now;
        syncIdentityEverywhere(identity);
        return;
    }

    // Different known person: confirm quickly, not slowly.
    if (pendingIdentityName !== incomingName) {
        pendingIdentityName = incomingName;
        pendingIdentityCount = 1;

        // Keep old user visible while confirming the new user.
        syncIdentityEverywhere({
            ...lastKnownIdentity,
            name: currentName,
            known: true,
            lastCheck: new Date().toLocaleTimeString()
        });
        return;
    }

    pendingIdentityCount += 1;

    if (pendingIdentityCount < IDENTITY_SWITCH_CONFIRM_COUNT) {
        syncIdentityEverywhere({
            ...lastKnownIdentity,
            name: currentName,
            known: true,
            lastCheck: new Date().toLocaleTimeString()
        });
        return;
    }

    pendingIdentityName = "";
    pendingIdentityCount = 0;
    lastStableIdentityName = incomingName;
    lastStableIdentityTime = now;

    syncIdentityEverywhere(identity);
}

function syncIdentityEverywhere(identity) {
    if (!identity || typeof identity !== "object") {
        return;
    }

    updateIdentityUI(identity);

    currentIdentityPayload = {
        ...identity,
        known: Boolean(identity.known),
        privacyMode: Boolean(identity.privacyMode),
        fullControl: Boolean(identity.fullControl || identity.full_control),
        full_control: Boolean(identity.fullControl || identity.full_control)
    };

    if (selectedTwinObject && selectedTwinObject.label && selectedTwinObject.label.includes("person")) {
        selectedTwinObject.identity = currentIdentityPayload;
        selectedTwinObject.lastSeen = identity.lastCheck || new Date().toLocaleTimeString();
    }

    if (Array.isArray(digitalTwinObjects)) {
        digitalTwinObjects = digitalTwinObjects.map((obj) => {
            if (obj && obj.label && String(obj.label).includes("person")) {
                return {
                    ...obj,
                    identity: currentIdentityPayload,
                    lastSeen: identity.lastCheck || new Date().toLocaleTimeString()
                };
            }
            return obj;
        });
    }

    updateDigitalTwinInfo();
    drawDigitalTwinMap();
    syncIdentityModal();
}

/* =========================================================
   Snapshot
   ========================================================= */

async function takeSnapshot() {
    try {
        updateLastCommand("Snapshot");
        addChatMessage("assistant", "📸 Capturing snapshot...");

        await ensureCameraReady();

        const frameBlob = await captureCurrentFrameBlob();
        addSnapshotThumbnail(frameBlob);
        await saveSnapshotToVault(frameBlob);

        await uploadCurrentFrame();

        addChatMessage("assistant", "Snapshot captured.");
        addSystemLog("Snapshot captured.", "Snapshot");
    } catch (error) {
        console.error("Snapshot error:", error);
        addChatMessage("assistant", `Snapshot failed: ${error.message}`);
    }
}

function addSnapshotThumbnail(blob) {
    const gallery = document.getElementById("recentGalleryRow");

    if (!gallery || !blob) {
        return;
    }

    const thumbs = Array.from(gallery.querySelectorAll(".shot-thumb img"));

    if (!thumbs.length) {
        return;
    }

    const newUrl = URL.createObjectURL(blob);

    for (let i = thumbs.length - 1; i > 0; i--) {
        if (thumbs[i].dataset.objectUrl) {
            URL.revokeObjectURL(thumbs[i].dataset.objectUrl);
        }

        thumbs[i].src = thumbs[i - 1].src || "";
        thumbs[i].dataset.objectUrl = thumbs[i - 1].dataset.objectUrl || "";

        if (!thumbs[i].src) {
            thumbs[i].removeAttribute("src");
        }
    }

    if (thumbs[0].dataset.objectUrl) {
        URL.revokeObjectURL(thumbs[0].dataset.objectUrl);
    }

    thumbs[0].src = newUrl;
    thumbs[0].dataset.objectUrl = newUrl;
}

function deleteLatestImage() {
    clearAllSnapshots();
    addChatMessage("assistant", "All local snapshots removed.");
}

function clearAllSnapshots() {
    localStorage.removeItem(SNAPSHOT_STORAGE_KEY);

    const gallery = document.getElementById("recentGalleryRow");

    if (!gallery) {
        return;
    }

    const thumbs = Array.from(gallery.querySelectorAll(".shot-thumb img"));

    thumbs.forEach((img) => {
        if (img.dataset.objectUrl) {
            URL.revokeObjectURL(img.dataset.objectUrl);
        }

        img.removeAttribute("src");
        img.removeAttribute("data-object-url");
        img.alt = "";

        if (img.parentElement) {
            img.parentElement.classList.remove("active");
        }
    });
}

/* =========================================================
   Voice
   ========================================================= */

function setupSpeechRecognition() {
    const SpeechRecognition =
        window.SpeechRecognition ||
        window.webkitSpeechRecognition;

    if (!SpeechRecognition) {
        speechRecognitionSupported = false;
        console.warn("Speech Recognition is not supported in this browser.");
        return;
    }

    speechRecognitionSupported = true;

    speechRecognition = new SpeechRecognition();
    speechRecognition.lang = "en-US";
    speechRecognition.continuous = false;
    speechRecognition.interimResults = false;
    speechRecognition.maxAlternatives = 1;

    speechRecognition.onstart = () => {
        isListening = true;
        updateAudioStatus();
        updateBrainState("Listening");
        addChatMessage("assistant", "Listening... speak now.");
    };

    speechRecognition.onresult = (event) => {
        let transcript = "";

        for (let i = event.resultIndex; i < event.results.length; i++) {
            transcript += event.results[i][0].transcript;
        }

        transcript = transcript.trim();

        if (transcript) {
            addChatMessage("assistant", `I heard: ${transcript}`);
            sendTextMessage(transcript);
        }
    };

    speechRecognition.onerror = (event) => {
        console.error("Speech recognition error:", event.error);

        isListening = false;
        updateAudioStatus();

        let message = "Voice recognition failed.";

        if (event.error === "not-allowed") {
            message = "Microphone permission denied. Please allow microphone access in Chrome.";
        } else if (event.error === "no-speech") {
            message = "I did not hear anything. Try speaking again.";
        } else if (event.error === "audio-capture") {
            message = "No microphone was detected.";
        } else if (event.error) {
            message = `Voice recognition error: ${event.error}`;
        }

        addChatMessage("assistant", message);
        updateBrainState("Idle");
    };

    speechRecognition.onend = () => {
        isListening = false;
        updateAudioStatus();

        const brainStateValue = document.getElementById("brainStateValue");

        if (brainStateValue && brainStateValue.textContent === "Listening") {
            updateBrainState("Idle");
        }
    };
}

function engageVoice() {
    if (!speechRecognitionSupported || !speechRecognition) {
        addChatMessage(
            "assistant",
            "Voice input is not supported in this browser. Please use Google Chrome."
        );
        return;
    }

    if (isListening) {
        stopVoiceListening();
        return;
    }

    startVoiceListening();
}

function startVoiceListening() {
    if (!speechRecognition) {
        addChatMessage("assistant", "Voice recognition is not ready.");
        return;
    }

    try {
        if ("speechSynthesis" in window) {
            window.speechSynthesis.cancel();
        }

        speechRecognition.start();
    } catch (error) {
        console.error("Speech recognition start error:", error);
        addChatMessage("assistant", "Voice recognition is already running. Please try again.");
    }
}

function stopVoiceListening() {
    if (!speechRecognition) {
        return;
    }

    try {
        speechRecognition.stop();
    } catch (error) {
        console.warn("Speech recognition stop warning:", error);
    }

    isListening = false;
    updateAudioStatus();
    updateBrainState("Idle");
    addChatMessage("assistant", "Voice listening stopped.");
}

function updateAudioStatus() {
    const audioStatusValue = document.getElementById("audioStatusValue");

    if (!audioStatusValue) {
        return;
    }

    if (isListening) {
        audioStatusValue.textContent = "Listening";
    } else {
        audioStatusValue.textContent = isMuted ? "Muted" : "Active";
    }

    const voiceBtn = document.getElementById("voiceInputBtn");
    if (voiceBtn) {
        if (isListening) {
            voiceBtn.classList.add("listening");
        } else {
            voiceBtn.classList.remove("listening");
        }
    }
}

function togglePhoneMute() {
    isMuted = !isMuted;

    if ("speechSynthesis" in window) {
        window.speechSynthesis.cancel();
    }

    updateAudioStatus();

    addChatMessage(
        "assistant",
        isMuted ? "Voice playback muted." : "Voice playback activated."
    );
}

function speakText(text) {
    if (!text || typeof text !== "string") {
        return Promise.resolve();
    }

    if (isMuted) {
        return Promise.resolve();
    }

    if (!("speechSynthesis" in window)) {
        console.warn("Text to speech is not supported in this browser.");
        return Promise.resolve();
    }

    window.speechSynthesis.cancel();

    return new Promise((resolve) => {
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.lang = "en-US";
        utterance.rate = 0.88;
        utterance.pitch = 1;
        utterance.volume = 1;
        utterance.onend = () => resolve();
        utterance.onerror = () => resolve();
        window.speechSynthesis.speak(utterance);
    });
}

/* =========================================================
   Camera Mirror / Fullscreen
   ========================================================= */

function toggleCameraMirror() {
    cameraMirrorEnabled = !cameraMirrorEnabled;
    updateCameraMirrorView();

    addChatMessage(
        "assistant",
        cameraMirrorEnabled
            ? "Camera mirror mode enabled."
            : "Camera mirror mode disabled."
    );
}

function updateCameraMirrorView() {
    const cameraWrap = document.getElementById("cameraWrap");
    const mirrorBtn = document.getElementById("mirrorBtn");

    if (cameraWrap) {
        cameraWrap.classList.toggle("mirror-mode", cameraMirrorEnabled);
    }

    if (mirrorBtn) {
        mirrorBtn.classList.toggle("active", cameraMirrorEnabled);
    }
}

function toggleFullscreenCamera() {
    const cameraWrap = document.getElementById("cameraWrap");

    if (!cameraWrap) {
        return;
    }

    cameraWrap.classList.toggle("fullscreen");

    setTimeout(() => {
        prepareOverlayCanvasSize();

        if (liveBoxesEnabled && lastDetections.length > 0) {
            drawLiveBoxes(lastDetections);
        }
    }, 100);
}

/* =========================================================
   Live Boxes
   ========================================================= */

async function toggleLiveBoxes() {
    liveBoxesEnabled = !liveBoxesEnabled;
    window.liveBoxesEnabled = liveBoxesEnabled;

    updateLiveBoxesVisual();

    if (liveBoxesEnabled) {
        try {
            const cameraVideo = document.getElementById("cameraVideo");

            if (!cameraStream || !cameraVideo || cameraVideo.readyState < 2) {
                addChatMessage("assistant", "Starting camera first so Live Boxes can work...");
                await startBrowserCamera();
            }

            prepareOverlayCanvasSize();
            clearLiveBoxesOverlay();
            startLiveBoxesLoop();

            setTimeout(() => {
                runLiveBoxScan();
            }, 300);

            addChatMessage(
                "assistant",
                "Live boxes enabled. Object boxes will update automatically."
            );

            if (typeof addSystemLog === "function") {
                addSystemLog("Live boxes enabled.", "Vision");
            }
        } catch (error) {
            console.error("Live boxes start error:", error);

            liveBoxesEnabled = false;
            window.liveBoxesEnabled = false;
            updateLiveBoxesVisual();
            clearLiveBoxesOverlay();

            addChatMessage("assistant", `Live boxes failed: ${error.message}`);
        }
    } else {
        stopLiveBoxesLoop();
        clearLiveBoxesOverlay();

        addChatMessage("assistant", "Live boxes disabled.");

        if (typeof addSystemLog === "function") {
            addSystemLog("Live boxes disabled.", "Vision");
        }
    }
}

function startLiveBoxesLoop() {
    stopLiveBoxesLoop();

    runLiveBoxScan();

    liveBoxesLoopId = setInterval(() => {
        runLiveBoxScan();
    }, LIVE_BOX_INTERVAL_MS);
}

function stopLiveBoxesLoop() {
    if (liveBoxesLoopId) {
        clearInterval(liveBoxesLoopId);
        liveBoxesLoopId = null;
    }

    liveBoxesIsScanning = false;
}

async function runLiveBoxScan() {
    if (!liveBoxesEnabled || liveBoxesIsScanning) {
        return;
    }

    const cameraVideo = document.getElementById("cameraVideo");

    if (!cameraStream || !cameraVideo || cameraVideo.readyState < 2) {
        return;
    }

    try {
        if (cameraRequestBusy) {
            return;
        }

        cameraRequestBusy = true;
        liveBoxesIsScanning = true;

        const scanStartedAt = performance.now();

        await uploadCurrentFrame();

        const data = await sendCommandToBackend("what do you see");

        recordAnalysisLatency(performance.now() - scanStartedAt);

        handleBackendPayload(data);

        const detections = extractDetectionsFromPayload(data);

        // console.log("SARAS Live Boxes detections:", detections);

        const cameraVideo = document.getElementById("cameraVideo");
        const videoWidth = cameraVideo?.videoWidth || 960;
        const videoHeight = cameraVideo?.videoHeight || 540;
        const safeDetections = filterSafeLiveBoxes(detections, videoWidth, videoHeight);

        if (Array.isArray(safeDetections) && safeDetections.length > 0) {
            lastDetections = safeDetections;
            updateObjectsCount(safeDetections.length);
            prepareOverlayCanvasSize();
            drawLiveBoxes(safeDetections);
        } else {
            lastDetections = [];
            updateObjectsCount(0);
            clearLiveBoxesOverlay();
        }
    } catch (error) {
        console.error("Live boxes scan error:", error);
    } finally {
        liveBoxesIsScanning = false;
        cameraRequestBusy = false;
    }
}

function updateLiveBoxesVisual() {
    const toggleVisual = document.getElementById("liveToggleVisual");

    if (!toggleVisual) {
        return;
    }

    if (liveBoxesEnabled) {
        toggleVisual.classList.remove("toggle-off");
        toggleVisual.classList.add("toggle-on");
    } else {
        toggleVisual.classList.remove("toggle-on");
        toggleVisual.classList.add("toggle-off");
    }
}

function clearLiveBoxesOverlay() {
    const overlayCanvas = document.getElementById("overlayCanvas");

    if (!overlayCanvas) {
        return;
    }

    const context = overlayCanvas.getContext("2d");

    if (!context) {
        return;
    }

    context.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

    lastValidPersonBox = null;
    lastValidPersonBoxTime = 0;

    safeLastPersonDetection = null;
    safeLastPersonBox = null;
    safeLastPersonTime = 0;
}

function prepareOverlayCanvasSize() {
    const cameraVideo = document.getElementById("cameraVideo");
    const overlayCanvas = document.getElementById("overlayCanvas");

    if (!cameraVideo || !overlayCanvas) {
        return;
    }

    const displayWidth = cameraVideo.clientWidth || cameraVideo.videoWidth || 960;
    const displayHeight = cameraVideo.clientHeight || cameraVideo.videoHeight || 540;

    if (overlayCanvas.width !== displayWidth) {
        overlayCanvas.width = displayWidth;
    }

    if (overlayCanvas.height !== displayHeight) {
        overlayCanvas.height = displayHeight;
    }
}

function drawLiveBoxes(detections) {
    const overlayCanvas = document.getElementById("overlayCanvas");
    const cameraVideo = document.getElementById("cameraVideo");

    if (!overlayCanvas || !cameraVideo) {
        return;
    }

    prepareOverlayCanvasSize();

    const context = overlayCanvas.getContext("2d");

    if (!context) {
        return;
    }

    context.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

    if (!liveBoxesEnabled) {
        return;
    }

    if (!Array.isArray(detections) || detections.length === 0) {
        clearLiveBoxesOverlay();
        return;
    }

    const videoWidth = cameraVideo.videoWidth || 960;
    const videoHeight = cameraVideo.videoHeight || 540;

    detections.forEach((det) => {
        let box = normalizeDetectionBox(det, videoWidth, videoHeight);

        const label = det.label || det.name || det.class_name || "object";

        box = stabilizePersonBox(box, label, videoWidth, videoHeight);

        if (!box) {
            return;
        }

        const scaleX = overlayCanvas.width / videoWidth;
        const scaleY = overlayCanvas.height / videoHeight;

        let x = box.x * scaleX;
        const y = box.y * scaleY;
        const width = box.width * scaleX;
        const height = box.height * scaleY;

        if (cameraMirrorEnabled) {
            x = overlayCanvas.width - x - width;
        }

        const confidence = det.confidence !== undefined
            ? Number(det.confidence).toFixed(2)
            : "";

        context.lineWidth = 3;
        context.strokeStyle = "#22d3ee";
        context.fillStyle = "rgba(34, 211, 238, 0.13)";

        context.strokeRect(x, y, width, height);
        context.fillRect(x, y, width, height);

        const text = confidence ? `${label} ${confidence}` : label;

        context.font = "bold 14px Inter, system-ui, sans-serif";

        const textWidth = context.measureText(text).width;
        const labelHeight = 26;
        const labelY = Math.max(0, y - labelHeight);

        context.fillStyle = "rgba(2, 8, 23, 0.92)";
        context.fillRect(x, labelY, textWidth + 18, labelHeight);

        context.fillStyle = "#e0f2fe";
        context.fillText(text, x + 9, labelY + 18);
    });
}

function stabilizePersonBox(box, label, videoWidth, videoHeight) {
    const text = String(label || "").toLowerCase();

    if (!text.includes("person") || !box) {
        return box;
    }

    const now = Date.now();

    const centerX = box.x + box.width / 2;
    const centerY = box.y + box.height / 2;

    // Reject impossible or very tiny boxes.
    if (
        box.width <= 0 ||
        box.height <= 0 ||
        box.width < videoWidth * 0.10 ||
        box.height < videoHeight * 0.10
    ) {
        if (lastValidPersonBox && now - lastValidPersonBoxTime < PERSON_BOX_KEEP_MS) {
            return lastValidPersonBox;
        }
        return null;
    }

    // If the new person box suddenly jumps far away, keep the previous good box.
    if (lastValidPersonBox && now - lastValidPersonBoxTime < PERSON_BOX_KEEP_MS) {
        const oldCenterX = lastValidPersonBox.x + lastValidPersonBox.width / 2;
        const oldCenterY = lastValidPersonBox.y + lastValidPersonBox.height / 2;

        const dx = Math.abs(centerX - oldCenterX) / videoWidth;
        const dy = Math.abs(centerY - oldCenterY) / videoHeight;

        if (dx > PERSON_BOX_JUMP_LIMIT || dy > PERSON_BOX_JUMP_LIMIT) {
            return lastValidPersonBox;
        }
    }

    lastValidPersonBox = box;
    lastValidPersonBoxTime = now;

    return box;
}

function getDetectionConfidence(det) {
    return Number(det.confidence ?? det.score ?? det.probability ?? 0);
}

function getDetectionLabel(det) {
    return String(det.label || det.name || det.class_name || det.class || "object").toLowerCase();
}

function filterSafeLiveBoxes(detections, videoWidth, videoHeight) {
    if (!Array.isArray(detections)) {
        return [];
    }

    const now = Date.now();

    const safeNonPersons = detections.filter((det) => {
        const label = getDetectionLabel(det);
        const box = normalizeDetectionBox(det, videoWidth, videoHeight);

        if (!box) {
            return false;
        }

        if (label.includes("person")) {
            return false;
        }

        // Keep non-person detections, but remove impossible boxes.
        return (
            box.width > videoWidth * 0.04 &&
            box.height > videoHeight * 0.04 &&
            box.x >= -videoWidth * 0.05 &&
            box.y >= -videoHeight * 0.05 &&
            box.x + box.width <= videoWidth * 1.05 &&
            box.y + box.height <= videoHeight * 1.05
        );
    });

    const personCandidates = detections
        .filter((det) => {
            const label = getDetectionLabel(det);
            const confidence = getDetectionConfidence(det);
            const box = normalizeDetectionBox(det, videoWidth, videoHeight);

            if (!label.includes("person") || !box) {
                return false;
            }

            if (confidence < SAFE_PERSON_MIN_CONFIDENCE) {
                return false;
            }

            if (
                box.width < videoWidth * SAFE_PERSON_MIN_WIDTH_RATIO ||
                box.height < videoHeight * SAFE_PERSON_MIN_HEIGHT_RATIO
            ) {
                return false;
            }

            if (
                box.x < -videoWidth * 0.05 ||
                box.y < -videoHeight * 0.05 ||
                box.x + box.width > videoWidth * 1.05 ||
                box.y + box.height > videoHeight * 1.05
            ) {
                return false;
            }

            return true;
        })
        .sort((a, b) => getDetectionConfidence(b) - getDetectionConfidence(a));

    const bestPersons = personCandidates.slice(0, 2);
    const primaryPerson = bestPersons[0] || null;

    if (!primaryPerson) {
        if (safeLastPersonDetection && now - safeLastPersonTime < SAFE_PERSON_KEEP_MS) {
            return [safeLastPersonDetection, ...safeNonPersons];
        }

        safeLastPersonDetection = null;
        safeLastPersonBox = null;
        return safeNonPersons;
    }

    const newBox = normalizeDetectionBox(primaryPerson, videoWidth, videoHeight);

    // Apply jump guard only to the primary (highest confidence) person.
    if (safeLastPersonBox && now - safeLastPersonTime < SAFE_PERSON_KEEP_MS) {
        const newCenterX = newBox.x + newBox.width / 2;
        const newCenterY = newBox.y + newBox.height / 2;
        const oldCenterX = safeLastPersonBox.x + safeLastPersonBox.width / 2;
        const oldCenterY = safeLastPersonBox.y + safeLastPersonBox.height / 2;

        const dx = Math.abs(newCenterX - oldCenterX) / videoWidth;
        const dy = Math.abs(newCenterY - oldCenterY) / videoHeight;

        if (dx > SAFE_PERSON_MAX_JUMP_RATIO || dy > SAFE_PERSON_MAX_JUMP_RATIO) {
            return [safeLastPersonDetection, ...safeNonPersons];
        }
    }

    safeLastPersonDetection = primaryPerson;
    safeLastPersonBox = newBox;
    safeLastPersonTime = now;

    return [...bestPersons, ...safeNonPersons];
}

function normalizeDetectionBox(det, videoWidth, videoHeight) {
    if (!det || typeof det !== "object") {
        return null;
    }

    if (Array.isArray(det.box) && det.box.length >= 4) {
        const a = Number(det.box[0]);
        const b = Number(det.box[1]);
        const c = Number(det.box[2]);
        const d = Number(det.box[3]);

        if (c > a && d > b) {
            return {
                x: a,
                y: b,
                width: c - a,
                height: d - b
            };
        }

        return {
            x: a,
            y: b,
            width: c,
            height: d
        };
    }

    if (Array.isArray(det.bbox) && det.bbox.length >= 4) {
        const x1 = Number(det.bbox[0]);
        const y1 = Number(det.bbox[1]);
        const x2 = Number(det.bbox[2]);
        const y2 = Number(det.bbox[3]);

        return {
            x: x1,
            y: y1,
            width: Math.max(0, x2 - x1),
            height: Math.max(0, y2 - y1)
        };
    }

    if (
        det.x !== undefined &&
        det.y !== undefined &&
        det.width !== undefined &&
        det.height !== undefined
    ) {
        return {
            x: Number(det.x),
            y: Number(det.y),
            width: Number(det.width),
            height: Number(det.height)
        };
    }

    if (
        det.x1 !== undefined &&
        det.y1 !== undefined &&
        det.x2 !== undefined &&
        det.y2 !== undefined
    ) {
        const x1 = Number(det.x1);
        const y1 = Number(det.y1);
        const x2 = Number(det.x2);
        const y2 = Number(det.y2);

        return {
            x: x1,
            y: y1,
            width: Math.max(0, x2 - x1),
            height: Math.max(0, y2 - y1)
        };
    }

    if (det.position && typeof det.position === "string") {
        return approximateBoxFromPosition(det.position, videoWidth, videoHeight);
    }

    return null;
}

function approximateBoxFromPosition(position, videoWidth, videoHeight) {
    const text = String(position || "").toLowerCase();

    const boxWidth = videoWidth * 0.28;
    const boxHeight = videoHeight * 0.34;

    let x = (videoWidth - boxWidth) / 2;
    let y = (videoHeight - boxHeight) / 2;

    if (text.includes("left")) {
        x = videoWidth * 0.12;
    }

    if (text.includes("right")) {
        x = videoWidth * 0.60;
    }

    if (text.includes("upper")) {
        y = videoHeight * 0.12;
    }

    if (text.includes("lower")) {
        y = videoHeight * 0.58;
    }

    return {
        x,
        y,
        width: boxWidth,
        height: boxHeight
    };
}

/* =========================================================
   Demo Mode
   ========================================================= */

function wait(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
}

function setDemoButtonState(isRunning) {
    const demoButton = document.querySelector(".demo-btn");

    if (!demoButton) {
        return;
    }

    demoButton.classList.toggle("demo-running", isRunning);
    demoButton.disabled = isRunning;
    demoButton.textContent = isRunning ? "⏳ Demo Running..." : "🚀 Demo Mode";
}

async function startDemoMode() {
    if (demoModeIsRunning) {
        return;
    }

    demoModeIsRunning = true;
    setDemoButtonState(true);

    try {
        updateBrainState("Demo Mode");
        updateLastCommand("Demo Mode");

        addChatMessage("assistant", "Demo Mode started. I will activate vision, live boxes, analysis, and the 2D Digital Twin.");

        await startBrowserCamera();
        await wait(700);

        if (!liveBoxesEnabled) {
            toggleLiveBoxes();
            await wait(1200);
        }

        await uploadCurrentFrame();

        const data = await sendCommandToBackend("what do you see");

        handleBackendPayload(data);

        const reply = getReplyFromPayload(data, "Demo scene analysis completed.");
        addChatMessage("assistant", reply);

        await wait(500);

        await takeSnapshot();

        updateBrainState("Demo Complete");
        addChatMessage("assistant", "Demo Mode completed successfully. SARAS is ready.");

    } catch (error) {
        console.error("Demo Mode error:", error);
        updateBrainState("Demo Error");
        addChatMessage("assistant", `Demo Mode failed: ${error.message}`);
    } finally {
        demoModeIsRunning = false;
        setDemoButtonState(false);
    }
}

async function runDemoMode() {
    await startDemoMode();
}

/* =========================================================
   Logout
   ========================================================= */

async function logoutIdentity() {
    try {
        lastWelcomedIdentityName = "";
        lastLoggedIdentityEvent = "";
        stopLiveBoxesLoop();
        stopIdentityLoop();

        liveBoxesEnabled = false;
        window.liveBoxesEnabled = false;
        updateLiveBoxesVisual();
        clearLiveBoxesOverlay();

        updateIdentityUI({
            name: "Unknown",
            known: false,
            accessLevel: "limited",
            privacyMode: true,
            fullControl: false,
            full_control: false,
            lastCheck: new Date().toLocaleTimeString()
        });

        updateBrainState("Idle");
        updateLastCommand("Logout");

        try {
            await fetch("/logout", {
                method: "POST",
                headers: {
                    "Accept": "application/json"
                }
            });
        } catch (fetchError) {
            console.warn("Logout endpoint warning:", fetchError);
        }

        addChatMessage("assistant", "Logged out. Privacy mode is now active.");

        setTimeout(() => {
            window.location.href = "/login";
        }, 500);
    } catch (error) {
        console.error("Logout error:", error);
        addChatMessage("assistant", `Logout failed: ${error.message}`);
    }
}

/* =========================================================
   Fast Identity Loop
========================================================= */

function stopIdentityLoop() {
    try {
        if (typeof identityLoopId !== "undefined" && identityLoopId) {
            clearInterval(identityLoopId);
            identityLoopId = null;
        }

        if (typeof identityLoopRunning !== "undefined") {
            identityLoopRunning = false;
        }

        console.log("Identity loop stopped.");
        return true;
    } catch (error) {
        console.warn("stopIdentityLoop error:", error);
        return false;
    }
}

window.stopIdentityLoop = stopIdentityLoop;

function startIdentityLoop() {
    stopIdentityLoop();

    const runLoopOnce = async () => {
        if (identityLoopRunning) {
            return;
        }

        identityLoopRunning = true;

        try {
            await runIdentityCheck();
        } catch (error) {
            console.warn("Identity loop error:", error);
        } finally {
            identityLoopRunning = false;
        }
    };

    setTimeout(runLoopOnce, 150);

    identityLoopId = setInterval(runLoopOnce, IDENTITY_INTERVAL_MS);
}
function handleStableIdentityUpdate(payload) {
    try {
        if (!payload || typeof payload !== "object") {
            return;
        }

        if (typeof updateIdentityFromPayload === "function") {
            updateIdentityFromPayload(payload);
            return;
        }

        if (typeof handleBackendPayload === "function") {
            handleBackendPayload(payload);
            return;
        }

        console.warn("No identity update handler found.");
    } catch (error) {
        console.warn("handleStableIdentityUpdate error:", error);
    }
}

window.handleStableIdentityUpdate = handleStableIdentityUpdate;

function fetchWithTimeout(url, options = {}, timeoutMs = 4500) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);

    return fetch(url, {
        ...options,
        signal: controller.signal
    }).finally(() => {
        clearTimeout(timer);
    });
}

async function runIdentityCheck() {
    const now = Date.now();

    if (now - lastIdentityRequestTime < IDENTITY_MIN_GAP_MS) {
        return;
    }

    lastIdentityRequestTime = now;

    const cameraVideo = document.getElementById("cameraVideo");

    if (!cameraVideo || !cameraVideo.srcObject || cameraVideo.readyState < 2) {
        return;
    }

    const captureCanvas = document.getElementById("captureCanvas");

    if (!captureCanvas) {
        return;
    }

    const sourceWidth = cameraVideo.videoWidth || 640;
    const sourceHeight = cameraVideo.videoHeight || 360;

    if (!sourceWidth || !sourceHeight) {
        return;
    }

    const targetWidth = 420;
    const targetHeight = Math.round((sourceHeight / sourceWidth) * targetWidth);

    captureCanvas.width = targetWidth;
    captureCanvas.height = targetHeight;

    const ctx = captureCanvas.getContext("2d");

    if (!ctx) {
        return;
    }

    ctx.drawImage(cameraVideo, 0, 0, targetWidth, targetHeight);

    const blob = await new Promise((resolve) => {
        captureCanvas.toBlob(resolve, "image/jpeg", 0.72);
    });

    if (!blob) {
        return;
    }

    const formData = new FormData();
    formData.append("frame", blob, `dashboard_identity_${Date.now()}.jpg`);
    formData.append("source", "identity_loop");
    formData.append("timestamp", String(Date.now()));

    try {
        const uploadResponse = await fetchWithTimeout("/upload_frame", {
            method: "POST",
            body: formData,
            cache: "no-store"
        }, IDENTITY_REQUEST_TIMEOUT_MS);

        if (!uploadResponse.ok) {
            identityFailCount += 1;
            console.warn("Identity frame upload failed:", uploadResponse.status);
            return;
        }

        const response = await fetchWithTimeout(`/login_recognize?t=${Date.now()}`, {
            method: "POST",
            headers: {
                "Accept": "application/json",
                "Cache-Control": "no-store"
            },
            cache: "no-store"
        }, IDENTITY_REQUEST_TIMEOUT_MS);

        if (!response.ok) {
            identityFailCount += 1;
            console.warn("Fast identity recognition failed:", response.status);
            return;
        }

        const data = await response.json();
        console.log("SARAS /login_recognize response:", data);

        if (!data || typeof data !== "object") {
            identityFailCount += 1;
            return;
        }

        identityFailCount = 0;
        lastIdentitySuccessTime = Date.now();

        handleStableIdentityUpdate(data);
    } catch (error) {
        identityFailCount += 1;
        console.warn("runIdentityCheck error:", error);
    } finally {
        if (identityFailCount >= IDENTITY_MAX_FAILS_BEFORE_REFRESH) {
            console.warn("Identity loop had repeated failures. Restarting identity loop only.");
            identityFailCount = 0;
            stopIdentityLoop();

            setTimeout(() => {
                startIdentityLoop();
            }, 1200);
        }
    }
}

/* =========================================================
   Snapshot Vault (localStorage)
   ========================================================= */

function blobToDataUrl(blob) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();

        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error("Could not read snapshot file."));

        reader.readAsDataURL(blob);
    });
}

async function saveSnapshotToVault(blob) {
    if (!blob) {
        return;
    }

    const dataUrl = await blobToDataUrl(blob);
    const saved = getSavedSnapshots();

    saved.unshift({
        src: dataUrl,
        createdAt: new Date().toLocaleString()
    });

    const limited = saved.slice(0, MAX_SAVED_SNAPSHOTS);

    localStorage.setItem(SNAPSHOT_STORAGE_KEY, JSON.stringify(limited));
    renderSnapshotVault(limited);
}

function getSavedSnapshots() {
    try {
        const raw = localStorage.getItem(SNAPSHOT_STORAGE_KEY);

        if (!raw) {
            return [];
        }

        const parsed = JSON.parse(raw);

        return Array.isArray(parsed) ? parsed : [];
    } catch (error) {
        console.warn("Could not load saved snapshots:", error);
        return [];
    }
}

function loadSavedSnapshots() {
    renderSnapshotVault(getSavedSnapshots());
}

function renderSnapshotVault(snapshots) {
    const gallery = document.getElementById("recentGalleryRow");

    if (!gallery) {
        return;
    }

    const thumbs = Array.from(gallery.querySelectorAll(".shot-thumb img"));

    thumbs.forEach((img, index) => {
        const item = snapshots[index];

        if (item && item.src) {
            img.src = item.src;
            img.alt = item.createdAt || "SARAS snapshot";
            img.title = item.createdAt || "";

            if (img.parentElement) {
                img.parentElement.classList.add("active");
            }
        } else {
            img.removeAttribute("src");
            img.alt = "";
            img.title = "";

            if (img.parentElement) {
                img.parentElement.classList.remove("active");
            }
        }
    });
}

/* =========================================================
   Chat UI
   ========================================================= */

function addChatMessage(role, text) {
    const chatMessages = document.getElementById("chatMessages");
    const chatEmpty = document.getElementById("chatEmpty");

    if (!chatMessages) {
        return;
    }

    if (chatEmpty) {
        chatEmpty.style.display = "none";
    }

    const message = document.createElement("div");
    message.className = `chat-message ${role}`;
    message.textContent = text;

    chatMessages.appendChild(message);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    if (role === "assistant" && !isMuted) {
        const blockedMessages = [
            "Listening... speak now.",
            "I heard:",
            "Voice listening stopped.",
            "Voice playback muted.",
            "Voice playback activated.",
            "Identity status refreshed.",
            "Identity status refreshed from live camera."
        ];

        const shouldSkipVoice = blockedMessages.some((blocked) =>
            String(text).startsWith(blocked)
        );

        if (!shouldSkipVoice) {
            speakText(text);
        }
    }
}

function clearChatWindow() {
    const chatMessages = document.getElementById("chatMessages");

    if (!chatMessages) {
        return;
    }

    chatMessages.innerHTML = `
        <div class="chat-empty" id="chatEmpty">
            No messages yet. Start talking or type a message.
        </div>
    `;
}
/* =========================================================
   User Management Access
   ========================================================= */

function openUserManagementPage() {
    const accessLevel =
        lastKnownIdentity?.accessLevel ||
        currentIdentityPayload?.accessLevel ||
        "limited";

    const normalizedAccess = String(accessLevel)
        .toLowerCase()
        .trim()
        .replaceAll("_", " ");

    const isFullControl = normalizedAccess === "full control";

    if (!isFullControl) {
        addChatMessage(
            "assistant",
            "User Management is available only for full control users."
        );
        return;
    }

    window.location.href = "/identity";
}

function updateUserManagementButtonVisibility() {
    const userManagementBtn = document.getElementById("userManagementBtn");

    if (!userManagementBtn) {
        return;
    }

    const accessLevel =
        lastKnownIdentity?.accessLevel ||
        currentIdentityPayload?.accessLevel ||
        "limited";

    const normalizedAccess = String(accessLevel)
        .toLowerCase()
        .trim()
        .replaceAll("_", " ");

    const isFullControl = normalizedAccess === "full control";

    userManagementBtn.style.display = isFullControl ? "inline-flex" : "none";
}
/* =========================================================
   Identity Modal
   ========================================================= */

function openIdentityModal() {
    syncIdentityModal();

    const overlay = document.getElementById("identityModalOverlay");

    if (overlay) {
        overlay.classList.add("active");
    }
}

function closeIdentityModal(event = null) {
    if (event && event.target && event.target.id !== "identityModalOverlay") {
        return;
    }

    const overlay = document.getElementById("identityModalOverlay");

    if (overlay) {
        overlay.classList.remove("active");
    }
}

function syncIdentityModal() {
    const identity = currentIdentityPayload || lastKnownIdentity || {};

    const name = identity.name || lastKnownIdentity.name || "Unknown";
    const accessLevel = identity.accessLevel || lastKnownIdentity.accessLevel || "limited";
    const privacyMode = Boolean(identity.privacyMode ?? lastKnownIdentity.privacyMode ?? true);
    const fullControl = Boolean(identity.fullControl || identity.full_control || lastKnownIdentity.fullControl);
    const known = Boolean(identity.known && name && name !== "Unknown");

    const modalAvatar = document.getElementById("modalIdentityAvatar");
    const modalName = document.getElementById("modalCurrentUserName");
    const modalStatus = document.getElementById("modalCurrentUserStatus");
    const modalAccess = document.getElementById("modalCurrentAccessLevel");
    const modalPrivacy = document.getElementById("modalCurrentPrivacyMode");
    const modalFull = document.getElementById("modalCurrentFullControl");
    const modalTime = document.getElementById("modalCurrentIdentityTime");
    const modalMessage = document.getElementById("modalIdentityMessage");

    if (modalAvatar) {
        modalAvatar.textContent = known ? String(name).charAt(0).toUpperCase() : "?";
    }

    if (modalName) {
        modalName.textContent = known ? name : "Unknown Person";
    }

    if (modalStatus) {
        if (known && fullControl && !privacyMode) {
            modalStatus.textContent = "Identity verified - full control";
        } else if (known && !fullControl && !privacyMode) {
            modalStatus.textContent = "Identity verified - limited access";
        } else {
            modalStatus.textContent = "Privacy mode active";
        }
    }

    if (modalAccess) {
        modalAccess.textContent = accessLevel;
    }

    if (modalPrivacy) {
        modalPrivacy.textContent = privacyMode ? "On" : "Off";
    }

    if (modalFull) {
        modalFull.textContent = fullControl && !privacyMode ? "Yes" : "No";
    }

    if (modalTime) {
        modalTime.textContent =
            identity.lastCheck ||
            lastKnownIdentity.lastCheck ||
            new Date().toLocaleTimeString();
    }

    if (modalMessage) {
        if (known && fullControl && !privacyMode) {
            modalMessage.textContent = `Known user detected: ${name}. Full control is active.`;
        } else if (known && !fullControl && !privacyMode) {
            modalMessage.textContent = `Known user detected: ${name}. Limited access is active.`;
        } else {
            modalMessage.textContent = "Unknown person detected. Privacy mode active.";
        }
    }
}
/* =========================================================
   Unified App Modals
   ========================================================= */

let sarasActivityLogs = [
    {
        type: "System",
        message: "SARAS dashboard initialized.",
        time: new Date().toLocaleTimeString()
    }
];

function openAppModal(modalId) {
    syncAllModalData();

    const modal = document.getElementById(modalId);

    if (modal) {
        modal.classList.add("active");
    }
}

function closeAppModal(modalId, event = null) {
    if (event && event.target && event.target.id !== modalId) {
        return;
    }

    const modal = document.getElementById(modalId);

    if (modal) {
        modal.classList.remove("active");
    }
}

function syncAllModalData() {
    syncBrainModal();
    syncMemoryModal();
    syncSnapshotModal();
    syncHealthModal();
    renderSystemLogs();
}

function syncBrainModal() {
    copyText("brainStateValue", "modalBrainStateValue");
    copyText("lastCommandValue", "modalLastCommandValue");
    copyText("brainUpdateValue", "modalBrainUpdateValue");
}

function syncMemoryModal() {
    copyText("memSceneSummary", "modalMemSceneSummary");
    copyText("memMainObject", "modalMemMainObject");
    copyText("memDetectedObjects", "modalMemDetectedObjects");
    copyText("memAnalysisTime", "modalMemAnalysisTime");
}

function syncSnapshotModal() {
    const sourceImages = Array.from(document.querySelectorAll("#recentGalleryRow .shot-thumb img"));
    const targetImages = Array.from(document.querySelectorAll("#snapshotModalGrid .snapshot-modal-thumb img"));

    targetImages.forEach((img, index) => {
        const source = sourceImages[index];

        if (source && source.getAttribute("src")) {
            img.src = source.getAttribute("src");
            img.alt = source.alt || "SARAS snapshot";
        } else {
            img.removeAttribute("src");
            img.alt = "";
        }
    });
}

function syncHealthModal() {
    const cameraVideo = document.getElementById("cameraVideo");

    const cameraStatus = cameraStream && cameraVideo && cameraVideo.readyState >= 2
        ? "Active"
        : "Standby";

    setText("healthCameraStatus", cameraStatus);
    setText("healthVisionStatus", liveBoxesEnabled ? "Scanning" : "Ready");
    setText("healthIdentityStatus", currentIdentityPayload?.known ? "Recognized" : "Checking");
    setText("healthAudioStatus", isMuted ? "Muted" : "Active");
    setText("healthLastError", "None");

    let score = 80;

    if (cameraStatus === "Active") score += 5;
    if (liveBoxesEnabled) score += 5;
    if (currentIdentityPayload?.known) score += 5;
    if (!isMuted) score += 2;

    score = Math.min(score, 98);

    setText("systemReadinessScore", `${score}%`);
}

function copyText(sourceId, targetId) {
    const source = document.getElementById(sourceId);
    const target = document.getElementById(targetId);

    if (source && target) {
        target.textContent = source.textContent;
    }
}

function setText(elementId, value) {
    const element = document.getElementById(elementId);

    if (element) {
        element.textContent = value;
    }
}

function addSystemLog(message, type = "System") {
    sarasActivityLogs.unshift({
        type,
        message,
        time: new Date().toLocaleTimeString()
    });

    sarasActivityLogs = sarasActivityLogs.slice(0, 40);

    renderSystemLogs();
}

function renderSystemLogs() {
    const logsList = document.getElementById("sarasLogsList");

    if (!logsList) {
        return;
    }

    logsList.innerHTML = "";

    sarasActivityLogs.forEach((log) => {
        const row = document.createElement("div");
        row.className = "log-row";

        row.innerHTML = `
            <span>${log.type} • ${log.time}</span>
            <strong>${log.message}</strong>
        `;

        logsList.appendChild(row);
    });
}

function clearSystemLogs() {
    sarasActivityLogs = [
        {
            type: "System",
            message: "Logs cleared.",
            time: new Date().toLocaleTimeString()
        }
    ];

    renderSystemLogs();
}
/* =========================================================
   More Tools Launcher
   ========================================================= */

function openToolFromToolsModal(targetModalId) {
    closeAppModal("toolsModal");

    setTimeout(() => {
        openAppModal(targetModalId);
    }, 120);
}
/* =========================================================
   Light / Dark Theme Toggle
   ========================================================= */

const SARAS_THEME_KEY = "saras_theme_mode";

function initializeThemeMode() {
    const savedTheme = localStorage.getItem(SARAS_THEME_KEY) || "light";

    if (savedTheme === "dark") {
        document.body.classList.add("dark-theme");
    } else {
        document.body.classList.remove("dark-theme");
    }

    updateThemeToggleButton();
}

function toggleThemeMode() {
    const isDark = document.body.classList.toggle("dark-theme");
    localStorage.setItem(SARAS_THEME_KEY, isDark ? "dark" : "light");
    updateThemeToggleButton();

    if (typeof addSystemLog === "function") {
        addSystemLog(isDark ? "Dark mode enabled." : "Light mode enabled.", "Theme");
    }
}

function updateThemeToggleButton() {
    const icon = document.getElementById("themeToggleIcon");
    const text = document.getElementById("themeToggleText");

    const isDark = document.body.classList.contains("dark-theme");

    if (icon) {
        icon.textContent = isDark ? "☀️" : "🌙";
    }

    if (text) {
        text.textContent = isDark ? "Light Mode" : "Dark Mode";
    }

    const topBtn = document.getElementById("topThemeBtn");
    if (topBtn) {
        topBtn.textContent = isDark ? "☀️" : "🌙";
        topBtn.title = isDark ? "Switch to Light Mode" : "Switch to Dark Mode";
    }
}
/* =========================================================
   2D Digital Twin Full View
   ========================================================= */

function openDigitalTwinFullView() {
    const modal = document.getElementById("digitalTwinFullModal");

    if (!modal) {
        return;
    }

    modal.classList.add("active");

    setTimeout(() => {
        syncDigitalTwinFullInfo();
        drawDigitalTwinFullMap();
    }, 80);
}

function closeDigitalTwinFullView(event = null) {
    if (event && event.target && event.target.id !== "digitalTwinFullModal") {
        return;
    }

    const modal = document.getElementById("digitalTwinFullModal");

    if (modal) {
        modal.classList.remove("active");
    }
}

function syncDigitalTwinFullInfo() {
    const obj = selectedTwinObject || digitalTwinObjects.find((item) => item.label.includes("person")) || null;

    const avatar = document.getElementById("fullDtAvatar");
    const name = document.getElementById("fullDtName");
    const type = document.getElementById("fullDtType");
    const access = document.getElementById("fullDtAccess");
    const known = document.getElementById("fullDtKnown");
    const confidence = document.getElementById("fullDtConfidence");
    const lastSeen = document.getElementById("fullDtLastSeen");
    const decisionBadge = document.getElementById("fullDtDecisionBadge");
    const decisionReason = document.getElementById("fullDtDecisionReason");

    if (!obj) {
        if (avatar) avatar.textContent = "•";
        if (name) name.textContent = "-";
        if (type) type.textContent = "-";
        if (access) access.textContent = "-";
        if (known) known.textContent = "-";
        if (confidence) confidence.textContent = "-";
        if (lastSeen) lastSeen.textContent = "-";
        if (decisionBadge) decisionBadge.textContent = "Waiting";
        if (decisionReason) decisionReason.textContent = "No object selected yet.";
        return;
    }

    const identity = normalizeIdentityPayload(obj.identity || currentIdentityPayload || {});
    const isPerson = String(obj.label || "").toLowerCase().includes("person");

    if (avatar) {
        avatar.textContent = isPerson ? "👤" : getTwinIcon(obj.label);
    }

    if (name) {
        name.textContent = identity.known ? identity.name : "Unknown";
    }

    if (type) {
        type.textContent = obj.displayLabel || normalizeTwinLabel(obj.label);
    }

    if (access) {
        access.textContent = identity.accessLevel || "limited";
    }

    if (known) {
        known.textContent = identity.known ? "Yes" : "No";
    }

    if (confidence) {
        confidence.textContent = Number(obj.confidence || 0).toFixed(2);
    }

    if (lastSeen) {
        lastSeen.textContent = obj.lastSeen || new Date().toLocaleTimeString();
    }

    if (decisionBadge && decisionReason) {
        const privacyMode = Boolean(identity.privacyMode);
        const fullControl = Boolean(identity.fullControl || identity.full_control);
        const userKnown = Boolean(identity.known);

        if (userKnown && fullControl && !privacyMode) {
            decisionBadge.textContent = "Authorized";
            decisionBadge.style.color = "#166534";
            decisionBadge.style.background = "rgba(220, 252, 231, 0.95)";
            decisionBadge.style.borderColor = "rgba(34, 197, 94, 0.28)";
            decisionReason.textContent = `${identity.name} is recognized and has full control access.`;
        } else if (userKnown && !fullControl && !privacyMode) {
            decisionBadge.textContent = "Limited Access";
            decisionBadge.style.color = "#075985";
            decisionBadge.style.background = "rgba(224, 242, 254, 0.95)";
            decisionBadge.style.borderColor = "rgba(14, 165, 233, 0.28)";
            decisionReason.textContent = `${identity.name} is recognized but has limited permissions.`;
        } else {
            decisionBadge.textContent = "Access Locked";
            decisionBadge.style.color = "#991b1b";
            decisionBadge.style.background = "rgba(254, 226, 226, 0.95)";
            decisionBadge.style.borderColor = "rgba(239, 68, 68, 0.28)";
            decisionReason.textContent = "Unknown or private identity state detected. Sensitive actions remain locked.";
        }
    }
}

function drawDigitalTwinFullMap() {
    const fullCanvas = document.getElementById("digitalTwinFullCanvas");

    if (!fullCanvas) {
        return;
    }

    const ctx = fullCanvas.getContext("2d");

    if (!ctx) {
        return;
    }

    const width = fullCanvas.width;
    const height = fullCanvas.height;

    ctx.clearRect(0, 0, width, height);

    drawFullTwinGrid(ctx, width, height);
    drawFullTwinRoom(ctx, width, height);
    drawFullTwinObjects(ctx, width, height);
}

function drawFullTwinGrid(ctx, width, height) {
    ctx.save();
    ctx.strokeStyle = document.body.classList.contains("dark-theme")
        ? "rgba(34, 211, 238, 0.10)"
        : "rgba(37, 99, 235, 0.09)";
    ctx.lineWidth = 1;

    for (let x = 0; x <= width; x += 40) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();
    }

    for (let y = 0; y <= height; y += 40) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
        ctx.stroke();
    }

    ctx.restore();
}

function drawFullTwinRoom(ctx, width, height) {
    const roomLeft = width * 0.10;
    const roomTop = height * 0.12;
    const roomWidth = width * 0.72;
    const roomHeight = height * 0.72;

    ctx.save();

    ctx.strokeStyle = "#22d3ee";
    ctx.lineWidth = 4;
    ctx.shadowColor = "rgba(34, 211, 238, 0.35)";
    ctx.shadowBlur = 14;

    ctx.strokeRect(roomLeft, roomTop, roomWidth, roomHeight);

    ctx.shadowBlur = 0;
    ctx.strokeStyle = document.body.classList.contains("dark-theme")
        ? "rgba(148, 163, 184, 0.34)"
        : "rgba(37, 99, 235, 0.24)";
    ctx.lineWidth = 2;

    ctx.strokeRect(roomLeft + 70, roomTop + 70, 120, 170);
    ctx.strokeRect(roomLeft + roomWidth - 220, roomTop + 110, 160, 170);
    ctx.strokeRect(roomLeft + roomWidth / 2 - 90, roomTop + roomHeight / 2 - 55, 180, 110);

    ctx.fillStyle = document.body.classList.contains("dark-theme")
        ? "#e0f2fe"
        : "#1e3a8a";
    ctx.font = "bold 15px Inter, system-ui, sans-serif";
    ctx.fillText("Lobby", roomLeft + roomWidth / 2 - 20, roomTop + roomHeight + 30);
    ctx.fillText("Entrance", roomLeft + 18, roomTop + roomHeight - 18);
    ctx.fillText("Room Zone", roomLeft + roomWidth - 120, roomTop + 28);

    ctx.restore();
}

function drawFullTwinObjects(ctx, width, height) {
    const sourceObjects = Array.isArray(digitalTwinObjects) ? digitalTwinObjects : [];

    sourceObjects.forEach((obj) => {
        drawFullTwinObject(ctx, obj, width, height);
    });

    if (selectedTwinObject) {
        drawFullTwinSelection(ctx, selectedTwinObject, width, height);
    }
}

function scaleTwinPointToFull(obj, width, height) {
    const sourceWidth = 760;
    const sourceHeight = 360;

    return {
        x: (obj.mapX / sourceWidth) * width,
        y: (obj.mapY / sourceHeight) * height
    };
}

function drawFullTwinObject(ctx, obj, width, height) {
    const point = scaleTwinPointToFull(obj, width, height);
    const color = getTwinColor(obj.label);
    const radius = Math.max(18, (obj.radius || 14) * 1.35);

    ctx.save();

    ctx.beginPath();
    ctx.arc(point.x, point.y, radius + 18, 0, Math.PI * 2);
    ctx.fillStyle = color + "22";
    ctx.fill();

    ctx.beginPath();
    ctx.arc(point.x, point.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.shadowColor = color;
    ctx.shadowBlur = 20;
    ctx.fill();

    ctx.shadowBlur = 0;
    ctx.fillStyle = "#020817";
    ctx.font = "bold 18px Arial";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(getTwinIcon(obj.label), point.x, point.y + 1);

    ctx.fillStyle = document.body.classList.contains("dark-theme")
        ? "#e0f2fe"
        : "#0f172a";
    ctx.font = "bold 14px Inter, system-ui, sans-serif";
    ctx.fillText(obj.displayLabel || normalizeTwinLabel(obj.label), point.x, point.y + radius + 20);

    ctx.restore();
}

function drawFullTwinSelection(ctx, obj, width, height) {
    const point = scaleTwinPointToFull(obj, width, height);
    const radius = Math.max(18, (obj.radius || 14) * 1.35);

    ctx.save();

    ctx.setLineDash([7, 7]);
    ctx.strokeStyle = "rgba(34, 211, 238, 0.80)";
    ctx.lineWidth = 2;

    ctx.beginPath();
    ctx.arc(point.x, point.y, radius + 28, 0, Math.PI * 2);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(point.x + radius + 28, point.y);
    ctx.lineTo(point.x + radius + 150, point.y);
    ctx.stroke();

    ctx.restore();
}
/* =========================================================
   Topbar Settings Dropdown
   ========================================================= */

function toggleSettingsMenu(event = null) {
    if (event && typeof event.stopPropagation === "function") {
        event.stopPropagation();
    }

    const menu = document.getElementById("settingsDropdown");

    if (!menu) {
        return;
    }

    menu.classList.toggle("active");
}

function closeSettingsMenu() {
    const menu = document.getElementById("settingsDropdown");

    if (menu) {
        menu.classList.remove("active");
    }
}

document.addEventListener("click", (event) => {
    const wrapper = document.querySelector(".topbar-settings-wrap");

    if (!wrapper) {
        return;
    }

    if (!wrapper.contains(event.target)) {
        closeSettingsMenu();
    }
});

/* =========================================================
   SARAS v2 — System Health Monitor
   Polls /api/system_health every 5 seconds.
   Only writes to the existing #healthModal elements.
   ========================================================= */

async function fetchSystemHealth() {
    try {
        const fetcher = typeof fetchWithTimeout === "function"
            ? fetchWithTimeout
            : (url, opts) => fetch(url, opts);

        const response = await fetcher("/api/system_health", {
            method: "GET",
            cache: "no-store",
            headers: { "Accept": "application/json" }
        }, 4000);

        if (!response.ok) {
            return;
        }

        const data = await response.json();

        if (!data || !data.success) {
            return;
        }

        // --- Readiness score ---
        const scoreEl = document.getElementById("systemReadinessScore");
        if (scoreEl) {
            scoreEl.textContent = data.readiness_score + "%";
        }

        // --- Camera status ---
        const cameraEl = document.getElementById("healthCameraStatus");
        if (cameraEl) {
            cameraEl.textContent = data.camera_status === "active" ? "Active" : "Waiting";
            _setHealthBoxState(cameraEl, data.camera_status === "active" ? "green" : "yellow");
        }

        // --- Vision status ---
        const visionEl = document.getElementById("healthVisionStatus");
        if (visionEl) {
            visionEl.textContent = "Online";
            _setHealthBoxState(visionEl, "green");
        }

        // --- Identity status ---
        const identityEl = document.getElementById("healthIdentityStatus");
        if (identityEl) {
            identityEl.textContent = data.identity_status || "Waiting";
            _setHealthBoxState(
                identityEl,
                data.identity_known ? "green" : (data.camera_status === "active" ? "yellow" : "grey")
            );
        }

        // --- Audio status (unchanged — always Active if server is up) ---
        const audioEl = document.getElementById("healthAudioStatus");
        if (audioEl) {
            audioEl.textContent = "Active";
            _setHealthBoxState(audioEl, "green");
        }

        // --- Last error ---
        const errEl = document.getElementById("healthLastError");
        if (errEl) {
            errEl.textContent = data.last_error || "None";
        }

    } catch (err) {
        console.warn("[SARAS] fetchSystemHealth failed:", err.message || err);
    }
}

/**
 * Helper: sets green / yellow / grey colour class on a health box element.
 * Reads parent .modal-info-box and toggles success-box / warning-box classes.
 */
function _setHealthBoxState(el, state) {
    const box = el.closest(".modal-info-box");
    if (!box) return;

    box.classList.remove("success-box", "warning-box", "error-box");

    if (state === "green") {
        box.classList.add("success-box");
    } else if (state === "yellow") {
        box.classList.add("warning-box");
    }
    // grey = no extra class (default neutral style)
}

window.fetchSystemHealth = fetchSystemHealth;