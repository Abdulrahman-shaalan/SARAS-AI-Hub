from pathlib import Path
from datetime import datetime
import sys

ROOT = Path(".")
APP_JS = ROOT / "static" / "js" / "app.js"
STYLE_CSS = ROOT / "static" / "css" / "style.css"

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")


def fail(message):
    print(f"❌ {message}")
    sys.exit(1)


def backup_file(path: Path):
    if not path.exists():
        fail(f"File not found: {path}")

    backup_path = path.with_name(f"{path.stem}_backup_before_decision_engine_{timestamp}{path.suffix}")
    backup_path.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"✅ Backup created: {backup_path}")


def replace_exact(source: str, old: str, new: str, label: str):
    if old not in source:
        print(f"⚠️  Skipped exact replace: {label} not found or already changed.")
        return source

    print(f"✅ Replaced: {label}")
    return source.replace(old, new, 1)


def insert_after(source: str, marker: str, insertion: str, label: str):
    if insertion.strip() in source:
        print(f"ℹ️  Already installed: {label}")
        return source

    index = source.find(marker)
    if index == -1:
        print(f"⚠️  Marker not found: {label}")
        return source

    insert_at = index + len(marker)
    print(f"✅ Inserted: {label}")
    return source[:insert_at] + insertion + source[insert_at:]


def insert_before(source: str, marker: str, insertion: str, label: str):
    if insertion.strip() in source:
        print(f"ℹ️  Already installed: {label}")
        return source

    index = source.find(marker)
    if index == -1:
        print(f"⚠️  Marker not found: {label}")
        return source

    print(f"✅ Inserted: {label}")
    return source[:index] + insertion + source[index:]


def replace_between_markers(source: str, start_marker: str, end_marker: str, new_block: str, label: str):
    start = source.find(start_marker)
    if start == -1:
        print(f"⚠️  Start marker not found: {label}")
        return source

    end = source.find(end_marker, start)
    if end == -1:
        print(f"⚠️  End marker not found: {label}")
        return source

    print(f"✅ Replaced block: {label}")
    return source[:start] + new_block.rstrip() + "\n\n" + source[end:]


def insert_guard_after_try(source: str, function_signature: str, guard_code: str, label: str):
    if guard_code.strip() in source:
        print(f"ℹ️  Guard already installed: {label}")
        return source

    func_index = source.find(function_signature)
    if func_index == -1:
        print(f"⚠️  Function not found: {label}")
        return source

    try_marker = "    try {\n"
    try_index = source.find(try_marker, func_index)

    if try_index == -1:
        print(f"⚠️  try block not found: {label}")
        return source

    insert_at = try_index + len(try_marker)
    print(f"✅ Guard inserted: {label}")
    return source[:insert_at] + guard_code + source[insert_at:]


decision_constants = r'''
/* =========================================================
   SARAS Decision Engine
   ========================================================= */

const SARAS_ACCESS = {
    FULL_CONTROL: "full_control",
    USER: "user",
    LIMITED: "limited",
    UNKNOWN: "unknown"
};

const SARAS_BRAIN_STATE = {
    CHECKING: "Checking Identity",
    AUTHORIZED: "Authorized",
    LIMITED_ACCESS: "Limited Access",
    ACCESS_LOCKED: "Access Locked",
    STANDBY: "Standby",
    OBSERVING: "Observing"
};

window.sarasDecisionState = {
    name: "Unknown",
    accessLevel: SARAS_ACCESS.LIMITED,
    privacyMode: true,
    fullControl: false,
    known: false,
    brainState: SARAS_BRAIN_STATE.CHECKING,
    lastSeenAt: null
};

let lastUnknownAlertAt = 0;
const UNKNOWN_ALERT_COOLDOWN_MS = 8000;
'''

decision_helpers = r'''
/* =========================================================
   Decision Engine Helpers
   ========================================================= */

function normalizeAccessKey(value) {
    const text = String(value || "limited")
        .toLowerCase()
        .trim()
        .replaceAll("_", " ");

    if (text === "full control" || text === "fullcontrol") {
        return SARAS_ACCESS.FULL_CONTROL;
    }

    if (text === "user") {
        return SARAS_ACCESS.USER;
    }

    if (text === "unknown") {
        return SARAS_ACCESS.UNKNOWN;
    }

    return SARAS_ACCESS.LIMITED;
}

function buildSarasDecisionState(identity) {
    const now = new Date().toISOString();

    const normalizedAccess = normalizeAccessKey(identity?.accessLevel);

    const known = Boolean(
        identity?.known &&
        identity?.name &&
        String(identity.name).trim().toLowerCase() !== "unknown" &&
        String(identity.name).trim().toLowerCase() !== "unknown person"
    );

    const fullControl = Boolean(
        identity?.fullControl ||
        identity?.full_control ||
        normalizedAccess === SARAS_ACCESS.FULL_CONTROL
    );

    const privacyMode = Boolean(identity?.privacyMode);

    if (!known || privacyMode) {
        return {
            name: known ? identity.name : "Unknown",
            accessLevel: known ? identity.accessLevel || SARAS_ACCESS.LIMITED : SARAS_ACCESS.LIMITED,
            privacyMode: true,
            fullControl: false,
            known: false,
            brainState: SARAS_BRAIN_STATE.ACCESS_LOCKED,
            lastSeenAt: now
        };
    }

    if (fullControl) {
        return {
            name: identity.name,
            accessLevel: SARAS_ACCESS.FULL_CONTROL,
            privacyMode: false,
            fullControl: true,
            known: true,
            brainState: SARAS_BRAIN_STATE.AUTHORIZED,
            lastSeenAt: now
        };
    }

    return {
        name: identity.name,
        accessLevel: normalizedAccess === SARAS_ACCESS.USER
            ? SARAS_ACCESS.USER
            : identity.accessLevel || SARAS_ACCESS.USER,
        privacyMode: false,
        fullControl: false,
        known: true,
        brainState: SARAS_BRAIN_STATE.LIMITED_ACCESS,
        lastSeenAt: now
    };
}

function applySarasDecisionState(decisionState, options = {}) {
    if (!decisionState) {
        return;
    }

    window.sarasDecisionState = decisionState;

    if (decisionState.brainState) {
        updateBrainState(decisionState.brainState);
    }

    document.body.classList.remove("access-full", "access-limited", "access-locked");

    if (decisionState.known && decisionState.fullControl && !decisionState.privacyMode) {
        document.body.classList.add("access-full");
    } else if (decisionState.known && !decisionState.fullControl && !decisionState.privacyMode) {
        document.body.classList.add("access-limited");
    } else {
        document.body.classList.add("access-locked");
    }

    applyFeaturePermissions(decisionState);

    if (!decisionState.known && !options.silentUnknownAlert) {
        handleUnknownPersonAlert();
    }

    updateDigitalTwinIdentityFromDecision(decisionState);
}

function applyFeaturePermissions(decisionState) {
    const isKnown = Boolean(decisionState?.known);
    const isFullControl = Boolean(decisionState?.fullControl);
    const isLocked = !isKnown || Boolean(decisionState?.privacyMode);

    const fullControlItems = document.querySelectorAll("[data-requires='full_control']");
    const knownItems = document.querySelectorAll("[data-requires='known']");
    const safeItems = document.querySelectorAll("[data-requires='safe']");

    fullControlItems.forEach((item) => {
        const locked = !isFullControl || isLocked;
        item.disabled = locked;
        item.classList.toggle("locked-feature", locked);
        item.title = locked ? "Requires full_control access." : "";
    });

    knownItems.forEach((item) => {
        const locked = !isKnown || isLocked;
        item.disabled = locked;
        item.classList.toggle("locked-feature", locked);
        item.title = locked ? "Requires a known identity." : "";
    });

    safeItems.forEach((item) => {
        const locked = isLocked;
        item.disabled = locked;
        item.classList.toggle("locked-feature", locked);
        item.title = locked ? "Locked while privacy mode is active." : "";
    });
}

function ensureUnknownPersonAlertElement() {
    let alertBox = document.getElementById("unknownPersonAlert");

    if (alertBox) {
        return alertBox;
    }

    alertBox = document.createElement("div");
    alertBox.id = "unknownPersonAlert";
    alertBox.textContent = "Unknown person detected. Privacy Mode enabled.";

    const identityBlock = document.getElementById("identityBlock");
    const cameraWrap = document.getElementById("cameraWrap");
    const main = document.querySelector("main") || document.body;

    if (identityBlock && identityBlock.parentElement) {
        identityBlock.parentElement.insertBefore(alertBox, identityBlock.nextSibling);
    } else if (cameraWrap && cameraWrap.parentElement) {
        cameraWrap.parentElement.insertBefore(alertBox, cameraWrap);
    } else {
        main.prepend(alertBox);
    }

    return alertBox;
}

function handleUnknownPersonAlert() {
    const now = Date.now();

    if (now - lastUnknownAlertAt < UNKNOWN_ALERT_COOLDOWN_MS) {
        return;
    }

    lastUnknownAlertAt = now;

    console.warn("SARAS Alert: Unknown person detected. Privacy Mode enabled.");

    const alertBox = ensureUnknownPersonAlertElement();

    if (alertBox) {
        alertBox.textContent = "Unknown person detected. Privacy Mode enabled.";
        alertBox.classList.add("active");

        setTimeout(() => {
            alertBox.classList.remove("active");
        }, 5000);
    }

    if (typeof addChatMessage === "function") {
        addChatMessage("assistant", "Unknown person detected. Privacy Mode enabled.");
    }
}

function updateDigitalTwinIdentityFromDecision(decisionState) {
    if (!Array.isArray(digitalTwinObjects) || digitalTwinObjects.length === 0) {
        return;
    }

    digitalTwinObjects.forEach((obj) => {
        const label = String(obj.label || "").toLowerCase();

        if (label.includes("person")) {
            obj.identity = {
                name: decisionState.name || "Unknown",
                accessLevel: decisionState.accessLevel || SARAS_ACCESS.LIMITED,
                privacyMode: Boolean(decisionState.privacyMode),
                fullControl: Boolean(decisionState.fullControl),
                full_control: Boolean(decisionState.fullControl),
                known: Boolean(decisionState.known),
                lastCheck: new Date().toLocaleTimeString()
            };

            obj.lastSeen = new Date().toLocaleTimeString();
        }
    });

    updateDigitalTwinInfo();
    drawDigitalTwinMap();
}

function hasSarasAccess(requiredAccess) {
    const state = window.sarasDecisionState || {};

    if (requiredAccess === "full_control") {
        return Boolean(state.known && state.fullControl && !state.privacyMode);
    }

    if (requiredAccess === "known") {
        return Boolean(state.known && !state.privacyMode);
    }

    if (requiredAccess === "safe") {
        return Boolean(!state.privacyMode);
    }

    return true;
}

function guardSarasAccess(requiredAccess, featureName) {
    if (hasSarasAccess(requiredAccess)) {
        return true;
    }

    const label = featureName || "This feature";

    addChatMessage(
        "assistant",
        `${label} is locked by the Decision Engine. Current access: ${window.sarasDecisionState?.accessLevel || "limited"}.`
    );

    updateBrainState("Access Locked");

    return false;
}
'''

new_normalize_identity_payload = r'''function normalizeIdentityPayload(payload) {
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

    const cleanName = String(name || "Unknown").trim();

    const isKnown =
        cleanName &&
        cleanName.toLowerCase() !== "unknown" &&
        cleanName.toLowerCase() !== "unknown person";

    const cleanAccess = cleanLabel(accessLevelRaw);
    const accessLower = cleanAccess.toLowerCase().trim().replaceAll("_", " ");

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

    const hasPrivacySignal =
        data.privacy_mode !== undefined ||
        data.privacyMode !== undefined ||
        data.privacy !== undefined ||
        data.identity?.privacy_mode !== undefined ||
        data.identity?.privacyMode !== undefined ||
        data.access?.privacy_mode !== undefined ||
        data.access?.privacyMode !== undefined;

    let privacyMode =
        data.privacy_mode ??
        data.privacyMode ??
        data.privacy ??
        data.identity?.privacy_mode ??
        data.identity?.privacyMode ??
        data.access?.privacy_mode ??
        data.access?.privacyMode;

    let privacyIsOn;

    if (hasPrivacySignal) {
        privacyIsOn = !(
            privacyMode === false ||
            String(privacyMode).toLowerCase() === "off" ||
            String(privacyMode).toLowerCase() === "false" ||
            String(privacyMode) === "0"
        );
    } else {
        // If server does not send privacy mode:
        // known user => privacy off
        // unknown user => privacy on
        privacyIsOn = !isKnown;
    }

    let finalAccess = cleanAccess || "limited";

    if (isKnown && normalizeAccessKey(finalAccess) === SARAS_ACCESS.LIMITED) {
        finalAccess = fullControl ? SARAS_ACCESS.FULL_CONTROL : SARAS_ACCESS.USER;
    }

    return {
        name: isKnown ? cleanName : "Unknown",
        accessLevel: finalAccess,
        privacyMode: privacyIsOn,
        fullControl: fullControl,
        full_control: fullControl,
        known: Boolean(isKnown),
        lastCheck: new Date().toLocaleTimeString()
    };
}
'''

new_update_identity_ui = r'''function updateIdentityUI(identity, options = {}) {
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

    const finalIdentity = {
        ...identity,
        name: isKnown ? identity.name : "Unknown",
        accessLevel: identity.accessLevel || "limited",
        privacyMode: privacyMode,
        fullControl: isFullControl,
        full_control: isFullControl,
        known: isKnown,
        lastCheck: identity.lastCheck || new Date().toLocaleTimeString()
    };

    const decisionState = buildSarasDecisionState(finalIdentity);

    if (identityTopName) {
        identityTopName.textContent = decisionState.known ? decisionState.name : "Unknown";
    }

    if (identityTopAccess) {
        identityTopAccess.textContent = decisionState.accessLevel || "limited";
    }

    if (identityTopPrivacy) {
        identityTopPrivacy.textContent = decisionState.privacyMode ? "On" : "Off";
    }

    if (identityBlock) {
        identityBlock.classList.remove("identity-known", "identity-unknown");
        identityBlock.classList.add(decisionState.known ? "identity-known" : "identity-unknown");
    }

    if (identityAvatar) {
        identityAvatar.textContent = decisionState.known
            ? decisionState.name.charAt(0).toUpperCase()
            : "?";
    }

    if (currentUserName) {
        currentUserName.textContent = decisionState.known ? decisionState.name : "Unknown Person";
    }

    if (currentUserStatus) {
        if (decisionState.known && decisionState.fullControl && !decisionState.privacyMode) {
            currentUserStatus.textContent = "Identity verified - full control";
        } else if (decisionState.known && !decisionState.fullControl && !decisionState.privacyMode) {
            currentUserStatus.textContent = "Identity verified - limited access";
        } else {
            currentUserStatus.textContent = "Privacy mode active";
        }
    }

    if (currentAccessLevel) {
        currentAccessLevel.textContent = decisionState.accessLevel || "limited";
    }

    if (currentPrivacyMode) {
        currentPrivacyMode.textContent = decisionState.privacyMode ? "On" : "Off";
    }

    if (currentFullControl) {
        currentFullControl.textContent =
            decisionState.fullControl && !decisionState.privacyMode ? "Yes" : "No";
    }

    if (currentIdentityTime) {
        currentIdentityTime.textContent = finalIdentity.lastCheck;
    }

    if (identityMessage) {
        if (decisionState.known && decisionState.fullControl && !decisionState.privacyMode) {
            identityMessage.textContent = `Known user detected: ${decisionState.name}. Access level: full_control.`;
        } else if (decisionState.known && !decisionState.fullControl && !decisionState.privacyMode) {
            identityMessage.textContent = `Known user detected: ${decisionState.name}. Access level: ${decisionState.accessLevel}.`;
        } else {
            identityMessage.textContent = "Unknown person detected. Privacy mode active.";
        }
    }

    lastKnownIdentity = {
        name: decisionState.known ? decisionState.name : "",
        accessLevel: decisionState.accessLevel || "limited",
        privacyMode: decisionState.privacyMode,
        fullControl: decisionState.fullControl,
        lastCheck: finalIdentity.lastCheck
    };

    currentIdentityPayload = {
        ...finalIdentity,
        name: decisionState.known ? decisionState.name : "Unknown",
        accessLevel: decisionState.accessLevel || "limited",
        known: decisionState.known,
        privacyMode: decisionState.privacyMode,
        fullControl: decisionState.fullControl,
        full_control: decisionState.fullControl
    };

    applySarasDecisionState(decisionState, options);

    updateDigitalTwinInfo();
}
'''

new_get_twin_color = r'''function getTwinColor(label, identity = null) {
    const text = String(label || "").toLowerCase();

    if (text.includes("person")) {
        const normalizedIdentity = normalizeIdentityPayload(identity || currentIdentityPayload || {});

        if (normalizedIdentity.known && normalizedIdentity.fullControl && !normalizedIdentity.privacyMode) {
            return "#22c55e"; // full_control = green
        }

        if (normalizedIdentity.known && !normalizedIdentity.fullControl && !normalizedIdentity.privacyMode) {
            return "#3b82f6"; // user = blue
        }

        return "#ef4444"; // unknown / privacy = red
    }

    if (text.includes("chair")) return "#a855f7";
    if (text.includes("door")) return "#f59e0b";
    if (text.includes("desk") || text.includes("table") || text.includes("laptop")) return "#38bdf8";

    return "#22c55e";
}
'''

show_checking_extra = r'''
    window.sarasDecisionState = {
        name: "Unknown",
        accessLevel: SARAS_ACCESS.LIMITED,
        privacyMode: true,
        fullControl: false,
        known: false,
        brainState: SARAS_BRAIN_STATE.CHECKING,
        lastSeenAt: new Date().toISOString()
    };

    applyFeaturePermissions(window.sarasDecisionState);
'''

css_block = r'''

/* =========================================================
   SARAS Decision Engine UI
   ========================================================= */

.locked-feature {
    opacity: 0.45;
    cursor: not-allowed !important;
    filter: grayscale(0.35);
}

#unknownPersonAlert {
    display: none;
    padding: 10px 14px;
    margin: 10px 0;
    border-radius: 12px;
    background: rgba(239, 68, 68, 0.12);
    border: 1px solid rgba(239, 68, 68, 0.45);
    color: #fecaca;
    font-weight: 700;
    letter-spacing: 0.01em;
    box-shadow: 0 0 18px rgba(239, 68, 68, 0.16);
}

#unknownPersonAlert.active {
    display: block;
}

body.access-full #brainStateTop,
body.access-full #brainStateValue {
    color: #86efac;
}

body.access-limited #brainStateTop,
body.access-limited #brainStateValue {
    color: #93c5fd;
}

body.access-locked #brainStateTop,
body.access-locked #brainStateValue {
    color: #fca5a5;
}
'''


def patch_app_js():
    backup_file(APP_JS)

    source = APP_JS.read_text(encoding="utf-8")

    last_known_marker = '''let lastKnownIdentity = {
    name: "",
    accessLevel: "limited",
    privacyMode: true,
    fullControl: false,
    lastCheck: ""
};
'''

    source = insert_after(
        source,
        last_known_marker,
        decision_constants,
        "Decision Engine constants"
    )

    source = replace_between_markers(
        source,
        "function normalizeIdentityPayload(payload) {",
        "function updateIdentityUI(identity) {",
        new_normalize_identity_payload,
        "normalizeIdentityPayload"
    )

    source = replace_between_markers(
        source,
        "function updateIdentityUI(identity) {",
        "function updateIdentityFromPayload(data) {",
        new_update_identity_ui,
        "updateIdentityUI"
    )

    source = insert_before(
        source,
        "/* =========================================================\n   Snapshot\n   ========================================================= */",
        decision_helpers + "\n",
        "Decision Engine helper functions"
    )

    old_checking_payload = '''    currentIdentityPayload = {
        name: "Unknown",
        known: false,
        accessLevel: "limited",
        privacyMode: true,
        fullControl: false,
        full_control: false,
        lastCheck: new Date().toLocaleTimeString()
    };
'''

    new_checking_payload = old_checking_payload + show_checking_extra

    source = replace_exact(
        source,
        old_checking_payload,
        new_checking_payload,
        "showCheckingIdentityState decision state"
    )

    source = replace_exact(
        source,
        "    const color = getTwinColor(obj.label);",
        "    const color = getTwinColor(obj.label, obj.identity);",
        "drawTwinObject uses identity-aware color"
    )

    source = replace_between_markers(
        source,
        "function getTwinColor(label) {",
        "function getTwinIcon(label) {",
        new_get_twin_color,
        "getTwinColor"
    )

    source = insert_guard_after_try(
        source,
        "async function analyzeCurrentView() {",
        '''        if (!guardSarasAccess("known", "Analyze Current View")) {
            return;
        }

''',
        "Analyze Current View access guard"
    )

    source = insert_guard_after_try(
        source,
        "async function describeScene() {",
        '''        if (!guardSarasAccess("known", "Describe Scene")) {
            return;
        }

''',
        "Describe Scene access guard"
    )

    source = insert_guard_after_try(
        source,
        "async function readText() {",
        '''        if (!guardSarasAccess("known", "Read Text")) {
            return;
        }

''',
        "Read Text access guard"
    )

    source = insert_guard_after_try(
        source,
        "async function takeSnapshot() {",
        '''        if (!guardSarasAccess("known", "Snapshot")) {
            return;
        }

''',
        "Snapshot access guard"
    )

    old_demo_start = '''async function startDemoMode() {
    if (demoModeIsRunning) {
        return;
    }

    demoModeIsRunning = true;
'''

    new_demo_start = '''async function startDemoMode() {
    if (demoModeIsRunning) {
        return;
    }

    if (!guardSarasAccess("full_control", "Demo Mode")) {
        return;
    }

    demoModeIsRunning = true;
'''

    source = replace_exact(
        source,
        old_demo_start,
        new_demo_start,
        "Demo Mode full_control guard"
    )

    old_logout_identity = '''        updateIdentityUI({
            name: "Unknown",
            known: false,
            accessLevel: "limited",
            privacyMode: true,
            fullControl: false,
            full_control: false,
            lastCheck: new Date().toLocaleTimeString()
        });
'''

    new_logout_identity = '''        updateIdentityUI({
            name: "Unknown",
            known: false,
            accessLevel: "limited",
            privacyMode: true,
            fullControl: false,
            full_control: false,
            lastCheck: new Date().toLocaleTimeString()
        }, {
            silentUnknownAlert: true
        });
'''

    source = replace_exact(
        source,
        old_logout_identity,
        new_logout_identity,
        "Logout silent unknown alert"
    )

    APP_JS.write_text(source, encoding="utf-8")
    print(f"✅ Updated: {APP_JS}")


def patch_css():
    if not STYLE_CSS.exists():
        print(f"⚠️  CSS file not found, skipped: {STYLE_CSS}")
        return

    backup_file(STYLE_CSS)

    css = STYLE_CSS.read_text(encoding="utf-8")

    if "#unknownPersonAlert" in css and ".locked-feature" in css:
        print("ℹ️  Decision Engine CSS already exists.")
        return

    css = css.rstrip() + css_block + "\n"
    STYLE_CSS.write_text(css, encoding="utf-8")
    print(f"✅ Updated: {STYLE_CSS}")


def main():
    print("🚀 Applying SARAS Decision Engine patch...")

    patch_app_js()
    patch_css()

    print("")
    print("✅ Done.")
    print("")
    print("Next checks:")
    print("1) node --check static/js/app.js")
    print("2) python3 -m py_compile saras_app.py")
    print("3) Restart server")
    print("4) Hard refresh browser: Command + Shift + R")


if __name__ == "__main__":
    main()
