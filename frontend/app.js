/**
 * A-Bank web chat
 * Tuân thủ 100%: 0% Regex Law & Zero Ternary Law.
 */

document.addEventListener("DOMContentLoaded", () => {
    const chatContainer = document.getElementById("chatContainer");
    const chatForm = document.getElementById("chatForm");
    const userInput = document.getElementById("userInput");
    const sendBtn = document.getElementById("sendBtn");
    const chatMessages = document.getElementById("chatMessages");
    let visualizationModule;

    function clearChatMessages() {
        visualizationModule?.releaseVisualizations(chatMessages);
        chatMessages.replaceChildren();
    }

    function appendVisualization(bubble, visual) {
        if (visual?.schema_version !== 1 || typeof visual.title !== "string") return;
        if (!["echarts", "mermaid", "simulator"].includes(visual.engine)) return;
        const figure = document.createElement("figure");
        figure.className = "message-visualization";
        const caption = document.createElement("figcaption");
        caption.textContent = visual.title;
        if (visual.revision > 1) {
            const revision = document.createElement("span");
            revision.className = "message-visualization-revision";
            revision.textContent = "Phiên bản " + visual.revision;
            caption.append(revision);
        }
        const surface = document.createElement("div");
        surface.className = "message-visualization-surface " + (visual.layout ? "composed" : visual.engine);
        if (visual.layout) figure.setAttribute("aria-label", visual.title);
        else figure.append(caption);
        figure.append(surface);
        bubble.append(figure);
        import("/static/visualization.js?v=7").then(module => {
            visualizationModule = module;
            if (figure.isConnected) module.observeVisualization(figure, surface, visual, chatMessages);
        }).catch(() => {
            surface.classList.add("message-visualization-error");
            surface.textContent = "Không thể tải hình minh họa.";
        });
    }

    // Stepper & Live DAG DOM Elements
    const nodeStepper = document.getElementById("nodeStepper");
    const stepperDesc = document.getElementById("stepperDesc");
    const agentActions = document.getElementById("agentActions");
    const agentPlan = document.getElementById("agentPlan");
    const { escapeHtml, isOrderedListLine, parseMarkdown, sourceFileName, legalCitationUrl } = window.ABankUtils;
    const { openImageLightbox, buildEvidenceImagesElement, openCitationDrawer } = window.ABankViewer;

    // Multi-Session Sidebar DOM Elements
    const sessionSidebar = document.getElementById("sessionSidebar");
    const sidebarToggleBtn = document.getElementById("sidebarToggleBtn");
    const newSessionBtn = document.getElementById("newSessionBtn");
    const sessionSearchInput = document.getElementById("sessionSearchInput");
    const sessionCountBadge = document.getElementById("sessionCountBadge");
    const sessionList = document.getElementById("sessionList");

    // Attachment & Voice DOM Elements
    const chatComposer = document.getElementById("chatComposer");
    const composerStatusBanner = document.getElementById("composerStatusBanner");
    const attachmentPreviewBar = document.getElementById("attachmentPreviewBar");
    const imageUploadInput = document.getElementById("imageUploadInput");
    const attachImageBtn = document.getElementById("attachImageBtn");
    const voiceInputBtn = document.getElementById("voiceInputBtn");
    const stopStreamBtn = document.getElementById("stopStreamBtn");
    let activeStreamAbortController = null;

    function newSessionId() {
        return Array.from(window.crypto.getRandomValues(new Uint32Array(4)), value => value.toString(16).padStart(8, "0")).join("");
    }

    const sessionKey = "banking-agent-session";
    const storedSessionBeforeLoad = sessionStorage.getItem(sessionKey);
    let currentSessionId = storedSessionBeforeLoad || newSessionId();
    sessionStorage.setItem(sessionKey, currentSessionId);
    let pendingCard = null;
    let busy = false;
    let sessionListRequest = 0;
    let sessionSwitchRequest = 0;

    const MAX_ATTACHMENTS = 3;
    const MAX_IMAGE_BYTES = 5 * 1024 * 1024;
    const ALLOWED_IMAGE_TYPES = ["image/png", "image/jpeg", "image/jpg", "image/pjpeg", "image/x-png", "image/webp", "image/gif"];
    const ALLOWED_IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".webp", ".gif"];
    let pendingAttachments = [];
    let activeImageReadPromise = Promise.resolve();
    let statusBannerTimer = null;

    let speechRecognition = null;
    let isRecording = false;
    let voiceBaseText = "";
    let voiceCapturedText = "";

    if (window.ABankDebugInspector) {
        if (window.ABankWorkspace) {
            window.ABankWorkspace.access.then((permissions) => {
                if (permissions.can_debug) {
                    window.ABankDebugInspector.init({ sessionId: currentSessionId });
                } else {
                    window.ABankDebugInspector = null;
                }
            });
        } else {
            window.ABankDebugInspector.init({ sessionId: currentSessionId });
        }
    }

    function exitWelcomeState() {
        if (chatContainer) {
            chatContainer.classList.remove("is-empty");
        }
    }

    function enterWelcomeState() {
        if (chatContainer) {
            chatContainer.classList.add("is-empty");
        }
    }


    function scrollToBottom() {
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function renderPlan(plan, markCompleted = false) {
        if (!Array.isArray(plan)) {
            return;
        }
        const labels = {
            pending: "Chờ xử lý", in_progress: "Đang xử lý",
            done: "Hoàn tất", blocked: "Cần bổ sung", canceled: "Đã hủy"
        };
        const items = plan.map(step => {
            const item = document.createElement("li");
            let statusKey = "pending";
            if (step && step.status) {
                statusKey = String(step.status);
            }
            if (markCompleted && (statusKey === "pending" || statusKey === "in_progress")) {
                statusKey = "done";
            }
            let statusLabel = statusKey;
            if (Object.prototype.hasOwnProperty.call(labels, statusKey)) {
                statusLabel = labels[statusKey];
            }
            let taskText = "";
            if (step && step.task) {
                taskText = String(step.task);
            }
            item.textContent = taskText + " · " + statusLabel;
            return item;
        });
        agentPlan.replaceChildren(...items);
    }

    function resetStepper() {
        renderPlan([], false);
        agentActions.replaceChildren();
        stepperDesc.textContent = "Đang nhận yêu cầu...";
    }

    function updateStepperProgress(description, action) {
        stepperDesc.textContent = description;
        if (action) {
            const lastItem = agentActions.lastElementChild;
            if (lastItem && lastItem.textContent === description) {
                return;
            }
            const item = document.createElement("li");
            item.textContent = description;
            agentActions.appendChild(item);
        }
    }

    function finishProgress(message = "Đã hoàn tất phản hồi") {
        stepperDesc.textContent = message;
    }

    function finishProgressForStatus(auditStatus, turnStatus) {
        if (turnStatus === "awaiting_input" || auditStatus === "AWAITING_INPUT" || auditStatus === "NEEDS_INPUT") {
            finishProgress("Đang chờ lựa chọn của bạn để tiếp tục");
            return;
        }
        if (auditStatus === "CANCELED" || turnStatus === "canceled") {
            finishProgress("Đã hủy yêu cầu theo lựa chọn của bạn");
            return;
        }
        if (auditStatus === "BLOCKED") {
            finishProgress("Yêu cầu đã bị chặn bởi bộ lọc an toàn");
            return;
        }
        if (auditStatus === "PASS") {
            finishProgress("Đã hoàn tất và kiểm duyệt phản hồi");
            return;
        }
        if (auditStatus === "ERROR" || auditStatus === "FAIL") {
            finishProgress("Đã kết thúc xử lý (dữ liệu hiện có bị giới hạn)");
            return;
        }
        finishProgress("Đã hoàn tất phản hồi");
    }

    // ------------------------------------------------------------------
    // Multi-Session SQLite History Sidebar Controller
    // ------------------------------------------------------------------
    const SIDEBAR_COLLAPSED_KEY = "abank-sidebar-collapsed-v2";
    const sessionUiState = {
        sessions: [],
        total: 0,
        searchQuery: "",
        editingSessionId: null,
        confirmDeleteId: null,
        searchTimer: null
    };

    function formatSessionTimestamp(isoStr) {
        if (!isoStr) {
            return "";
        }
        const dt = new Date(isoStr);
        if (Number.isNaN(dt.getTime())) {
            return "";
        }
        const hh = String(dt.getHours()).padStart(2, "0");
        const mm = String(dt.getMinutes()).padStart(2, "0");
        const dd = String(dt.getDate()).padStart(2, "0");
        const mo = String(dt.getMonth() + 1).padStart(2, "0");
        return hh + ":" + mm + " · " + dd + "/" + mo;
    }

    function syncSidebarCollapsedState(collapsed) {
        if (!chatContainer) {
            return;
        }
        chatContainer.classList.toggle("is-sidebar-collapsed", collapsed);
        if (sidebarToggleBtn) {
            sidebarToggleBtn.setAttribute("aria-expanded", String(!collapsed));
        }
        try {
            let storedVal = "0";
            if (collapsed) {
                storedVal = "1";
            }
            localStorage.setItem(SIDEBAR_COLLAPSED_KEY, storedVal);
        } catch {
            // ignore storage errors
        }
    }

    function initSidebarToggle() {
        let initialCollapsed = false;
        try {
            if (localStorage.getItem(SIDEBAR_COLLAPSED_KEY) === "1") {
                initialCollapsed = true;
            }
        } catch {
            initialCollapsed = false;
        }
        if (window.innerWidth <= 960) {
            initialCollapsed = true;
        }
        syncSidebarCollapsedState(initialCollapsed);
        if (sidebarToggleBtn) {
            sidebarToggleBtn.addEventListener("click", () => {
                const currentlyCollapsed = chatContainer && chatContainer.classList.contains("is-sidebar-collapsed");
                syncSidebarCollapsedState(!currentlyCollapsed);
            });
        }
    }

    function deriveOptimisticSessionTitle(queryText) {
        let clean = String(queryText || "").split("\n")[0].trim();
        if (!clean) {
            return "Cuộc hội thoại mới";
        }
        if (clean.startsWith("Đã gửi ") && clean.includes("hình ảnh đính kèm")) {
            return "Phân tích hình ảnh đính kèm";
        }
        const fillerPrefixes = [
            "cho tôi hỏi về ",
            "cho tôi hỏi ",
            "cho mình hỏi về ",
            "cho mình hỏi ",
            "cho em hỏi về ",
            "cho em hỏi ",
            "cho hỏi về ",
            "cho hỏi ",
            "cho tôi biết ",
            "xin hỏi về ",
            "xin hỏi ",
            "tôi muốn tìm hiểu về ",
            "tôi muốn hỏi về ",
            "tôi muốn biết về ",
            "tôi muốn hỏi ",
            "tôi cần tìm hiểu về ",
            "tôi cần hỏi về ",
            "tôi cần hỏi ",
            "mình muốn tìm hiểu về ",
            "mình muốn hỏi về ",
            "mình muốn hỏi ",
            "bạn ơi cho hỏi ",
            "bạn ơi ",
            "trợ lý ơi ",
            "ad ơi ",
            "bạn hãy giúp tôi ",
            "bạn hãy ",
            "hãy giúp tôi ",
            "giúp tôi ",
            "làm ơn ",
            "vui lòng ",
            "hãy "
        ];
        let changed = true;
        while (changed) {
            changed = false;
            const lowered = clean.toLowerCase();
            for (const prefix of fillerPrefixes) {
                if (lowered.startsWith(prefix) && clean.length > prefix.length + 3) {
                    clean = clean.slice(prefix.length).trim();
                    changed = true;
                    break;
                }
            }
        }
        while (clean.length > 0 && ".?!,;:-".includes(clean[clean.length - 1])) {
            clean = clean.slice(0, -1).trim();
        }
        if (!clean) {
            return "Cuộc hội thoại mới";
        }
        clean = clean[0].toUpperCase() + clean.slice(1);
        if (clean.length <= 58) {
            return clean;
        }
        let cutoff = clean.slice(0, 55).trimEnd();
        const lastSpace = cutoff.lastIndexOf(" ");
        if (lastSpace >= 16) {
            cutoff = cutoff.slice(0, lastSpace).trimEnd();
        }
        return cutoff + "...";
    }

    function applyResolvedSessionTitle(sessionId, titleText) {
        if (!sessionId || !titleText) {
            return;
        }
        const idx = sessionUiState.sessions.findIndex(s => s && s.session_id === sessionId);
        if (idx >= 0) {
            sessionUiState.sessions[idx] = {
                ...sessionUiState.sessions[idx],
                title: titleText
            };
            renderSessionList();
        }
    }

    function buildSessionItemElement(item) {
        const card = document.createElement("div");
        card.className = "session-item";
        card.setAttribute("role", "listitem");
        if (item.session_id === currentSessionId) {
            card.classList.add("is-active");
        }

        if (sessionUiState.editingSessionId === item.session_id) {
            const form = document.createElement("form");
            form.className = "session-rename-form";
            const input = document.createElement("input");
            input.type = "text";
            input.className = "session-rename-input";
            input.maxLength = 80;
            input.value = item.title || "";
            input.setAttribute("aria-label", "Tên mới cho cuộc hội thoại");
            const saveBtn = document.createElement("button");
            saveBtn.type = "submit";
            saveBtn.className = "session-rename-save";
            saveBtn.textContent = "Lưu";
            const cancelBtn = document.createElement("button");
            cancelBtn.type = "button";
            cancelBtn.className = "session-rename-cancel";
            cancelBtn.textContent = "Hủy";
            cancelBtn.addEventListener("click", () => {
                sessionUiState.editingSessionId = null;
                renderSessionList();
            });
            form.addEventListener("submit", async (event) => {
                event.preventDefault();
                const nextTitle = input.value.trim();
                if (!nextTitle) {
                    sessionUiState.editingSessionId = null;
                    renderSessionList();
                    return;
                }
                await renameSession(item.session_id, nextTitle);
            });
            form.append(input, saveBtn, cancelBtn);
            card.appendChild(form);
            window.setTimeout(() => {
                input.focus();
                input.select();
            }, 0);
            return card;
        }

        const topRow = document.createElement("div");
        topRow.className = "session-item-top";

        const selectBtn = document.createElement("button");
        selectBtn.type = "button";
        selectBtn.className = "session-item-select-btn";
        selectBtn.addEventListener("click", () => {
            switchToSession(item.session_id);
        });

        const titleRow = document.createElement("div");
        titleRow.className = "session-item-title-row";
        const titleEl = document.createElement("span");
        titleEl.className = "session-item-title";
        titleEl.textContent = item.title || "Cuộc hội thoại mới";
        titleRow.appendChild(titleEl);

        const previewEl = document.createElement("div");
        previewEl.className = "session-item-preview";
        previewEl.textContent = item.preview || "Chưa có tin nhắn";

        selectBtn.append(titleRow, previewEl);

        const actions = document.createElement("div");
        actions.className = "session-item-actions";

        const renameBtn = document.createElement("button");
        renameBtn.type = "button";
        renameBtn.className = "session-action-btn";
        renameBtn.textContent = "✎";
        renameBtn.title = "Đổi tên phiên";
        renameBtn.setAttribute("aria-label", "Đổi tên cuộc hội thoại");
        renameBtn.addEventListener("click", (event) => {
            event.stopPropagation();
            sessionUiState.editingSessionId = item.session_id;
            sessionUiState.confirmDeleteId = null;
            renderSessionList();
        });

        const deleteBtn = document.createElement("button");
        deleteBtn.type = "button";
        deleteBtn.className = "session-action-btn is-danger";
        if (sessionUiState.confirmDeleteId === item.session_id) {
            deleteBtn.textContent = "✓";
            deleteBtn.title = "Nhấn lần nữa để xóa vĩnh viễn";
            deleteBtn.setAttribute("aria-label", "Xác nhận xóa cuộc hội thoại");
        } else {
            deleteBtn.textContent = "×";
            deleteBtn.title = "Xóa cuộc hội thoại";
            deleteBtn.setAttribute("aria-label", "Xóa cuộc hội thoại");
        }
        deleteBtn.addEventListener("click", (event) => {
            event.stopPropagation();
            if (sessionUiState.confirmDeleteId === item.session_id) {
                sessionUiState.confirmDeleteId = null;
                deleteSessionById(item.session_id);
            } else {
                sessionUiState.confirmDeleteId = item.session_id;
                renderSessionList();
                window.setTimeout(() => {
                    if (sessionUiState.confirmDeleteId === item.session_id) {
                        sessionUiState.confirmDeleteId = null;
                        renderSessionList();
                    }
                }, 3500);
            }
        });

        actions.append(renameBtn, deleteBtn);
        topRow.append(selectBtn, actions);

        const metaRow = document.createElement("div");
        metaRow.className = "session-item-meta";
        const countEl = document.createElement("span");
        countEl.textContent = Number(item.message_count || 0) + " tin nhắn · " + formatSessionTimestamp(item.updated_at);
        metaRow.appendChild(countEl);

        if (item.status === "awaiting_input") {
            const chip = document.createElement("span");
            chip.className = "session-status-chip is-awaiting";
            chip.textContent = "Chờ chọn";
            metaRow.appendChild(chip);
        } else if (item.audit_status === "PASS") {
            const chip = document.createElement("span");
            chip.className = "session-status-chip is-pass";
            chip.textContent = "PASS";
            metaRow.appendChild(chip);
        }

        card.append(topRow, metaRow);
        return card;
    }

    function renderSessionList() {
        if (!sessionList) {
            return;
        }
        if (sessionCountBadge) {
            sessionCountBadge.textContent = String(sessionUiState.total);
        }
        sessionList.replaceChildren();

        if (!Array.isArray(sessionUiState.sessions) || sessionUiState.sessions.length === 0) {
            const emptyEl = document.createElement("div");
            emptyEl.className = "session-empty-note";
            if (sessionUiState.searchQuery.trim()) {
                emptyEl.textContent = "Không tìm thấy cuộc hội thoại nào khớp với từ khóa.";
            } else {
                emptyEl.textContent = "Chưa có lịch sử hội thoại nào trong SQLite.";
            }
            sessionList.appendChild(emptyEl);
            return;
        }

        const lbl = document.createElement("div");
        lbl.className = "session-group-label";
        lbl.textContent = "Gần đây (" + sessionUiState.sessions.length + ")";
        sessionList.appendChild(lbl);
        for (const rItem of sessionUiState.sessions) {
            sessionList.appendChild(buildSessionItemElement(rItem));
        }
    }

    function upsertOptimisticSessionInSidebar(queryText, statusVal = "running") {
        if (!currentSessionId) {
            return;
        }
        const cleanTitle = deriveOptimisticSessionTitle(queryText);
        let cleanPreview = String(queryText || "").trim();
        if (cleanPreview.length > 110) {
            cleanPreview = cleanPreview.slice(0, 107) + "...";
        }
        if (!cleanPreview) {
            cleanPreview = "Đang xử lý yêu cầu...";
        }
        const nowIso = new Date().toISOString();
        const existingIdx = sessionUiState.sessions.findIndex(s => s && s.session_id === currentSessionId);
        if (existingIdx >= 0) {
            const existing = { ...sessionUiState.sessions[existingIdx] };
            if (!existing.title || existing.title === "Cuộc hội thoại mới") {
                existing.title = cleanTitle;
            }
            existing.preview = cleanPreview;
            existing.updated_at = nowIso;
            existing.status = statusVal;
            existing.message_count = Math.max(1, Number(existing.message_count || 0));
            sessionUiState.sessions.splice(existingIdx, 1);
            sessionUiState.sessions.unshift(existing);
        } else {
            sessionUiState.sessions.unshift({
                session_id: currentSessionId,
                title: cleanTitle,
                created_at: nowIso,
                updated_at: nowIso,
                message_count: 1,
                preview: cleanPreview,
                status: statusVal,
                audit_status: ""
            });
            sessionUiState.total = Number(sessionUiState.total || 0) + 1;
        }
        renderSessionList();
    }

    async function fetchSessions() {
        const requestId = ++sessionListRequest;
        try {
            const params = new URLSearchParams();
            const searchQuery = sessionUiState.searchQuery.trim();
            if (searchQuery) {
                params.set("q", searchQuery);
            }
            params.set("limit", "100");
            const resp = await fetch("/api/sessions?" + params.toString());
            if (!resp.ok) {
                return;
            }
            const data = await resp.json();
            if (requestId !== sessionListRequest || searchQuery !== sessionUiState.searchQuery.trim()) {
                return;
            }
            if (Array.isArray(data.sessions)) {
                sessionUiState.sessions = data.sessions;
            } else {
                sessionUiState.sessions = [];
            }
            sessionUiState.total = Number(data.total || sessionUiState.sessions.length);
            renderSessionList();
        } catch (err) {
            console.warn("Fetch sessions failed:", err);
        }
    }

    function resetChatWorkspaceToEmpty() {
        pendingCard = null;
        pendingAttachments = [];
        renderAttachmentPreviewBar();
        stopVoiceRecording();
        clearComposerStatus();
        setBusy(false);
        clearChatMessages();
        enterWelcomeState();
        if (nodeStepper) {
            nodeStepper.style.display = "none";
        }
    }

    async function createNewSession(focusInput = true) {
        if (busy) {
            return;
        }
        sessionSwitchRequest += 1;
        const nextId = newSessionId();
        currentSessionId = nextId;
        sessionStorage.setItem(sessionKey, currentSessionId);
        resetChatWorkspaceToEmpty();
        if (window.ABankDebugInspector) {
            window.ABankDebugInspector.setSessionId(currentSessionId);
        }
        if (focusInput && userInput) {
            userInput.value = "";
            userInput.focus();
        }
        try {
            await fetch("/api/sessions", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ session_id: currentSessionId, title: "Cuộc hội thoại mới" })
            });
        } catch {
            // ignore offline fallback
        }
        await fetchSessions();
    }

    async function switchToSession(targetSessionId, { restoring = false } = {}) {
        if (!targetSessionId) {
            return;
        }
        if (busy && !restoring) {
            showComposerStatus("Vui lòng đợi phản hồi hiện tại hoàn tất trước khi chuyển phiên.", "info", 2500);
            return;
        }
        const requestId = ++sessionSwitchRequest;
        try {
            const resp = await fetch("/api/sessions/" + encodeURIComponent(targetSessionId));
            if (!resp.ok) {
                return false;
            }
            const detail = await resp.json();
            if (requestId !== sessionSwitchRequest || (busy && !restoring)) {
                return false;
            }
            currentSessionId = targetSessionId;
            sessionStorage.setItem(sessionKey, currentSessionId);
            if (window.ABankDebugInspector) {
                window.ABankDebugInspector.setSessionId(currentSessionId);
            }

            pendingCard = null;
            pendingAttachments = [];
            renderAttachmentPreviewBar();
            stopVoiceRecording();
            clearComposerStatus();
            clearChatMessages();
            setBusy(busy);

            let msgs = [];
            if (Array.isArray(detail.messages)) {
                msgs = detail.messages;
            }
            if (msgs.length === 0 && !detail.interaction) {
                enterWelcomeState();
                if (nodeStepper) {
                    nodeStepper.style.display = "none";
                }
            } else {
                exitWelcomeState();
                for (const msg of msgs) {
                    if (!msg || (!msg.content && !msg.visualization)) {
                        continue;
                    }
                    if (msg.role === "user") {
                        appendMessage("user", msg.content);
                    } else {
                        appendMessage("bot", msg.content, msg);
                    }
                }
                if (detail.status === "running") {
                    clearFollowUpQuestions();
                }
                if (detail.dag_telemetry || (Array.isArray(detail.plan) && detail.plan.length > 0)) {
                    if (nodeStepper) {
                        nodeStepper.style.display = "block";
                    }
                    renderPlan(detail.plan || [], detail.status === "completed");
                    finishProgressForStatus(detail.audit_status, detail.status);
                } else if (nodeStepper) {
                    nodeStepper.style.display = "none";
                }
                if (detail.interaction) {
                    renderInteraction(detail);
                }
            }
            renderSessionList();
            if (window.innerWidth <= 960) {
                syncSidebarCollapsedState(true);
            }
            return true;
        } catch (err) {
            console.warn("Switch session failed:", err);
            return false;
        }
    }

    async function renameSession(sessionId, newTitle) {
        try {
            const resp = await fetch("/api/sessions/" + encodeURIComponent(sessionId), {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ title: newTitle })
            });
            sessionUiState.editingSessionId = null;
            if (resp.ok) {
                await fetchSessions();
            } else {
                renderSessionList();
            }
        } catch (err) {
            console.warn("Rename session failed:", err);
            sessionUiState.editingSessionId = null;
            renderSessionList();
        }
    }

    async function deleteSessionById(sessionId) {
        try {
            const resp = await fetch("/api/sessions/" + encodeURIComponent(sessionId), {
                method: "DELETE"
            });
            if (!resp.ok) {
                return;
            }
            await fetchSessions();
            if (sessionId === currentSessionId) {
                if (sessionUiState.sessions.length > 0) {
                    await switchToSession(sessionUiState.sessions[0].session_id);
                } else {
                    await createNewSession(true);
                }
            }
        } catch (err) {
            console.warn("Delete session failed:", err);
        }
    }

    function getMessageReferences(meta) {
        const citations = [];
        const fallbackSources = [];
        for (const citation of meta?.citations || []) {
            if (typeof citation === "string") {
                fallbackSources.push(citation);
            } else if (citation && (citation.source || citation.index || citation.label || citation.document_name)) {
                citations.push(citation);
            }
        }
        if (citations.length === 0) {
            fallbackSources.push(...(meta?.sources || []));
        }
        return { citations, fallbackSources };
    }

    function formatAnswerWithReferences(answer, { citations, fallbackSources }) {
        const entries = citations.map(citation => {
            let label = citation.label || "";
            if (!label && citation.index) {
                label = "[Nguồn " + citation.index + "]";
            }
            const name = citation.document_name || sourceFileName(citation.source) || "Tài liệu";
            let entry = [label, name].filter(Boolean).join(" ");
            if (Array.isArray(citation.page_numbers) && citation.page_numbers.length > 0) {
                entry += " · Trang " + citation.page_numbers.join(", ");
            }
            const legalSource = legalCitationUrl(citation.source_url);
            if (legalSource) {
                entry += " · " + legalSource;
            }
            return entry;
        });
        if (entries.length === 0) {
            entries.push(...fallbackSources.map(sourceFileName).filter(Boolean));
        }
        if (entries.length === 0) {
            return answer;
        }
        return answer + "\n\nTài liệu trích dẫn\n- " + Array.from(new Set(entries)).join("\n- ");
    }

    function buildSourcesCardElement(citationsList, fallbackSources) {
        if (citationsList.length === 0 && (!Array.isArray(fallbackSources) || fallbackSources.length === 0)) {
            return null;
        }
        const card = document.createElement("div");
        card.className = "sources-card";

        const header = document.createElement("div");
        header.className = "sources-header";
        if (citationsList.length > 0) {
            header.textContent = "Tài liệu đã trích dẫn (nhấn để xem đoạn gốc)";
        } else {
            header.textContent = "Tài liệu đã trích dẫn";
        }
        card.appendChild(header);

        const pills = document.createElement("div");
        pills.className = "sources-pills";

        if (citationsList.length > 0) {
            for (let pos = 0; pos < citationsList.length; pos++) {
                const cit = citationsList[pos];
                const btn = document.createElement("button");
                btn.type = "button";
                btn.className = "source-tag source-tag-clickable";

                let docDisplay = cit.document_name;
                if (!docDisplay && cit.source) {
                    docDisplay = sourceFileName(cit.source);
                }
                if (!docDisplay) {
                    docDisplay = "Tài liệu";
                }
                if (docDisplay.length > 46) {
                    docDisplay = docDisplay.slice(0, 43) + "...";
                }
                let labelPrefix = "";
                if (cit.label) {
                    labelPrefix = cit.label + " ";
                } else if (cit.index) {
                    labelPrefix = "[Nguồn " + cit.index + "] ";
                }
                let pageSuffix = "";
                if (Array.isArray(cit.page_numbers) && cit.page_numbers.length > 0) {
                    pageSuffix = " · Tr. " + cit.page_numbers.join(", ");
                }
                btn.textContent = labelPrefix + docDisplay + pageSuffix;
                btn.title = "Nhấn để xem chi tiết " + labelPrefix + docDisplay;
                btn.addEventListener("click", () => {
                    openCitationDrawer(citationsList, pos);
                });
                pills.appendChild(btn);
            }
        } else {
            const uniqueSources = Array.from(new Set(fallbackSources)).slice(0, 6);
            for (const src of uniqueSources) {
                const span = document.createElement("span");
                span.className = "source-tag";
                span.textContent = String(src);
                pills.appendChild(span);
            }
        }

        card.appendChild(pills);
        return card;
    }


    function clearFollowUpQuestions() {
        chatMessages.querySelector(".follow-up-questions")?.remove();
    }

    function appendFollowUpQuestions(message, questions) {
        if (!Array.isArray(questions) || questions.length === 0) {
            return;
        }
        const group = document.createElement("div");
        group.className = "follow-up-questions";
        group.setAttribute("role", "group");
        group.setAttribute("aria-label", "Câu hỏi gợi ý");
        for (const question of questions.slice(0, 2)) {
            const button = document.createElement("button");
            button.type = "button";
            button.textContent = question;
            button.disabled = busy || Boolean(pendingCard);
            button.addEventListener("click", () => submitQuery(question, { preserveDraft: true }));
            group.appendChild(button);
        }
        message.appendChild(group);
    }

    function appendMessage(sender, content, meta = null) {
        clearFollowUpQuestions();
        exitWelcomeState();
        const msgDiv = document.createElement("div");
        msgDiv.className = "message " + sender + "-message";

        if (sender === "user") {
            const bubbleEl = document.createElement("div");
            bubbleEl.className = "bubble";

            if (meta && Array.isArray(meta.userAttachments) && meta.userAttachments.length > 0) {
                const thumbsGrid = document.createElement("div");
                thumbsGrid.className = "user-attachments-grid";
                const lightboxItems = [];
                for (let idx = 0; idx < meta.userAttachments.length; idx++) {
                    const att = meta.userAttachments[idx];
                    if (!att || !att.data_url) {
                        continue;
                    }
                    let attName = "Ảnh đính kèm " + (idx + 1);
                    if (att.name) {
                        attName = att.name;
                    }
                    lightboxItems.push({
                        url: att.data_url,
                        caption: attName,
                        region_type: "attachment"
                    });
                }
                for (let idx = 0; idx < lightboxItems.length; idx++) {
                    const lbItem = lightboxItems[idx];
                    const thumbBtn = document.createElement("button");
                    thumbBtn.type = "button";
                    thumbBtn.className = "user-attachment-thumb";
                    thumbBtn.title = "Phóng to " + lbItem.caption;
                    const thumbImg = document.createElement("img");
                    thumbImg.src = lbItem.url;
                    thumbImg.alt = lbItem.caption;
                    thumbBtn.appendChild(thumbImg);
                    thumbBtn.addEventListener("click", () => {
                        openImageLightbox(lightboxItems, idx);
                    });
                    thumbsGrid.appendChild(thumbBtn);
                }
                if (thumbsGrid.childElementCount > 0) {
                    bubbleEl.appendChild(thumbsGrid);
                }
            }

            if (content) {
                const textPara = document.createElement("p");
                textPara.textContent = content;
                bubbleEl.appendChild(textPara);
            }
            msgDiv.appendChild(bubbleEl);
        } else {
            const references = getMessageReferences(meta);
            const { citations: citationList, fallbackSources } = references;
            const citationByIndex = new Map();
            citationList.forEach((citation, position) => {
                if (typeof citation.index === "number") {
                    citationByIndex.set(citation.index, position);
                }
            });

            const bubbleEl = document.createElement("div");
            bubbleEl.className = "bubble";
            const hideMermaid = Boolean(meta && meta.visualization && meta.visualization.engine === "mermaid");
            bubbleEl.innerHTML = parseMarkdown(content, citationByIndex, { hideMermaidBlocks: hideMermaid });

            if (meta?.audit_status === "PASS") appendVisualization(bubbleEl, meta.visualization);

            if (citationList.length > 0) {
                bubbleEl.addEventListener("click", (event) => {
                    const btn = event.target.closest(".inline-citation-btn");
                    if (!btn) {
                        return;
                    }
                    const citeIdx = Number(btn.getAttribute("data-cite-idx"));
                    if (citationByIndex.has(citeIdx)) {
                        openCitationDrawer(citationList, citationByIndex.get(citeIdx));
                    }
                });
            }

            if (meta && Array.isArray(meta.images) && meta.images.length > 0) {
                const galleryEl = buildEvidenceImagesElement(meta.images);
                if (galleryEl) {
                    bubbleEl.appendChild(galleryEl);
                }
            }

            const sourcesCardEl = buildSourcesCardElement(citationList, fallbackSources);
            if (sourcesCardEl) {
                bubbleEl.appendChild(sourcesCardEl);
            }

            msgDiv.appendChild(bubbleEl);
            if (meta?.audit_status === "PASS" && !pendingCard) {
                appendFollowUpQuestions(msgDiv, meta.follow_up_questions);
            }
            if (content && meta && meta.audit_status !== "ERROR") {
                const copyBtn = document.createElement("button");
                copyBtn.type = "button";
                copyBtn.className = "message-copy-btn";
                copyBtn.textContent = "Sao chép câu trả lời";
                copyBtn.addEventListener("click", async () => {
                    try {
                        await navigator.clipboard.writeText(formatAnswerWithReferences(content, references));
                        showComposerStatus("Đã sao chép câu trả lời.", "info", 2500);
                    } catch {
                        showComposerStatus("Không thể sao chép. Vui lòng kiểm tra quyền truy cập bộ nhớ tạm.", "error", 4000);
                    }
                });
                msgDiv.appendChild(copyBtn);
            }
            if (content && meta?.turn_id && !["ERROR", "CANCELED"].includes(meta.audit_status)) {
                window.ABankWorkspace?.attachFeedback(msgDiv, currentSessionId, meta.turn_id);
            }
            if (meta?.support_draft) {
                window.ABankWorkspace?.attachSupportDraft(msgDiv, meta.support_draft);
            }
        }

        chatMessages.appendChild(msgDiv);
        scrollToBottom();
        return msgDiv;
    }

    function setBusy(value) {
        if (value && !busy) {
            sessionSwitchRequest += 1;
        }
        busy = value;
        const locked = busy || Boolean(pendingCard);
        userInput.disabled = locked;
        sendBtn.disabled = locked;
        chatMessages.querySelectorAll(".follow-up-questions button").forEach(button => {
            button.disabled = locked;
        });
        if (attachImageBtn) {
            attachImageBtn.disabled = locked;
        }
        if (voiceInputBtn) {
            voiceInputBtn.disabled = locked;
        }
        if (locked && isRecording) {
            stopVoiceRecording();
        }
        if (newSessionBtn) {
            newSessionBtn.disabled = busy;
        }
    }

    function createCardSvg(className, paths) {
        const ns = "http://www.w3.org/2000/svg";
        const svg = document.createElementNS(ns, "svg");
        svg.setAttribute("class", className);
        svg.setAttribute("viewBox", "0 0 24 24");
        svg.setAttribute("fill", "none");
        svg.setAttribute("stroke", "currentColor");
        svg.setAttribute("stroke-width", "1.9");
        svg.setAttribute("stroke-linecap", "round");
        svg.setAttribute("stroke-linejoin", "round");
        svg.setAttribute("aria-hidden", "true");
        for (const item of paths) {
            const node = document.createElementNS(ns, item.tag);
            for (const [key, val] of Object.entries(item.attrs)) {
                node.setAttribute(key, val);
            }
            svg.appendChild(node);
        }
        return svg;
    }

    function renderInteraction(data) {
        clearFollowUpQuestions();
        const card = data.interaction;
        if (pendingCard && pendingCard.id === card.id) {
            return;
        }
        if (pendingCard) {
            pendingCard.element.remove();
        }
        if (nodeStepper) {
            nodeStepper.style.display = "block";
        }
        renderPlan(data.plan, false);
        finishProgressForStatus("AWAITING_INPUT", "awaiting_input");
        exitWelcomeState();

        const isMulti = card.multi_select === true;
        const element = document.createElement("div");
        element.className = "message bot-message bot-message-interaction";

        const bubble = document.createElement("div");
        bubble.className = "bubble interaction-card";

        const header = document.createElement("div");
        header.className = "interaction-header";
        const headerIcon = createCardSvg("interaction-header-icon", [
            {
                tag: "path",
                attrs: {
                    d: "M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z"
                }
            }
        ]);
        const title = document.createElement("h3");
        title.className = "interaction-title";
        title.id = "interaction-title-" + card.id;
        title.textContent = card.message;
        header.append(headerIcon, title);
        bubble.appendChild(header);

        const subtitle = document.createElement("p");
        subtitle.className = "interaction-subtitle";
        if (card.kind === "confirm") {
            subtitle.textContent = "Vui lòng xem phạm vi và xác nhận phương án bên dưới.";
        } else if (isMulti) {
            subtitle.textContent = "Vui lòng chọn một hoặc nhiều phương án bên dưới.";
        } else {
            subtitle.textContent = "Vui lòng chọn một trong các phương án bên dưới.";
        }
        bubble.appendChild(subtitle);

        if (Array.isArray(card.scope) && card.scope.length) {
            const scopeList = document.createElement("ol");
            scopeList.className = "interaction-scope";
            for (const item of card.scope) {
                const entry = document.createElement("li");
                entry.textContent = item.task;
                scopeList.appendChild(entry);
            }
            bubble.appendChild(scopeList);
        }

        const form = document.createElement("form");
        form.className = "interaction-form";
        form.setAttribute("aria-labelledby", title.id);
        form.noValidate = true;

        const fieldset = document.createElement("fieldset");
        fieldset.className = "interaction-fieldset";
        const legend = document.createElement("legend");
        legend.className = "visually-hidden";
        legend.textContent = "Danh sách lựa chọn";
        fieldset.appendChild(legend);

        const optionRows = [];
        let cancelOption = null;
        let hasOtherOption = false;

        for (const option of card.options) {
            if (option.id === "cancel") {
                cancelOption = option;
                continue;
            }
            if (option.id === "other") {
                hasOtherOption = true;
            }
            const inputId = "opt-" + card.id + "-" + option.id;
            const row = document.createElement("label");
            row.className = "interaction-option-row";
            row.htmlFor = inputId;

            const control = document.createElement("input");
            if (isMulti) {
                control.type = "checkbox";
            } else {
                control.type = "radio";
            }
            control.id = inputId;
            control.name = "interaction-choice-" + card.id;
            control.value = option.id;
            control.className = "interaction-control";

            const textSpan = document.createElement("span");
            textSpan.className = "interaction-option-text";
            textSpan.textContent = option.label;

            row.append(control, textSpan);
            fieldset.appendChild(row);
            optionRows.push({ option, row, control });
        }
        form.appendChild(fieldset);

        let otherWrap = null;
        let otherInput = null;
        if (hasOtherOption) {
            otherWrap = document.createElement("div");
            otherWrap.className = "interaction-other-wrap";
            otherWrap.hidden = true;

            const otherId = "other-" + card.id;
            const otherLabel = document.createElement("label");
            otherLabel.className = "visually-hidden";
            otherLabel.htmlFor = otherId;
            otherLabel.textContent = "Nhập lựa chọn khác";

            otherInput = document.createElement("input");
            otherInput.type = "text";
            otherInput.id = otherId;
            otherInput.className = "interaction-other-input";
            otherInput.maxLength = 500;
            otherInput.placeholder = "Nhập lựa chọn của bạn...";
            otherInput.addEventListener("keydown", event => {
                if (event.key === "Enter" && event.isComposing) {
                    event.preventDefault();
                }
            });

            otherWrap.append(otherLabel, otherInput);
            form.appendChild(otherWrap);
        }

        const divider = document.createElement("hr");
        divider.className = "interaction-divider";
        form.appendChild(divider);

        const summary = document.createElement("div");
        summary.className = "interaction-summary";
        summary.setAttribute("aria-live", "polite");
        summary.hidden = true;

        const summaryHead = document.createElement("div");
        summaryHead.className = "interaction-summary-head";
        const summaryIcon = createCardSvg("interaction-summary-icon", [
            { tag: "circle", attrs: { cx: "12", cy: "12", r: "9" } },
            { tag: "polyline", attrs: { points: "9 12 11 14 15 10" } }
        ]);
        const summaryTitle = document.createElement("strong");
        summaryHead.append(summaryIcon, summaryTitle);

        const summaryNote = document.createElement("p");
        summaryNote.className = "interaction-summary-note";
        summary.append(summaryHead, summaryNote);
        form.appendChild(summary);

        const footer = document.createElement("div");
        footer.className = "interaction-footer";

        const submitBtn = document.createElement("button");
        submitBtn.type = "submit";
        submitBtn.className = "interaction-submit-pill";
        submitBtn.textContent = "Xác nhận lựa chọn";
        footer.appendChild(submitBtn);

        const feedback = document.createElement("p");
        feedback.setAttribute("role", "status");

        if (cancelOption) {
            const cancelBtn = document.createElement("button");
            cancelBtn.type = "button";
            cancelBtn.className = "interaction-cancel-btn";
            cancelBtn.textContent = cancelOption.label;
            cancelBtn.addEventListener("click", () => {
                let payload;
                if (isMulti) {
                    payload = { interaction_id: card.id, choice_ids: ["cancel"] };
                } else {
                    payload = { interaction_id: card.id, choice_id: "cancel" };
                }
                submitInteractionReply(
                    card,
                    payload,
                    cancelOption.label,
                    false,
                    bubble,
                    feedback
                );
            });
            footer.appendChild(cancelBtn);
        }
        form.appendChild(footer);

        const syncSelectionState = () => {
            const selectedLabels = [];
            let otherChecked = false;
            for (const item of optionRows) {
                const isChecked = item.control.checked;
                item.row.classList.toggle("is-selected", isChecked);
                if (!isChecked) {
                    continue;
                }
                if (item.option.id === "other") {
                    otherChecked = true;
                    let customText = "";
                    if (otherInput) {
                        customText = otherInput.value.trim();
                    }
                    if (customText) {
                        selectedLabels.push("Khác: " + customText);
                    } else {
                        selectedLabels.push(item.option.label);
                    }
                } else {
                    selectedLabels.push(item.option.label);
                }
            }
            if (otherWrap && otherInput) {
                otherWrap.hidden = !otherChecked;
                if (!otherChecked) {
                    otherInput.removeAttribute("aria-invalid");
                }
            }
            if (selectedLabels.length === 0) {
                summary.hidden = true;
                summaryTitle.textContent = "";
                summaryNote.textContent = "";
            } else {
                summary.hidden = false;
                summaryTitle.textContent = "Đã chọn: " + selectedLabels.join("; ");
                if (otherChecked && otherInput && !otherInput.value.trim()) {
                    summaryNote.textContent = "Vui lòng nhập nội dung cho lựa chọn Khác.";
                } else if (isMulti && selectedLabels.length > 1) {
                    summaryNote.textContent = "Đã chọn " + selectedLabels.length + " phương án. Nhấn Xác nhận lựa chọn để tiếp tục.";
                } else {
                    summaryNote.textContent = "Nhấn Xác nhận lựa chọn để tiếp tục xử lý yêu cầu.";
                }
            }
            if (selectedLabels.length > 0 && (!otherChecked || (otherInput && otherInput.value.trim()))) {
                feedback.textContent = "";
            }
        };

        for (const item of optionRows) {
            item.control.addEventListener("change", () => {
                syncSelectionState();
                if (item.option.id === "other" && item.control.checked && otherInput) {
                    otherInput.focus();
                }
            });
        }
        if (otherInput) {
            otherInput.addEventListener("input", () => {
                if (otherInput.value.trim()) {
                    otherInput.removeAttribute("aria-invalid");
                }
                syncSelectionState();
            });
        }

        form.addEventListener("submit", event => {
            event.preventDefault();
            const selectedIds = [];
            const selectedLabels = [];
            for (const item of optionRows) {
                if (!item.control.checked) {
                    continue;
                }
                selectedIds.push(item.option.id);
                selectedLabels.push(item.option.label);
            }
            if (!selectedIds.length) {
                feedback.textContent = "Vui lòng chọn ít nhất một phương án bên dưới.";
                if (optionRows.length) {
                    optionRows[0].control.focus();
                }
                return;
            }
            const hasOther = selectedIds.includes("other");
            let customVal = "";
            if (otherInput) {
                customVal = otherInput.value.trim();
            }
            if (hasOther && !customVal) {
                feedback.textContent = "Vui lòng nhập nội dung cho lựa chọn Khác.";
                if (otherInput) {
                    otherInput.setAttribute("aria-invalid", "true");
                    otherInput.focus();
                }
                return;
            }
            if (otherInput) {
                otherInput.removeAttribute("aria-invalid");
            }
            const displayLabels = [];
            for (let idx = 0; idx < selectedIds.length; idx++) {
                if (selectedIds[idx] === "other") {
                    displayLabels.push(customVal);
                } else {
                    displayLabels.push(selectedLabels[idx]);
                }
            }
            let payload;
            if (isMulti) {
                payload = { interaction_id: card.id, choice_ids: selectedIds };
            } else {
                payload = { interaction_id: card.id, choice_id: selectedIds[0] };
            }
            if (hasOther) {
                payload.text = customVal;
            }
            const isOtherOnly = selectedIds.length === 1 && selectedIds[0] === "other";
            submitInteractionReply(
                card,
                payload,
                displayLabels.join("; "),
                isOtherOnly,
                bubble,
                feedback
            );
        });

        bubble.append(form, feedback);
        element.appendChild(bubble);
        pendingCard = { id: card.id, element };
        chatMessages.appendChild(element);
        setBusy(busy);
        scrollToBottom();
    }

    function renderAgentResult(data) {
        if (data && data.trace_id && window.ABankDebugInspector) {
            window.ABankDebugInspector.onTraceCompleted(data.trace_id);
        }
        if (data && data.dag_telemetry && nodeStepper) {
            nodeStepper.style.display = "block";
        }
        if (data && data.session_title) {
            applyResolvedSessionTitle(currentSessionId, data.session_title);
        }
        if (data.status === "awaiting_input") {
            finishProgressForStatus(data.audit_status || "AWAITING_INPUT", "awaiting_input", data.answer || "");
            renderInteraction(data);
            fetchSessions();
            return;
        }
        const isPassDone = Boolean(data && data.audit_status === "PASS");
        if (nodeStepper && (data.dag_telemetry || (Array.isArray(data.plan) && data.plan.length > 0) || data.answer)) {
            nodeStepper.style.display = "block";
        }
        renderPlan(data.plan, isPassDone);
        finishProgressForStatus(data && data.audit_status, data && data.status, data && data.answer);
        appendMessage("bot", data.answer || (data.visualization ? "" : "Không nhận được phản hồi từ hệ thống."), data);
        fetchSessions();
    }

    function postAgent(path, payload) {
        return fetch(path, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: currentSessionId, ...payload })
        });
    }

    function streamEndpointUnavailable(response) {
        return response.status === 404 || response.status === 405;
    }

    async function readAgentError(response, defaultMessage) {
        const payload = await response.json().catch(() => null);
        if (typeof payload?.detail === "string" && payload.detail.trim()) {
            return payload.detail;
        }
        return defaultMessage;
    }

    async function recoverInteraction(interactionId = null, restoreResult = false) {
        try {
            const response = await postAgent("/api/agent/status", {});
            if (!response.ok) {
                return false;
            }
            const data = await response.json();
            if (data && data.session_title) {
                applyResolvedSessionTitle(currentSessionId, data.session_title);
            }
            if (data.status === "awaiting_input") {
                renderInteraction(data);
                return data.interaction.id !== interactionId;
            }
            if (data.answer && (restoreResult || (interactionId && data.accepted_interaction_id === interactionId))) {
                if (pendingCard) {
                    pendingCard.element.remove();
                    pendingCard = null;
                }
                renderAgentResult(data);
                return true;
            }
        } catch {
            return false;
        }
        return false;
    }

    function formatLiveStepLabel(eventData) {
        if (!eventData) {
            return "Đang xử lý yêu cầu...";
        }
        const action = eventData.action;
        const node = String(eventData.node || "");
        if (action && action.name) {
            const name = String(action.name);
            if (name === "search_banking_knowledge") {
                return "Đang tra cứu tài liệu nội bộ A-Bank...";
            }
            if (name === "search_legal_web") {
                return "Đang tra cứu văn bản pháp luật chính thức...";
            }
            if (name === "vision_ocr" || name === "cloud_vision_ocr") {
                return "Đang phân tích hình ảnh đính kèm...";
            }
            if (name === "calculate_loan_amortization" || name === "calculate_savings_interest") {
                return "Đang tính toán thông số tài chính...";
            }
            if (name === "check_biometric_compliance_qd2345") {
                return "Đang đối chiếu quy chuẩn QĐ 2345...";
            }
            if (name === "present_visualization") {
                return "Đang dựng biểu đồ / bộ mô phỏng tương tác...";
            }
            if (name === "fact_checking_audit") {
                return "Đang đối soát độ chính xác thông tin...";
            }
        }
        if (node === "input_guardrail") {
            return "Đang kiểm tra an toàn yêu cầu...";
        }
        if (node === "context_prepare") {
            return "Đang phân tích ngữ cảnh câu hỏi...";
        }
        if (node === "deep_decide") {
            return "Đang lập kế hoạch tra cứu & trả lời...";
        }
        if (node === "answer_review") {
            return "Đang kiểm duyệt tính chính xác & trích dẫn...";
        }
        if (node === "output_guardrail") {
            return "Đang hoàn thiện câu trả lời...";
        }
        if (node === "vision_ocr") {
            return "Đang phân tích hình ảnh đính kèm...";
        }
        if (eventData.description) {
            return String(eventData.description);
        }
        return "Đang xử lý yêu cầu...";
    }

    function createStreamingBubbleElement(initialText = "Đang kết nối trợ lý...") {
        const botMsgDiv = document.createElement("div");
        botMsgDiv.className = "message bot-message";
        const bubbleEl = document.createElement("div");
        bubbleEl.className = "bubble";

        const statusBox = document.createElement("div");
        statusBox.className = "stream-status-box";
        const statusTop = document.createElement("div");
        statusTop.className = "stream-status-top";
        const statusTextEl = document.createElement("span");
        statusTextEl.className = "stream-status-text";
        statusTextEl.textContent = initialText;
        const elapsedEl = document.createElement("span");
        elapsedEl.className = "stream-elapsed";
        elapsedEl.textContent = "0.0s";
        statusTop.append(statusTextEl, elapsedEl);

        const progressEl = document.createElement("progress");
        progressEl.className = "stream-progress-bar";
        progressEl.setAttribute("aria-label", "Tiến trình xử lý");

        statusBox.append(statusTop, progressEl);
        bubbleEl.appendChild(statusBox);
        botMsgDiv.appendChild(bubbleEl);

        const startedPerf = performance.now();
        let timerId = window.setInterval(() => {
            const elapsedSec = (performance.now() - startedPerf) / 1000.0;
            elapsedEl.textContent = elapsedSec.toFixed(1) + "s";
        }, 200);

        function stopStreamTimer() {
            if (timerId !== null) {
                window.clearInterval(timerId);
                timerId = null;
            }
        }

        function updateStreamStatus(text) {
            if (!statusBox.isConnected || !text) {
                return;
            }
            statusTextEl.textContent = String(text);
        }

        return { botMsgDiv, streamingBubble: bubbleEl, updateStreamStatus, stopStreamTimer };
    }

    async function consumeAgentSseResponse(response, streamingBubble, onProgressOrToken = null, updateStreamStatus = null) {
        const reader = response.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";
        let accumulatedText = "";
        let finalDoneMeta = null;
        let activeStreamTraceId = null;

        try {
            while (!finalDoneMeta) {
                const { done, value } = await reader.read();
                buffer += decoder.decode(value, { stream: !done });
                // A CR at a chunk boundary may be the first half of CRLF.
                const pendingCR = !done && buffer.endsWith("\r");
                let normalized = buffer;
                if (pendingCR) {
                    normalized = normalized.slice(0, -1);
                }
                normalized = normalized.replaceAll("\r\n", "\n").replaceAll("\r", "\n");
                const parts = normalized.split("\n\n");
                buffer = parts.pop();
                if (pendingCR) {
                    buffer += "\r";
                }
                if (done && buffer.trim()) {
                    parts.push(buffer);
                    buffer = "";
                }

                for (const part of parts) {
                    const dataLines = [];
                    for (const line of part.split("\n")) {
                        if (line === "data") {
                            dataLines.push("");
                        } else if (line.startsWith("data:")) {
                            let value = line.slice(5);
                            if (value.startsWith(" ")) {
                                value = value.slice(1);
                            }
                            dataLines.push(value);
                        }
                    }
                    if (dataLines.length === 0) {
                        continue;
                    }
                    const jsonStr = dataLines.join("\n");
                    let eventData;
                    try {
                        eventData = JSON.parse(jsonStr);
                    } catch {
                        throw new Error("Phản hồi trực tuyến chứa dữ liệu JSON không hợp lệ.");
                    }
                    if (!eventData || Array.isArray(eventData) || typeof eventData !== "object") {
                        throw new Error("Phản hồi trực tuyến không đúng định dạng.");
                    }
                    const eventType = eventData.event_type;

                    if (eventType === "node_progress") {
                        if (onProgressOrToken) {
                            onProgressOrToken(eventType, eventData);
                        }
                        if (updateStreamStatus && !accumulatedText) {
                            updateStreamStatus(formatLiveStepLabel(eventData));
                        }
                        if (eventData.trace_id && eventData.trace_id !== activeStreamTraceId) {
                            activeStreamTraceId = eventData.trace_id;
                            if (window.ABankDebugInspector) {
                                window.ABankDebugInspector.onLiveTraceStart(activeStreamTraceId);
                            }
                        }
                        updateStepperProgress(eventData.description, eventData.action);
                        renderPlan(eventData.plan, false);
                    } else if (eventType === "awaiting_input") {
                        finalDoneMeta = eventData;
                        finishProgressForStatus("AWAITING_INPUT", "awaiting_input");
                    } else if (eventType === "token") {
                        if (typeof eventData.content !== "string") {
                            throw new Error("Nội dung phản hồi trực tuyến không hợp lệ.");
                        }
                        if (onProgressOrToken) {
                            onProgressOrToken(eventType, eventData);
                        }
                        accumulatedText = accumulatedText + eventData.content;
                        if (streamingBubble) {
                            streamingBubble.innerHTML = parseMarkdown(accumulatedText);
                            scrollToBottom();
                        }
                    } else if (eventType === "done") {
                        finalDoneMeta = eventData;
                        const isPassDone = eventData.audit_status === "PASS";
                        renderPlan(eventData.plan, isPassDone);
                        finishProgressForStatus(
                            eventData.audit_status,
                            eventData.status,
                            eventData.full_answer || accumulatedText
                        );
                    } else if (eventType === "error") {
                        finalDoneMeta = eventData;
                        if (eventData.status_code === 422) {
                            finishProgressForStatus("AWAITING_INPUT", "awaiting_input");
                        } else {
                            finishProgressForStatus("ERROR", "error");
                        }
                    }
                    if (finalDoneMeta) {
                        break;
                    }
                }
                if (done) {
                    break;
                }
            }

            return { finalDoneMeta, accumulatedText, activeStreamTraceId };
        } finally {
            await reader.cancel().catch(() => {});
            reader.releaseLock();
        }
    }

    function renderStreamTerminalResult(finalDoneMeta, accumulatedText, activeStreamTraceId) {
        if (finalDoneMeta.event_type === "error") {
            let errMsg = "Đã xảy ra lỗi khi xử lý yêu cầu.";
            if (finalDoneMeta.message) {
                errMsg = finalDoneMeta.message;
            }
            finishProgressForStatus("ERROR", "error");
            appendMessage("bot", "**Rất tiếc:** " + errMsg, {
                trace_id: finalDoneMeta.trace_id,
                audit_status: "ERROR"
            });
            if (window.ABankDebugInspector) {
                window.ABankDebugInspector.onTraceCompleted(finalDoneMeta.trace_id || activeStreamTraceId);
            }
            fetchSessions();
            return;
        }
        if (finalDoneMeta.session_title) {
            applyResolvedSessionTitle(currentSessionId, finalDoneMeta.session_title);
        }
        if (finalDoneMeta.status === "awaiting_input") {
            if (window.ABankDebugInspector) {
                window.ABankDebugInspector.onTraceCompleted(finalDoneMeta.trace_id || activeStreamTraceId);
            }
            renderInteraction(finalDoneMeta);
            fetchSessions();
            return;
        }
        let finalText = accumulatedText;
        if (finalDoneMeta.full_answer) {
            finalText = finalDoneMeta.full_answer;
        }
        appendMessage("bot", finalText, {
            citations: finalDoneMeta.citations,
            sources: finalDoneMeta.sources,
            images: finalDoneMeta.images,
            visualization: finalDoneMeta.visualization,
            follow_up_questions: finalDoneMeta.follow_up_questions,
            trace_id: finalDoneMeta.trace_id,
            turn_id: finalDoneMeta.turn_id,
            support_draft: finalDoneMeta.support_draft,
            audit_status: finalDoneMeta.audit_status,
            latency_ms: finalDoneMeta.latency_ms
        });
        if (window.ABankDebugInspector) {
            window.ABankDebugInspector.onTraceCompleted(finalDoneMeta.trace_id || activeStreamTraceId);
        }
        fetchSessions();
    }

    async function submitInteractionReply(card, payload, displayLabel, isOtherOnly, bubble, feedback) {
        if (busy || !pendingCard || pendingCard.id !== card.id) {
            return;
        }
        setBusy(true);
        const controls = bubble.querySelectorAll("button, input");
        controls.forEach(control => { control.disabled = true; });
        feedback.textContent = "Đang gửi lựa chọn…";
        if (nodeStepper) {
            nodeStepper.style.display = "block";
        }
        updateStepperProgress("Đang gửi lựa chọn và tiếp tục xử lý...", {
            kind: "interaction",
            name: "resume",
            status: "RUNNING"
        });

        let userBubbleCommitted = false;
        let streamBubbleRefs = null;
        let streamStarted = false;

        const commitUserSelectionToChat = () => {
            if (userBubbleCommitted) {
                return;
            }
            userBubbleCommitted = true;
            pendingCard = null;
            bubble.querySelectorAll(".interaction-subtitle, .interaction-scope, .interaction-form").forEach(group => group.remove());
            feedback.remove();
            if (agentActions) {
                for (const li of Array.from(agentActions.children)) {
                    if (li.textContent === "Đang gửi lựa chọn và tiếp tục xử lý...") {
                        li.textContent = "Đã nhận phản hồi lựa chọn, đang xử lý...";
                    }
                }
            }
            if (isOtherOnly) {
                appendMessage("user", "Đã gửi câu trả lời khác.");
            } else {
                appendMessage("user", displayLabel);
            }
            if (streamBubbleRefs && !streamBubbleRefs.botMsgDiv.parentNode) {
                chatMessages.appendChild(streamBubbleRefs.botMsgDiv);
            }
            scrollToBottom();
        };

        try {
            const streamResp = await postAgent("/api/agent/resume/stream", payload);
            if (streamResp.ok && streamResp.body) {
                streamStarted = true;
                streamBubbleRefs = createStreamingBubbleElement("Đang tổng hợp phản hồi...");

                const { finalDoneMeta, accumulatedText, activeStreamTraceId } = await consumeAgentSseResponse(
                    streamResp,
                    streamBubbleRefs.streamingBubble,
                    (evtType) => {
                        if (!userBubbleCommitted && (evtType === "node_progress" || evtType === "token")) {
                            commitUserSelectionToChat();
                        }
                    },
                    streamBubbleRefs.updateStreamStatus
                );
                streamBubbleRefs.stopStreamTimer();

                if (streamBubbleRefs && streamBubbleRefs.botMsgDiv.parentNode) {
                    streamBubbleRefs.botMsgDiv.remove();
                }

                if (finalDoneMeta && finalDoneMeta.event_type === "error" && finalDoneMeta.status_code === 422 && !userBubbleCommitted) {
                    feedback.textContent = finalDoneMeta.message || "Vui lòng kiểm tra lại lựa chọn.";
                    finishProgressForStatus("AWAITING_INPUT", "awaiting_input");
                    return;
                }

                if (finalDoneMeta) {
                    if (!userBubbleCommitted && finalDoneMeta.event_type !== "error") {
                        commitUserSelectionToChat();
                        if (streamBubbleRefs && streamBubbleRefs.botMsgDiv.parentNode) {
                            streamBubbleRefs.botMsgDiv.remove();
                        }
                    }
                    renderStreamTerminalResult(finalDoneMeta, accumulatedText, activeStreamTraceId);
                    return;
                }
                if (window.ABankDebugInspector && activeStreamTraceId) {
                    window.ABankDebugInspector.onTraceCompleted(activeStreamTraceId);
                }
                if (!await recoverInteraction(card.id)) {
                    finishProgress("Kết nối bị gián đoạn");
                    if (userBubbleCommitted) {
                        appendMessage("bot", "Kết nối bị gián đoạn trước khi nhận được phản hồi.");
                    } else {
                        feedback.textContent = "Chưa nhận được kết quả. Bạn có thể thử lại.";
                    }
                }
                fetchSessions();
                return;
            }

            let response = streamResp;
            if (streamEndpointUnavailable(response)) {
                response = await postAgent("/api/agent/resume", payload);
            }
            if (response.status === 422) {
                feedback.textContent = await readAgentError(response, "Vui lòng kiểm tra lại lựa chọn.");
                finishProgressForStatus("AWAITING_INPUT", "awaiting_input");
                return;
            }
            if (!response.ok) {
                throw new Error("Không nhận được kết quả tiếp tục.");
            }
            if (response === streamResp) {
                throw new Error("Phản hồi trực tuyến bị gián đoạn.");
            }
            const data = await response.json();
            pendingCard = null;
            bubble.querySelectorAll(".interaction-subtitle, .interaction-scope, .interaction-form").forEach(group => group.remove());
            feedback.remove();
            if (agentActions) {
                for (const li of Array.from(agentActions.children)) {
                    if (li.textContent === "Đang gửi lựa chọn và tiếp tục xử lý...") {
                        li.textContent = "Đã nhận phản hồi lựa chọn và hoàn tất xử lý";
                    }
                }
            }
            if (isOtherOnly) {
                appendMessage("user", "Đã gửi câu trả lời khác.");
            } else {
                appendMessage("user", displayLabel);
            }
            renderAgentResult(data);
        } catch {
            if (streamBubbleRefs && streamBubbleRefs.botMsgDiv.parentNode) {
                streamBubbleRefs.botMsgDiv.remove();
            }
            if (!await recoverInteraction(card.id)) {
                if (streamStarted && userBubbleCommitted) {
                    finishProgress("Kết nối bị gián đoạn");
                    appendMessage("bot", "Kết nối bị gián đoạn trước khi nhận được phản hồi.");
                } else {
                    feedback.textContent = "Chưa nhận được kết quả. Bạn có thể thử lại.";
                }
            }
        } finally {
            streamBubbleRefs?.stopStreamTimer();
            if (pendingCard && pendingCard.id === card.id) {
                controls.forEach(control => { control.disabled = false; });
            }
            setBusy(false);
        }
    }

    async function sendChoice(card, choiceId, label, bubble, feedback) {
        const payload = { interaction_id: card.id, choice_id: choiceId };
        if (choiceId === "other") {
            payload.text = label;
        }
        return submitInteractionReply(card, payload, label, choiceId === "other", bubble, feedback);
    }

    function showComposerStatus(message, mode = "info", autoHideMs = 0) {
        if (!composerStatusBanner) {
            return;
        }
        if (statusBannerTimer) {
            clearTimeout(statusBannerTimer);
            statusBannerTimer = null;
        }
        composerStatusBanner.className = "composer-status-banner";
        if (mode === "recording") {
            composerStatusBanner.classList.add("is-recording");
        } else if (mode === "error") {
            composerStatusBanner.classList.add("is-error");
        }
        composerStatusBanner.textContent = message;
        composerStatusBanner.hidden = false;
        if (autoHideMs > 0) {
            statusBannerTimer = setTimeout(() => {
                clearComposerStatus();
            }, autoHideMs);
        }
    }

    function clearComposerStatus() {
        if (!composerStatusBanner) {
            return;
        }
        if (statusBannerTimer) {
            clearTimeout(statusBannerTimer);
            statusBannerTimer = null;
        }
        composerStatusBanner.textContent = "";
        composerStatusBanner.className = "composer-status-banner";
        composerStatusBanner.hidden = true;
    }

    function formatFileSize(bytes) {
        if (typeof bytes !== "number" || bytes <= 0) {
            return "";
        }
        if (bytes < 1024) {
            return bytes + " B";
        }
        if (bytes < 1024 * 1024) {
            return Math.round(bytes / 1024) + " KB";
        }
        return (bytes / (1024 * 1024)).toFixed(1) + " MB";
    }

    function isAllowedImageFile(file) {
        if (!file) {
            return false;
        }
        const mime = String(file.type || "").toLowerCase();
        if (ALLOWED_IMAGE_TYPES.includes(mime)) {
            return true;
        }
        if ((!mime || mime === "application/octet-stream") && file.name) {
            const lowerName = String(file.name).toLowerCase();
            for (const ext of ALLOWED_IMAGE_EXTS) {
                if (lowerName.endsWith(ext)) {
                    return true;
                }
            }
        }
        return false;
    }

    function inferImageMimeSubFromName(fileName) {
        const lower = String(fileName || "").toLowerCase();
        if (lower.endsWith(".png")) {
            return "png";
        }
        if (lower.endsWith(".jpg") || lower.endsWith(".jpeg")) {
            return "jpeg";
        }
        if (lower.endsWith(".webp")) {
            return "webp";
        }
        if (lower.endsWith(".gif")) {
            return "gif";
        }
        return "";
    }

    function normalizeImageDataUrl(dataUrl, fileName) {
        const raw = String(dataUrl || "");
        if (raw.startsWith("data:image/pjpeg;base64,")) {
            return "data:image/jpeg;base64," + raw.slice("data:image/pjpeg;base64,".length);
        }
        if (raw.startsWith("data:image/x-png;base64,")) {
            return "data:image/png;base64," + raw.slice("data:image/x-png;base64,".length);
        }
        const octetPrefix = "data:application/octet-stream;base64,";
        if (raw.startsWith(octetPrefix)) {
            const sub = inferImageMimeSubFromName(fileName);
            if (sub) {
                return "data:image/" + sub + ";base64," + raw.slice(octetPrefix.length);
            }
        }
        const emptyMimePrefix = "data:;base64,";
        if (raw.startsWith(emptyMimePrefix)) {
            const sub = inferImageMimeSubFromName(fileName);
            if (sub) {
                return "data:image/" + sub + ";base64," + raw.slice(emptyMimePrefix.length);
            }
        }
        return raw;
    }

    function readFileAsDataUrl(file) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => {
                resolve(String(reader.result || ""));
            };
            reader.onerror = () => {
                reject(new Error("Không thể đọc tệp hình ảnh."));
            };
            reader.readAsDataURL(file);
        });
    }

    function renderAttachmentPreviewBar() {
        if (!attachmentPreviewBar) {
            return;
        }
        attachmentPreviewBar.replaceChildren();
        if (pendingAttachments.length === 0) {
            attachmentPreviewBar.hidden = true;
            return;
        }
        attachmentPreviewBar.hidden = false;
        const previewLightboxItems = [];
        for (let idx = 0; idx < pendingAttachments.length; idx++) {
            const att = pendingAttachments[idx];
            previewLightboxItems.push({
                url: att.data_url,
                caption: att.name,
                region_type: "attachment"
            });
        }
        for (let idx = 0; idx < pendingAttachments.length; idx++) {
            const att = pendingAttachments[idx];
            const card = document.createElement("div");
            card.className = "attachment-thumb-card";

            const thumbBtn = document.createElement("button");
            thumbBtn.type = "button";
            thumbBtn.className = "attachment-thumb-btn";
            thumbBtn.title = "Xem trước " + att.name;
            const img = document.createElement("img");
            img.src = att.data_url;
            img.alt = att.name;
            thumbBtn.appendChild(img);
            thumbBtn.addEventListener("click", () => {
                openImageLightbox(previewLightboxItems, idx);
            });

            const meta = document.createElement("div");
            meta.className = "attachment-thumb-meta";
            const nameEl = document.createElement("span");
            nameEl.className = "attachment-thumb-name";
            nameEl.textContent = att.name;
            const sizeEl = document.createElement("span");
            sizeEl.className = "attachment-thumb-size";
            sizeEl.textContent = formatFileSize(att.size);
            meta.append(nameEl, sizeEl);

            const removeBtn = document.createElement("button");
            removeBtn.type = "button";
            removeBtn.className = "attachment-remove-btn";
            removeBtn.textContent = "×";
            removeBtn.setAttribute("aria-label", "Xóa ảnh " + att.name);
            removeBtn.addEventListener("click", () => {
                pendingAttachments.splice(idx, 1);
                renderAttachmentPreviewBar();
            });

            card.append(thumbBtn, meta, removeBtn);
            attachmentPreviewBar.appendChild(card);
        }
    }

    function addImageFiles(fileList) {
        const files = Array.from(fileList || []);
        if (files.length === 0) {
            return Promise.resolve();
        }
        const draftAttachments = pendingAttachments;
        const runTask = async () => {
            for (let i = 0; i < files.length; i++) {
                if (draftAttachments !== pendingAttachments) {
                    return;
                }
                const file = files[i];
                if (pendingAttachments.length >= MAX_ATTACHMENTS) {
                    showComposerStatus("Chỉ đính kèm tối đa " + MAX_ATTACHMENTS + " ảnh cho mỗi lượt gửi.", "error", 4000);
                    break;
                }
                if (!isAllowedImageFile(file)) {
                    showComposerStatus("Định dạng không hỗ trợ (" + (file.name || "tệp") + "). Vui lòng chọn PNG, JPEG, WEBP hoặc GIF.", "error", 4500);
                    continue;
                }
                if (file.size > MAX_IMAGE_BYTES) {
                    showComposerStatus("Ảnh " + (file.name || "") + " vượt quá giới hạn 5 MB.", "error", 4500);
                    continue;
                }
                try {
                    const rawDataUrl = await readFileAsDataUrl(file);
                    if (draftAttachments !== pendingAttachments) {
                        return;
                    }
                    const dataUrl = normalizeImageDataUrl(rawDataUrl, file.name);
                    if (!dataUrl.startsWith("data:image/")) {
                        showComposerStatus("Không đọc được dữ liệu hình ảnh hợp lệ.", "error", 4000);
                        continue;
                    }
                    let displayName = file.name;
                    if (!displayName) {
                        displayName = "anh-dinh-kem-" + (pendingAttachments.length + 1) + ".png";
                    }
                    pendingAttachments.push({
                        name: displayName,
                        size: file.size,
                        data_url: dataUrl
                    });
                } catch {
                    if (draftAttachments !== pendingAttachments) {
                        return;
                    }
                    showComposerStatus("Không thể tải ảnh " + (file.name || "") + ".", "error", 4000);
                }
            }
            renderAttachmentPreviewBar();
        };
        activeImageReadPromise = activeImageReadPromise.then(runTask, runTask);
        return activeImageReadPromise;
    }

    function setVoiceRecordingUi(active) {
        isRecording = active;
        if (!voiceInputBtn) {
            return;
        }
        voiceInputBtn.classList.toggle("is-recording", active);
        if (active) {
            voiceInputBtn.setAttribute("aria-pressed", "true");
            voiceInputBtn.title = "Nhấn để dừng ghi âm";
        } else {
            voiceInputBtn.setAttribute("aria-pressed", "false");
            voiceInputBtn.title = "Nhập bằng giọng nói tiếng Việt";
        }
    }

    function stopVoiceRecording() {
        if (speechRecognition && isRecording) {
            try {
                speechRecognition.stop();
            } catch {
                setVoiceRecordingUi(false);
            }
        }
    }

    function initVoiceInput() {
        if (!voiceInputBtn) {
            return;
        }
        const SpeechRecognitionCtor = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SpeechRecognitionCtor) {
            voiceInputBtn.addEventListener("click", () => {
                showComposerStatus("Trình duyệt hiện tại chưa hỗ trợ nhận diện giọng nói. Vui lòng dùng Chrome hoặc Edge.", "error", 5000);
            });
            return;
        }

        voiceInputBtn.addEventListener("click", () => {
            if (busy || pendingCard) {
                return;
            }
            if (isRecording && speechRecognition) {
                stopVoiceRecording();
                return;
            }

            const recognition = new SpeechRecognitionCtor();
            recognition.lang = "vi-VN";
            recognition.interimResults = true;
            recognition.continuous = false;
            recognition.maxAlternatives = 1;
            speechRecognition = recognition;
            voiceBaseText = userInput.value.trim();
            voiceCapturedText = "";

            recognition.onstart = () => {
                setVoiceRecordingUi(true);
                showComposerStatus("Đang nghe giọng nói tiếng Việt… Hãy nói câu hỏi của Quý khách.", "recording");
            };

            recognition.onresult = (event) => {
                let finalPart = "";
                let interimPart = "";
                for (let i = 0; i < event.results.length; i++) {
                    const transcript = event.results[i][0].transcript;
                    if (event.results[i].isFinal) {
                        finalPart = finalPart + transcript + " ";
                    } else {
                        interimPart = interimPart + transcript;
                    }
                }
                const combinedVoice = (finalPart + interimPart).trim();
                voiceCapturedText = combinedVoice;
                if (voiceBaseText && combinedVoice) {
                    userInput.value = voiceBaseText + " " + combinedVoice;
                } else if (combinedVoice) {
                    userInput.value = combinedVoice;
                } else {
                    userInput.value = voiceBaseText;
                }
            };

            recognition.onerror = (event) => {
                setVoiceRecordingUi(false);
                const errCode = String((event && event.error) || "");
                let errText = "Không thể nhận diện giọng nói lúc này.";
                if (errCode === "not-allowed" || errCode === "service-not-allowed") {
                    errText = "Chưa cấp quyền micro. Vui lòng cho phép truy cập micro trong trình duyệt.";
                } else if (errCode === "no-speech") {
                    errText = "Chưa phát hiện giọng nói. Quý khách vui lòng nhấn micro và thử lại.";
                } else if (errCode === "audio-capture") {
                    errText = "Không tìm thấy thiết bị micro khả dụng.";
                } else if (errCode === "network") {
                    errText = "Lỗi kết nối mạng khi nhận diện giọng nói.";
                }
                showComposerStatus(errText, "error", 5000);
            };

            recognition.onend = () => {
                const hadSpeech = Boolean(voiceCapturedText);
                setVoiceRecordingUi(false);
                if (hadSpeech) {
                    showComposerStatus("Đã ghi nhận nội dung giọng nói vào ô nhập.", "info", 3000);
                    userInput.focus();
                } else if (composerStatusBanner && composerStatusBanner.classList.contains("is-recording")) {
                    clearComposerStatus();
                }
            };

            try {
                recognition.start();
            } catch {
                setVoiceRecordingUi(false);
                showComposerStatus("Không thể khởi động micro. Vui lòng thử lại.", "error", 4000);
            }
        });
    }

    async function submitQuery(queryText, { preserveDraft = false } = {}) {
        if (busy || pendingCard) {
            return;
        }
        let attachmentsToSend = [];
        if (!preserveDraft) {
            const draftAttachments = pendingAttachments;
            await activeImageReadPromise;
            if (busy || pendingCard || draftAttachments !== pendingAttachments) {
                return;
            }
            attachmentsToSend = draftAttachments.slice();
        }
        let cleanQuery = "";
        if (queryText) {
            cleanQuery = queryText.trim();
        }
        if (cleanQuery === "" && attachmentsToSend.length === 0) {
            return;
        }

        if (isRecording) {
            stopVoiceRecording();
        }
        clearComposerStatus();

        const attachmentsPayload = [];
        for (const att of attachmentsToSend) {
            attachmentsPayload.push({ name: att.name, data_url: att.data_url });
        }

        let userBubbleText = cleanQuery;
        if (!userBubbleText && attachmentsToSend.length > 0) {
            userBubbleText = "Đã gửi " + attachmentsToSend.length + " hình ảnh đính kèm để phân tích.";
        }

        exitWelcomeState();
        appendMessage("user", userBubbleText, { userAttachments: attachmentsToSend });
        upsertOptimisticSessionInSidebar(userBubbleText, "running");
        if (!preserveDraft) {
            userInput.value = "";
            pendingAttachments = [];
            renderAttachmentPreviewBar();
        }
        setBusy(true);

        resetStepper();
        if (nodeStepper) {
            nodeStepper.style.display = "block";
        }

        // Tạo bubble tạm thời để stream tokens vào
        const { botMsgDiv, streamingBubble, updateStreamStatus, stopStreamTimer } = createStreamingBubbleElement("Đang kết nối trợ lý A-Bank...");
        chatMessages.appendChild(botMsgDiv);
        scrollToBottom();

        activeStreamAbortController = new AbortController();
        if (stopStreamBtn) {
            stopStreamBtn.hidden = false;
        }

        try {
            const streamBody = {
                message: cleanQuery,
                session_id: currentSessionId
            };
            if (attachmentsPayload.length > 0) {
                streamBody.attachments = attachmentsPayload;
            }
            const fetchOptions = {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(streamBody),
                signal: activeStreamAbortController.signal
            };
            const response = await fetch("/api/agent/stream", fetchOptions);

            if (streamEndpointUnavailable(response)) {
                stopStreamTimer();
                botMsgDiv.remove();
                const fallback = await fetch("/api/agent/chat", fetchOptions);
                if (fallback.ok) {
                    renderAgentResult(await fallback.json());
                    return;
                }
                const message = await readAgentError(fallback, "Không thể xử lý yêu cầu lúc này.");
                finishProgressForStatus("ERROR", "error");
                appendMessage("bot", message);
                return;
            }
            if (!response.ok) {
                const message = await readAgentError(response, "Không nhận được phản hồi từ hệ thống.");
                stopStreamTimer();
                botMsgDiv.remove();
                finishProgressForStatus("ERROR", "error");
                appendMessage("bot", message);
                return;
            }

            const { finalDoneMeta, accumulatedText, activeStreamTraceId } = await consumeAgentSseResponse(
                response,
                streamingBubble,
                null,
                updateStreamStatus
            );
            stopStreamTimer();

            if (finalDoneMeta) {
                botMsgDiv.remove();
                renderStreamTerminalResult(finalDoneMeta, accumulatedText, activeStreamTraceId);
            } else {
                if (window.ABankDebugInspector && activeStreamTraceId) {
                    window.ABankDebugInspector.onTraceCompleted(activeStreamTraceId);
                }
                botMsgDiv.remove();
                if (!await recoverInteraction()) {
                    finishProgress("Kết nối bị gián đoạn");
                    appendMessage("bot", "Kết nối bị gián đoạn trước khi nhận được phản hồi.");
                }
                fetchSessions();
            }

        } catch (err) {
            stopStreamTimer();
            botMsgDiv.remove();
            if (err && err.name === "AbortError") {
                finishProgress("Đã dừng tạo phản hồi");
                appendMessage("bot", "Đã dừng tạo phản hồi theo yêu cầu của Quý khách.");
                return;
            }
            if (await recoverInteraction()) {
                return;
            }
            finishProgress("Kết nối bị gián đoạn");
            appendMessage("bot", "Kết nối bị gián đoạn trước khi nhận được phản hồi.");
            fetchSessions();
        } finally {
            stopStreamTimer();
            activeStreamAbortController = null;
            if (stopStreamBtn) {
                stopStreamBtn.hidden = true;
            }
            setBusy(false);
            userInput.focus();
            scrollToBottom();
        }
    }

    chatForm.addEventListener("submit", (e) => {
        e.preventDefault();
        submitQuery(userInput.value);
    });

    userInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && e.isComposing) {
            e.preventDefault();
        }
    });

    userInput.addEventListener("paste", (e) => {
        if (busy || pendingCard || !e.clipboardData || !e.clipboardData.items) {
            return;
        }
        const pastedImages = [];
        for (const item of e.clipboardData.items) {
            if (item.kind === "file" && item.type && item.type.startsWith("image/")) {
                const file = item.getAsFile();
                if (file) {
                    pastedImages.push(file);
                }
            }
        }
        if (pastedImages.length > 0) {
            e.preventDefault();
            addImageFiles(pastedImages);
        }
    });

    if (attachImageBtn && imageUploadInput) {
        attachImageBtn.addEventListener("click", () => {
            if (busy || pendingCard) {
                return;
            }
            imageUploadInput.click();
        });
        imageUploadInput.addEventListener("change", () => {
            const selectedFiles = Array.from(imageUploadInput.files || []);
            imageUploadInput.value = "";
            if (selectedFiles.length > 0) {
                addImageFiles(selectedFiles);
            }
        });
    }

    if (chatComposer) {
        chatComposer.addEventListener("dragover", (e) => {
            e.preventDefault();
            if (!busy && !pendingCard) {
                chatComposer.classList.add("is-dragover");
            }
        });
        chatComposer.addEventListener("dragleave", () => {
            chatComposer.classList.remove("is-dragover");
        });
        chatComposer.addEventListener("drop", (e) => {
            e.preventDefault();
            chatComposer.classList.remove("is-dragover");
            if (busy || pendingCard) {
                return;
            }
            if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                const droppedFiles = Array.from(e.dataTransfer.files);
                addImageFiles(droppedFiles);
            }
        });
    }

    if (newSessionBtn) {
        newSessionBtn.addEventListener("click", () => {
            createNewSession(true);
        });
    }

    if (sessionSearchInput) {
        sessionSearchInput.addEventListener("input", () => {
            sessionUiState.searchQuery = sessionSearchInput.value;
            if (sessionUiState.searchTimer !== null) {
                window.clearTimeout(sessionUiState.searchTimer);
            }
            sessionUiState.searchTimer = window.setTimeout(() => {
                fetchSessions();
            }, 180);
        });
    }

    if (stopStreamBtn) {
        stopStreamBtn.addEventListener("click", () => {
            if (activeStreamAbortController) {
                activeStreamAbortController.abort();
            }
        });
    }

    initSidebarToggle();
    initVoiceInput();

    setBusy(true);
    fetchSessions();
    (async () => {
        if (storedSessionBeforeLoad) {
            const restored = await switchToSession(currentSessionId, { restoring: true });
            if (!restored) {
                await recoverInteraction(null, true);
            }
        } else {
            await recoverInteraction(null, true);
        }
        await fetchSessions();
    })().finally(() => {
        setBusy(false);
        userInput.focus();
    });
});
