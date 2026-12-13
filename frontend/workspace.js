(() => {
    const get = (id) => document.getElementById(id);
    const feedbackDialog = get("answerFeedbackDialog");
    const supportDialog = get("workspaceSupportDialog");
    const reviewDialog = get("workspaceReviewDialog");
    const feedbackStatus = get("answerFeedbackStatus");
    const supportStatus = get("workspaceSupportStatus");
    const reviewStatus = get("workspaceReviewStatus");
    let feedbackTarget;
    let lastRequest;
    let permissions = {};
    const ticketLabels = {
        pending_delivery: "Chờ hệ thống tiếp nhận xác nhận",
        received: "Đã tiếp nhận",
        in_progress: "Đang xử lý",
        resolved: "Đã giải quyết",
        closed: "Đã đóng"
    };
    const feedbackLabels = {
        wrong_amount: "Sai số tiền hoặc mức phí",
        wrong_date: "Sai ngày hiệu lực",
        wrong_citation: "Sai nguồn trích dẫn",
        other: "Lý do khác"
    };
    const reviewLabels = { new: "Chờ duyệt", confirmed: "Đã xác minh", dismissed: "Đã bỏ qua" };

    async function api(path, method = "GET", body) {
        const options = { method, cache: "no-store" };
        if (body) {
            options.headers = { "Content-Type": "application/json" };
            options.body = JSON.stringify(body);
        }
        const response = await fetch(path, options);
        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
            let detail = "Yêu cầu chưa hoàn tất. Vui lòng thử lại.";
            if (typeof data.detail === "string") detail = data.detail;
            throw new Error(detail);
        }
        return data;
    }

    function textRow(text) {
        const item = document.createElement("li");
        const label = document.createElement("span");
        label.textContent = text;
        item.append(label);
        return item;
    }

    function action(label, callback) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = label;
        button.addEventListener("click", async () => {
            button.disabled = true;
            try {
                await callback();
            } finally {
                button.disabled = false;
            }
        });
        return button;
    }

    function attachFeedback(message, sessionId, turnId) {
        const button = action("Báo sai", () => {
            feedbackTarget = { session_id: sessionId, turn_id: turnId };
            get("answerFeedbackForm").reset();
            feedbackStatus.textContent = "";
            feedbackDialog.showModal();
        });
        button.className = "message-copy-btn";
        message.append(button);
    }

    function attachSupportDraft(message, draft) {
        const button = action("Mở phiếu hỗ trợ", () => {
            get("workspaceIssueType").value = draft.issue_type;
            get("workspaceIssueDescription").value = draft.description;
            supportStatus.textContent = "";
            supportDialog.showModal();
            loadTickets();
        });
        button.className = "message-copy-btn";
        message.append(button);
    }

    const feedbackForm = get("answerFeedbackForm");
    feedbackForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        const submit = feedbackForm.querySelector("button[type=submit]");
        submit.disabled = true;
        try {
            await api("/api/answer-feedback", "POST", {
                ...feedbackTarget,
                reason: get("answerFeedbackReason").value
            });
            feedbackStatus.textContent = "Đã lưu phản hồi.";
        } catch (error) {
            feedbackStatus.textContent = error.message;
        } finally {
            submit.disabled = false;
        }
    });

    function showTickets(tickets) {
        const list = get("workspaceTicketList");
        list.replaceChildren();
        if (!tickets.length) {
            list.append(textRow("Bạn chưa có phiếu hỗ trợ."));
        }
        for (const ticket of tickets) {
            const label = ticket.external_id || ticket.id;
            let destination = "";
            if (ticket.destination === "workspace") destination = " · Hàng đợi nội bộ";
            const item = textRow(label + " · " + ticketLabels[ticket.status] + destination);
            if (ticket.status === "pending_delivery") {
                item.append(action("Thử gửi lại", async () => {
                    try {
                        const result = await api("/api/support/tickets/" + encodeURIComponent(ticket.id) + "/retry", "POST");
                        supportStatus.textContent = ticketLabels[result.status];
                        await loadTickets();
                    } catch (error) {
                        supportStatus.textContent = error.message;
                    }
                }));
            }
            list.append(item);
        }
    }

    async function loadTickets(refresh = false) {
        try {
            const data = await api("/api/support/tickets");
            let tickets = data.tickets;
            if (refresh) {
                tickets = await Promise.all(tickets.map((ticket) => {
                    if (!ticket.external_id) return ticket;
                    return api("/api/support/tickets/" + encodeURIComponent(ticket.id)).catch(() => ticket);
                }));
            }
            showTickets(tickets);
        } catch (error) {
            supportStatus.textContent = error.message;
        }
    }

    const supportForm = get("workspaceSupportForm");
    supportForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        const submit = supportForm.querySelector("button[type=submit]");
        submit.disabled = true;
        const fields = Object.fromEntries(new FormData(supportForm));
        const signature = JSON.stringify(fields);
        try {
            if (lastRequest?.signature !== signature) {
                lastRequest = { signature, key: crypto.randomUUID() };
            }
            const result = await api("/api/support/tickets", "POST", { ...fields, request_key: lastRequest.key });
            supportStatus.textContent = ticketLabels[result.status] + " · " + (result.external_id || result.id);
            supportForm.reset();
            lastRequest = null;
            await loadTickets();
        } catch (error) {
            supportStatus.textContent = error.message;
        } finally {
            submit.disabled = false;
        }
    });

    function statusSelect(labels, selected, ariaLabel) {
        const select = document.createElement("select");
        select.setAttribute("aria-label", ariaLabel);
        for (const [value, label] of Object.entries(labels)) {
            const option = document.createElement("option");
            option.value = value;
            option.textContent = label;
            option.selected = value === selected;
            select.append(option);
        }
        return select;
    }

    function reviewRow(item, path, labels, status) {
        const select = statusSelect(labels, status, "Trạng thái duyệt");
        item.append(select, action("Lưu", async () => {
            try {
                await api(path, "PATCH", { status: select.value });
                reviewStatus.textContent = "Đã cập nhật trạng thái.";
            } catch (error) {
                reviewStatus.textContent = error.message;
            }
        }));
        return item;
    }

    function citeLocation(citation) {
        return [
            citation.source || citation.file_name,
            citation.document_version?.slice(0, 12),
            citation.page_numbers?.join?.(", "),
            citation.sheet_name,
            citation.cell_ranges?.join?.(", ") || citation.cell_range
        ].filter(Boolean).join(" · ");
    }

    async function loadReview() {
        try {
            const [reports, tickets] = await Promise.all([
                api("/api/operator/feedback"),
                api("/api/operator/tickets")
            ]);
            const feedbackList = get("workspaceFeedbackQueue");
            feedbackList.replaceChildren();
            for (const report of reports.feedback) {
                const locations = report.citations.map(citeLocation).filter(Boolean);
                const item = textRow([feedbackLabels[report.reason], report.turn_id, ...locations].join(" · "));
                feedbackList.append(reviewRow(item, "/api/operator/feedback/" + report.id, reviewLabels, report.status));
            }
            if (!reports.feedback.length) feedbackList.append(textRow("Chưa có phản hồi."));
            const ticketList = get("workspaceInternalQueue");
            ticketList.replaceChildren();
            const { pending_delivery, ...localLabels } = ticketLabels;
            for (const ticket of tickets.tickets) {
                const item = textRow([ticket.id, ticket.owner, ticket.description].join(" · "));
                ticketList.append(reviewRow(item, "/api/operator/tickets/" + ticket.id, localLabels, ticket.status));
            }
            if (!tickets.tickets.length) ticketList.append(textRow("Chưa có phiếu nội bộ."));
        } catch (error) {
            reviewStatus.textContent = error.message;
        }
    }

    document.querySelectorAll("[data-workspace-close]").forEach((button) => {
        button.addEventListener("click", () => button.closest("dialog").close());
    });
    get("workspaceSupportBtn").addEventListener("click", () => {
        supportDialog.showModal();
        loadTickets();
    });
    get("workspaceRefreshTickets").addEventListener("click", () => loadTickets(true));
    get("workspaceReviewBtn").addEventListener("click", () => {
        reviewDialog.showModal();
        loadReview();
    });
    get("workspaceReloadReview").addEventListener("click", loadReview);
    get("workspaceExportFeedback").addEventListener("click", async () => {
        try {
            const reports = await api("/api/operator/feedback?status=confirmed&limit=200");
            const url = URL.createObjectURL(new Blob([JSON.stringify(reports.feedback, null, 2)], {
                type: "application/json"
            }));
            const link = document.createElement("a");
            link.href = url;
            link.download = "answer-feedback-confirmed.json";
            link.click();
            window.setTimeout(() => URL.revokeObjectURL(url), 1000);
        } catch (error) {
            reviewStatus.textContent = error.message;
        }
    });

    const access = api("/api/access").then((data) => {
        permissions = data;
        get("debugTraceBtn").hidden = !data.can_debug;
        get("workspaceSupportBtn").hidden = !data.can_submit_support;
        get("workspaceReviewBtn").hidden = data.mode !== "accounts" || !data.can_debug;
        return data;
    }).catch(() => permissions);
    window.ABankWorkspace = { attachFeedback, attachSupportDraft, access };
})();
