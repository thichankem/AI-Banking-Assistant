/**
 * A-Bank Shared Frontend Utilities & Safe Markdown Renderer
 * 0% Regex Law & Zero Ternary Law.
 */

(function () {
    "use strict";

    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) {
            node.className = className;
        }
        if (text !== undefined && text !== null) {
            node.textContent = String(text);
        }
        return node;
    }

    function svgEl(tag, attrs, text) {
        const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
        if (attrs && typeof attrs === "object") {
            const keys = Object.keys(attrs);
            for (let i = 0; i < keys.length; i++) {
                const k = keys[i];
                if (attrs[k] !== undefined && attrs[k] !== null) {
                    node.setAttribute(k, String(attrs[k]));
                }
            }
        }
        if (text !== undefined && text !== null) {
            node.textContent = String(text);
        }
        return node;
    }

    function escapeHtml(str) {
        if (!str) {
            return "";
        }
        return str
            .split("&").join("&amp;")
            .split("<").join("&lt;")
            .split(">").join("&gt;")
            .split('"').join("&quot;")
            .split("'").join("&#039;");
    }

    function isDigitsOnly(str) {
        if (!str || str.length === 0) {
            return false;
        }
        for (let i = 0; i < str.length; i++) {
            const ch = str.charAt(i);
            if (ch < "0" || ch > "9") {
                return false;
            }
        }
        return true;
    }

    function isHex64(value) {
        const s = String(value || "");
        if (s.length !== 64) {
            return false;
        }
        for (let i = 0; i < s.length; i++) {
            const ch = s.charAt(i);
            const isDigit = ch >= "0" && ch <= "9";
            const isHexLower = ch >= "a" && ch <= "f";
            if (!isDigit && !isHexLower) {
                return false;
            }
        }
        return true;
    }

    function isSafeDocFileName(name) {
        if (!name || !name.toLowerCase().endsWith(".pdf")) {
            return false;
        }
        for (let i = 0; i < name.length; i++) {
            const ch = name.charAt(i);
            const ok = (
                (ch >= "A" && ch <= "Z")
                || (ch >= "a" && ch <= "z")
                || (ch >= "0" && ch <= "9")
                || ch === "_"
                || ch === "."
                || ch === "-"
            );
            if (!ok) {
                return false;
            }
        }
        return name.length > 4;
    }

    function sourceFileName(source) {
        return String(source || "").split("\\").join("/").split("/").pop();
    }

    function legalCitationUrl(source) {
        if (!source) {
            return "";
        }
        try {
            const url = new URL(source);
            if (url.username || url.password) {
                return "";
            }
            const lowerPath = url.pathname.toLowerCase();
            if (url.origin === "https://thuvienphapluat.vn"
                && lowerPath.startsWith("/van-ban/")
                && lowerPath.endsWith(".aspx")) {
                return url.href;
            }
            if (url.origin === "https://congbaocdn.chinhphu.vn" && !url.search && !url.hash) {
                const parts = url.pathname.split("/");
                // Expect ["", "CongBaoCP", "VanBan", YYYY, M|MM, id(>0), "<name>.pdf"]
                if (parts.length === 7
                    && parts[0] === ""
                    && parts[1] === "CongBaoCP"
                    && parts[2] === "VanBan"
                    && isDigitsOnly(parts[3]) && parts[3].length === 4
                    && isDigitsOnly(parts[4]) && (parts[4].length === 1 || parts[4].length === 2)
                    && isDigitsOnly(parts[5]) && parts[5].charAt(0) !== "0"
                    && isSafeDocFileName(parts[6])) {
                    return url.href;
                }
            }
        } catch {
            return "";
        }
        return "";
    }

    function linkifyCitationMarkers(safeHtml, citationByIndex) {
        if (!safeHtml || !citationByIndex || citationByIndex.size === 0) {
            return safeHtml;
        }
        const out = [];
        let cursor = 0;
        while (cursor < safeHtml.length) {
            const nextSource = safeHtml.indexOf("[Source", cursor);
            const nextNguon = safeHtml.indexOf("[Nguồn", cursor);
            let openIdx = -1;
            if (nextSource >= 0 && nextNguon >= 0) {
                openIdx = Math.min(nextSource, nextNguon);
            } else if (nextSource >= 0) {
                openIdx = nextSource;
            } else {
                openIdx = nextNguon;
            }
            if (openIdx < 0) {
                out.push(safeHtml.slice(cursor));
                break;
            }
            const lastTagOpen = safeHtml.lastIndexOf("<", openIdx);
            const lastTagClose = safeHtml.lastIndexOf(">", openIdx);
            if (lastTagOpen > lastTagClose) {
                out.push(safeHtml.slice(cursor, openIdx + 1));
                cursor = openIdx + 1;
                continue;
            }
            const closeIdx = safeHtml.indexOf("]", openIdx);
            if (closeIdx < 0 || closeIdx - openIdx > 80) {
                out.push(safeHtml.slice(cursor, openIdx + 1));
                cursor = openIdx + 1;
                continue;
            }
            const inner = safeHtml.slice(openIdx + 1, closeIdx);
            const normalizedParts = inner.split(";").join(",").split(",");
            const buttons = [];
            let allValid = true;
            for (let p = 0; p < normalizedParts.length; p++) {
                let token = normalizedParts[p].trim();
                if (!token) {
                    continue;
                }
                if (token.startsWith("Source ")) {
                    token = token.slice(7).trim();
                } else if (token.startsWith("Source")) {
                    token = token.slice(6).trim();
                } else if (token.startsWith("Nguồn ")) {
                    token = token.slice(6).trim();
                } else if (token.startsWith("Nguồn")) {
                    token = token.slice(5).trim();
                } else if (p === 0) {
                    allValid = false;
                    break;
                }
                if (token.indexOf(" ") >= 0) {
                    token = token.split(" ")[0].trim();
                }
                if (!isDigitsOnly(token)) {
                    allValid = false;
                    break;
                }
                const num = Number(token);
                if (!citationByIndex.has(num)) {
                    allValid = false;
                    break;
                }
                buttons.push(
                    '<button type="button" class="inline-citation-btn" data-cite-idx="'
                    + num
                    + '" title="View excerpt Source '
                    + num
                    + '">[Source '
                    + num
                    + ']</button>'
                );
            }
            if (allValid && buttons.length > 0) {
                out.push(safeHtml.slice(cursor, openIdx));
                out.push(buttons.join(" "));
                cursor = closeIdx + 1;
            } else {
                out.push(safeHtml.slice(cursor, openIdx + 1));
                cursor = openIdx + 1;
            }
        }
        return out.join("");
    }

    function renderInlineFormatting(str, citationByIndex = null) {
        let safe = escapeHtml(str);
        for (const tag of ["&lt;br&gt;", "&lt;br/&gt;", "&lt;br /&gt;", "&lt;BR&gt;", "&lt;BR/&gt;", "&lt;BR /&gt;"]) {
            safe = safe.split(tag).join("<br>");
        }
        for (const [marker, htmlTag] of [["**", "strong"], ["`", "code"]]) {
            const parts = safe.split(marker);
            if (parts.length > 1) {
                const out = [];
                for (let i = 0; i < parts.length; i++) {
                    if (i % 2 === 1) {
                        out.push("<" + htmlTag + ">" + parts[i] + "</" + htmlTag + ">");
                    } else {
                        out.push(parts[i]);
                    }
                }
                safe = out.join("");
            }
        }
        if (citationByIndex && citationByIndex.size > 0) {
            safe = linkifyCitationMarkers(safe, citationByIndex);
        }
        return safe;
    }

    function isOrderedListLine(trimmed) {
        if (!trimmed) {
            return false;
        }
        let digitCount = 0;
        while (digitCount < trimmed.length && digitCount < 3) {
            const ch = trimmed.charAt(digitCount);
            if (ch < "0" || ch > "9") {
                break;
            }
            digitCount += 1;
        }
        if (digitCount === 0 || digitCount + 1 >= trimmed.length) {
            return false;
        }
        return trimmed.charAt(digitCount) === "." && trimmed.charAt(digitCount + 1) === " ";
    }

    function stripOrderedListPrefix(trimmed) {
        const dotIdx = trimmed.indexOf(". ");
        if (dotIdx > 0) {
            return trimmed.substring(dotIdx + 2);
        }
        return trimmed;
    }

    function parseMarkdown(text, citationByIndex = null, options = null) {
        if (!text) {
            return "";
        }
        const hideMermaidBlocks = Boolean(options && options.hideMermaidBlocks);
        const lines = text.split("\n");
        const htmlParts = [];
        let listTag = "";
        let inTable = false;
        let tableRows = [];
        let inCodeFence = false;
        let codeLang = "";
        let codeLines = [];

        function closeActiveList() {
            if (listTag === "ul") {
                htmlParts.push("</ul>");
            } else if (listTag === "ol") {
                htmlParts.push("</ol>");
            }
            listTag = "";
        }

        function flushCodeFence() {
            if (!inCodeFence) {
                return;
            }
            if (!(hideMermaidBlocks && codeLang === "mermaid")) {
                htmlParts.push('<pre class="md-code-block"><code>' + escapeHtml(codeLines.join("\n")) + "</code></pre>");
            }
            inCodeFence = false;
            codeLang = "";
            codeLines = [];
        }

        function flushTable() {
            if (!inTable) {
                return;
            }
            if (tableRows.length === 0) {
                inTable = false;
                tableRows = [];
                return;
            }
            const tblHtml = ['<div class="table-wrap"><table>'];
            let startIdx = 0;
            if (tableRows.length >= 2) {
                tblHtml.push("<thead><tr>");
                for (const c of tableRows[0]) {
                    tblHtml.push("<th>" + renderInlineFormatting(c, citationByIndex) + "</th>");
                }
                tblHtml.push("</tr></thead>");
                startIdx = 2;
            }
            tblHtml.push("<tbody>");
            for (let r = startIdx; r < tableRows.length; r++) {
                tblHtml.push("<tr>");
                for (const c of tableRows[r]) {
                    tblHtml.push("<td>" + renderInlineFormatting(c, citationByIndex) + "</td>");
                }
                tblHtml.push("</tr>");
            }
            tblHtml.push("</tbody></table></div>");
            htmlParts.push(tblHtml.join(""));
            inTable = false;
            tableRows = [];
        }

        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const trimmed = line.trim();
            if (trimmed.startsWith("```")) {
                if (inCodeFence) {
                    flushCodeFence();
                } else {
                    if (inTable) {
                        flushTable();
                    }
                    closeActiveList();
                    inCodeFence = true;
                    codeLang = trimmed.substring(3).trim().toLowerCase();
                    codeLines = [];
                }
                continue;
            }
            if (inCodeFence) {
                codeLines.push(line);
                continue;
            }
            if (trimmed.startsWith("|") && trimmed.endsWith("|")) {
                closeActiveList();
                const rawCells = trimmed.substring(1, trimmed.length - 1).split("|");
                const cells = [];
                for (const cell of rawCells) {
                    cells.push(cell.trim());
                }
                inTable = true;
                tableRows.push(cells);
                continue;
            }
            if (inTable) {
                flushTable();
            }
            if (trimmed === "") {
                continue;
            }
            if (trimmed === "---" || trimmed === "***") {
                closeActiveList();
                htmlParts.push('<hr class="md-divider">');
                continue;
            }
            if (trimmed.startsWith("#### ")) {
                closeActiveList();
                htmlParts.push("<h5>" + renderInlineFormatting(trimmed.substring(5), citationByIndex) + "</h5>");
                continue;
            }
            if (trimmed.startsWith("### ")) {
                closeActiveList();
                htmlParts.push("<h4>" + renderInlineFormatting(trimmed.substring(4), citationByIndex) + "</h4>");
                continue;
            }
            if (trimmed.startsWith("## ")) {
                closeActiveList();
                htmlParts.push("<h3>" + renderInlineFormatting(trimmed.substring(3), citationByIndex) + "</h3>");
                continue;
            }
            if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
                if (listTag !== "ul") {
                    closeActiveList();
                    htmlParts.push("<ul>");
                    listTag = "ul";
                }
                htmlParts.push("<li>" + renderInlineFormatting(trimmed.substring(2), citationByIndex) + "</li>");
                continue;
            }
            if (isOrderedListLine(trimmed)) {
                if (listTag !== "ol") {
                    closeActiveList();
                    htmlParts.push("<ol>");
                    listTag = "ol";
                }
                htmlParts.push("<li>" + renderInlineFormatting(stripOrderedListPrefix(trimmed), citationByIndex) + "</li>");
                continue;
            }
            closeActiveList();
            htmlParts.push("<p>" + renderInlineFormatting(trimmed, citationByIndex) + "</p>");
        }

        flushCodeFence();
        closeActiveList();
        if (inTable) {
            flushTable();
        }
        return htmlParts.join("");
    }

    function formatMs(val) {
        if (typeof val !== "number" || Number.isNaN(val)) {
            return "—";
        }
        if (val >= 1000) {
            return (val / 1000).toFixed(2) + " s (" + val.toFixed(1) + " ms)";
        }
        return val.toFixed(2) + " ms";
    }

    function formatShortMs(val) {
        if (typeof val !== "number" || Number.isNaN(val)) {
            return "—";
        }
        if (val >= 1000) {
            return (val / 1000).toFixed(2) + "s";
        }
        return val.toFixed(1) + "ms";
    }

    function formatTimeLabel(isoStr) {
        if (!isoStr) {
            return "—";
        }
        const dt = new Date(isoStr);
        if (Number.isNaN(dt.getTime())) {
            return String(isoStr);
        }
        const hh = String(dt.getHours()).padStart(2, "0");
        const mm = String(dt.getMinutes()).padStart(2, "0");
        const ss = String(dt.getSeconds()).padStart(2, "0");
        return hh + ":" + mm + ":" + ss;
    }

    function fallbackCopyViaTextarea(textStr, btn, defaultLabel, onSuccess) {
        try {
            const ta = document.createElement("textarea");
            ta.value = textStr;
            ta.setAttribute("readonly", "");
            ta.style.position = "fixed";
            ta.style.opacity = "0";
            document.body.appendChild(ta);
            ta.select();
            const ok = document.execCommand("copy");
            ta.remove();
            if (ok) {
                if (typeof onSuccess === "function") {
                    onSuccess();
                } else if (btn) {
                    btn.textContent = "Copied";
                    window.setTimeout(() => {
                        btn.textContent = defaultLabel || "Copy";
                    }, 1500);
                }
            }
        } catch {
            // Ignore
        }
    }

    function copyText(text, btn, defaultLabel, onSuccess) {
        const str = String(text || "");
        if (!str) {
            return;
        }
        if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(str).then(() => {
                if (typeof onSuccess === "function") {
                    onSuccess();
                } else if (btn) {
                    btn.textContent = "Copied";
                    window.setTimeout(() => {
                        btn.textContent = defaultLabel || "Copy";
                    }, 1500);
                }
            }).catch(() => {
                fallbackCopyViaTextarea(str, btn, defaultLabel, onSuccess);
            });
        } else {
            fallbackCopyViaTextarea(str, btn, defaultLabel, onSuccess);
        }
    }

    window.ABankUtils = {
        el,
        svgEl,
        escapeHtml,
        isDigitsOnly,
        isHex64,
        sourceFileName,
        legalCitationUrl,
        linkifyCitationMarkers,
        renderInlineFormatting,
        isOrderedListLine,
        stripOrderedListPrefix,
        parseMarkdown,
        formatMs,
        formatShortMs,
        formatTimeLabel,
        copyText
    };
})();
