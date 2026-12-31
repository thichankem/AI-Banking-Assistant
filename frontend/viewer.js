/**
 * A-Bank Evidence Image Lightbox & PDF/DOCX/XLSX Citation Viewer
 * 0% Regex Law & Zero Ternary Law.
 */

(function () {
    "use strict";

    const { isHex64, parseMarkdown, sourceFileName, legalCitationUrl, copyText } = window.ABankUtils;

    let lightboxElements = null;
    let lightboxState = { images: [], activeIndex: 0 };

    function formatImageMetaSummary(item) {
        if (!item) {
            return "";
        }
        const subParts = [];
        if (item.document_name) {
            subParts.push(item.document_name);
        }
        if (Number.isInteger(item.step_number)) {
            subParts.push("Step " + item.step_number);
        }
        if (item.page_number) {
            subParts.push("Trang " + item.page_number);
        }
        if (typeof item.region_index === "number" && item.region_index >= 0 && typeof item.region_count === "number" && item.region_count > 1) {
            subParts.push("Khung " + (item.region_index + 1) + "/" + item.region_count);
        }
        return subParts.join(" · ");
    }

    function setEvidenceImageSource(image, item, onSource, onUnavailable) {
        const fallback = item.url;
        const preferred = item.detail_url || fallback;
        image.onerror = null;
        if (preferred !== fallback) {
            image.onerror = () => {
                image.onerror = () => {
                    image.onerror = null;
                    if (typeof onUnavailable === "function") { onUnavailable(); }
                };
                image.src = fallback;
                if (typeof onSource === "function") { onSource(fallback); }
            };
        } else {
            image.onerror = () => {
                image.onerror = null;
                if (typeof onUnavailable === "function") { onUnavailable(); }
            };
        }
        image.src = preferred;
        if (typeof onSource === "function") { onSource(preferred); }
    }

    function attachDialogLightDismissFallback(dialogEl, onClose) {
        if (!dialogEl || ("closedBy" in HTMLDialogElement.prototype)) {
            return;
        }
        let pressedOutside = false;
        function isOutside(event) {
            const rect = dialogEl.getBoundingClientRect();
            return (
                event.clientX < rect.left
                || event.clientX > rect.right
                || event.clientY < rect.top
                || event.clientY > rect.bottom
            );
        }
        dialogEl.addEventListener("pointerdown", (event) => {
            pressedOutside = isOutside(event);
        });
        dialogEl.addEventListener("pointerup", (event) => {
            if (pressedOutside && isOutside(event)) {
                if (typeof onClose === "function") {
                    onClose();
                } else if (dialogEl.open) {
                    dialogEl.close();
                }
            }
        });
    }

    function ensureLightbox() {
        if (lightboxElements) {
            return lightboxElements;
        }
        const overlay = document.createElement("dialog");
        overlay.className = "image-lightbox-overlay";
        overlay.setAttribute("closedby", "any");
        overlay.setAttribute("aria-label", "Zoomed image viewer");

        const dialog = document.createElement("div");
        dialog.className = "image-lightbox-content";

        const topbar = document.createElement("div");
        topbar.className = "image-lightbox-topbar";

        const counterEl = document.createElement("span");
        counterEl.className = "image-lightbox-counter";

        const closeBtn = document.createElement("button");
        closeBtn.type = "button";
        closeBtn.className = "image-lightbox-close";
        closeBtn.textContent = "×";
        closeBtn.setAttribute("aria-label", "Close zoomed image");

        const originalLink = document.createElement("a");
        originalLink.className = "image-lightbox-original";
        originalLink.textContent = "Open full image";
        originalLink.target = "_blank";
        originalLink.rel = "noopener";

        topbar.append(counterEl, originalLink, closeBtn);

        const stage = document.createElement("div");
        stage.className = "image-lightbox-stage";

        const prevBtn = document.createElement("button");
        prevBtn.type = "button";
        prevBtn.className = "image-lightbox-nav image-lightbox-prev";
        prevBtn.textContent = "‹";
        prevBtn.setAttribute("aria-label", "Previous image");
        prevBtn.title = "Previous image (<-)";

        const fullImg = document.createElement("img");
        fullImg.className = "image-lightbox-img";
        fullImg.alt = "";

        const nextBtn = document.createElement("button");
        nextBtn.type = "button";
        nextBtn.className = "image-lightbox-nav image-lightbox-next";
        nextBtn.textContent = "›";
        nextBtn.setAttribute("aria-label", "Next image");
        nextBtn.title = "Next image (->)";

        stage.append(prevBtn, fullImg, nextBtn);

        const metaBox = document.createElement("div");
        metaBox.className = "image-lightbox-meta";

        dialog.append(topbar, stage, metaBox);
        overlay.appendChild(dialog);
        document.body.appendChild(overlay);

        function renderLightboxImage() {
            const images = lightboxState.images;
            const total = images.length;
            const idx = lightboxState.activeIndex;
            const item = images[idx];
            if (!item) {
                return;
            }

            let imgAlt = "Illustration";
            if (item.caption) {
                imgAlt = item.caption;
            }
            fullImg.alt = imgAlt;
            setEvidenceImageSource(fullImg, item, (source) => {
                const isAsset = source.startsWith("/api/assets/") || source.startsWith("/api/documents/pdf/region?");
                originalLink.hidden = !isAsset;
                if (isAsset) {
                    originalLink.href = source;
                } else {
                    originalLink.removeAttribute("href");
                }
            });

            if (total <= 1) {
                counterEl.hidden = true;
                prevBtn.hidden = true;
                nextBtn.hidden = true;
            } else {
                counterEl.hidden = false;
                counterEl.textContent = "Image " + (idx + 1) + " / " + total;
                prevBtn.hidden = false;
                nextBtn.hidden = false;
                prevBtn.disabled = idx <= 0;
                nextBtn.disabled = idx >= total - 1;
            }

            metaBox.replaceChildren();

            const badgesRow = document.createElement("div");
            badgesRow.className = "image-lightbox-badges";
            if (item.citation_label) {
                const citeBadge = document.createElement("span");
                citeBadge.className = "evidence-image-badge";
                citeBadge.textContent = item.citation_label;
                badgesRow.appendChild(citeBadge);
            }
            const typeBadge = document.createElement("span");
            typeBadge.className = "evidence-image-type";
            typeBadge.textContent = regionTypeLabel(item.region_type);
            badgesRow.appendChild(typeBadge);
            metaBox.appendChild(badgesRow);

            const titleEl = document.createElement("div");
            titleEl.className = "image-lightbox-title";
            titleEl.textContent = imgAlt;
            metaBox.appendChild(titleEl);

            const metaSummary = formatImageMetaSummary(item);
            if (metaSummary) {
                const subEl = document.createElement("div");
                subEl.className = "image-lightbox-sub";
                subEl.textContent = metaSummary;
                metaBox.appendChild(subEl);
            }
        }

        function stepLightbox(delta) {
            const nextIdx = lightboxState.activeIndex + delta;
            if (nextIdx >= 0 && nextIdx < lightboxState.images.length) {
                lightboxState.activeIndex = nextIdx;
                renderLightboxImage();
            }
        }

        function closeLightbox() {
            if (overlay.open) {
                overlay.close();
            }
        }

        prevBtn.addEventListener("click", () => {
            stepLightbox(-1);
        });
        nextBtn.addEventListener("click", () => {
            stepLightbox(1);
        });
        closeBtn.addEventListener("click", closeLightbox);
        overlay.addEventListener("close", () => {
            fullImg.onerror = null;
            fullImg.removeAttribute("src");
        });
        attachDialogLightDismissFallback(overlay, closeLightbox);
        overlay.addEventListener("click", (event) => {
            if (event.target === overlay) {
                closeLightbox();
            }
        });
        document.addEventListener("keydown", (event) => {
            if (!overlay.open) {
                return;
            }
            if (event.key === "ArrowLeft") {
                stepLightbox(-1);
            } else if (event.key === "ArrowRight") {
                stepLightbox(1);
            }
        });

        lightboxElements = { overlay, fullImg, metaBox, renderLightboxImage };
        return lightboxElements;
    }

    function openImageLightbox(imagesList, startIndex = 0) {
        if (!Array.isArray(imagesList) || imagesList.length === 0) {
            return;
        }
        const box = ensureLightbox();
        let idx = startIndex;
        if (typeof idx !== "number" || idx < 0) {
            idx = 0;
        } else if (idx >= imagesList.length) {
            idx = imagesList.length - 1;
        }
        lightboxState = { images: imagesList, activeIndex: idx };
        box.renderLightboxImage();
        if (!box.overlay.open) {
            box.overlay.showModal();
        }
    }

    function regionTypeLabel(regionType) {
        if (regionType === "app_step") {
            return "App Step";
        }
        if (regionType === "slide_visual") {
            return "Visual Guide";
        }
        if (regionType === "table") {
            return "Table";
        }
        if (regionType === "visual_card") {
            return "KPI Card";
        }
        return "Illustration";
    }

    function buildEvidenceImagesElement(images) {
        if (!Array.isArray(images) || images.length === 0) {
            return null;
        }
        const validImages = [];
        for (const item of images) {
            if (item && item.url) {
                validImages.push(item);
            }
        }
        if (validImages.length === 0) {
            return null;
        }

        const firstItem = validImages[0];
        const total = validImages.length;

        const card = document.createElement("div");
        card.className = "evidence-images-card";

        const header = document.createElement("div");
        header.className = "evidence-images-header";

        const headerTitle = document.createElement("span");
        headerTitle.textContent = "Related illustrations (" + total + ")";
        header.appendChild(headerTitle);
        card.appendChild(header);

        const singleWrap = document.createElement("div");
        singleWrap.className = "evidence-images-single";

        const tile = document.createElement("button");
        tile.type = "button";
        if (total > 1) {
            tile.className = "evidence-image-item has-more";
        } else {
            tile.className = "evidence-image-item";
        }

        const thumbWrap = document.createElement("div");
        thumbWrap.className = "evidence-image-thumb-wrap";

        const imgEl = document.createElement("img");
        imgEl.loading = "lazy";
        imgEl.decoding = "async";
        let imgAlt = "Illustration";
        if (firstItem.caption) {
            imgAlt = firstItem.caption;
        }
        imgEl.alt = imgAlt;
        setEvidenceImageSource(imgEl, firstItem, null, () => {
            thumbWrap.hidden = true;
        });
        thumbWrap.appendChild(imgEl);

        if (total > 1) {
            const moreBadge = document.createElement("span");
            moreBadge.className = "evidence-image-more-badge";
            moreBadge.textContent = "+" + (total - 1) + " more";
            thumbWrap.appendChild(moreBadge);
        }

        const metaDiv = document.createElement("div");
        metaDiv.className = "evidence-image-meta";

        const topRow = document.createElement("div");
        topRow.className = "evidence-image-badges";

        if (firstItem.citation_label) {
            const citeBadge = document.createElement("span");
            citeBadge.className = "evidence-image-badge";
            citeBadge.textContent = firstItem.citation_label;
            topRow.appendChild(citeBadge);
        }

        const typeBadge = document.createElement("span");
        typeBadge.className = "evidence-image-type";
        typeBadge.textContent = regionTypeLabel(firstItem.region_type);
        topRow.appendChild(typeBadge);

        if (total > 1) {
            const countPill = document.createElement("span");
            countPill.className = "evidence-image-count-pill";
            countPill.textContent = "1/" + total;
            topRow.appendChild(countPill);
        }

        const capEl = document.createElement("div");
        capEl.className = "evidence-image-caption";
        const metaSummary = formatImageMetaSummary(firstItem);
        if (metaSummary) {
            capEl.textContent = metaSummary;
        } else {
            capEl.textContent = imgAlt;
        }

        metaDiv.append(topRow, capEl);
        tile.append(thumbWrap, metaDiv);

        tile.addEventListener("click", () => {
            openImageLightbox(validImages, 0);
        });
        singleWrap.appendChild(tile);

        card.appendChild(singleWrap);
        return card;
    }

    let citationViewerElements = null;
    let citationDrawerState = { citations: [], activePos: 0, renderToken: 0, evidenceCollapsed: false };
    const docPreviewCache = new Map();
    const pdfLocateCache = new Map();

    function chunkTypeLabel(chunkType) {
        if (chunkType === "table") {
            return "Table";
        }
        if (chunkType === "multimodal") {
            return "Multimedia";
        }
        return "Text";
    }

    function resolveCitationFileType(citation) {
        if (!citation) {
            return "";
        }
        if (citation.file_type) {
            const ft = String(citation.file_type).trim().toLowerCase();
            if (ft === "pdf" || ft === "docx" || ft === "xlsx") {
                return ft;
            }
        }
        const rawSource = String(citation.source || "").split("\\").join("/").trim().toLowerCase();
        if (rawSource.endsWith(".pdf")) {
            return "pdf";
        }
        if (rawSource.endsWith(".docx")) {
            return "docx";
        }
        if (rawSource.endsWith(".xlsx")) {
            return "xlsx";
        }
        return "";
    }

    function foldClientText(value) {
        const decomposed = String(value || "").toLowerCase().normalize("NFKD");
        let out = "";
        let prevSpace = true;
        for (let i = 0; i < decomposed.length; i++) {
            const code = decomposed.charCodeAt(i);
            if (code >= 0x0300 && code <= 0x036f) {
                continue;
            }
            const ch = decomposed[i];
            if (ch === "đ") {
                out += "d";
                prevSpace = false;
            } else if ((ch >= "a" && ch <= "z") || (ch >= "0" && ch <= "9")) {
                out += ch;
                prevSpace = false;
            } else if (!prevSpace) {
                out += " ";
                prevSpace = true;
            }
        }
        return out.trim();
    }

    function documentVersionQuery(citation) {
        let version = "";
        if (citation && citation.document_version) {
            version = String(citation.document_version);
        }
        if (isHex64(version)) {
            return "&version=" + encodeURIComponent(version);
        }
        return "";
    }

    function buildPdfPageUrl(citation, pageNumber) {
        if (!citation) {
            return "";
        }
        const rawSource = String(citation.source || "").split("\\").join("/").trim();
        let baseUrl = "";
        if (rawSource.toLowerCase().endsWith(".pdf")) {
            baseUrl = "/api/documents/pdf?source=" + encodeURIComponent(rawSource) + documentVersionQuery(citation);
        } else if (citation.pdf_url) {
            const rawUrl = String(citation.pdf_url).trim();
            const hashIdx = rawUrl.indexOf("#");
            if (hashIdx >= 0) {
                baseUrl = rawUrl.slice(0, hashIdx);
            } else {
                baseUrl = rawUrl;
            }
        }
        if (!baseUrl) {
            return "";
        }
        let targetPage = 0;
        if (typeof pageNumber === "number" && pageNumber > 0) {
            targetPage = pageNumber;
        } else if (Array.isArray(citation.page_numbers) && citation.page_numbers.length > 0) {
            const first = Number(citation.page_numbers[0]);
            if (Number.isInteger(first) && first > 0) {
                targetPage = first;
            }
        }
        if (targetPage > 0) {
            return baseUrl + "#page=" + targetPage;
        }
        return baseUrl;
    }

    function buildRawFileUrl(citation) {
        if (!citation || !citation.source) {
            return "";
        }
        const rawSource = String(citation.source || "").split("\\").join("/").trim();
        if (!rawSource) {
            return "";
        }
        return "/api/documents/file?source=" + encodeURIComponent(rawSource) + documentVersionQuery(citation);
    }

    function extractCitationXPaths(citation, fallbackXPaths) {
        const out = [];
        const seen = new Set();
        let prov = null;
        if (citation && citation.provenance) {
            prov = citation.provenance;
        }
        let locs = [];
        if (prov && Array.isArray(prov.locations)) {
            locs = prov.locations;
        }
        for (const loc of locs) {
            if (loc && loc.xpath) {
                const xp = String(loc.xpath);
                if (!seen.has(xp)) {
                    seen.add(xp);
                    out.push(xp);
                }
            }
        }
        if (Array.isArray(fallbackXPaths)) {
            for (const xp of fallbackXPaths) {
                if (xp && !seen.has(String(xp))) {
                    seen.add(String(xp));
                    out.push(String(xp));
                }
            }
        }
        return out;
    }

    function extractCitationExcelTarget(citation) {
        let sheetName = "";
        let rangeText = "";
        if (citation && citation.sheet_name) {
            sheetName = String(citation.sheet_name);
        }
        if (citation && Array.isArray(citation.cell_ranges) && citation.cell_ranges.length > 0) {
            rangeText = String(citation.cell_ranges[0]);
        }
        let prov = null;
        if (citation && citation.provenance) {
            prov = citation.provenance;
        }
        let locs = [];
        if (prov && Array.isArray(prov.locations)) {
            locs = prov.locations;
        }
        for (const loc of locs) {
            if (!loc) {
                continue;
            }
            if (!sheetName && loc.sheet_name) {
                sheetName = String(loc.sheet_name);
            }
            if (!rangeText && loc.cell_range) {
                rangeText = String(loc.cell_range);
            }
            if (sheetName && rangeText) {
                break;
            }
        }
        return { sheetName, rangeText };
    }

    function ensureCitationViewer() {
        if (citationViewerElements) {
            return citationViewerElements;
        }
        const dialog = document.getElementById("citationViewerDialog");
        const badgeEl = document.getElementById("citationViewerBadge");
        const typeEl = document.getElementById("citationViewerType");
        const fileKindEl = document.getElementById("citationViewerFileKind");
        const titleEl = document.getElementById("citationViewerTitle");
        const toggleEvidenceBtn = document.getElementById("citationToggleEvidenceBtn");
        const prevBtn = document.getElementById("citationPrevBtn");
        const nextBtn = document.getElementById("citationNextBtn");
        const tabsRow = document.getElementById("citationViewerTabs");
        const workspace = document.getElementById("citationViewerWorkspace");
        const evidencePane = document.getElementById("citationEvidencePane");
        const metaBox = document.getElementById("citationMetaBox");
        const copyBtn = document.getElementById("citationCopyBtn");
        const excerptEl = document.getElementById("citationExcerptEl");
        const imagesBox = document.getElementById("citationImagesBox");
        const docToolbar = document.getElementById("citationDocToolbar");
        const docStatus = document.getElementById("citationDocStatus");
        const docOutline = document.getElementById("citationDocOutline");
        const docViewport = document.getElementById("citationDocViewport");

        let activePdfObserver = null;
        let activeScrollCleanup = null;

        function clearActiveObserver() {
            if (activePdfObserver) {
                activePdfObserver.disconnect();
                activePdfObserver = null;
            }
            if (activeScrollCleanup) {
                activeScrollCleanup();
                activeScrollCleanup = null;
            }
        }

        function setDocStatus(message, isError = false) {
            if (!message) {
                docStatus.hidden = true;
                docStatus.textContent = "";
                docStatus.className = "citation-doc-status";
                return;
            }
            docStatus.hidden = false;
            docStatus.textContent = message;
            if (isError) {
                docStatus.className = "citation-doc-status is-error";
            } else {
                docStatus.className = "citation-doc-status";
            }
        }

        function renderEvidencePane(item) {
            metaBox.replaceChildren();
            const metaRows = [];
            let docTitle = item.document_name;
            if (!docTitle && item.source) {
                docTitle = sourceFileName(item.source);
            }
            if (docTitle) {
                metaRows.push(["Document", docTitle]);
            }
            if (item.source) {
                metaRows.push(["Source file", item.source]);
            }
            let sectionPath = item.breadcrumb;
            if (!sectionPath) {
                sectionPath = item.section_title;
            } else if (item.section_title && item.breadcrumb.indexOf(item.section_title) < 0) {
                sectionPath = item.breadcrumb + " > " + item.section_title;
            }
            if (sectionPath) {
                metaRows.push(["Section / Hierarchy", sectionPath]);
            }
            if (Array.isArray(item.page_numbers) && item.page_numbers.length > 0) {
                metaRows.push(["Trang", "Trang " + item.page_numbers.join(", ")]);
            }
            const xlTarget = extractCitationExcelTarget(item);
            if (xlTarget.sheetName) {
                let xlDisplay = xlTarget.sheetName;
                if (xlTarget.rangeText) {
                    xlDisplay += " (" + xlTarget.rangeText + ")";
                }
                metaRows.push(["Spreadsheet", xlDisplay]);
            }
            for (const pair of metaRows) {
                const row = document.createElement("div");
                row.className = "citation-meta-row";
                const lbl = document.createElement("span");
                lbl.className = "citation-meta-label";
                lbl.textContent = pair[0];
                const val = document.createElement("span");
                val.className = "citation-meta-value";
                val.textContent = pair[1];
                row.append(lbl, val);
                metaBox.appendChild(row);
            }

            excerptEl.replaceChildren();
            const excerptText = String(item.excerpt || "").trim();
            if (excerptText) {
                excerptEl.innerHTML = parseMarkdown(excerptText);
                copyBtn.hidden = false;
                copyBtn.textContent = "Copy";
            } else {
                const emptyNote = document.createElement("p");
                emptyNote.className = "citation-empty-note";
                emptyNote.textContent = "No stored text excerpt for this source.";
                excerptEl.appendChild(emptyNote);
                copyBtn.hidden = true;
            }

            imagesBox.replaceChildren();
            if (Array.isArray(item.images) && item.images.length > 0) {
                const imgGallery = buildEvidenceImagesElement(item.images);
                if (imgGallery) {
                    imagesBox.appendChild(imgGallery);
                    imagesBox.hidden = false;
                } else {
                    imagesBox.hidden = true;
                }
            } else {
                imagesBox.hidden = true;
            }
            evidencePane.scrollTop = 0;
        }

        async function renderPdfReader(item, rawSource, renderToken) {
            docOutline.hidden = true;
            docOutline.replaceChildren();
            setDocStatus("Loading PDF page layout and locating cited passage...");

            const sourceParams = encodeURIComponent(rawSource) + documentVersionQuery(item);
            const manifestKey = "pdf:" + sourceParams;
            let manifest = docPreviewCache.get(manifestKey);
            let manifestPromise;
            if (manifest) {
                manifestPromise = Promise.resolve(manifest);
            } else {
                manifestPromise = fetch("/api/documents/pdf/manifest?source=" + sourceParams).then((res) => {
                    if (!res.ok) {
                        throw new Error("Failed to load PDF manifest (" + res.status + ")");
                    }
                    return res.json();
                });
            }

            const locateKey = sourceParams + "|" + String(item.chunk_id || "") + "|" + String((item.page_numbers || []).join(","));
            let locateData = pdfLocateCache.get(locateKey);
            let locatePromise;
            if (locateData) {
                locatePromise = Promise.resolve(locateData);
            } else {
                let reqPages = [];
                if (Array.isArray(item.page_numbers)) {
                    reqPages = item.page_numbers;
                }
                let reqImages = [];
                if (Array.isArray(item.images)) {
                    reqImages = item.images;
                }
                locatePromise = fetch("/api/documents/pdf/locate", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        source: rawSource,
                        version: String(item.document_version || ""),
                        page_numbers: reqPages,
                        chunk_id: String(item.chunk_id || ""),
                        excerpt: String(item.excerpt || ""),
                        section_title: String(item.section_title || ""),
                        images: reqImages
                    })
                }).then((res) => {
                    if (!res.ok) {
                        return { pages: {} };
                    }
                    return res.json();
                }).catch(() => {
                    return { pages: {} };
                });
            }

            let targetPages = [];
            if (Array.isArray(item.page_numbers) && item.page_numbers.length > 0) {
                for (const p of item.page_numbers) {
                    const num = Number(p);
                    if (Number.isInteger(num) && num > 0) {
                        targetPages.push(num);
                    }
                }
            }
            if (targetPages.length === 0) {
                targetPages = [1];
            }

            try {
                manifest = await manifestPromise;
            } catch (err) {
                if (renderToken !== citationDrawerState.renderToken) {
                    return;
                }
                setDocStatus(err.message || "Unable to open PDF document.", true);
                return;
            }
            if (renderToken !== citationDrawerState.renderToken) {
                return;
            }
            docPreviewCache.set(manifestKey, manifest);

            let fallbackPageCount = 0;
            if (Array.isArray(manifest.pages)) {
                fallbackPageCount = manifest.pages.length;
            }
            const totalPages = Number(manifest.total_pages || fallbackPageCount);
            const pageCards = new Map();
            let currentZoom = 1.0;
            let basePageWidth = 760;
            if (docViewport.clientWidth > 160) {
                basePageWidth = Math.min(880, Math.max(460, docViewport.clientWidth - 52));
            }

            const stack = document.createElement("div");
            stack.className = "pdf-pages-stack";

            function cardSizeForPage(pageMeta) {
                const pw = Math.max(1, Number(pageMeta.width || 595));
                const ph = Math.max(1, Number(pageMeta.height || 842));
                const wPx = Math.round(basePageWidth * currentZoom);
                const hPx = Math.round((wPx * ph) / pw);
                return { wPx, hPx };
            }

            function loadPageImage(pageNumber) {
                const rec = pageCards.get(pageNumber);
                if (!rec || rec.loaded) {
                    return;
                }
                rec.loaded = true;
                rec.img.src = "/api/documents/pdf/page?source=" + sourceParams + "&page=" + pageNumber + "&dpi=144";
            }

            for (const pMeta of manifest.pages || []) {
                const pNum = Number(pMeta.page_number);
                const size = cardSizeForPage(pMeta);
                const card = document.createElement("div");
                card.className = "pdf-page-card";
                card.setAttribute("data-pdf-page", String(pNum));
                card.style.width = size.wPx + "px";
                card.style.height = size.hPx + "px";

                const badge = document.createElement("span");
                badge.className = "pdf-page-badge";
                badge.textContent = "Trang " + pNum + " / " + totalPages;

                const placeholder = document.createElement("div");
                placeholder.className = "pdf-page-placeholder";
                placeholder.textContent = "Loading page " + pNum + "...";

                const img = document.createElement("img");
                img.className = "pdf-page-img";
                img.alt = "Page " + pNum + " of " + (manifest.file_name || "PDF");
                img.addEventListener("load", () => {
                    placeholder.hidden = true;
                });

                const overlayLayer = document.createElement("div");
                overlayLayer.className = "pdf-overlay-layer";

                card.append(placeholder, img, overlayLayer, badge);
                stack.appendChild(card);
                pageCards.set(pNum, { card, img, overlayLayer, meta: pMeta, loaded: false });
            }

            docViewport.replaceChildren(stack);

            // Build PDF Reader Toolbar
            docToolbar.replaceChildren();
            const leftGroup = document.createElement("div");
            leftGroup.className = "doc-toolbar-group";

            const focusBtn = document.createElement("button");
            focusBtn.type = "button";
            focusBtn.className = "doc-tool-btn doc-tool-primary";
            focusBtn.textContent = "Jump to citation";
            leftGroup.appendChild(focusBtn);

            if (targetPages.length > 1) {
                for (const tp of targetPages) {
                    const jumpPill = document.createElement("button");
                    jumpPill.type = "button";
                    jumpPill.className = "doc-tool-btn";
                    jumpPill.textContent = "Tr. " + tp;
                    jumpPill.addEventListener("click", () => {
                        scrollToPageHighlight(tp, null);
                    });
                    leftGroup.appendChild(jumpPill);
                }
            }

            const prevPageBtn = document.createElement("button");
            prevPageBtn.type = "button";
            prevPageBtn.className = "doc-tool-btn";
            prevPageBtn.textContent = "‹";
            prevPageBtn.title = "Previous page";

            const pageInput = document.createElement("input");
            pageInput.type = "number";
            pageInput.min = "1";
            pageInput.max = String(totalPages);
            pageInput.value = String(targetPages[0]);
            pageInput.className = "doc-page-input";
            pageInput.setAttribute("aria-label", "PDF page number");

            const pageTotalLbl = document.createElement("span");
            pageTotalLbl.className = "doc-toolbar-label";
            pageTotalLbl.textContent = "/ " + totalPages + " trang";

            const nextPageBtn = document.createElement("button");
            nextPageBtn.type = "button";
            nextPageBtn.className = "doc-tool-btn";
            nextPageBtn.textContent = "›";
            nextPageBtn.title = "Next page";

            leftGroup.append(prevPageBtn, pageInput, pageTotalLbl, nextPageBtn);

            const rightGroup = document.createElement("div");
            rightGroup.className = "doc-toolbar-group";

            const zoomOutBtn = document.createElement("button");
            zoomOutBtn.type = "button";
            zoomOutBtn.className = "doc-tool-btn";
            zoomOutBtn.textContent = "−";
            zoomOutBtn.title = "Zoom out";

            const zoomLabelBtn = document.createElement("button");
            zoomLabelBtn.type = "button";
            zoomLabelBtn.className = "doc-tool-btn";
            zoomLabelBtn.textContent = "100%";
            zoomLabelBtn.title = "Reset zoom to 100%";

            const zoomInBtn = document.createElement("button");
            zoomInBtn.type = "button";
            zoomInBtn.className = "doc-tool-btn";
            zoomInBtn.textContent = "+";
            zoomInBtn.title = "Zoom in";

            const searchWrap = document.createElement("div");
            searchWrap.className = "doc-search-wrap";
            const searchInput = document.createElement("input");
            searchInput.type = "search";
            searchInput.className = "doc-search-input";
            searchInput.placeholder = "Search PDF...";
            searchInput.setAttribute("aria-label", "Search inside PDF");
            const searchGoBtn = document.createElement("button");
            searchGoBtn.type = "button";
            searchGoBtn.className = "doc-tool-btn";
            searchGoBtn.textContent = "Find";
            const searchCountEl = document.createElement("span");
            searchCountEl.className = "doc-search-count";
            const searchNextBtn = document.createElement("button");
            searchNextBtn.type = "button";
            searchNextBtn.className = "doc-tool-btn";
            searchNextBtn.textContent = "↓";
            searchNextBtn.title = "Next match";
            searchNextBtn.hidden = true;
            searchWrap.append(searchInput, searchGoBtn, searchCountEl, searchNextBtn);

            const openRawLink = document.createElement("a");
            openRawLink.className = "doc-tool-btn";
            openRawLink.href = buildPdfPageUrl(item, targetPages[0]);
            openRawLink.target = "_blank";
            openRawLink.rel = "noopener noreferrer";
            openRawLink.textContent = "Open original PDF ↗";

            rightGroup.append(zoomOutBtn, zoomLabelBtn, zoomInBtn, searchWrap, openRawLink);
            docToolbar.append(leftGroup, rightGroup);

            // Lazy-load visible pages + sync pageInput cleanly via scroll center
            clearActiveObserver();
            activePdfObserver = new IntersectionObserver((entries) => {
                for (const entry of entries) {
                    if (entry.isIntersecting) {
                        const pNum = Number(entry.target.getAttribute("data-pdf-page"));
                        loadPageImage(pNum);
                    }
                }
            }, { root: docViewport, rootMargin: "550px 0px", threshold: 0.01 });

            for (const rec of pageCards.values()) {
                activePdfObserver.observe(rec.card);
            }

            let ignoreScrollSyncUntil = 0;
            function syncPageInputFromScroll() {
                if (Date.now() < ignoreScrollSyncUntil) {
                    return;
                }
                const vpMid = docViewport.scrollTop + (docViewport.clientHeight * 0.42);
                let bestPage = 1;
                let bestDist = 1e12;
                for (const [pNum, rec] of pageCards.entries()) {
                    const top = rec.card.offsetTop;
                    const bottom = top + rec.card.offsetHeight;
                    if (vpMid >= top && vpMid <= bottom) {
                        bestPage = pNum;
                        break;
                    }
                    const dist = Math.abs(((top + bottom) * 0.5) - vpMid);
                    if (dist < bestDist) {
                        bestDist = dist;
                        bestPage = pNum;
                    }
                }
                pageInput.value = String(bestPage);
            }
            docViewport.addEventListener("scroll", syncPageInputFromScroll, { passive: true });
            activeScrollCleanup = () => {
                docViewport.removeEventListener("scroll", syncPageInputFromScroll);
            };

            let activeLocatePages = {};
            let activeSearchMatches = [];
            let activeSearchPos = 0;

            function paintOverlaysOnPages(locatePagesMap, searchMatchesList) {
                for (const [pNum, rec] of pageCards.entries()) {
                    rec.overlayLayer.replaceChildren();
                    const pKey = String(pNum);
                    let locPage = null;
                    if (locatePagesMap && locatePagesMap[pKey]) {
                        locPage = locatePagesMap[pKey];
                    }
                    if (locPage && Array.isArray(locPage.boxes)) {
                        for (const bx of locPage.boxes) {
                            if (!bx || !Array.isArray(bx.bbox) || bx.bbox.length !== 4) {
                                continue;
                            }
                            const [x0, y0, x1, y1] = bx.bbox;
                            const el = document.createElement("div");
                            if (bx.kind === "region") {
                                el.className = "pdf-region-box";
                            } else {
                                el.className = "pdf-highlight-box";
                            }
                            el.style.left = (x0 * 100).toFixed(2) + "%";
                            el.style.top = (y0 * 100).toFixed(2) + "%";
                            el.style.width = (Math.max(0.02, x1 - x0) * 100).toFixed(2) + "%";
                            el.style.height = (Math.max(0.012, y1 - y0) * 100).toFixed(2) + "%";
                            rec.overlayLayer.appendChild(el);
                        }
                    }
                    if (locPage && Array.isArray(locPage.focus_box) && locPage.focus_box.length === 4) {
                        const [fx0, fy0, fx1, fy1] = locPage.focus_box;
                        const anchor = document.createElement("div");
                        anchor.className = "pdf-focus-anchor";
                        anchor.style.left = (Math.max(0, fx0 - 0.008) * 100).toFixed(2) + "%";
                        anchor.style.top = (Math.max(0, fy0 - 0.008) * 100).toFixed(2) + "%";
                        anchor.style.width = (Math.min(1, fx1 - fx0 + 0.016) * 100).toFixed(2) + "%";
                        anchor.style.height = (Math.min(1, fy1 - fy0 + 0.016) * 100).toFixed(2) + "%";
                        const pill = document.createElement("span");
                        pill.className = "pdf-anchor-pill";
                        if (item.label) {
                            pill.textContent = item.label;
                        } else if (item.index) {
                            pill.textContent = "Source " + item.index;
                        } else {
                            pill.textContent = "Cited passage";
                        }
                        anchor.appendChild(pill);
                        rec.overlayLayer.appendChild(anchor);
                    }
                    if (Array.isArray(searchMatchesList)) {
                        for (const sm of searchMatchesList) {
                            if (Number(sm.page_number) !== pNum || !Array.isArray(sm.boxes)) {
                                continue;
                            }
                            for (const bx of sm.boxes) {
                                if (!bx || !Array.isArray(bx.bbox) || bx.bbox.length !== 4) {
                                    continue;
                                }
                                const [x0, y0, x1, y1] = bx.bbox;
                                const el = document.createElement("div");
                                el.className = "pdf-highlight-box is-search";
                                el.style.left = (x0 * 100).toFixed(2) + "%";
                                el.style.top = (y0 * 100).toFixed(2) + "%";
                                el.style.width = (Math.max(0.02, x1 - x0) * 100).toFixed(2) + "%";
                                el.style.height = (Math.max(0.012, y1 - y0) * 100).toFixed(2) + "%";
                                rec.overlayLayer.appendChild(el);
                            }
                        }
                    }
                }
            }

            function scrollToPageHighlight(pageNumber, overrideFocusBox, smoothScroll = false) {
                const clamped = Math.max(1, Math.min(totalPages, Number(pageNumber) || 1));
                const rec = pageCards.get(clamped);
                if (!rec) {
                    return;
                }
                loadPageImage(clamped);
                if (clamped > 1) {
                    loadPageImage(clamped - 1);
                }
                if (clamped < totalPages) {
                    loadPageImage(clamped + 1);
                }
                ignoreScrollSyncUntil = Date.now() + 500;
                pageInput.value = String(clamped);

                const pInfo = activeLocatePages[String(clamped)];
                let pFocusBox = null;
                if (pInfo && pInfo.focus_box) {
                    pFocusBox = pInfo.focus_box;
                }
                const fBox = overrideFocusBox || pFocusBox;
                const cardTop = rec.card.offsetTop;
                const cardHeight = rec.card.offsetHeight;
                let targetTop = Math.max(0, cardTop - 16);
                if (Array.isArray(fBox) && fBox.length === 4) {
                    const boxTop = fBox[1] * cardHeight;
                    const boxHeight = (fBox[3] - fBox[1]) * cardHeight;
                    if (boxHeight > docViewport.clientHeight * 0.62) {
                        targetTop = Math.max(0, cardTop + boxTop - 38);
                    } else {
                        const centerY = ((fBox[1] + fBox[3]) * 0.5) * cardHeight;
                        targetTop = Math.max(0, cardTop + centerY - Math.round(docViewport.clientHeight * 0.38));
                        if (cardTop + boxTop - targetTop < 32) {
                            targetTop = Math.max(0, cardTop + boxTop - 36);
                        }
                    }
                }
                let scrollBehavior = "auto";
                if (smoothScroll) {
                    scrollBehavior = "smooth";
                }
                docViewport.scrollTo({ top: targetTop, behavior: scrollBehavior });
            }

            function applyZoom(newZoom) {
                currentZoom = Math.max(0.55, Math.min(1.85, newZoom));
                zoomLabelBtn.textContent = Math.round(currentZoom * 100) + "%";
                const prevPage = Number(pageInput.value) || targetPages[0];
                for (const rec of pageCards.values()) {
                    const sz = cardSizeForPage(rec.meta);
                    rec.card.style.width = sz.wPx + "px";
                    rec.card.style.height = sz.hPx + "px";
                }
                scrollToPageHighlight(prevPage, null);
            }

            // Immediately jump to target page right away before OCR completes
            scrollToPageHighlight(targetPages[0], null);

            focusBtn.addEventListener("click", () => {
                scrollToPageHighlight(targetPages[0], null, true);
                paintOverlaysOnPages(activeLocatePages, activeSearchMatches);
            });
            prevPageBtn.addEventListener("click", () => {
                const curr = Number(pageInput.value) || 1;
                if (curr > 1) {
                    scrollToPageHighlight(curr - 1, null);
                }
            });
            nextPageBtn.addEventListener("click", () => {
                const curr = Number(pageInput.value) || 1;
                if (curr < totalPages) {
                    scrollToPageHighlight(curr + 1, null);
                }
            });
            pageInput.addEventListener("change", () => {
                scrollToPageHighlight(Number(pageInput.value) || 1, null);
            });
            zoomOutBtn.addEventListener("click", () => {
                applyZoom(currentZoom - 0.15);
            });
            zoomInBtn.addEventListener("click", () => {
                applyZoom(currentZoom + 0.15);
            });
            zoomLabelBtn.addEventListener("click", () => {
                applyZoom(1.0);
            });

            async function runPdfSearch() {
                const q = searchInput.value.trim();
                if (q.length < 2) {
                    activeSearchMatches = [];
                    searchCountEl.textContent = "";
                    searchNextBtn.hidden = true;
                    paintOverlaysOnPages(activeLocatePages, []);
                    return;
                }
                setDocStatus("Searching \"" + q + "\" across PDF...");
                try {
                    const resp = await fetch(
                        "/api/documents/pdf/search?source="
                        + sourceParams
                        + "&q="
                        + encodeURIComponent(q)
                    );
                    if (!resp.ok) {
                        setDocStatus("Unable to search inside PDF.", true);
                        return;
                    }
                    const body = await resp.json();
                    if (renderToken !== citationDrawerState.renderToken) {
                        return;
                    }
                    if (Array.isArray(body.matches)) {
                        activeSearchMatches = body.matches;
                    } else {
                        activeSearchMatches = [];
                    }
                    activeSearchPos = 0;
                    paintOverlaysOnPages(activeLocatePages, activeSearchMatches);
                    if (activeSearchMatches.length === 0) {
                        searchCountEl.textContent = "0 kq";
                        searchNextBtn.hidden = true;
                        setDocStatus("No matches found for \"" + q + "\".");
                    } else {
                        searchCountEl.textContent = "1/" + activeSearchMatches.length;
                        searchNextBtn.hidden = activeSearchMatches.length <= 1;
                        const firstMatch = activeSearchMatches[0];
                        scrollToPageHighlight(firstMatch.page_number, firstMatch.focus_box);
                        setDocStatus("Found on " + activeSearchMatches.length + " page(s).");
                    }
                } catch (_err) {
                    setDocStatus("Connection error while searching PDF.", true);
                }
            }

            searchGoBtn.addEventListener("click", runPdfSearch);
            searchInput.addEventListener("keydown", (event) => {
                if (event.key === "Enter") {
                    event.preventDefault();
                    runPdfSearch();
                }
            });
            searchNextBtn.addEventListener("click", () => {
                if (activeSearchMatches.length === 0) {
                    return;
                }
                activeSearchPos = (activeSearchPos + 1) % activeSearchMatches.length;
                searchCountEl.textContent = (activeSearchPos + 1) + "/" + activeSearchMatches.length;
                const match = activeSearchMatches[activeSearchPos];
                scrollToPageHighlight(match.page_number, match.focus_box);
            });

            // Wait for Level-2 OCR location boxes and scroll straight to exact position
            locateData = await locatePromise;
            if (renderToken !== citationDrawerState.renderToken) {
                return;
            }
            pdfLocateCache.set(locateKey, locateData);
            if (locateData && locateData.pages) {
                activeLocatePages = locateData.pages;
            } else {
                activeLocatePages = {};
            }
            paintOverlaysOnPages(activeLocatePages, activeSearchMatches);

            const primaryInfo = activeLocatePages[String(targetPages[0])];
            if (primaryInfo && Array.isArray(primaryInfo.boxes) && primaryInfo.boxes.length > 0) {
                scrollToPageHighlight(targetPages[0], primaryInfo.focus_box);
                setDocStatus("");
            } else {
                setDocStatus("Opened page " + targetPages[0] + " / " + totalPages + " of PDF document.");
            }
        }

        async function renderDocxReader(item, rawSource, renderToken) {
            setDocStatus("Loading Word document (.docx)...");
            const sourceParams = encodeURIComponent(rawSource) + documentVersionQuery(item);
            const cacheKey = "docx:" + sourceParams + "|" + String(item.chunk_id || "");
            let data = docPreviewCache.get(cacheKey);
            if (!data) {
                try {
                    const url = "/api/documents/docx/preview?source="
                        + sourceParams
                        + "&chunk_id="
                        + encodeURIComponent(String(item.chunk_id || ""));
                    const resp = await fetch(url);
                    if (!resp.ok) {
                        throw new Error("Failed to load Word file (" + resp.status + ")");
                    }
                    data = await resp.json();
                    docPreviewCache.set(cacheKey, data);
                } catch (err) {
                    if (renderToken !== citationDrawerState.renderToken) {
                        return;
                    }
                    setDocStatus(err.message || "Unable to read Word file.", true);
                    return;
                }
            }
            if (renderToken !== citationDrawerState.renderToken) {
                return;
            }

            docViewport.innerHTML = data.html || "";

            // Build Heading Outline
            let outlineList = [];
            if (Array.isArray(data.outline)) {
                outlineList = data.outline;
            }
            docOutline.replaceChildren();
            if (outlineList.length > 0) {
                const outlineTitle = document.createElement("div");
                outlineTitle.className = "doc-outline-title";
                outlineTitle.textContent = "Document outline";
                docOutline.appendChild(outlineTitle);
                for (const hd of outlineList) {
                    const btn = document.createElement("button");
                    btn.type = "button";
                    btn.className = "doc-outline-item lvl-" + Math.min(4, Math.max(1, Number(hd.level || 1)));
                    btn.textContent = hd.text;
                    btn.addEventListener("click", () => {
                        const target = findDocxNodeByXPath(hd.xpath);
                        if (target) {
                            target.scrollIntoView({ behavior: "smooth", block: "start" });
                        }
                    });
                    docOutline.appendChild(btn);
                }
                docOutline.hidden = false;
            } else {
                docOutline.hidden = true;
            }

            function findDocxNodeByXPath(xpathStr) {
                if (!xpathStr) {
                    return null;
                }
                const allNodes = docViewport.querySelectorAll("[data-xpath]");
                for (const node of allNodes) {
                    if (node.getAttribute("data-xpath") === xpathStr) {
                        return node;
                    }
                }
                // Strip run/drawing suffix down to parent w:p[...] or w:tbl[...]
                let trimmed = String(xpathStr);
                while (trimmed.indexOf("/") >= 0) {
                    const lastSlash = trimmed.lastIndexOf("/");
                    if (lastSlash <= 0) {
                        break;
                    }
                    trimmed = trimmed.slice(0, lastSlash);
                    for (const node of allNodes) {
                        if (node.getAttribute("data-xpath") === trimmed) {
                            return node;
                        }
                    }
                }
                return null;
            }

            // Locate & highlight exact XPaths from provenance (or fallback by excerpt matching)
            const xpaths = extractCitationXPaths(item, data.fallback_xpaths);
            const matchedElements = [];
            const seenEls = new Set();
            for (const xp of xpaths) {
                const node = findDocxNodeByXPath(xp);
                if (node && !seenEls.has(node)) {
                    seenEls.add(node);
                    node.classList.add("doc-cited-highlight");
                    matchedElements.push(node);
                }
            }

            if (matchedElements.length === 0 && item.excerpt) {
                const targetLines = String(item.excerpt)
                    .split("\n")
                    .map(foldClientText)
                    .filter((s) => s.length >= 16);
                const blocks = docViewport.querySelectorAll(".docx-block, .docx-table tr");
                for (const blk of blocks) {
                    const blkFold = foldClientText(blk.textContent || "");
                    if (blkFold.length < 10) {
                        continue;
                    }
                    let hit = false;
                    for (const tl of targetLines) {
                        if (blkFold.indexOf(tl.slice(0, 48)) >= 0 || tl.indexOf(blkFold.slice(0, 48)) >= 0) {
                            hit = true;
                            break;
                        }
                    }
                    if (hit && !seenEls.has(blk)) {
                        seenEls.add(blk);
                        blk.classList.add("doc-cited-highlight");
                        matchedElements.push(blk);
                    }
                }
            }

            // Build Word Toolbar
            docToolbar.replaceChildren();
            const leftGroup = document.createElement("div");
            leftGroup.className = "doc-toolbar-group";

            const focusBtn = document.createElement("button");
            focusBtn.type = "button";
            focusBtn.className = "doc-tool-btn doc-tool-primary";
            focusBtn.textContent = "Jump to citation";
            focusBtn.disabled = matchedElements.length === 0;
            focusBtn.addEventListener("click", () => {
                if (matchedElements.length > 0) {
                    matchedElements[0].scrollIntoView({ behavior: "smooth", block: "center" });
                }
            });
            leftGroup.appendChild(focusBtn);

            if (outlineList.length > 0) {
                const outlineBtn = document.createElement("button");
                outlineBtn.type = "button";
                outlineBtn.className = "doc-tool-btn";
                outlineBtn.textContent = "Outline (" + outlineList.length + ")";
                outlineBtn.setAttribute("aria-pressed", "true");
                outlineBtn.addEventListener("click", () => {
                    docOutline.hidden = !docOutline.hidden;
                    if (docOutline.hidden) {
                        outlineBtn.setAttribute("aria-pressed", "false");
                    } else {
                        outlineBtn.setAttribute("aria-pressed", "true");
                    }
                });
                leftGroup.appendChild(outlineBtn);
            }

            const rightGroup = document.createElement("div");
            rightGroup.className = "doc-toolbar-group";

            const searchWrap = document.createElement("div");
            searchWrap.className = "doc-search-wrap";
            const searchInput = document.createElement("input");
            searchInput.type = "search";
            searchInput.className = "doc-search-input";
            searchInput.placeholder = "Search Word document...";
            searchInput.setAttribute("aria-label", "Search inside Word file");
            const searchCount = document.createElement("span");
            searchCount.className = "doc-search-count";
            const searchNextBtn = document.createElement("button");
            searchNextBtn.type = "button";
            searchNextBtn.className = "doc-tool-btn";
            searchNextBtn.textContent = "↓";
            searchNextBtn.hidden = true;
            searchWrap.append(searchInput, searchCount, searchNextBtn);

            let wordSearchHits = [];
            let wordSearchIdx = 0;

            function runWordSearch() {
                for (const prevHit of docViewport.querySelectorAll(".doc-search-highlight")) {
                    prevHit.classList.remove("doc-search-highlight");
                }
                wordSearchHits = [];
                wordSearchIdx = 0;
                const qFold = foldClientText(searchInput.value);
                if (qFold.length < 2) {
                    searchCount.textContent = "";
                    searchNextBtn.hidden = true;
                    return;
                }
                for (const blk of docViewport.querySelectorAll(".docx-block, .docx-table tr")) {
                    if (foldClientText(blk.textContent || "").indexOf(qFold) >= 0) {
                        blk.classList.add("doc-search-highlight");
                        wordSearchHits.push(blk);
                    }
                }
                if (wordSearchHits.length === 0) {
                    searchCount.textContent = "0 kq";
                    searchNextBtn.hidden = true;
                } else {
                    searchCount.textContent = "1/" + wordSearchHits.length;
                    searchNextBtn.hidden = wordSearchHits.length <= 1;
                    wordSearchHits[0].scrollIntoView({ behavior: "smooth", block: "center" });
                }
            }

            searchInput.addEventListener("input", runWordSearch);
            searchNextBtn.addEventListener("click", () => {
                if (wordSearchHits.length === 0) {
                    return;
                }
                wordSearchIdx = (wordSearchIdx + 1) % wordSearchHits.length;
                searchCount.textContent = (wordSearchIdx + 1) + "/" + wordSearchHits.length;
                wordSearchHits[wordSearchIdx].scrollIntoView({ behavior: "smooth", block: "center" });
            });

            const downloadLink = document.createElement("a");
            downloadLink.className = "doc-tool-btn";
            downloadLink.href = buildRawFileUrl(item);
            downloadLink.target = "_blank";
            downloadLink.rel = "noopener noreferrer";
            downloadLink.textContent = "Download Word ↗";

            rightGroup.append(searchWrap, downloadLink);
            docToolbar.append(leftGroup, rightGroup);

            if (matchedElements.length > 0) {
                setDocStatus("");
                matchedElements[0].scrollIntoView({ behavior: "auto", block: "center" });
            } else {
                docViewport.scrollTop = 0;
                setDocStatus("Loaded full Word document (.docx).");
            }
        }

        async function renderXlsxReader(item, rawSource, renderToken) {
            docOutline.hidden = true;
            docOutline.replaceChildren();
            setDocStatus("Loading Excel workbook (.xlsx)...");

            const targetInfo = extractCitationExcelTarget(item);
            const url = "/api/documents/xlsx/preview?source="
                + encodeURIComponent(rawSource)
                + documentVersionQuery(item)
                + "&sheet="
                + encodeURIComponent(targetInfo.sheetName)
                + "&range="
                + encodeURIComponent(targetInfo.rangeText)
                + "&chunk_id="
                + encodeURIComponent(String(item.chunk_id || ""));

            let data = null;
            try {
                const resp = await fetch(url);
                if (!resp.ok) {
                    throw new Error("Failed to load Excel file (" + resp.status + ")");
                }
                data = await resp.json();
            } catch (err) {
                if (renderToken !== citationDrawerState.renderToken) {
                    return;
                }
                setDocStatus(err.message || "Unable to read Excel file.", true);
                return;
            }
            if (renderToken !== citationDrawerState.renderToken) {
                return;
            }

            let sheets = [];
            if (Array.isArray(data.sheets)) {
                sheets = data.sheets;
            }
            if (sheets.length === 0) {
                docViewport.replaceChildren();
                setDocStatus("Excel file has no visible sheets.", true);
                return;
            }

            let activeSheetIdx = 0;
            const resolvedSheetName = String(data.target_sheet || targetInfo.sheetName || "").trim();
            if (resolvedSheetName) {
                for (let idx = 0; idx < sheets.length; idx++) {
                    if (sheets[idx].name === resolvedSheetName) {
                        activeSheetIdx = idx;
                        break;
                    }
                }
            }
            const targetRange = data.target_range || null;

            const shell = document.createElement("div");
            shell.className = "xlsx-viewer-shell";
            const sheetTabBar = document.createElement("div");
            sheetTabBar.className = "xlsx-sheet-tabs";
            sheetTabBar.setAttribute("role", "tablist");
            sheetTabBar.setAttribute("aria-label", "Excel sheets");

            const tableWrapper = document.createElement("div");
            tableWrapper.className = "xlsx-table-wrapper";
            tableWrapper.setAttribute("role", "region");
            tableWrapper.setAttribute("tabindex", "0");
            tableWrapper.setAttribute("aria-label", "Excel worksheet content");

            shell.append(sheetTabBar, tableWrapper);
            docViewport.replaceChildren(shell);

            let firstCitedCellEl = null;

            function renderSheet(idx) {
                activeSheetIdx = idx;
                const sheet = sheets[idx];
                const tabBtns = sheetTabBar.querySelectorAll(".xlsx-sheet-tab");
                for (let t = 0; t < tabBtns.length; t++) {
                    if (t === idx) {
                        tabBtns[t].setAttribute("aria-selected", "true");
                        const targetLeft = Math.max(
                            0,
                            tabBtns[t].offsetLeft - Math.round((sheetTabBar.clientWidth - tabBtns[t].offsetWidth) * 0.5)
                        );
                        sheetTabBar.scrollLeft = targetLeft;
                    } else {
                        tabBtns[t].setAttribute("aria-selected", "false");
                    }
                }

                const mergeLookup = new Map();
                const skippedCells = new Set();
                for (const m of sheet.merges || []) {
                    const key = m.min_row + ":" + m.min_col;
                    mergeLookup.set(key, {
                        rowspan: (m.max_row - m.min_row) + 1,
                        colspan: (m.max_col - m.min_col) + 1
                    });
                    for (let mr = m.min_row; mr <= m.max_row; mr++) {
                        for (let mc = m.min_col; mc <= m.max_col; mc++) {
                            if (mr !== m.min_row || mc !== m.min_col) {
                                skippedCells.add(mr + ":" + mc);
                            }
                        }
                    }
                }

                const tbl = document.createElement("table");
                tbl.className = "xlsx-grid-table";

                const thead = document.createElement("thead");
                const headTr = document.createElement("tr");
                const cornerTh = document.createElement("th");
                cornerTh.className = "xlsx-corner-th";
                cornerTh.textContent = "#";
                headTr.appendChild(cornerTh);
                for (const ch of sheet.col_headers || []) {
                    const th = document.createElement("th");
                    th.textContent = ch.label;
                    headTr.appendChild(th);
                }
                thead.appendChild(headTr);
                tbl.appendChild(thead);

                const tbody = document.createElement("tbody");
                firstCitedCellEl = null;
                const matchesTargetSheet = !resolvedSheetName || sheet.name === resolvedSheetName;

                for (const rowObj of sheet.rows || []) {
                    const tr = document.createElement("tr");
                    const rowTh = document.createElement("th");
                    rowTh.className = "xlsx-row-th";
                    rowTh.textContent = String(rowObj.row_num);
                    tr.appendChild(rowTh);

                    for (const cellObj of rowObj.cells || []) {
                        const coordKey = cellObj.r + ":" + cellObj.c;
                        if (skippedCells.has(coordKey)) {
                            continue;
                        }
                        const td = document.createElement("td");
                        const cellInner = document.createElement("div");
                        cellInner.className = "xlsx-cell-inner";
                        cellInner.textContent = cellObj.v;
                        td.appendChild(cellInner);
                        td.setAttribute("data-a1", cellObj.a1);
                        td.title = sheet.name + "!" + cellObj.a1;
                        if (cellObj.b) {
                            td.classList.add("is-bold");
                        }
                        if (cellObj.al === "right") {
                            td.classList.add("align-right");
                        } else if (cellObj.al === "center") {
                            td.classList.add("align-center");
                        }
                        const mInfo = mergeLookup.get(coordKey);
                        if (mInfo) {
                            if (mInfo.rowspan > 1) {
                                td.rowSpan = mInfo.rowspan;
                            }
                            if (mInfo.colspan > 1) {
                                td.colSpan = mInfo.colspan;
                            }
                        }
                        if (matchesTargetSheet && targetRange) {
                            if (
                                cellObj.r >= targetRange.min_row
                                && cellObj.r <= targetRange.max_row
                                && cellObj.c >= targetRange.min_col
                                && cellObj.c <= targetRange.max_col
                            ) {
                                td.classList.add("xlsx-cell-cited");
                                if (!firstCitedCellEl) {
                                    firstCitedCellEl = td;
                                }
                            }
                        }
                        tr.appendChild(td);
                    }
                    tbody.appendChild(tr);
                }
                tbl.appendChild(tbody);
                tableWrapper.replaceChildren(tbl);

                if (firstCitedCellEl) {
                    firstCitedCellEl.scrollIntoView({ behavior: "auto", block: "nearest", inline: "nearest" });
                } else {
                    tableWrapper.scrollTop = 0;
                }
            }

            for (let idx = 0; idx < sheets.length; idx++) {
                const sBtn = document.createElement("button");
                sBtn.type = "button";
                sBtn.role = "tab";
                sBtn.className = "xlsx-sheet-tab";
                sBtn.textContent = sheets[idx].name;
                if (idx === activeSheetIdx) {
                    sBtn.setAttribute("aria-selected", "true");
                } else {
                    sBtn.setAttribute("aria-selected", "false");
                }
                sBtn.addEventListener("click", () => {
                    renderSheet(idx);
                });
                sheetTabBar.appendChild(sBtn);
            }

            // Build Excel Toolbar
            docToolbar.replaceChildren();
            const leftGroup = document.createElement("div");
            leftGroup.className = "doc-toolbar-group";

            const focusBtn = document.createElement("button");
            focusBtn.type = "button";
            focusBtn.className = "doc-tool-btn doc-tool-primary";
            focusBtn.textContent = "Jump to cited cell";
            focusBtn.addEventListener("click", () => {
                if (resolvedSheetName) {
                    for (let idx = 0; idx < sheets.length; idx++) {
                        if (sheets[idx].name === resolvedSheetName) {
                            renderSheet(idx);
                            break;
                        }
                    }
                }
                if (firstCitedCellEl) {
                    firstCitedCellEl.scrollIntoView({ behavior: "smooth", block: "center", inline: "center" });
                }
            });
            leftGroup.appendChild(focusBtn);

            if (targetInfo.rangeText) {
                const rangeBadge = document.createElement("span");
                rangeBadge.className = "doc-toolbar-label";
                let sheetPrefix = "";
                if (resolvedSheetName) {
                    sheetPrefix = resolvedSheetName + "!";
                }
                rangeBadge.textContent = "Range: " + sheetPrefix + targetInfo.rangeText;
                leftGroup.appendChild(rangeBadge);
            }

            const rightGroup = document.createElement("div");
            rightGroup.className = "doc-toolbar-group";

            const searchWrap = document.createElement("div");
            searchWrap.className = "doc-search-wrap";
            const searchInput = document.createElement("input");
            searchInput.type = "search";
            searchInput.className = "doc-search-input";
            searchInput.placeholder = "Search sheet...";
            searchInput.setAttribute("aria-label", "Search inside Excel sheet");
            const searchCount = document.createElement("span");
            searchCount.className = "doc-search-count";
            const searchNextBtn = document.createElement("button");
            searchNextBtn.type = "button";
            searchNextBtn.className = "doc-tool-btn";
            searchNextBtn.textContent = "↓";
            searchNextBtn.hidden = true;
            searchWrap.append(searchInput, searchCount, searchNextBtn);

            let xlHits = [];
            let xlHitIdx = 0;

            function runExcelSearch() {
                for (const prev of tableWrapper.querySelectorAll(".xlsx-cell-search")) {
                    prev.classList.remove("xlsx-cell-search");
                }
                xlHits = [];
                xlHitIdx = 0;
                const qFold = foldClientText(searchInput.value);
                if (qFold.length < 2) {
                    searchCount.textContent = "";
                    searchNextBtn.hidden = true;
                    return;
                }
                for (const td of tableWrapper.querySelectorAll("tbody td")) {
                    if (foldClientText(td.textContent || "").indexOf(qFold) >= 0) {
                        td.classList.add("xlsx-cell-search");
                        xlHits.push(td);
                    }
                }
                if (xlHits.length === 0) {
                    searchCount.textContent = "0 kq";
                    searchNextBtn.hidden = true;
                } else {
                    searchCount.textContent = "1/" + xlHits.length;
                    searchNextBtn.hidden = xlHits.length <= 1;
                    xlHits[0].scrollIntoView({ behavior: "smooth", block: "center", inline: "center" });
                }
            }

            searchInput.addEventListener("input", runExcelSearch);
            searchNextBtn.addEventListener("click", () => {
                if (xlHits.length === 0) {
                    return;
                }
                xlHitIdx = (xlHitIdx + 1) % xlHits.length;
                searchCount.textContent = (xlHitIdx + 1) + "/" + xlHits.length;
                xlHits[xlHitIdx].scrollIntoView({ behavior: "smooth", block: "center", inline: "center" });
            });

            const downloadLink = document.createElement("a");
            downloadLink.className = "doc-tool-btn";
            downloadLink.href = buildRawFileUrl(item);
            downloadLink.target = "_blank";
            downloadLink.rel = "noopener noreferrer";
            downloadLink.textContent = "Download Excel ↗";

            rightGroup.append(searchWrap, downloadLink);
            docToolbar.append(leftGroup, rightGroup);

            renderSheet(activeSheetIdx);
            setDocStatus("");
        }

        function renderActiveCitation() {
            const citations = citationDrawerState.citations;
            const pos = citationDrawerState.activePos;
            const item = citations[pos];
            if (!item) {
                return;
            }
            citationDrawerState.renderToken += 1;
            const renderToken = citationDrawerState.renderToken;
            clearActiveObserver();

            let badgeText = "Cited source";
            if (item.label) {
                badgeText = item.label;
            } else if (item.index) {
                badgeText = "[Source " + item.index + "]";
            }
            badgeEl.textContent = badgeText;
            typeEl.textContent = chunkTypeLabel(item.chunk_type);

            let docTitle = item.document_name;
            if (!docTitle && item.source) {
                docTitle = sourceFileName(item.source);
            }
            if (!docTitle) {
                docTitle = "Citation Document Details";
            }
            titleEl.textContent = docTitle;

            const fileType = resolveCitationFileType(item);
            fileKindEl.className = "citation-file-kind-pill";
            if (fileType === "pdf") {
                fileKindEl.textContent = "PDF";
                fileKindEl.classList.add("kind-pdf");
                fileKindEl.hidden = false;
            } else if (fileType === "docx") {
                fileKindEl.textContent = "WORD";
                fileKindEl.classList.add("kind-docx");
                fileKindEl.hidden = false;
            } else if (fileType === "xlsx") {
                fileKindEl.textContent = "EXCEL";
                fileKindEl.classList.add("kind-xlsx");
                fileKindEl.hidden = false;
            } else {
                fileKindEl.hidden = true;
            }

            prevBtn.disabled = pos <= 0;
            nextBtn.disabled = pos >= citations.length - 1;
            const hideNav = citations.length <= 1;
            prevBtn.hidden = hideNav;
            nextBtn.hidden = hideNav;

            tabsRow.replaceChildren();
            if (citations.length > 1) {
                tabsRow.hidden = false;
                for (let idx = 0; idx < citations.length; idx++) {
                    const tabItem = citations[idx];
                    const tabBtn = document.createElement("button");
                    tabBtn.type = "button";
                    tabBtn.role = "tab";
                    tabBtn.className = "citation-viewer-tab";
                    if (idx === pos) {
                        tabBtn.setAttribute("aria-selected", "true");
                        tabBtn.setAttribute("focusgroupstart", "");
                    } else {
                        tabBtn.setAttribute("aria-selected", "false");
                    }
                    if (tabItem.label) {
                        tabBtn.textContent = tabItem.label;
                    } else if (tabItem.index) {
                        tabBtn.textContent = "[Source " + tabItem.index + "]";
                    } else {
                        tabBtn.textContent = "Source " + (idx + 1);
                    }
                    tabBtn.addEventListener("click", () => {
                        citationDrawerState.activePos = idx;
                        renderActiveCitation();
                    });
                    tabsRow.appendChild(tabBtn);
                }
            } else {
                tabsRow.hidden = true;
            }

            renderEvidencePane(item);

            const rawSource = String(item.source || "").split("\\").join("/").trim();
            docToolbar.replaceChildren();
            docViewport.replaceChildren();
            docOutline.hidden = true;
            docOutline.replaceChildren();

            const legalSource = legalCitationUrl(item.source_url);
            if (legalSource) {
                const link = document.createElement("a");
                link.className = "doc-tool-btn";
                link.href = legalSource;
                link.target = "_blank";
                link.rel = "noopener noreferrer";
                link.textContent = "Open document on Thu Vien Phap Luat ↗";
                docToolbar.append(link);
                setDocStatus("Excerpt from web search results.");
                return;
            }
            if (!rawSource || !fileType) {
                setDocStatus("This citation is not linked to a local PDF, Word, or Excel file.");
                return;
            }
            if (fileType === "pdf") {
                renderPdfReader(item, rawSource, renderToken);
            } else if (fileType === "docx") {
                renderDocxReader(item, rawSource, renderToken);
            } else if (fileType === "xlsx") {
                renderXlsxReader(item, rawSource, renderToken);
            }
        }

        toggleEvidenceBtn.addEventListener("click", () => {
            citationDrawerState.evidenceCollapsed = !citationDrawerState.evidenceCollapsed;
            if (citationDrawerState.evidenceCollapsed) {
                workspace.classList.add("evidence-collapsed");
                toggleEvidenceBtn.setAttribute("aria-pressed", "true");
                toggleEvidenceBtn.textContent = "Show Chunk Excerpt";
            } else {
                workspace.classList.remove("evidence-collapsed");
                toggleEvidenceBtn.setAttribute("aria-pressed", "false");
                toggleEvidenceBtn.textContent = "Expand document";
            }
        });

        prevBtn.addEventListener("click", () => {
            if (citationDrawerState.activePos > 0) {
                citationDrawerState.activePos = citationDrawerState.activePos - 1;
                renderActiveCitation();
            }
        });
        nextBtn.addEventListener("click", () => {
            if (citationDrawerState.activePos < citationDrawerState.citations.length - 1) {
                citationDrawerState.activePos = citationDrawerState.activePos + 1;
                renderActiveCitation();
            }
        });

        copyBtn.addEventListener("click", () => {
            const active = citationDrawerState.citations[citationDrawerState.activePos];
            if (!active || !active.excerpt) {
                return;
            }
            copyText(active.excerpt, copyBtn, "Copy");
        });

        dialog.addEventListener("close", () => {
            clearActiveObserver();
        });
        attachDialogLightDismissFallback(dialog);

        citationViewerElements = { dialog, renderActiveCitation };
        return citationViewerElements;
    }

    function openCitationDrawer(citationsList, activePos) {
        if (!Array.isArray(citationsList) || citationsList.length === 0) {
            return;
        }
        const viewer = ensureCitationViewer();
        let pos = activePos;
        if (typeof pos !== "number" || pos < 0 || pos >= citationsList.length) {
            pos = 0;
        }
        citationDrawerState.citations = citationsList;
        citationDrawerState.activePos = pos;
        if (!viewer.dialog.open) {
            viewer.dialog.showModal();
        }
        viewer.renderActiveCitation();
    }

    window.ABankViewer = {
        openImageLightbox,
        buildEvidenceImagesElement,
        openCitationDrawer
    };
})();
