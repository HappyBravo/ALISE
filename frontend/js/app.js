document.addEventListener('DOMContentLoaded', () => {

    /* ==========================================================================
       0. DOM REFERENCES & GLOBAL STATE
       ========================================================================== */

    // --- Input Panel (Stage 1) ---
    const searchBox = document.getElementById('search-query');
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('image-upload');
    const dropMessage = document.getElementById('drop-message');
    const imagePreviewContainer = document.getElementById('image-preview-container');
    const imagePreview = document.getElementById('image-preview');
    const clearImageBtn = document.getElementById('clear-image-btn');

    // --- Action Buttons ---
    const searchBtn = document.getElementById('search-btn');
    const cancelBtn = document.getElementById('cancel-btn');
    const clearAllBtn = document.getElementById('clear-all-btn');

    // --- Layout & Results (Stage 2 & 3) ---
    const appContainer = document.getElementById('app-container');
    const resultsPanel = document.getElementById('results-panel');
    const loadingIndicator = document.getElementById('loading-indicator');
    const loadingText = document.getElementById('loading-text');
    const masonryGrid = document.getElementById('masonry-grid');

    // --- Modal Pop-up (Stage 4) ---
    const imageModal = document.getElementById('image-modal');
    const closeModalBtn = document.getElementById('close-modal-btn');
    const editDetailsBtn = document.getElementById('edit-details-btn');
    const saveDetailsBtn = document.getElementById('save-details-btn');
    const modalFilename = document.getElementById('modal-filename');
    const modalDescription = document.getElementById('modal-description');
    const modalTags = document.getElementById('modal-tags');
    const modalFileLink = document.getElementById('modal-file-link');
    const modalRealImage = document.getElementById('modal-real-image');
    const modalMockImage = document.getElementById('modal-mock-image');
    const modalCharacters = document.getElementById('modal-characters');
    const modalPersons = document.getElementById('modal-persons');

    // --- Search Parameters Accordion ---
    const paramsSection = document.getElementById('params-section');
    const paramsToggleBtn = document.getElementById('params-toggle-btn');
    const paramMinScore = document.getElementById('param-min-score');
    const paramTopK = document.getElementById('param-top-k');
    const paramImageWeight = document.getElementById('param-image-weight');
    const paramTextWeight = document.getElementById('param-text-weight');
    const paramDetConf = document.getElementById('param-det-conf');
    const paramRequireText = document.getElementById('param-require-text');
    const resetParamsBtn = document.getElementById('reset-params-btn');

    const valMinScore = document.getElementById('val-min-score');
    const valTopK = document.getElementById('val-top-k');
    const valImageWeight = document.getElementById('val-image-weight');
    const valTextWeight = document.getElementById('val-text-weight');
    const valDetConf = document.getElementById('val-det-conf');

    // --- Parameter Group Containers & Badges ---
    const groupGeneral = document.getElementById('group-general');
    const groupImage = document.getElementById('group-image');
    const groupTextHybrid = document.getElementById('group-text-hybrid');

    const badgeGeneral = document.getElementById('badge-general');
    const badgeImage = document.getElementById('badge-image');
    const badgeTextHybrid = document.getElementById('badge-text-hybrid');

    const rowRequireText = document.getElementById('row-require-text');
    const rowImageWeight = document.getElementById('row-image-weight');
    const rowTextWeight = document.getElementById('row-text-weight');

    const DEFAULT_PARAMS = {
        min_score: 0.45,
        top_k: 12,
        image_weight: 0.60,
        text_weight: 0.40,
        detection_confidence: 0.18,
        require_text_match: false,
    };

    // --- State Tracking & Backend Variables ---
    const TEST_MODE = false;

    let lastSearchQuery = "";
    let lastImageName = "";
    let lastSearchParamsKey = "";
    let hasPreviousResults = false;
    let isSearchingNow = false;
    let activeModalCard = null;
    let activeModalRequestToken = 0;

    let loadingInterval;
    let mockFetchTimer;
    let activeAbortController = null;
    let activeSearchId = null;
    const loadingMessages = ['Searching...', 'Finding on database...', 'Please wait...'];

    if (TEST_MODE) { console.log("Running in Test mode!!!"); }

    // --- Reset fields on page load to clear browser cache ---
    searchBox.value = '';
    searchBox.style.height = 'auto';
    fileInput.value = '';
    imagePreview.src = '';
    imagePreviewContainer.style.display = 'none';
    dropMessage.style.display = 'block';


    /* ==========================================================================
       1. THEME & BACKGROUND SPICES
       ========================================================================== */

    const bgImageLayer = document.getElementById('bg-image');
    const bgToggleBtn = document.getElementById('bg-toggle-btn');

    // --- Wallpaper Toggle Logic ---
    let isBgEnabled = localStorage.getItem('alice-bg-enabled') !== 'false';

    function applyBgState() {
        if (isBgEnabled) {
            bgImageLayer.style.opacity = '1';
            bgToggleBtn.classList.remove('disabled-bg');
            loadRandomBackground();
        } else {
            bgImageLayer.style.opacity = '0';
            bgToggleBtn.classList.add('disabled-bg');
        }
    }

    async function loadRandomBackground() {
        if (bgImageLayer.style.backgroundImage) return;

        try {
            const response = await fetch('/api/random-bg');
            const data = await response.json();
            if (data.url) {
                bgImageLayer.style.backgroundImage = `url('${data.url}')`;
            }
        } catch (error) {
            console.error("Could not load background image", error);
        }
    }

    applyBgState();

    bgToggleBtn.addEventListener('click', () => {
        isBgEnabled = !isBgEnabled;
        localStorage.setItem('alice-bg-enabled', isBgEnabled);
        applyBgState();
    });

    // --- Theme Switching & Slider Logic ---
    const themeBtns = document.querySelectorAll('.theme-btn');
    const slideBg = document.getElementById('slide-bg');

    const savedTheme = localStorage.getItem('alice-theme') || 'auto';
    applyTheme(savedTheme);
    updateToggleUI(savedTheme);

    themeBtns.forEach((btn) => {
        btn.addEventListener('click', () => {
            const newTheme = btn.getAttribute('data-theme-val');
            localStorage.setItem('alice-theme', newTheme);
            applyTheme(newTheme);
            updateToggleUI(newTheme);
        });
    });

    function updateToggleUI(theme) {
        themeBtns.forEach(btn => {
            btn.classList.remove('active');
            btn.style.color = '';
        });

        const activeBtn = document.querySelector(`.theme-btn[data-theme-val="${theme}"]`);
        if (activeBtn) activeBtn.classList.add('active');

        if (theme === 'auto') {
            slideBg.style.transform = 'translateX(0px)';
            slideBg.style.backgroundColor = 'var(--text-secondary)';
            if (activeBtn) activeBtn.style.color = 'var(--bg-solid)';
        } else if (theme === 'light') {
            slideBg.style.transform = 'translateX(36px)';
            slideBg.style.backgroundColor = '#87CEEB';
            if (activeBtn) activeBtn.style.color = '#FFD700';
        } else if (theme === 'dark') {
            slideBg.style.transform = 'translateX(72px)';
            slideBg.style.backgroundColor = '#000000';
            if (activeBtn) activeBtn.style.color = '#FFFFFF';
        }
    }

    function applyTheme(theme) {
        if (theme === 'auto') {
            const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
            document.documentElement.setAttribute('data-theme', prefersDark ? 'dark' : 'light');

            window.matchMedia('(prefers-color-scheme: dark)').onchange = (e) => {
                if (localStorage.getItem('alice-theme') === 'auto') {
                    document.documentElement.setAttribute('data-theme', e.matches ? 'dark' : 'light');
                }
            };
        } else {
            document.documentElement.setAttribute('data-theme', theme);
        }
    }


    /* ==========================================================================
       2. INPUT PANEL & PARAMETER AVAILABILITY LOGIC (Stage 1)
       ========================================================================== */

    function syncParamAvailability() {
        const hasText = searchBox.value.trim().length > 0;
        const hasImage = fileInput.files.length > 0;
        const hasAny = hasText || hasImage;
        const isHybrid = hasText && hasImage;

        // Lock all parameter controls while a search request is actively running
        if (isSearchingNow) {
            [
                paramMinScore, paramTopK, paramImageWeight,
                paramTextWeight, paramDetConf, paramRequireText, resetParamsBtn,
            ].forEach(el => { el.disabled = true; });
            return;
        }

        // 1. General group: active whenever image OR text is present
        paramMinScore.disabled = !hasAny;
        paramTopK.disabled = !hasAny;
        groupGeneral.classList.toggle('is-locked', !hasAny);
        groupGeneral.classList.toggle('is-active', hasAny);
        badgeGeneral.textContent = hasAny ? 'Active' : 'Add image or text';

        // 2. Image group: active ONLY when an image is uploaded
        paramDetConf.disabled = !hasImage;
        groupImage.classList.toggle('is-locked', !hasImage);
        groupImage.classList.toggle('is-active', hasImage);
        badgeImage.textContent = hasImage ? 'Active' : 'Requires image';

        // 3. Text & Hybrid group:
        //    - Must Match Text Query: active whenever text is entered
        //    - Image/Text Priority weights: active ONLY when BOTH image & text are present
        paramRequireText.disabled = !hasText;
        rowRequireText.classList.toggle('is-disabled', !hasText);

        paramImageWeight.disabled = !isHybrid;
        paramTextWeight.disabled = !isHybrid;
        rowImageWeight.classList.toggle('is-disabled', !isHybrid);
        rowTextWeight.classList.toggle('is-disabled', !isHybrid);

        groupTextHybrid.classList.toggle('is-locked', !hasText);
        groupTextHybrid.classList.toggle('is-active', hasText);
        badgeTextHybrid.textContent = isHybrid
            ? 'Hybrid active'
            : (hasText ? 'Text active · +image for weights' : 'Requires text');

        resetParamsBtn.disabled = !hasAny;
    }

    function setParamsDisabled(disabled) {
        isSearchingNow = Boolean(disabled);
        syncParamAvailability();
    }

    function getSearchParams() {
        return {
            min_score: parseFloat(paramMinScore.value),
            top_k: parseInt(paramTopK.value, 10),
            image_weight: parseFloat(paramImageWeight.value),
            text_weight: parseFloat(paramTextWeight.value),
            detection_confidence: parseFloat(paramDetConf.value),
            require_text_match: paramRequireText.checked,
        };
    }

    function updateParamLabels() {
        valMinScore.textContent = parseFloat(paramMinScore.value).toFixed(2);
        valTopK.textContent = parseInt(paramTopK.value, 10);
        valImageWeight.textContent = parseFloat(paramImageWeight.value).toFixed(2);
        valTextWeight.textContent = parseFloat(paramTextWeight.value).toFixed(2);
        valDetConf.textContent = parseFloat(paramDetConf.value).toFixed(2);
    }

    paramsToggleBtn.addEventListener('click', () => {
        const isOpen = paramsSection.classList.toggle('open');
        paramsToggleBtn.setAttribute('aria-expanded', String(isOpen));
    });

    // Keep Image Priority and Text Priority balanced to 1.00 when sliding either one
    paramImageWeight.addEventListener('input', () => {
        const imgW = parseFloat(paramImageWeight.value);
        paramTextWeight.value = (1 - imgW).toFixed(2);
        updateParamLabels();
        checkReenableSearch();
    });

    paramTextWeight.addEventListener('input', () => {
        const txtW = parseFloat(paramTextWeight.value);
        paramImageWeight.value = (1 - txtW).toFixed(2);
        updateParamLabels();
        checkReenableSearch();
    });

    [paramMinScore, paramTopK, paramDetConf].forEach(slider => {
        slider.addEventListener('input', () => {
            updateParamLabels();
            checkReenableSearch();
        });
    });

    paramRequireText.addEventListener('change', () => {
        checkReenableSearch();
    });

    resetParamsBtn.addEventListener('click', () => {
        paramMinScore.value = DEFAULT_PARAMS.min_score;
        paramTopK.value = DEFAULT_PARAMS.top_k;
        paramImageWeight.value = DEFAULT_PARAMS.image_weight;
        paramTextWeight.value = DEFAULT_PARAMS.text_weight;
        paramDetConf.value = DEFAULT_PARAMS.detection_confidence;
        paramRequireText.checked = DEFAULT_PARAMS.require_text_match;
        updateParamLabels();
        checkReenableSearch();
    });

    updateParamLabels();
    syncParamAvailability();

    function checkReenableSearch() {
        if (appContainer.classList.contains('is-searching') && cancelBtn.style.display === 'none') {
            const currentQuery = searchBox.value.trim().toLowerCase();
            const currentImageName = fileInput.files.length > 0 ? fileInput.files[0].name : "";
            const currentParamsKey = JSON.stringify(getSearchParams());

            if (
                currentQuery !== lastSearchQuery ||
                currentImageName !== lastImageName ||
                currentParamsKey !== lastSearchParamsKey
            ) {
                searchBtn.disabled = false;
            } else {
                searchBtn.disabled = true;
            }
        }
    }

    searchBox.addEventListener('input', function () {
        this.style.height = 'auto';
        this.style.height = (this.scrollHeight) + 'px';

        const maxHeightLimit = window.innerHeight * 0.4;
        this.style.overflowY = (this.scrollHeight >= maxHeightLimit) ? 'auto' : 'hidden';

        syncParamAvailability();
        checkReenableSearch();
    });

    dropZone.addEventListener('click', () => fileInput.click());

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            fileInput.files = e.dataTransfer.files;
            showPreview(fileInput.files[0]);
            syncParamAvailability();
            checkReenableSearch();
        }
    });

    fileInput.addEventListener('change', function () {
        if (this.files.length > 0) {
            showPreview(this.files[0]);
            syncParamAvailability();
            checkReenableSearch();
        }
    });

    function showPreview(file) {
        const validTypes = ['image/jpeg', 'image/png'];

        if (file && validTypes.includes(file.type)) {
            const reader = new FileReader();
            reader.onload = (e) => {
                imagePreview.src = e.target.result;
                imagePreview.style.display = 'block';
                imagePreviewContainer.style.display = 'inline-block';
                dropMessage.style.display = 'none';
                clearImageBtn.style.display = 'flex';
            };
            reader.readAsDataURL(file);
        } else {
            dropZone.classList.add('input-error');
            setTimeout(() => {
                dropZone.classList.remove('input-error');
            }, 500);
            fileInput.value = '';
            syncParamAvailability();
        }
    }

    clearImageBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.value = '';
        imagePreview.src = '';
        imagePreviewContainer.style.display = 'none';
        dropMessage.style.display = 'block';
        syncParamAvailability();
        checkReenableSearch();
    });


    /* ==========================================================================
       3. SEARCH EXECUTION LOGIC (Stage 2)
       ========================================================================== */

    function renderMasonryItems(items, botMessage = null) {
        masonryGrid.innerHTML = '';

        if (botMessage) {
            masonryGrid.dataset.isMessage = 'true';
            const p = document.createElement('p');
            p.style.cssText = [
                'column-span: all',
                'break-inside: avoid',
                'width: 100%',
                'max-width: 520px',
                'margin: auto',
                'padding: 32px 20px',
                'text-align: center',
                'line-height: 1.6',
                'color: var(--text-primary)',
                'font-size: 1.05rem',
            ].join('; ');
            p.textContent = botMessage;
            masonryGrid.appendChild(p);
            return;
        }

        if (!items.length) {
            masonryGrid.dataset.isMessage = 'true';
            const p = document.createElement('p');
            p.style.cssText = [
                'column-span: all',
                'break-inside: avoid',
                'width: 100%',
                'margin: auto',
                'padding: 32px 20px',
                'text-align: center',
                'color: var(--text-secondary)',
            ].join('; ');
            p.textContent = 'No matching images found.';
            masonryGrid.appendChild(p);
            return;
        }

        masonryGrid.dataset.isMessage = 'false';

        const fragment = document.createDocumentFragment();

        items.forEach((item, index) => {
            const fullUrl = item.url ?? item.file_url ?? '#';
            const thumbUrl = item.thumb_url || fullUrl;

            const card = document.createElement('div');
            card.className = 'masonry-item';
            card.dataset.id = item.id ?? `item_${index}`;
            card.dataset.filename = item.filename ?? `ALICE_image_${index + 1}.jpg`;
            card.dataset.fileUrl = item.file_url ?? fullUrl;
            card.dataset.fullUrl = fullUrl;
            card.dataset.thumbUrl = thumbUrl;
            card.dataset.description = item.description ?? '';
            card.dataset.tags = Array.isArray(item.tags) ? item.tags.join(', ') : (item.tags ?? '');
            card.dataset.characters = Array.isArray(item.characters) ? item.characters.join(', ') : (item.characters ?? '');
            card.dataset.persons = Array.isArray(item.persons) ? item.persons.join(', ') : (item.persons ?? '');
            card.dataset.personIdentities = JSON.stringify(item.person_identities ?? []);

            const img = document.createElement('img');
            img.src = thumbUrl;
            img.alt = card.dataset.filename;
            img.loading = 'lazy';
            img.decoding = 'async';
            img.fetchPriority = index < 6 ? 'high' : 'low';

            // Seamless fallback to original URL if thumbnail generation fails
            if (thumbUrl !== fullUrl) {
                img.addEventListener('error', () => {
                    if (img.dataset.fallbackTried) return;
                    img.dataset.fallbackTried = '1';
                    img.src = fullUrl;
                });
            }

            card.appendChild(img);
            fragment.appendChild(card);
        });

        masonryGrid.appendChild(fragment);
    }

    searchBtn.addEventListener('click', async () => {
        if (!fileInput.value && !searchBox.value.trim()) {
            searchBox.classList.add('input-error');
            dropZone.classList.add('input-error');
            setTimeout(() => {
                searchBox.classList.remove('input-error');
                dropZone.classList.remove('input-error');
            }, 500);
            return; 
        }

        // Lock inputs & parameters during active search
        searchBox.disabled = true;
        dropZone.classList.add('disabled-zone');
        clearImageBtn.style.display = 'none';
        setParamsDisabled(true);

        // Transition UI to Stage 2 (Loading)
        appContainer.classList.add('is-searching');
        searchBtn.disabled = true;
        cancelBtn.style.display = 'block';
        clearAllBtn.style.display = 'none';

        resultsPanel.style.display = 'flex';
        loadingIndicator.style.display = 'flex';
        masonryGrid.style.display = 'none';

        let messageIndex = 0;
        loadingText.textContent = loadingMessages[0];
        clearInterval(loadingInterval);

        loadingInterval = setInterval(() => {
            messageIndex = (messageIndex + 1) % loadingMessages.length;
            loadingText.style.opacity = 0;
            setTimeout(() => {
                loadingText.textContent = loadingMessages[messageIndex];
                loadingText.style.opacity = 1;
            }, 300);
        }, 3000);

        const finishSearchUI = () => {
            clearInterval(loadingInterval);
            loadingIndicator.style.display = 'none';

            searchBox.disabled = false;
            dropZone.classList.remove('disabled-zone');
            if (fileInput.files.length > 0) clearImageBtn.style.display = 'flex';

            cancelBtn.style.display = 'none';
            clearAllBtn.style.display = 'block';
            
            const isMsg = masonryGrid.dataset.isMessage === 'true';
            masonryGrid.style.display = isMsg ? 'flex' : 'block';
            masonryGrid.style.alignItems = isMsg ? 'center' : '';
            masonryGrid.style.justifyContent = isMsg ? 'center' : '';

            lastSearchQuery = searchBox.value.trim().toLowerCase();
            lastImageName = fileInput.files.length > 0 ? fileInput.files[0].name : "";
            hasPreviousResults = true;
            lastSearchParamsKey = JSON.stringify(getSearchParams());

            setParamsDisabled(false);
            checkReenableSearch();
        };

        if (TEST_MODE) {
            mockFetchTimer = setTimeout(() => {
                masonryGrid.innerHTML = '';
                const aspectRatios = ['16/9', '9/16', '4/3', '3/4', '1/1', '3/2', '2/3', '21/9'];
                for (let i = 0; i < 20; i++) {
                    const ar = aspectRatios[Math.floor(Math.random() * aspectRatios.length)];
                    masonryGrid.innerHTML += `
                        <div class="mock-img" style="aspect-ratio: ${ar};" data-id="mock_${i + 1}" data-filename="ALICE_mock_${i + 1}.jpg" data-description="Mock vision-language description for block ${i + 1}." data-tags="mock, shape, ${ar.replace('/', '_')}">
                            Img ${i + 1}<br>
                            <span style="font-size: 0.8rem; color: #555;">${ar}</span>
                        </div>
                    `;
                }
                finishSearchUI();
            }, 2000);
            return;
        }

        // Live FastAPI Backend Call
        activeSearchId = (crypto.randomUUID && crypto.randomUUID()) || `${Date.now()}_${Math.random().toString(16).slice(2)}`;
        activeAbortController = new AbortController();

        const params = getSearchParams();
        const formData = new FormData();

        formData.append('query', searchBox.value.trim());
        formData.append('search_id', activeSearchId);
        formData.append('min_score', String(params.min_score));
        formData.append('top_k', String(params.top_k));
        formData.append('image_weight', String(params.image_weight));
        formData.append('text_weight', String(params.text_weight));
        formData.append('detection_confidence', String(params.detection_confidence));
        formData.append('require_text_match', String(params.require_text_match));

        if (fileInput.files.length > 0) {
            formData.append('image', fileInput.files[0]);
        }

        try {
            const response = await fetch('/api/search', {
                method: 'POST',
                body: formData,
                signal: activeAbortController.signal,
            });

            if (!response.ok) {
                throw new Error(`Search failed with status ${response.status}`);
            }

            const data = await response.json();
            renderMasonryItems(data.results || [], data.bot_response || null);
            finishSearchUI();
        } catch (err) {
            if (err.name === 'AbortError') {
                return;
            }
            console.error('Search error:', err);
            clearInterval(loadingInterval);
            loadingIndicator.style.display = 'none';
            searchBox.disabled = false;
            dropZone.classList.remove('disabled-zone');
            if (fileInput.files.length > 0) clearImageBtn.style.display = 'flex';
            cancelBtn.style.display = 'none';
            searchBtn.disabled = false;
            setParamsDisabled(false);
            masonryGrid.style.display = 'block';
            masonryGrid.innerHTML = `<p style="text-align: center; color: #ff6b6b;">Error running search. Check backend logs.</p>`;
        } finally {
            activeAbortController = null;
            activeSearchId = null;
        }
    });


    /* ==========================================================================
       4. CANCEL & CLEAR ACTIONS (Stage 3)
       ========================================================================== */

    // Cancel Button: Signals backend to halt inference and restores prior UI state
    cancelBtn.addEventListener('click', () => {
        clearTimeout(mockFetchTimer);
        clearInterval(loadingInterval);

        if (activeAbortController) {
            activeAbortController.abort();
        }
        if (activeSearchId) {
            fetch(`/api/search/cancel/${encodeURIComponent(activeSearchId)}`, {
                method: 'POST',
            }).catch(() => {});
        }

        // Unlock inputs & re-evaluate parameter availability
        searchBox.disabled = false;
        dropZone.classList.remove('disabled-zone');
        if (fileInput.files.length > 0) clearImageBtn.style.display = 'flex';
        setParamsDisabled(false);

        cancelBtn.style.display = 'none';

        if (hasPreviousResults) {
            loadingIndicator.style.display = 'none';
            masonryGrid.style.display = 'block';
            clearAllBtn.style.display = 'block';
            checkReenableSearch();
        } else {
            appContainer.classList.remove('is-searching');
            resultsPanel.style.display = 'none';
            searchBtn.disabled = false;
        }
    });

    clearAllBtn.addEventListener('click', () => {
        searchBox.value = '';
        searchBox.style.height = 'auto';
        fileInput.value = '';
        imagePreview.src = '';
        imagePreviewContainer.style.display = 'none';
        dropMessage.style.display = 'block';

        lastSearchQuery = "";
        lastImageName = "";
        lastSearchParamsKey = "";
        hasPreviousResults = false;
        masonryGrid.innerHTML = '';

        appContainer.classList.remove('is-searching');
        resultsPanel.style.display = 'none';
        clearAllBtn.style.display = 'none';
        searchBtn.disabled = false;
        setParamsDisabled(false);
    });


    /* ==========================================================================
       5. MODAL POP-UP DETAILS & EDITING (Stage 4)
       ========================================================================== */

    masonryGrid.addEventListener('click', (e) => {
        const clickedItem = e.target.closest('.masonry-item, .mock-img');
        if (clickedItem) openModal(clickedItem);
    });

    function openModal(item) {
        activeModalCard = item;
        const token = ++activeModalRequestToken;
        const imgEl = item.querySelector('img');
        const fullUrl = item.dataset.fullUrl || item.dataset.fileUrl || (imgEl ? imgEl.src : '');

        modalFilename.textContent = item.dataset.filename || 'ALICE_image.jpg';
        modalFileLink.href = item.dataset.fileUrl || fullUrl || '#';
        modalDescription.value = item.dataset.description || '';
        modalTags.value = item.dataset.tags || '';
        if (modalCharacters) modalCharacters.value = item.dataset.characters || '';
        if (modalPersons) modalPersons.value = item.dataset.persons || '';

        if (imgEl && imgEl.src) {
            if (modalRealImage) {
                // Show cached thumbnail immediately for zero blank flicker
                modalRealImage.src = imgEl.src;
                modalRealImage.style.display = 'block';

                // Seamlessly upgrade to crisp full-resolution original in background
                if (fullUrl && fullUrl !== '#' && fullUrl !== imgEl.src) {
                    const hiRes = new Image();
                    hiRes.decoding = 'async';
                    hiRes.onload = () => {
                        if (token === activeModalRequestToken && imageModal.open) {
                            modalRealImage.src = fullUrl;
                        }
                    };
                    hiRes.src = fullUrl;
                }
            }
            if (modalMockImage) {
                modalMockImage.style.display = 'none';
            }
        } else {
            if (modalRealImage) {
                modalRealImage.style.display = 'none';
            }
            if (modalMockImage) {
                modalMockImage.style.display = 'flex';
                modalMockImage.style.aspectRatio = item.style.aspectRatio || '4/3';
                modalMockImage.innerText = "Full Size View";
            }
        }
        makeFieldsReadOnly();
        imageModal.showModal();
    }

    editDetailsBtn.addEventListener('click', () => {
        [modalDescription, modalTags, modalCharacters, modalPersons].forEach(el => {
            if (el) el.removeAttribute('readonly');
        });
        modalDescription.focus();
        editDetailsBtn.style.display = 'none';
        saveDetailsBtn.style.display = 'block';
    });

    saveDetailsBtn.addEventListener('click', async () => {
        const updatedDesc = modalDescription.value;
        const updatedTags = modalTags.value;
        const updatedCharacters = modalCharacters ? modalCharacters.value : '';
        const updatedPersons = modalPersons ? modalPersons.value : '';

        let originalPersonIdentities = [];
        try {
            originalPersonIdentities = JSON.parse(activeModalCard?.dataset.personIdentities || '[]');
        } catch {
            originalPersonIdentities = [];
        }

        if (!TEST_MODE && activeModalCard && activeModalCard.dataset.id) {
            try {
                const res = await fetch(`/api/images/${encodeURIComponent(activeModalCard.dataset.id)}`, {
                    method: 'PATCH',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        description: updatedDesc,
                        tags: updatedTags,
                        characters: updatedCharacters,
                        persons: updatedPersons,
                        original_person_identities: originalPersonIdentities,
                    }),
                });
                if (!res.ok) throw new Error(`Save failed: ${res.status}`);

                const saved = await res.json();
                activeModalCard.dataset.description = saved.description ?? updatedDesc;
                activeModalCard.dataset.tags = (saved.tags || []).join(', ');
                activeModalCard.dataset.characters = (saved.characters || []).join(', ');
                activeModalCard.dataset.persons = (saved.persons || []).join(', ');
                activeModalCard.dataset.personIdentities = JSON.stringify(saved.person_identities || []);

                modalTags.value = activeModalCard.dataset.tags;
                if (modalCharacters) modalCharacters.value = activeModalCard.dataset.characters;
                if (modalPersons) modalPersons.value = activeModalCard.dataset.persons;
            } catch (err) {
                console.error('Failed to save metadata:', err);
                return;
            }
        } else if (activeModalCard) {
            activeModalCard.dataset.description = updatedDesc;
            activeModalCard.dataset.tags = updatedTags;
            activeModalCard.dataset.characters = updatedCharacters;
            activeModalCard.dataset.persons = updatedPersons;
        }

        makeFieldsReadOnly();
    });

    function makeFieldsReadOnly() {
        [modalDescription, modalTags, modalCharacters, modalPersons].forEach(el => {
            if (el) el.setAttribute('readonly', true);
        });
        editDetailsBtn.style.display = 'block';
        saveDetailsBtn.style.display = 'none';
    }

    closeModalBtn.addEventListener('click', () => imageModal.close());

    imageModal.addEventListener('click', (e) => {
        const dialogDimensions = imageModal.getBoundingClientRect();
        if (
            e.clientX < dialogDimensions.left || e.clientX > dialogDimensions.right ||
            e.clientY < dialogDimensions.top || e.clientY > dialogDimensions.bottom
        ) {
            imageModal.close();
        }
    });


    /* ==========================================================================
       6. MOBILE "BACK TO TOP" HELPER
       ========================================================================== */
    const backToTopBtn = document.getElementById('back-to-top');

    function updateBackToTopVisibility() {
        const isMobile = window.innerWidth <= 768;
        const scrolledDownEnough = window.scrollY > 250;
        const hasScrollableContent = document.documentElement.scrollHeight > window.innerHeight + 200;

        if (isMobile && scrolledDownEnough && hasScrollableContent) {
            backToTopBtn.classList.add('visible');
        } else {
            backToTopBtn.classList.remove('visible');
        }
    }

    window.addEventListener('scroll', updateBackToTopVisibility, { passive: true });
    window.addEventListener('resize', updateBackToTopVisibility);
    updateBackToTopVisibility();

    backToTopBtn.addEventListener('click', () => {
        window.scrollTo({
            top: 0,
            behavior: 'smooth'
        });
    });
});