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
    const modalMockImage = document.getElementById('modal-mock-image');

    // --- State Tracking & Mock Variables ---
    const TEST_MODE = true; // Set to true to generate mock blocks
    let lastSearchQuery = ""; // Tracks the exact text of the last search
    let lastImageName = "";   // Tracks the exact filename of the last searched image
    let hasPreviousResults = false; // Track if there are results already in the DOM
    let loadingInterval;
    let mockFetchTimer;
    const loadingMessages = ['Searching...', 'Finding on database...', 'Please wait...'];

    if(TEST_MODE) { console.log("Running in Test mode!!!"); }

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
    // FIX 1: Matched the variable name to the ID in your HTML and the rest of the JS
    const bgToggleBtn = document.getElementById('bg-toggle-btn');

    // --- Wallpaper Toggle Logic ---
    let isBgEnabled = localStorage.getItem('alice-bg-enabled') !== 'false'; // Defaults to true if not set

    function applyBgState() {
        if (isBgEnabled) {
            bgImageLayer.style.opacity = '1';
            bgToggleBtn.classList.remove('disabled-bg');
            // FIX 3: Safely attempt to load the background if they toggle it ON
            loadRandomBackground(); 
        } else {
            bgImageLayer.style.opacity = '0';
            bgToggleBtn.classList.add('disabled-bg');
        }
    }

    async function loadRandomBackground() {
        // Prevent re-fetching if an image is already loaded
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

    // Initialize the state on page load (this will automatically fetch if isBgEnabled is true)
    // FIX 2: Removed the broken 'if (isWallpaperEnabled)' check at the bottom and rely on applyBgState()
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
        // Reset all buttons
        themeBtns.forEach(btn => {
            btn.classList.remove('active');
            btn.style.color = ''; 
        });
        
        const activeBtn = document.querySelector(`.theme-btn[data-theme-val="${theme}"]`);
        if (activeBtn) activeBtn.classList.add('active');

        // Handle the slider bounce positioning and exact color requirements
        if (theme === 'auto') {
            slideBg.style.transform = 'translateX(0px)';
            slideBg.style.backgroundColor = 'var(--text-secondary)';
            if(activeBtn) activeBtn.style.color = 'var(--bg-solid)';
            
        } else if (theme === 'light') {
            slideBg.style.transform = 'translateX(36px)'; // 32px width + 4px gap
            slideBg.style.backgroundColor = '#87CEEB'; // Sky blue bg
            if(activeBtn) activeBtn.style.color = '#FFD700'; // Yellow sun
            
        } else if (theme === 'dark') {
            slideBg.style.transform = 'translateX(72px)';
            slideBg.style.backgroundColor = '#000000'; // Black bg
            if(activeBtn) activeBtn.style.color = '#FFFFFF'; // White crescent moon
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
       2. INPUT PANEL LOGIC (Stage 1)
       ========================================================================== */

    // Helper: Smart toggle to re-enable search button if user edits inputs after a search
    function checkReenableSearch() {
        if (appContainer.classList.contains('is-searching') && cancelBtn.style.display === 'none') {
            const currentQuery = searchBox.value.trim().toLowerCase();
            const currentImageName = fileInput.files.length > 0 ? fileInput.files[0].name : "";
            
            if (currentQuery !== lastSearchQuery || currentImageName !== lastImageName) {
                searchBtn.disabled = false; // Input changed, enable search
            } else {
                searchBtn.disabled = true;  // Input is identical, keep disabled
            }
        }
    }

    // Auto-expanding Textbox
    searchBox.addEventListener('input', function() {
        this.style.height = 'auto'; // Reset to recalculate
        this.style.height = (this.scrollHeight) + 'px'; 
        
        const maxHeightLimit = window.innerHeight * 0.4; // 40vh limit
        this.style.overflowY = (this.scrollHeight >= maxHeightLimit) ? 'auto' : 'hidden';

        checkReenableSearch();
    });

    // File Drag & Drop Listeners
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
            checkReenableSearch();
        }
    });

    fileInput.addEventListener('change', function() {
        if (this.files.length > 0) {
            showPreview(this.files[0]);
            checkReenableSearch();
        }
    });

    // Display image preview wrapper with strict format validation
    function showPreview(file) {
        const validTypes = ['image/jpeg', 'image/png']; // .jpg and .jpeg both register as image/jpeg
        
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
            // INVALID FORMAT: Trigger the red shake animation
            dropZone.classList.add('input-error');
            
            // Remove the animation class after 0.5s so it can trigger again
            setTimeout(() => {
                dropZone.classList.remove('input-error');
            }, 500);
            
            // Clear the invalid file from memory
            fileInput.value = ''; 
        }
    }

    // Remove Image Button ("X" on the thumbnail)
    clearImageBtn.addEventListener('click', (e) => {
        e.stopPropagation(); // Prevents triggering file dialog
        fileInput.value = ''; 
        imagePreview.src = '';
        imagePreviewContainer.style.display = 'none';
        dropMessage.style.display = 'block';
        checkReenableSearch();
    });


    /* ==========================================================================
       3. SEARCH EXECUTION LOGIC (Stage 2)
       ========================================================================== */

    searchBtn.addEventListener('click', () => {
        // Prevent empty searches and trigger red vibration effect
        if (!fileInput.value && !searchBox.value.trim()) {
            searchBox.classList.add('input-error');
            dropZone.classList.add('input-error');
            
            // Remove the class after the 0.4s animation finishes so it can be triggered again
            setTimeout(() => {
                searchBox.classList.remove('input-error');
                dropZone.classList.remove('input-error');
            }, 500); 
            return;
        }

        // Lock Inputs during search
        searchBox.disabled = true;
        dropZone.classList.add('disabled-zone');
        clearImageBtn.style.display = 'none'; 

        // Update UI Layout
        appContainer.classList.add('is-searching');
        searchBtn.disabled = true;
        cancelBtn.style.display = 'block';
        clearAllBtn.style.display = 'none';
        
        resultsPanel.style.display = 'flex';
        loadingIndicator.style.display = 'flex';
        masonryGrid.style.display = 'none';

        // Start rotating loading text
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

        // MOCK BACKEND CALL
        mockFetchTimer = setTimeout(() => {
            // Stop loading animations
            clearInterval(loadingInterval);
            loadingIndicator.style.display = 'none';
            
            // Unlock Inputs
            searchBox.disabled = false;
            dropZone.classList.remove('disabled-zone');
            if (fileInput.files.length > 0) clearImageBtn.style.display = 'flex';

            hasPreviousResults = true; // Flag that we have results in the DOM!
            
            // Swap Action Buttons
            cancelBtn.style.display = 'none';
            clearAllBtn.style.display = 'block'; 
            
            // Render Grid
            masonryGrid.style.display = 'block'; 
            
            if (TEST_MODE) {
                masonryGrid.innerHTML = ''; 
                const aspectRatios = ['16/9', '9/16', '4/3', '3/4', '1/1', '3/2', '2/3', '21/9'];
                for(let i = 0; i < 20; i++) {
                    const ar = aspectRatios[Math.floor(Math.random() * aspectRatios.length)];
                    masonryGrid.innerHTML += `
                        <div class="mock-img masonry-item" style="aspect-ratio: ${ar};">
                            Img ${i+1}<br>
                            <span style="font-size: 0.8rem; color: #555;">${ar}</span>
                        </div>
                    `;
                }
            } else {
                masonryGrid.innerHTML = '<p style="text-align: center; color: #888;">Live data goes here.</p>';
            }
            
            // Cache query strings to track future changes
            lastSearchQuery = searchBox.value.trim().toLowerCase();
            lastImageName = fileInput.files.length > 0 ? fileInput.files[0].name : "";
            
        }, TEST_MODE ? 2000 : 7000);
    });


    /* ==========================================================================
       4. CANCEL & CLEAR ACTIONS (Stage 3)
       ========================================================================== */

    // Cancel Button: Aborts search mid-way and preserves inputs
    cancelBtn.addEventListener('click', () => {
        clearTimeout(mockFetchTimer);
        clearInterval(loadingInterval);
        
        // Unlock Inputs
        searchBox.disabled = false;
        dropZone.classList.remove('disabled-zone');
        if (fileInput.files.length > 0) clearImageBtn.style.display = 'flex';
        
        cancelBtn.style.display = 'none';
        
        // 2. Smart Revert based on history
        if (hasPreviousResults) {
            // REVERT TO STAGE 3 (Restore previous results)
            loadingIndicator.style.display = 'none';
            masonryGrid.style.display = 'block';
            clearAllBtn.style.display = 'block'; 
        } else {
            // REVERT TO STAGE 1 (No previous results exist)
            appContainer.classList.remove('is-searching');
            resultsPanel.style.display = 'none';
            searchBtn.disabled = false;
        }

        // 3. Accurately recalculate if the Search button should be enabled
        checkReenableSearch();
    });

    // Clear All Button: Resets everything to Stage 1
    clearAllBtn.addEventListener('click', () => {
        // Clear all input data
        searchBox.value = '';
        searchBox.style.height = 'auto'; 
        fileInput.value = ''; 
        imagePreview.src = '';
        imagePreviewContainer.style.display = 'none';
        dropMessage.style.display = 'block';

        // Reset tracking strings & state
        lastSearchQuery = ""; 
        lastImageName = "";
        hasPreviousResults = false; // Reset the history state

        // Reset Layout
        appContainer.classList.remove('is-searching');
        resultsPanel.style.display = 'none';
        clearAllBtn.style.display = 'none';
        searchBtn.disabled = false; 
    });


    /* ==========================================================================
       5. MODAL POP-UP DETAILS & EDITING (Stage 4)
       ========================================================================== */
    
    // Event Delegation: Listen for clicks on dynamically generated grid items
    masonryGrid.addEventListener('click', (e) => {
        const clickedItem = e.target.closest('.mock-img'); 
        if (clickedItem) openModal(clickedItem);
    });

    function openModal(item) {
        // Mock API Data population
        const randomId = Math.floor(Math.random() * 10000);
        modalFilename.textContent = `ALICE_image_${randomId}.jpg`;
        modalFileLink.href = `#`; 
        
        modalDescription.value = "A generated description representing the vision-language model output. Describes scene context and primary subjects.";
        modalTags.value = "object, detected, bounding_box, scene, " + item.innerText.replace('\n', '');

        // Adapt mock image inside modal
        modalMockImage.style.display = 'flex';
        modalMockImage.style.aspectRatio = item.style.aspectRatio; 
        modalMockImage.innerText = "Full Size View";
        
        makeFieldsReadOnly();
        imageModal.showModal();
    }

    // Modal Close Triggers
    closeModalBtn.addEventListener('click', () => imageModal.close());
    
    imageModal.addEventListener('click', (e) => {
        // Closes modal if clicking the darkened backdrop (outside content)
        const dialogDimensions = imageModal.getBoundingClientRect();
        if (
            e.clientX < dialogDimensions.left || e.clientX > dialogDimensions.right ||
            e.clientY < dialogDimensions.top || e.clientY > dialogDimensions.bottom
        ) {
            imageModal.close();
        }
    });

    // Enter Edit Mode
    editDetailsBtn.addEventListener('click', () => {
        modalDescription.removeAttribute('readonly');
        modalTags.removeAttribute('readonly');
        modalDescription.focus(); 
        editDetailsBtn.style.display = 'none';
        saveDetailsBtn.style.display = 'block';
    });

    // Save Edits
    saveDetailsBtn.addEventListener('click', () => {
        // TODO: FastAPI PUT/PATCH request to update SQLite
        console.log("Mock Save - New Description:", modalDescription.value);
        console.log("Mock Save - New Tags:", modalTags.value);
        makeFieldsReadOnly();
    });

    // Helper: Locks textareas
    function makeFieldsReadOnly() {
        modalDescription.setAttribute('readonly', true);
        modalTags.setAttribute('readonly', true);
        editDetailsBtn.style.display = 'block';
        saveDetailsBtn.style.display = 'none';
    }

    /* ==========================================================================
       6. MOBILE "BACK TO TOP" HELPER
       ========================================================================== */
    const backToTopBtn = document.getElementById('back-to-top');

    window.addEventListener('scroll', () => {
        if (window.innerWidth <= 768) {
            const scrollBottom = document.documentElement.scrollHeight - window.innerHeight - window.scrollY;
            
            if (scrollBottom < 300) {
                backToTopBtn.classList.add('visible');
            } else {
                backToTopBtn.classList.remove('visible');
            }
        } else {
            // NEW FAILSAFE: If window is laptop size, always remove the visible class
            backToTopBtn.classList.remove('visible');
        }
    });

    backToTopBtn.addEventListener('click', () => {
        window.scrollTo({
            top: 0,
            behavior: 'smooth'
        });
    });

});