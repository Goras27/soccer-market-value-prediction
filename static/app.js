/* ═══════════════════════════════════════════════════════
   Soccer Player Market Value — Frontend Logic
   Search, API calls, Chart.js, What-If overrides
   ═══════════════════════════════════════════════════════ */

// ── State ─────────────────────────────────────────────
let currentData = null;       // last API response
let originalValue = null;     // for delta calculation
let radarChart = null;        // Chart.js instance
let searchTimeout = null;     // debounce timer
let currentPlayerId = null;
let currentSlug = null;
let currentLeagueSlug = null;

// ── DOM refs ──────────────────────────────────────────
const searchInput     = document.getElementById('searchInput');
const searchSpinner   = document.getElementById('searchSpinner');
const dropdown        = document.getElementById('dropdown');
const loadingOverlay  = document.getElementById('loadingOverlay');
const errorMessage    = document.getElementById('errorMessage');
const errorText       = document.getElementById('errorText');
const results         = document.getElementById('results');
const playerPhoto     = document.getElementById('playerPhoto');
const playerName      = document.getElementById('playerName');
const playerMeta      = document.getElementById('playerMeta');
const valueAmount     = document.getElementById('valueAmount');
const statsGrid       = document.getElementById('statsGrid');
const overridesGrid   = document.getElementById('overridesGrid');
const valueDelta      = document.getElementById('valueDelta');
const recalcBtn       = document.getElementById('recalcBtn');


// ── Search ────────────────────────────────────────────

searchInput.addEventListener('input', () => {
    const query = searchInput.value.trim();
    if (query.length < 3) {
        dropdown.classList.remove('active');
        dropdown.innerHTML = '';
        return;
    }
    clearTimeout(searchTimeout);
    searchTimeout = setTimeout(() => doSearch(query), 350);
});

searchInput.addEventListener('focus', () => {
    if (dropdown.innerHTML) dropdown.classList.add('active');
});

document.addEventListener('click', (e) => {
    if (!e.target.closest('.search-section')) {
        dropdown.classList.remove('active');
    }
});

async function doSearch(query) {
    searchSpinner.classList.add('active');
    try {
        const resp = await fetch(`/api/search?q=${encodeURIComponent(query)}`);
        const data = await resp.json();
        renderDropdown(data.results || []);
    } catch (err) {
        console.error('Search failed:', err);
        dropdown.innerHTML = '<div class="dropdown-item"><span class="dropdown-item__name">Search failed — try again</span></div>';
        dropdown.classList.add('active');
    } finally {
        searchSpinner.classList.remove('active');
    }
}

function renderDropdown(players) {
    if (!players.length) {
        dropdown.innerHTML = '<div class="dropdown-item"><span class="dropdown-item__name">No players found</span></div>';
        dropdown.classList.add('active');
        return;
    }

    dropdown.innerHTML = players.map(p => `
        <div class="dropdown-item" onclick="selectPlayer('${p.id}', '${p.slug}', '${escapeHtml(p.name)}', '${p.league_slug || ''}')">
            <span class="dropdown-item__icon">⚽</span>
            <div>
                <div class="dropdown-item__name">${escapeHtml(p.name)}</div>
                ${p.team ? `<div class="dropdown-item__extra">${escapeHtml(p.team)}</div>` : ''}
                ${p.extra ? `<div class="dropdown-item__extra">${escapeHtml(p.extra)}</div>` : ''}
            </div>
        </div>
    `).join('');
    dropdown.classList.add('active');
}


// ── Select & Predict ──────────────────────────────────

async function selectPlayer(playerId, slug, name, leagueSlug) {
    dropdown.classList.remove('active');
    searchInput.value = name;
    currentPlayerId = playerId;
    currentSlug = slug;
    currentLeagueSlug = leagueSlug || '';

    showLoading();
    hideError();
    hideResults();

    try {
        let url = `/api/predict?player_id=${playerId}&slug=${slug}`;
        if (currentLeagueSlug) url += `&league_slug=${currentLeagueSlug}`;
        const resp = await fetch(url);
        const data = await resp.json();

        if (data.error) {
            showError(data.error);
            return;
        }

        currentData = data;
        originalValue = data.prediction.predicted_value_eur;
        renderResults(data);
    } catch (err) {
        console.error('Prediction failed:', err);
        showError('Failed to get prediction. Please try again.');
    } finally {
        hideLoading();
    }
}


// ── Render Results ────────────────────────────────────

function renderResults(data) {
    const { player, stats, prediction, radar } = data;

    // Player card
    playerPhoto.src = player.photo_url || 'https://cdn.pixabay.com/photo/2016/08/08/09/17/avatar-1577909_1280.png';
    playerPhoto.onerror = function() {
        this.src = 'https://cdn.pixabay.com/photo/2016/08/08/09/17/avatar-1577909_1280.png';
    };
    playerName.textContent = player.name || 'Unknown Player';

    // Meta badges
    playerMeta.innerHTML = `
        ${player.position ? `<span class="badge badge--position">📍 ${player.position}</span>` : ''}
        ${player.team ? `<span class="badge badge--team">🏟️ ${player.team}</span>` : ''}
        ${player.league ? `<span class="badge badge--league">🏆 ${player.league}</span>` : ''}
        ${player.age ? `<span class="badge badge--age">🎂 Age ${player.age}</span>` : ''}
        ${player.nationality ? `<span class="badge badge--nation">🌍 ${player.nationality}</span>` : ''}
    `;

    // Value with count-up animation
    animateValue(valueAmount, 0, prediction.predicted_value_eur, 1200);

    // Radar chart
    renderRadar(radar);

    // Stats grid
    renderStats(stats);

    // Overrides
    renderOverrides(stats);

    showResults();
}


// ── Value Counter Animation ───────────────────────────

function animateValue(el, start, end, duration) {
    const startTime = performance.now();

    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);
        // Ease out cubic
        const eased = 1 - Math.pow(1 - progress, 3);
        const current = Math.round(start + (end - start) * eased);
        el.textContent = `€${current.toLocaleString()}`;
        if (progress < 1) requestAnimationFrame(update);
    }
    requestAnimationFrame(update);
}


// ── Radar Chart ───────────────────────────────────────

function renderRadar(radar) {
    const ctx = document.getElementById('radarChart').getContext('2d');

    // Normalize values to 0-100 scale
    const normalized = radar.values.map((v, i) =>
        Math.min(100, Math.round((v / radar.max_values[i]) * 100))
    );

    if (radarChart) radarChart.destroy();

    radarChart = new Chart(ctx, {
        type: 'radar',
        data: {
            labels: radar.labels,
            datasets: [{
                label: 'Player Stats',
                data: normalized,
                backgroundColor: 'rgba(0, 212, 170, 0.15)',
                borderColor: '#00d4aa',
                borderWidth: 2,
                pointBackgroundColor: '#00d4aa',
                pointBorderColor: '#0a0e17',
                pointBorderWidth: 2,
                pointRadius: 5,
                pointHoverRadius: 7,
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: 'rgba(17, 24, 39, 0.95)',
                    titleColor: '#f0f0f0',
                    bodyColor: '#9ca3af',
                    borderColor: 'rgba(0, 212, 170, 0.3)',
                    borderWidth: 1,
                    padding: 12,
                    callbacks: {
                        label: (ctx) => {
                            const raw = radar.values[ctx.dataIndex];
                            return `${ctx.label}: ${raw}`;
                        }
                    }
                }
            },
            scales: {
                r: {
                    beginAtZero: true,
                    max: 100,
                    ticks: {
                        stepSize: 25,
                        color: '#6b7280',
                        backdropColor: 'transparent',
                        font: { size: 10 }
                    },
                    grid: {
                        color: 'rgba(255, 255, 255, 0.06)',
                    },
                    angleLines: {
                        color: 'rgba(255, 255, 255, 0.06)',
                    },
                    pointLabels: {
                        color: '#9ca3af',
                        font: { size: 12, weight: '500' }
                    }
                }
            }
        }
    });
}


// ── Stats Grid ────────────────────────────────────────

const STAT_CONFIG = [
    { key: 'goals',           label: 'Goals',          icon: '⚽', max: 30 },
    { key: 'assists',         label: 'Assists',        icon: '🅰️', max: 20 },
    { key: 'appearances',     label: 'Appearances',    icon: '📋', max: 50 },
    { key: 'minutes_played',  label: 'Minutes',        icon: '⏱️', max: 4500 },
    { key: 'pass_completion', label: 'Pass %',         icon: '🎯', max: 100 },
    { key: 'tackles_per_game',label: 'Tackles/G',      icon: '🛡️', max: 5 },
    { key: 'dribbles_per_game', label: 'Dribbles/G',   icon: '💨', max: 5 },
    { key: 'key_passes_per_game', label: 'Key Passes/G', icon: '🔑', max: 4 },
    { key: 'shots_on_target_per_game', label: 'Shots OT/G', icon: '🎯', max: 3 },
    { key: 'interceptions_per_game', label: 'Interceptions/G', icon: '🧤', max: 4 },
    { key: 'yellow_cards',    label: 'Yellow Cards',   icon: '🟨', max: 15 },
    { key: 'international_caps', label: 'Int\'l Caps', icon: '🌍', max: 100 },
];

function renderStats(stats) {
    statsGrid.innerHTML = STAT_CONFIG.map(cfg => {
        const val = stats[cfg.key] ?? 0;
        const pct = Math.min(100, Math.round((val / cfg.max) * 100));
        const displayVal = Number.isInteger(val) ? val : val.toFixed(1);
        return `
            <div class="stat-item">
                <div class="stat-item__label">${cfg.icon} ${cfg.label}</div>
                <div class="stat-item__value">${displayVal}</div>
                <div class="stat-item__bar">
                    <div class="stat-item__bar-fill" style="width: ${pct}%"></div>
                </div>
            </div>
        `;
    }).join('');
}


// ── Overrides Panel ───────────────────────────────────

const OVERRIDE_FIELDS = [
    { key: 'age', label: 'Age', type: 'number', step: 1 },
    { key: 'goals', label: 'Goals', type: 'number', step: 1 },
    { key: 'assists', label: 'Assists', type: 'number', step: 1 },
    { key: 'appearances', label: 'Appearances', type: 'number', step: 1 },
    { key: 'minutes_played', label: 'Minutes', type: 'number', step: 1 },
    { key: 'international_caps', label: 'Int\'l Caps', type: 'number', step: 1 },
    { key: 'contract_years_remaining', label: 'Contract Yrs', type: 'number', step: 1 },
    { key: 'pass_completion', label: 'Pass %', type: 'number', step: 0.1 },
    { key: 'tackles_per_game', label: 'Tackles/G', type: 'number', step: 0.1 },
    { key: 'dribbles_per_game', label: 'Dribbles/G', type: 'number', step: 0.1 },
    { key: 'key_passes_per_game', label: 'Key Passes/G', type: 'number', step: 0.1 },
    { key: 'shots_on_target_per_game', label: 'Shots OT/G', type: 'number', step: 0.1 },
];

function renderOverrides(stats) {
    overridesGrid.innerHTML = OVERRIDE_FIELDS.map(f => {
        const val = stats[f.key] ?? '';
        return `
            <div class="override-field">
                <label for="ovr_${f.key}">${f.label}</label>
                <input type="${f.type}" id="ovr_${f.key}" value="${val}" step="${f.step}">
            </div>
        `;
    }).join('');

    // Reset delta
    valueDelta.textContent = '';
    valueDelta.classList.remove('visible', 'negative');
}

function toggleOverrides() {
    document.getElementById('overridesPanel').classList.toggle('open');
}

async function recalculate() {
    if (!currentPlayerId || !currentSlug) return;

    recalcBtn.disabled = true;
    recalcBtn.textContent = 'Recalculating…';

    // Build query params from override fields
    const params = new URLSearchParams({
        player_id: currentPlayerId,
        slug: currentSlug,
    });
    if (currentLeagueSlug) params.set('league_slug', currentLeagueSlug);

    OVERRIDE_FIELDS.forEach(f => {
        const input = document.getElementById(`ovr_${f.key}`);
        if (input && input.value !== '') {
            params.set(f.key, input.value);
        }
    });

    try {
        const resp = await fetch(`/api/predict?${params.toString()}`);
        const data = await resp.json();

        if (data.error) {
            showError(data.error);
            return;
        }

        const newValue = data.prediction.predicted_value_eur;
        const delta = newValue - originalValue;

        // Animate to new value
        const currentDisplayed = parseFloat(valueAmount.textContent.replace(/[€,]/g, '')) || 0;
        animateValue(valueAmount, currentDisplayed, newValue, 800);

        // Show delta
        if (delta !== 0) {
            const sign = delta > 0 ? '+' : '';
            valueDelta.textContent = `${sign}€${Math.abs(delta).toLocaleString()} from original`;
            valueDelta.classList.add('visible');
            valueDelta.classList.toggle('negative', delta < 0);
        } else {
            valueDelta.classList.remove('visible');
        }

        // Update radar
        renderRadar(data.radar);

        // Update current data
        currentData = data;
    } catch (err) {
        console.error('Recalculate failed:', err);
    } finally {
        recalcBtn.disabled = false;
        recalcBtn.textContent = 'Recalculate Value';
    }
}


// ── UI Helpers ────────────────────────────────────────

function showLoading()  { loadingOverlay.classList.add('active'); }
function hideLoading()  { loadingOverlay.classList.remove('active'); }
function showResults()  { results.classList.add('active'); }
function hideResults()  { results.classList.remove('active'); }

function showError(msg) {
    errorText.textContent = msg;
    errorMessage.classList.add('active');
}
function hideError() { errorMessage.classList.remove('active'); }

function escapeHtml(str) {
    if (!str) return '';
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}


// ── Keyboard Navigation ──────────────────────────────

searchInput.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
        dropdown.classList.remove('active');
        searchInput.blur();
    }
    if (e.key === 'Enter') {
        const first = dropdown.querySelector('.dropdown-item');
        if (first) first.click();
    }
});
