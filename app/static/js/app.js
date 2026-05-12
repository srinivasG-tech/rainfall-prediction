/* ═══════════════════════════════════════════════════
   RainCast — Frontend JavaScript
   Handles: rain animation, city selection, form submission,
            gauge, prediction history, scroll reveal
═══════════════════════════════════════════════════ */

'use strict';

// ─────────────────────────────────────────────────
// 1. RAIN BACKGROUND ANIMATION
// ─────────────────────────────────────────────────
function initRain() {
  const container = document.getElementById('rainBg');
  if (!container) return;

  const count = 60;
  for (let i = 0; i < count; i++) {
    const drop = document.createElement('div');
    drop.classList.add('raindrop');
    const left   = Math.random() * 100;
    const height = 40 + Math.random() * 80;
    const dur    = 0.6 + Math.random() * 1.4;
    const delay  = Math.random() * 3;

    drop.style.cssText = `
      left: ${left}%;
      height: ${height}px;
      animation-duration: ${dur}s;
      animation-delay: ${delay}s;
      opacity: ${0.15 + Math.random() * 0.35};
    `;
    container.appendChild(drop);
  }
}


// ─────────────────────────────────────────────────
// 2. CITY SELECTION & FORM AUTO-FILL
// ─────────────────────────────────────────────────
let cityPresets = {};
let activeCity  = null;

async function loadCityPresets() {
  try {
    const res  = await fetch('/api/cities');
    cityPresets = await res.json();
  } catch (e) {
    console.warn('Could not load city presets:', e);
  }
}

function initCitySelector() {
  const buttons = document.querySelectorAll('.city-btn');
  buttons.forEach(btn => {
    btn.addEventListener('click', () => {
      const city = btn.dataset.city;
      selectCity(city);
    });
  });
}

function selectCity(cityName) {
  const preset = cityPresets[cityName];
  if (!preset) return;

  activeCity = cityName;

  // highlight active button
  document.querySelectorAll('.city-btn').forEach(b => b.classList.remove('active'));
  const activeBtn = document.getElementById('cityBtn-' + cityName);
  if (activeBtn) activeBtn.classList.add('active');

  // show city info bar
  const infoBar   = document.getElementById('cityInfoBar');
  const infoText  = document.getElementById('cityInfoText');
  const infoBadge = document.getElementById('cityInfoState');
  if (infoBar) {
    infoBar.style.display = 'flex';
    infoText.textContent  = 'Weather defaults loaded for ' + cityName;
    infoBadge.textContent = preset.state || '';
  }

  // set hidden city field
  const cityField = document.getElementById('selectedCity');
  if (cityField) cityField.value = cityName;

  // fill numeric inputs
  const numericFields = [
    'MinTemp','MaxTemp','Rainfall','Evaporation','Sunshine',
    'WindGustSpeed','WindSpeed9am','WindSpeed3pm',
    'Humidity9am','Humidity3pm','Pressure9am','Pressure3pm',
    'Cloud9am','Cloud3pm','Temp9am','Temp3pm'
  ];

  numericFields.forEach(function(field) {
    const el = document.getElementById(field);
    if (el && preset[field] !== undefined) {
      el.value = preset[field];
      flashField(el);
    }
  });

  // fill select dropdowns
  const selectFields = ['WindGustDir','WindDir9am','WindDir3pm','RainToday'];
  selectFields.forEach(function(field) {
    const el = document.getElementById(field);
    if (el && preset[field] !== undefined) {
      el.value = preset[field];
      flashField(el);
    }
  });
}

function flashField(el) {
  el.classList.remove('field-flash');
  void el.offsetWidth;
  el.classList.add('field-flash');
  setTimeout(function() { el.classList.remove('field-flash'); }, 700);
}


// ─────────────────────────────────────────────────
// 3. GAUGE ANIMATION
// ─────────────────────────────────────────────────
function animateGauge(probability, isRain) {
  const path     = document.getElementById('gaugePath');
  const gaugeText= document.getElementById('gaugeText');
  if (!path || !gaugeText) return;

  const ARC_LEN = 251.2;
  const targetOffset = ARC_LEN - (ARC_LEN * probability / 100);
  const color = isRain ? '#58a6ff' : '#2dd4bf';
  path.setAttribute('stroke', color);

  const duration = 1200;
  const start = performance.now();

  function step(now) {
    const elapsed  = now - start;
    const progress = Math.min(elapsed / duration, 1);
    const eased    = 1 - Math.pow(1 - progress, 3);

    const offset = ARC_LEN - (ARC_LEN - targetOffset) * eased;
    path.setAttribute('stroke-dashoffset', offset);
    gaugeText.textContent = Math.round(probability * eased) + '%';

    if (progress < 1) requestAnimationFrame(step);
    else gaugeText.textContent = Math.round(probability) + '%';
  }

  requestAnimationFrame(step);
}


// ─────────────────────────────────────────────────
// 4. SHOW RESULT
// ─────────────────────────────────────────────────
function showResult(data) {
  const placeholder = document.getElementById('resultPlaceholder');
  const content     = document.getElementById('resultContent');
  const icon        = document.getElementById('resultIcon');
  const label       = document.getElementById('resultLabel');
  const metaConf    = document.getElementById('metaConf');
  const metaModel   = document.getElementById('metaModel');
  const cityLabel   = document.getElementById('resultCity');

  if (!content) return;

  const isRain = data.prediction === 1;

  icon.textContent  = isRain ? '🌧️' : '☀️';
  label.textContent = isRain ? 'Rain Tomorrow' : 'No Rain Tomorrow';
  label.className   = 'result-label ' + (isRain ? 'rain' : 'no-rain');
  metaConf.textContent  = data.confidence + '%';
  metaModel.textContent = data.model_used || '—';

  if (cityLabel) {
    cityLabel.textContent = activeCity ? ('📍 ' + activeCity) : '';
  }

  if (placeholder) placeholder.style.display = 'none';
  content.style.display = 'block';

  animateGauge(data.probability, isRain);

  // Intensify / dim rain particles based on prediction
  const drops = document.querySelectorAll('.raindrop');
  drops.forEach(function(d) {
    d.style.opacity = isRain
      ? (0.25 + Math.random() * 0.55).toFixed(2)
      : (0.05 + Math.random() * 0.1).toFixed(2);
  });
}


// ─────────────────────────────────────────────────
// 5. PREDICTION HISTORY
// ─────────────────────────────────────────────────
const history = [];

function addToHistory(data) {
  const now  = new Date();
  const time = now.toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'});
  history.unshift(Object.assign({}, data, { time: time, city: activeCity }));
  if (history.length > 5) history.pop();
  renderHistory();
}

function renderHistory() {
  const list = document.getElementById('historyList');
  if (!list) return;

  if (history.length === 0) {
    list.innerHTML = '<p class="no-history">No predictions yet.</p>';
    return;
  }

  list.innerHTML = history.map(function(h) {
    return '<div class="history-item">' +
      '<span class="' + (h.prediction === 1 ? 'history-result-rain' : 'history-result-norain') + '">' +
      (h.prediction === 1 ? '🌧️' : '☀️') + ' ' + h.label +
      '</span>' +
      '<span style="color:var(--accent-purple);font-size:0.75rem;">' + (h.city || '—') + '</span>' +
      '<span class="history-prob">' + h.probability + '%</span>' +
      '<span style="color:var(--text-muted);font-size:0.72rem;">' + h.time + '</span>' +
      '</div>';
  }).join('');
}


// ─────────────────────────────────────────────────
// 6. FORM SUBMISSION
// ─────────────────────────────────────────────────
function initForm() {
  const form    = document.getElementById('predictionForm');
  const btn     = document.getElementById('predictBtn');
  const btnText = btn ? btn.querySelector('.btn-text') : null;
  const btnIcon = btn ? btn.querySelector('.btn-icon') : null;
  const loader  = document.getElementById('btnLoader');

  if (!form) return;

  form.addEventListener('submit', async function(e) {
    e.preventDefault();

    const formData = new FormData(form);
    const payload  = {};
    for (const [key, val] of formData.entries()) {
      if (key === 'selectedCity') continue;
      payload[key] = isNaN(val) || val === '' ? val : parseFloat(val);
    }

    if (btn)     btn.disabled = true;
    if (btnText) btnText.textContent = 'Predicting...';
    if (btnIcon) btnIcon.style.display = 'none';
    if (loader)  loader.style.display  = 'inline-flex';

    try {
      const res  = await fetch('/predict', {
        method:  'POST',
        headers: { 'Content-Type': 'application/json' },
        body:    JSON.stringify(payload),
      });

      const data = await res.json();

      if (!res.ok) {
        alert('Error: ' + (data.error || 'Unknown error'));
        return;
      }

      showResult(data);
      addToHistory(data);

    } catch (err) {
      alert('Network error: ' + err.message);
    } finally {
      if (btn)     btn.disabled = false;
      if (btnText) btnText.textContent = 'Predict Rainfall';
      if (btnIcon) btnIcon.style.display = 'inline';
      if (loader)  loader.style.display  = 'none';
    }
  });
}


// ─────────────────────────────────────────────────
// 7. ANALYTICS — ANIMATE TABLE BARS
// ─────────────────────────────────────────────────
function animateTableBars() {
  const bars = document.querySelectorAll('.bar');
  const observer = new IntersectionObserver(function(entries) {
    entries.forEach(function(entry) {
      if (entry.isIntersecting) {
        entry.target.style.transition = 'width 1s ease';
        observer.unobserve(entry.target);
      }
    });
  }, { threshold: 0.1 });

  bars.forEach(function(bar) { observer.observe(bar); });
}


// ─────────────────────────────────────────────────
// 8. SCROLL REVEAL
// ─────────────────────────────────────────────────
function initScrollReveal() {
  const cards = document.querySelectorAll('.glass-card');
  const obs = new IntersectionObserver(function(entries) {
    entries.forEach(function(entry, i) {
      if (entry.isIntersecting) {
        setTimeout(function() {
          entry.target.style.opacity = '1';
          entry.target.style.transform = 'translateY(0)';
        }, i * 60);
        obs.unobserve(entry.target);
      }
    });
  }, { threshold: 0.05 });

  cards.forEach(function(card) {
    card.style.opacity    = '0';
    card.style.transform  = 'translateY(24px)';
    card.style.transition = 'opacity 0.5s ease, transform 0.5s ease';
    obs.observe(card);
  });
}


// ─────────────────────────────────────────────────
// INIT
// ─────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', async function() {
  initRain();
  await loadCityPresets();
  initCitySelector();
  initForm();
  animateTableBars();
  initScrollReveal();
});
