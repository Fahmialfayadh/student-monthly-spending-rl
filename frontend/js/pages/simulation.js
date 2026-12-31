import { api } from '../api.js';
import { createSpatialGraphViewport } from '../graph_canvas.js';
import { createPixiAtmosphere } from '../pixi_atmosphere.js';
import { appState, showToast } from '../state.js';
import { escapeHtml, formatIdr, formatRunDisplayLabel } from '../utils.js';

export function initSimulationPage(root) {
  const svg = root.querySelector('#sim-graph-svg');
  const graphStageEl = root.querySelector('#sim-graph-stage');
  const atmosphere = createPixiAtmosphere(graphStageEl);
  const scaleLine = root.querySelector('#sim-scale-line');
  const scaleLabel = root.querySelector('#sim-scale-label');
  const subtitle = root.querySelector('#sim-step-subtitle');
  const staleBanner = root.querySelector('#sim-stale-banner');
  const contextStrip = root.querySelector('#sim-context-strip');
  const spendingStrip = root.querySelector('#sim-spending-strip');
  const pantryStrip = root.querySelector('#sim-pantry-strip');
  const balanceVal = root.querySelector('#sim-balance-val');
  const attendVal = root.querySelector('#sim-attend-val');
  const pantryVal = root.querySelector('#sim-pantry-val');
  const agentPickerBtn = root.querySelector('#btn-sim-agent-picker');
  const agentPopover = root.querySelector('#sim-agent-popover');
  const agentNameEl = root.querySelector('#sim-agent-name');
  const agentCkptEl = root.querySelector('#sim-agent-ckpt');
  const weatherPill = root.querySelector('#sim-weather-pill');
  const classPill = root.querySelector('#sim-class-pill');
  const logToggleBtn = root.querySelector('#btn-sim-log-toggle');
  const logCloseBtn = root.querySelector('#btn-sim-log-close');
  const logDrawer = root.querySelector('#sim-log-drawer');
  const setupCloseBtn = root.querySelector('#btn-sim-setup-close');
  const quickResetBtn = root.querySelector('#btn-sim-quick-reset');
  const resultRewindBtn = root.querySelector('#btn-sim-result-rewind');
  const resultResetBtn = root.querySelector('#btn-sim-result-reset');
  const metersEl = root.querySelector('#sim-meters');
  const actionFormEl = root.querySelector('#sim-action-form');
  const logTbody = root.querySelector('#sim-log-tbody');
  const seedInput = root.querySelector('#sim-seed-input');
  const runSel = root.querySelector('#sim-run-select');
  const ckptSel = root.querySelector('#sim-ckpt-select');
  const stepBtn = root.querySelector('#btn-sim-step');
  const rewindBtn = root.querySelector('#btn-sim-rewind');
  const nextStepBtn = root.querySelector('#btn-sim-next-step');
  const playBtn = root.querySelector('#btn-sim-play');
  const returnModelBtn = root.querySelector('#btn-sim-return-model');
  const modePill = root.querySelector('#sim-mode-pill');
  const execStatePill = root.querySelector('#sim-exec-state-pill');
  const commandBar = root.querySelector('.sim-command-bar');
  const hudText = root.querySelector('#sim-hud-text');
  const digitalTimeEl = root.querySelector('#sim-digital-time');
  const slotLabelEl = root.querySelector('#sim-slot-label');
  const dayBadgeEl = root.querySelector('#sim-day-badge');
  const stepBadgeEl = root.querySelector('#sim-step-badge');
  const clockHourHand = root.querySelector('#sim-clock-hour');
  const clockMinHand = root.querySelector('#sim-clock-min');
  const hudReward = root.querySelector('#sim-hud-reward');
  const progressBar = root.querySelector('#sim-progress-bar');
  const progressFill = root.querySelector('#sim-progress-fill');
  const rewardSparkLine = root.querySelector('#sim-reward-line');
  const eventFeedEl = root.querySelector('#sim-event-feed');
  const resultCard = root.querySelector('#sim-result-card');
  const resultReason = root.querySelector('#sim-result-reason');
  const resultMetrics = root.querySelector('#sim-result-metrics');
  const modelHint = root.querySelector('#sim-model-hint');
  const stageError = root.querySelector('#sim-stage-error');
  const stageErrorText = root.querySelector('#sim-stage-error-text');
  const setupToggleBtn = root.querySelector('#btn-sim-setup-toggle');
  const setupRegion = root.querySelector('#sim-setup-region');
  const takeoverBtn = root.querySelector('#btn-sim-takeover');
  const manualDeck = root.querySelector('#sim-manual-deck');

  let playRunning = false;
  let playTimeout = null;
  let isStepping = false;
  let manualMode = false;
  let hasErrorState = false;
  let lastConfigRef = null;
  let lastNodeId = null;
  let lastSpendingSnapshot = null;
  let currentSeed = 42;
  let simHistory = [];
  let historyIndex = -1;
  let debugHeuristic = false;
  let playSpeedFactor = 1;
  let compatibleRunsCount = 0;
  let incompatibleRunsCount = 0;
  let episodeDone = false;
  const selectedActions = {};

  const METER_ICONS = {
    energy: '<svg class="meter-icon" width="15" height="15" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" aria-hidden="true"><path d="M10 2 4 10h3.5L6.5 16 13.5 8H10z"/></svg>',
    hunger: '<svg class="meter-icon" width="15" height="15" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true"><path d="M2.5 11h13c-.5 3-3 5-6.5 5s-6-2-6.5-5z"/><path d="M6 3c0 1 .8 1.2.8 2.2M9.5 3c0 1 .8 1.2.8 2.2M13 3c0 1 .8 1.2.8 2.2"/></svg>',
    mood: '<svg class="meter-icon" width="15" height="15" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true"><circle cx="9" cy="9" r="6.5"/><path d="M6 11.5c.8 1 1.8 1.5 3 1.5s2.2-.5 3-1.5"/><path d="M6.3 7.2h.01M11.7 7.2h.01"/></svg>',
    stress: '<svg class="meter-icon" width="15" height="15" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 10h2.8l1.7-4.5 3 8 2-4.5h4.5"/></svg>',
    craving: '<svg class="meter-icon" width="15" height="15" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 7h8.5v4a3.5 3.5 0 0 1-3.5 3.5h-1.5A3.5 3.5 0 0 1 3.5 11z"/><path d="M12 8h1.3a1.9 1.9 0 0 1 0 3.8H12"/><path d="M6.2 2.4c0 .9.7 1 .7 1.9M9.6 2.4c0 .9.7 1 .7 1.9"/></svg>',
  };

  const SLOT_LABELS = {
    pagi_awal: 'Pagi Hari',
    sesi_1: 'Sesi 1',
    sesi_2: 'Sesi 2',
    sesi_3: 'Sesi 3',
    malam: 'Malam',
  };

  const MEAL_LABELS = {
    skip: 'Tidak Makan',
    cook_fresh: 'Masak Segar',
    meal_prep: 'Meal Prep',
    eat_bekal: 'Makan Bekal',
    reheat_or_eat_bekal: 'Makan Bekal / Reheat',
    budget_external_meal: 'Makan Luar Hemat',
    varied_external_meal: 'Makan Luar Variasi',
  };

  const ROUTE_LABELS = {
    stay: 'Di Tempat',
    fastest: 'Rute Tercepat',
    cheapest: 'Rute Termurah',
    walk: 'Jalan Kaki',
    public_transit: 'Transport Umum',
    transit_hub_ride: 'Transit / Ojek',
    goride: 'GoRide',
  };

  function humanRouteName(route) {
    if (!route) return 'Di Tempat';
    if (ROUTE_LABELS[route]) return ROUTE_LABELS[route];
    return String(route)
      .replaceAll('->', ' → ')
      .replaceAll('_', ' ')
      .replace(/\b\p{L}/gu, (c) => c.toUpperCase());
  }

  function humanSlotName(name) {
    if (!name) return '-';
    if (SLOT_LABELS[name]) return SLOT_LABELS[name];
    return String(name).replaceAll('_', ' ').replace(/\b\p{L}/gu, (c) => c.toUpperCase());
  }

  function formatStepEventTags(ev = {}) {
    const tags = [];
    if (ev.is_raining) tags.push('Hujan');
    if (ev.new_daily_task_added) tags.push('Tugas harian baru');
    if (ev.forced_rest_due_to_mood_burnout) tags.push('Istirahat paksa (mood)');
    if (ev.campus_activity_cancelled_insufficient_funds || ev.activity_cancelled_insufficient_funds) tags.push('Aktivitas batal (saldo rendah)');
    if (ev.transit_minimarket_impulse) tags.push('Impuls minimarket (transit)');
    if (ev.node_minimarket_impulse) tags.push('Impuls minimarket');
    if ('cafe_spend_idr' in ev) {
      const cafeTotal = Number(ev.cafe_spend_idr || 0) + Number(ev.cafe_transport_idr || 0);
      tags.push(`Jajan kafe ${formatIdr(cafeTotal)}`);
    }
    if (ev.purchased_groceries?.length) tags.push(`Belanja: ${ev.purchased_groceries.join(', ')}`);
    if (ev.meal_prep_created_signature) tags.push(`Meal prep ${ev.meal_prep_created_signature}x${ev.meal_prep_portions_created ?? 0}`);
    if (ev.ate_fresh_from_meal_prep) tags.push('Makan meal prep segar');
    if (ev.packed_bekal_signature) tags.push(`Bekal ${ev.packed_bekal_signature}`);
    if (ev.ate_bekal_outside || ev.ate_bekal_at_campus) tags.push('Makan bekal di luar');
    if (ev.morning_heavy_cooking) tags.push('Masak berat pagi hari');
    if (Number(ev.boredom_mood_penalty || 0) < 0) tags.push(`Jenuh makanan (${Number(ev.boredom_mood_penalty).toFixed(1)})`);
    if (ev.skipped_meal_while_hungry) tags.push('Lewat makan saat lapar');
    if (ev.missed_scheduled_class) tags.push('Kelas terlewat');
    if (ev.night_cramming) tags.push('Belajar malam');
    if (ev.distracted_by_craving) tags.push('Terganggu craving kafe');
    if (ev.starvation_active) tags.push('Kelaparan');
    if (ev.mood_burnout_penalty_applied) tags.push('Mood burnout');
    if (ev.stress_burnout_penalty_applied) tags.push('Stres burnout');
    if (ev.low_attendance_penalty_applied) tags.push('Penalti kehadiran rendah');
    if (Number(ev.spoiled_units || 0) > 0) tags.push(`${ev.spoiled_units} bahan busuk`);
    return tags;
  }

  function buildAgentRouteNodeIds(sess) {
    const currentNodeId = sess?.graph_state?.current_node_id;
    if (!currentNodeId || currentNodeId === lastNodeId) return [];
    const edgeIds = sess?.info?.step_events?.traversed_edges || [];
    const edgesById = new Map((appState.worldConfig?.world_graph?.edges || []).map((e) => [e.id, e]));
    const route = [lastNodeId];
    let cursor = lastNodeId;
    for (const edgeId of edgeIds) {
      const edge = edgesById.get(edgeId);
      if (!edge) continue;
      if (edge.source === cursor) { route.push(edge.target); cursor = edge.target; }
      else if (edge.target === cursor) { route.push(edge.source); cursor = edge.source; }
    }
    if (cursor !== currentNodeId) route.push(currentNodeId);
    return route.filter((id, idx) => idx === 0 || id !== route[idx - 1]);
  }

  const viewport = createSpatialGraphViewport(svg, {
    onCameraChange: ({ widthPx, label, view, scale }) => {
      if (scaleLine) scaleLine.style.width = `${widthPx}px`;
      if (scaleLabel) scaleLabel.textContent = label;
      atmosphere.setCamera({ view, scale });
    },
  });

  root.querySelector('#btn-sim-zoom-in').addEventListener('click', () => viewport.zoomBy(0.75));
  root.querySelector('#btn-sim-zoom-out').addEventListener('click', () => viewport.zoomBy(1.33));
  root.querySelector('#btn-sim-fit').addEventListener('click', () => viewport.fitToNodes(appState.worldConfig));

  function syncSetupRunVisibility() {
    debugToggleBtn?.setAttribute('aria-pressed', String(debugHeuristic));
    debugToggleBtn?.classList.toggle('is-active', debugHeuristic);
    updateModelPickerState();
    updatePlayButtonLabel();
    refreshDockAvailability();
  }

  function getInventoryIconSvg(key, label = '') {
    const k = `${key} ${label}`.toLowerCase();
    let paths = '<rect x="3.5" y="5" width="11" height="10" rx="2"/><path d="M3.5 8.5h11"/>';
    if (k.includes('meal_prep')) {
      paths = '<rect x="2.5" y="6" width="13" height="9" rx="2"/><path d="M5 6V4.5h8V6M6 10.5h6"/>';
    } else if (k.includes('packed_lunch') || k.includes('bekal')) {
      paths = '<rect x="3" y="6.5" width="12" height="8.5" rx="2"/><path d="M6.5 6.5V5a2.5 2.5 0 0 1 5 0v1.5"/>';
    } else if (k.includes('rice') || k.includes('beras') || k.includes('nasi')) {
      paths = '<path d="M3 10.5h12c-.5 3-2.8 4.5-6 4.5s-5.5-1.5-6-4.5z"/><path d="M5.5 10.5c.8-2.2 2.2-3 3.5-3s2.7.8 3.5 3"/>';
    } else if (k.includes('egg') || k.includes('telur')) {
      paths = '<path d="M9 3.2c2.6 0 4.5 3.6 4.5 6.8a4.5 4.5 0 1 1-9 0c0-3.2 1.9-6.8 4.5-6.8z"/>';
    } else if (k.includes('noodle') || k.includes('mie')) {
      paths = '<path d="M3 10.5h12c-.5 3-2.8 4.5-6 4.5s-5.5-1.5-6-4.5z"/><path d="M5.5 5v5.5M8.5 4.5v6M11.5 5v5.5"/>';
    } else if (k.includes('veg') || k.includes('sayur')) {
      paths = '<path d="M4.5 13.5C4.5 8 8 4.5 13.5 4.5c0 5.5-3.5 9-9 9z"/><path d="M4.5 13.5L11 7"/>';
    } else if (k.includes('coffee') || k.includes('kopi')) {
      paths = '<path d="M4 7.5h8v4.5a3.5 3.5 0 0 1-3.5 3.5h-1A3.5 3.5 0 0 1 4 12z"/><path d="M12 8.5h1.5a1.5 1.5 0 0 1 0 3H12M6.5 3.5v2M9.5 3.5v2"/>';
    }
    return `<svg class="inv-icon" width="20" height="20" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths}</svg>`;
  }

  function getActivityIconSvg(label = '') {
    const k = String(label).toLowerCase();
    let paths = '<circle cx="9" cy="9" r="5.5"/><path d="M9 6.5v2.8l2 1.2"/>';
    if (k.includes('kelas') || k.includes('kuliah') || k.includes('class')) {
      paths = '<path d="M2.5 14.5c2.2-1 4.3-1 6.5 0 2.2-1 4.3-1 6.5 0V4.5c-2.2-1-4.3-1-6.5 0-2.2-1-4.3-1-6.5 0z"/><path d="M9 4.5v10"/>';
    } else if (k.includes('istirahat') || k.includes('tidur') || k.includes('rest') || k.includes('sleep')) {
      paths = '<path d="M3 12.5h12M3 9v5.5M15 10.5v4"/><path d="M5 9.5a2 2 0 0 1 2-2h2.5v2"/>';
    } else if (k.includes('belanja') || k.includes('grocery') || k.includes('beli')) {
      paths = '<path d="M4 6.5h10l-1 8H5z"/><path d="M6.8 6.5V5a2.2 2.2 0 0 1 4.4 0v1.5"/>';
    } else if (k.includes('kafe') || k.includes('hiburan') || k.includes('leisure') || k.includes('santai')) {
      paths = '<path d="M3.5 7.5h8.5v4a3.5 3.5 0 0 1-3.5 3.5H7A3.5 3.5 0 0 1 3.5 11.5z"/><path d="M12 8.5h1.5a1.6 1.6 0 0 1 0 3.2H12"/>';
    } else if (k.includes('belajar') || k.includes('tugas') || k.includes('study')) {
      paths = '<rect x="4" y="3.5" width="10" height="11" rx="1.5"/><path d="M6.5 7h5M6.5 9.5h5M6.5 12h3"/>';
    } else if (k.includes('masak') || k.includes('cook') || k.includes('meal prep')) {
      paths = '<path d="M3 9.5h12v2.5a3 3 0 0 1-3 3H6a3 3 0 0 1-3-3z"/><path d="M6.5 5v2M9 4.5v2.5M11.5 5v2"/>';
    } else if (k.includes('makan') || k.includes('eat')) {
      paths = '<circle cx="9" cy="9.5" r="5"/><circle cx="9" cy="9.5" r="2.5"/>';
    } else if (k.includes('pergi') || k.includes('travel') || k.includes('pindah')) {
      paths = '<path d="M3.5 9h11M10.5 5l4 4-4 4"/>';
    }
    return `<svg class="action-card-icon" width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths}</svg>`;
  }

  function updateModelPickerState() {
    runSel.disabled = debugHeuristic;
    ckptSel.disabled = debugHeuristic;
    if (agentNameEl && agentCkptEl) {
      if (debugHeuristic) {
        agentNameEl.textContent = 'Debug Heuristik BC';
        agentCkptEl.textContent = 'debug';
      } else if (compatibleRunsCount > 0 && runSel.value) {
        const selectedOpt = runSel.options[runSel.selectedIndex];
        agentNameEl.textContent = selectedOpt?.textContent || runSel.value;
        agentCkptEl.textContent = ckptSel.value;
      } else {
        agentNameEl.textContent = 'Tidak Ada Model Kompatibel';
        agentCkptEl.textContent = '—';
      }
    }
    agentPickerBtn?.classList.toggle('is-empty', !debugHeuristic && compatibleRunsCount === 0);
    if (!modelHint) return;
    modelHint.textContent = debugHeuristic
      ? 'Debug heuristik BC aktif'
      : compatibleRunsCount > 0
        ? `${compatibleRunsCount} cocok${incompatibleRunsCount > 0 ? ` · ${incompatibleRunsCount} tidak kompatibel` : ''}`
        : 'Tidak ada model kompatibel';
  }

  function showStageError(message) {
    hasErrorState = true;
    if (stageErrorText) stageErrorText.textContent = message;
    if (stageError) stageError.hidden = false;
    syncExecutionStateUI();
  }

  function hideStageError() {
    hasErrorState = false;
    if (stageError) stageError.hidden = true;
  }

  root.querySelector('#btn-sim-retry')?.addEventListener('click', () => {
    rebuildSession().catch((err) => showStageError(err.message));
  });

  function syncExecutionStateUI() {
    const mode = manualMode ? 'manual' : (debugHeuristic ? 'debug' : 'model');
    if (modePill) {
      modePill.dataset.mode = mode;
      modePill.textContent = manualMode ? 'Mode: Manual' : (debugHeuristic ? 'Mode: Debug BC' : 'Mode: Model');
    }
    if (commandBar) commandBar.dataset.mode = mode;

    const currentStep = Number(appState.simSession?.graph_state?.current_step ?? 0);
    const isRewound = historyIndex >= 0 && historyIndex < simHistory.length - 1;
    let execState = 'ready';
    let execLabel = 'Siap';
    if (hasErrorState) {
      execState = 'error';
      execLabel = 'Error';
    } else if (episodeDone) {
      execState = 'completed';
      execLabel = 'Selesai';
    } else if (playRunning) {
      execState = 'running';
      execLabel = isRewound ? 'Replay' : 'Berjalan';
    } else if (isRewound) {
      execState = 'rewind';
      execLabel = 'Rewind';
    } else if (currentStep > 0) {
      execState = 'paused';
      execLabel = 'Dijeda';
    }
    if (execStatePill) {
      execStatePill.dataset.state = execState;
      execStatePill.textContent = execLabel;
    }

    if (playRunning) {
      playBtn.textContent = '⏸ Jeda';
    } else if ((currentStep > 0 || isRewound) && !episodeDone) {
      playBtn.textContent = debugHeuristic ? '▶ Lanjut Heuristik' : '▶ Lanjut Play';
    } else {
      playBtn.textContent = debugHeuristic ? '▶ Jalankan Heuristik (Debug)' : '▶ Jalankan Model';
    }
  }

  function updatePlayButtonLabel() {
    syncExecutionStateUI();
  }

  function refreshDockAvailability() {
    const modelUnavailable = !debugHeuristic && compatibleRunsCount === 0;
    const canReplayForward = historyIndex >= 0 && historyIndex < simHistory.length - 1;
    const canRewind = historyIndex > 0 && !playRunning && !isStepping;
    playBtn.disabled = episodeDone || manualMode || (!canReplayForward && modelUnavailable);
    if (rewindBtn) {
      rewindBtn.disabled = !canRewind;
    }
    if (resultRewindBtn) {
      resultRewindBtn.disabled = !canRewind;
    }
    if (nextStepBtn) {
      nextStepBtn.disabled = episodeDone || playRunning || isStepping || (!manualMode && !canReplayForward && modelUnavailable);
      nextStepBtn.textContent = manualMode ? '⏭ Next Step (Manual)' : '⏭ Next Step';
    }
    stepBtn.disabled = episodeDone || playRunning || isStepping;
    playBtn.title = modelUnavailable ? 'Tidak ada run yang kompatibel dengan config aktif. Latih model dulu atau aktifkan mode debug heuristik di Pengaturan Episode.' : '';
    syncExecutionStateUI();
  }

  const debugToggleBtn = root.querySelector('#btn-sim-debug-toggle');
  debugToggleBtn?.addEventListener('click', () => {
    debugHeuristic = !debugHeuristic;
    syncSetupRunVisibility();
  });

  function setAgentPopover(open) {
    if (!agentPopover || !agentPickerBtn) return;
    agentPopover.hidden = !open;
    agentPickerBtn.setAttribute('aria-expanded', String(open));
  }

  agentPickerBtn?.addEventListener('click', (ev) => {
    ev.stopPropagation();
    setAgentPopover(agentPopover.hidden);
  });

  document.addEventListener('click', (ev) => {
    if (agentPopover && !agentPopover.hidden && !ev.target.closest('.sim-agent-selector-wrap')) {
      setAgentPopover(false);
    }
  });

  setupToggleBtn?.addEventListener('click', () => {
    const opening = setupRegion.hidden;
    setupRegion.hidden = !opening;
    if (opening && logDrawer) {
      logDrawer.hidden = true;
      logToggleBtn?.setAttribute('aria-expanded', 'false');
      logToggleBtn?.classList.remove('is-active');
    }
    setupToggleBtn.setAttribute('aria-expanded', String(opening));
    setupToggleBtn.classList.toggle('is-active', opening);
  });

  setupCloseBtn?.addEventListener('click', () => {
    setupRegion.hidden = true;
    setupToggleBtn?.setAttribute('aria-expanded', 'false');
    setupToggleBtn?.classList.remove('is-active');
  });

  logToggleBtn?.addEventListener('click', () => {
    if (!logDrawer) return;
    const opening = logDrawer.hidden;
    logDrawer.hidden = !opening;
    if (opening && setupRegion) {
      setupRegion.hidden = true;
      setupToggleBtn?.setAttribute('aria-expanded', 'false');
      setupToggleBtn?.classList.remove('is-active');
    }
    logToggleBtn.setAttribute('aria-expanded', String(opening));
    logToggleBtn.classList.toggle('is-active', opening);
  });

  logCloseBtn?.addEventListener('click', () => {
    if (!logDrawer) return;
    logDrawer.hidden = true;
    logToggleBtn?.setAttribute('aria-expanded', 'false');
    logToggleBtn?.classList.remove('is-active');
  });

  function setManualMode(active) {
    if (active) stopPlay();
    manualMode = Boolean(active);
    if (manualDeck) manualDeck.hidden = !manualMode;
    takeoverBtn?.setAttribute('aria-expanded', String(manualMode));
    takeoverBtn?.classList.toggle('is-active', manualMode);
    if (takeoverBtn) {
      takeoverBtn.textContent = manualMode ? '✕ Keluar Mode Manual' : '🎮 Ambil Kendali';
    }
    refreshDockAvailability();
    if (manualMode) {
      manualDeck?.querySelector('.action-card.is-selected:not(:disabled)')?.focus({ preventScroll: true });
    }
  }

  takeoverBtn?.addEventListener('click', () => {
    setManualMode(!manualMode);
  });

  returnModelBtn?.addEventListener('click', () => {
    setManualMode(false);
  });

  function stopPlay() {
    playRunning = false;
    if (playTimeout) {
      clearTimeout(playTimeout);
      playTimeout = null;
    }
    updatePlayButtonLabel();
  }

  function updateContextualActionVisibility(sess) {
    const cookWrap = actionFormEl.querySelector('#wrap-act-cook_combo');
    const bekalWrap = actionFormEl.querySelector('#wrap-act-bring_bekal');
    const grocWrap = actionFormEl.querySelector('#wrap-act-grocery_bundle');
    if (!cookWrap && !bekalWrap && !grocWrap) return;

    const mealIdx = Number(selectedActions.meal_mode ?? 0);
    const actIdx = Number(selectedActions.activity ?? 0);
    const actSpec = (appState.worldConfig?.activities || [])[actIdx];
    const handler = actSpec?.handler || '';

    // Cook combo only relevant when cooking fresh (1) or meal_prep (2)
    if (cookWrap) cookWrap.hidden = !(mealIdx === 1 || mealIdx === 2);
    // Grocery bundle only relevant when activity is grocery_shop
    if (grocWrap) grocWrap.hidden = handler !== 'grocery_shop';
    // Bring bekal only relevant when mask allows bring_bekal=1
    const bekalAllowed = Boolean(sess?.action_masks?.bring_bekal?.[1]);
    if (bekalWrap) bekalWrap.hidden = !bekalAllowed;
  }

  function renderSession({ animateAgent = true } = {}) {
    hideStageError();
    staleBanner.hidden = !appState.simStale;
    const sess = appState.simSession;
    if (!sess) return;

    const obs = sess.observation || {};
    const gs = sess.graph_state || {};
    const done = Boolean(sess.terminated || sess.truncated);
    const termReason = sess.info?.step_events?.termination_reason || '';

    if (subtitle) {
      subtitle.textContent = done
        ? `Episode selesai (${termReason || (sess.truncated ? 'truncated' : 'terminated')})`
        : `Lokasi: ${gs.current_node_label || gs.current_node_id || '-'}`;
    }

    episodeDone = done;
    stepBtn.disabled = done;
    refreshDockAvailability();

    if (weatherPill) {
      weatherPill.textContent = gs.is_raining ? 'Hujan' : 'Cerah';
      weatherPill.classList.toggle('is-rain', Boolean(gs.is_raining));
    }
    if (classPill) {
      classPill.textContent = gs.is_class_scheduled_now ? 'Ada Kelas' : 'Kosong';
      classPill.classList.toggle('is-class', Boolean(gs.is_class_scheduled_now));
    }
    if (contextStrip) {
      contextStrip.innerHTML = '';
    }

    balanceVal.textContent = formatIdr(obs.balance_idr ?? 0);
    attendVal.textContent = `${((obs.attendance_rate_so_far ?? 1) * 100).toFixed(0)}%`;
    if (pantryVal) pantryVal.textContent = formatIdr(obs.pantry_inventory_value_idr ?? 0);

    const meterDefs = [
      ['Energi', obs.energy ?? 0, METER_ICONS.energy, (v) => v < 25],
      ['Lapar', obs.hunger ?? 0, METER_ICONS.hunger, (v) => v > 75],
      ['Mood', obs.mood ?? 0, METER_ICONS.mood, (v) => v < 25],
      ['Stres', obs.academic_stress ?? 0, METER_ICONS.stress, (v) => v > 75],
      ['Jenuh', obs.cafe_craving ?? 0, METER_ICONS.craving, (v) => v > 75],
    ];
    metersEl.innerHTML = meterDefs.map(([label, val, icon, isCritical]) => {
      const clamped = Math.max(0, Math.min(100, Number(val) || 0));
      const crit = isCritical(clamped);
      return `
      <div class="sim-cond-tile${crit ? ' is-critical' : ''}" role="progressbar" aria-label="${label}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(clamped)}">
        <div class="sim-cond-top">
          <span class="sim-cond-name">${icon}${label}</span>
          <span class="sim-cond-val num">${clamped.toFixed(1)}</span>
        </div>
        <div class="sim-cond-bar-track">
          <div class="sim-cond-bar-fill" style="width: ${clamped}%"></div>
        </div>
        ${crit ? '<span class="meter-crit-badge">Kritis</span>' : ''}
      </div>`;
    }).join('');

    const sp = gs.spending_by_category_idr || sess.info?.spending_by_category_idr || {};
    const spendItems = [
      ['Transport', Number(sp.transport || 0)],
      ['Belanja Dapur', Number(sp.grocery || 0)],
      ['Makan Luar', Number(sp.external_food || 0)],
      ['Kafe & Impulsif', Number(sp.cafe || 0) + Number(sp.minimarket_impulse || 0)],
    ];
    const spendingTotal = spendItems.reduce((sum, [, val]) => sum + val, 0);
    spendingStrip.innerHTML = `
      <div class="sim-strip-head">
        <span>Pengeluaran Episode</span>
        <strong class="num">${formatIdr(spendingTotal)}</strong>
      </div>
      <div class="sim-spend-list">
        ${spendItems.map(([label, val]) => {
          const pct = spendingTotal > 0 ? Math.round((val / spendingTotal) * 100) : 0;
          return `
            <div class="sim-spend-row">
              <div class="sim-spend-meta">
                <span>${label}</span>
                <span class="num">${formatIdr(val)}</span>
              </div>
              <div class="sim-spend-bar"><span style="width: ${pct}%"></span></div>
            </div>`;
        }).join('')}
      </div>
    `;

    const pantry = gs.pantry || {};
    const ingsCfg = appState.worldConfig?.pantry_and_cooking?.ingredients || {};
    const readyLabels = { meal_prep: 'Meal Prep', packed_lunch: 'Bekal' };
    const pantrySlots = Object.entries(pantry)
      .map(([k, qty]) => ({
        key: k,
        label: readyLabels[k] || ingsCfg[k]?.label || k,
        qty: Number(qty || 0),
        isReadyMeal: Boolean(readyLabels[k]),
      }))
      .filter((slot) => slot.qty > 0 || slot.isReadyMeal);
    const slotsHtml = pantrySlots.length
      ? pantrySlots.map((slot) => `
          <div class="sim-pantry-chip${slot.qty > 0 ? '' : ' is-empty'}" title="${escapeHtml(slot.label)}">
            ${getInventoryIconSvg(slot.key, slot.label)}
            <span class="num">${slot.qty}</span>
            <span>${escapeHtml(slot.label)}</span>
          </div>`).join('')
      : '<span class="sim-pantry-empty">Dapur kosong</span>';
    pantryStrip.innerHTML = `
      <div class="sim-strip-head">
        <span>Stok Dapur</span>
        <strong class="num">${formatIdr(obs.pantry_inventory_value_idr ?? 0)}</strong>
      </div>
      <div class="sim-pantry-chips">${slotsHtml}</div>
    `;

    const headMeta = [
      ['activity', 'Aktivitas'],
      ['route', 'Preferensi Rute'],
      ['meal_mode', 'Mode Makan'],
      ['cook_combo', 'Kombinasi Masak'],
      ['bring_bekal', 'Bawa Bekal'],
      ['grocery_bundle', 'Paket Belanja'],
    ];
    headMeta.forEach(([h]) => {
      const masks = sess.action_masks?.[h] || [];
      const firstValid = masks.findIndex(Boolean);
      if (firstValid >= 0 && (!masks[selectedActions[h]] || selectedActions[h] === undefined)) {
        selectedActions[h] = firstValid;
      } else if (selectedActions[h] === undefined) {
        selectedActions[h] = 0;
      }
    });
    const focusedCardBeforeRender = document.activeElement?.classList?.contains('action-card')
      ? { head: document.activeElement.dataset.actionHead, index: document.activeElement.dataset.actionIndex }
      : null;
    actionFormEl.innerHTML = headMeta.map(([h, label]) => {
      const labels = sess.action_labels?.[h] || [];
      const masks = sess.action_masks?.[h] || [];
      return `
        <div class="field-group action-card-group" id="wrap-act-${h}">
          <label>${label}</label>
          <div class="action-card-row" role="group" aria-label="${label}">
            ${labels.map((lbl, idx) => {
              const allowed = Boolean(masks[idx]);
              const isSelected = selectedActions[h] === idx;
              const iconHtml = h === 'activity' ? getActivityIconSvg(lbl) : '';
              return `<button type="button" class="action-card${h === 'activity' ? ' is-activity-tile' : ''}${isSelected ? ' is-selected' : ''}" data-action-head="${h}" data-action-index="${idx}" ${allowed && !done ? '' : 'disabled'} aria-pressed="${isSelected}">${iconHtml}<span class="action-card-text">${escapeHtml(lbl)}</span>${allowed ? '' : '<span class="action-card-lock" aria-hidden="true">Terkunci</span>'}</button>`;
            }).join('')}
          </div>
        </div>
      `;
    }).join('');
    actionFormEl.querySelectorAll('.action-card').forEach((btn) => {
      btn.addEventListener('click', () => {
        const h = btn.dataset.actionHead;
        selectedActions[h] = Number(btn.dataset.actionIndex);
        actionFormEl.querySelectorAll(`.action-card[data-action-head="${h}"]`).forEach((other) => {
          const isSelected = other === btn;
          other.classList.toggle('is-selected', isSelected);
          other.setAttribute('aria-pressed', String(isSelected));
        });
        if (h === 'activity' || h === 'meal_mode') updateContextualActionVisibility(sess);
      });
    });
    if (focusedCardBeforeRender) {
      actionFormEl.querySelector(
        `.action-card[data-action-head="${focusedCardBeforeRender.head}"][data-action-index="${focusedCardBeforeRender.index}"]:not(:disabled)`,
      )?.focus({ preventScroll: true });
    }
    updateContextualActionVisibility(sess);

    const totalSteps = Number(gs.total_steps ?? 150) || 150;
    const currentStep = Number(gs.current_step ?? 0) || 0;
    const stepPct = Math.round(Math.min(100, Math.max(0, (currentStep / totalSteps) * 100)));
    const slotText = humanSlotName(gs.time_slot_name);
    const hoursText = gs.time_slot_hours || '';
    if (hudText) hudText.textContent = `Hari ${gs.current_day ?? 1}/30 · ${slotText}${hoursText ? ` ${hoursText}` : ''} · Step ${currentStep}/${totalSteps}`;
    if (digitalTimeEl) digitalTimeEl.textContent = hoursText || slotText;
    if (slotLabelEl) slotLabelEl.textContent = slotText;
    if (dayBadgeEl) dayBadgeEl.textContent = `Hari ${gs.current_day ?? 1}/30`;
    if (stepBadgeEl) stepBadgeEl.textContent = `Step ${currentStep}/${totalSteps}`;
    if (clockHourHand && clockMinHand) {
      const m = String(hoursText).match(/(\d{1,2}):(\d{2})/);
      const h = m ? Number(m[1]) : (gs.time_slot_name === 'malam' ? 20 : gs.time_slot_name === 'sesi_3' ? 16 : gs.time_slot_name === 'sesi_2' ? 13 : gs.time_slot_name === 'sesi_1' ? 10 : 7);
      const min = m ? Number(m[2]) : 0;
      const hourDeg = ((h % 12) + min / 60) * 30;
      const minDeg = min * 6;
      clockHourHand.setAttribute('transform', `rotate(${hourDeg.toFixed(1)} 19 19)`);
      clockMinHand.setAttribute('transform', `rotate(${minDeg.toFixed(1)} 19 19)`);
    }
    if (progressFill) progressFill.style.width = `${stepPct}%`;
    if (progressBar) progressBar.setAttribute('aria-valuenow', String(stepPct));
    const cumulativeReward = appState.simLogs.reduce((sum, row) => sum + Number(row.reward || 0), 0);
    if (hudReward) {
      hudReward.textContent = appState.simLogs.length
        ? `Reward kumulatif: ${cumulativeReward.toFixed(2)}`
        : 'Reward kumulatif: -';
    }
    if (rewardSparkLine) {
      if (appState.simLogs.length >= 2) {
        let running = 0;
        const series = appState.simLogs.map((row) => { running += Number(row.reward || 0); return running; });
        const min = Math.min(...series, 0);
        const max = Math.max(...series, 0);
        const spread = (max - min) || 1;
        const points = series.map((val, idx) => {
          const x = (idx / (series.length - 1)) * 100;
          const y = 29 - ((val - min) / spread) * 26;
          return `${x.toFixed(1)},${y.toFixed(1)}`;
        }).join(' ');
        rewardSparkLine.setAttribute('points', points);
      } else {
        rewardSparkLine.setAttribute('points', '0,16 100,16');
      }
    }

    const lastLog = appState.simLogs[appState.simLogs.length - 1];
    if (eventFeedEl) {
      if (lastLog) {
        const rewardSign = lastLog.reward >= 0 ? '+' : '';
        const rewardCls = lastLog.reward >= 0 ? 'is-pos' : 'is-neg';
        const mealLabel = MEAL_LABELS[lastLog.meal] || humanRouteName(lastLog.meal);
        const routeLabel = humanRouteName(lastLog.route);
        const sc = lastLog.stepCost || {};
        const mealCostText = sc.external_food > 0 ? formatIdr(sc.external_food) : 'Rp 0';
        const transportCostText = sc.transport > 0 ? formatIdr(sc.transport) : 'Rp 0';
        const otherCost = (sc.grocery || 0) + (sc.cafe || 0) + (sc.minimarket_impulse || 0);
        const totalStepCost = (sc.external_food || 0) + (sc.transport || 0) + otherCost;
        const tagsHtml = (lastLog.tags || []).length
          ? `<div class="sim-event-tags">${lastLog.tags.map((t) => `<span class="sim-event-tag">${escapeHtml(t)}</span>`).join('')}</div>`
          : '';
        eventFeedEl.innerHTML = `
          <div class="sim-spotlight-top">
            <span class="sim-event-step num">Step ${lastLog.step}</span>
            <span class="sim-event-reward num ${rewardCls}">Reward ${rewardSign}${lastLog.reward.toFixed(2)}</span>
          </div>
          <div class="sim-spotlight-action">
            <span class="sim-spotlight-icon-box">${getActivityIconSvg(lastLog.activity)}</span>
            <div class="sim-spotlight-titles">
              <strong class="sim-spotlight-activity">${escapeHtml(lastLog.activity)}</strong>
              <span class="sim-spotlight-loc">${escapeHtml(lastLog.location)}</span>
            </div>
          </div>
          <div class="sim-spotlight-rows">
            <div class="sim-spotlight-row">
              <span class="sim-spotlight-k">Makan</span>
              <span class="sim-spotlight-v">${escapeHtml(mealLabel)}</span>
              <span class="sim-spotlight-cost num">${mealCostText}</span>
            </div>
            <div class="sim-spotlight-row">
              <span class="sim-spotlight-k">Perjalanan</span>
              <span class="sim-spotlight-v">${escapeHtml(routeLabel)}</span>
              <span class="sim-spotlight-cost num">${transportCostText}</span>
            </div>
            ${otherCost > 0 ? `
            <div class="sim-spotlight-row">
              <span class="sim-spotlight-k">Lainnya</span>
              <span class="sim-spotlight-v">Belanja / Kafe</span>
              <span class="sim-spotlight-cost num">${formatIdr(otherCost)}</span>
            </div>` : ''}
            <div class="sim-spotlight-row is-total">
              <span class="sim-spotlight-k">Keluar Step Ini</span>
              <span class="sim-spotlight-v"></span>
              <span class="sim-spotlight-cost num">${formatIdr(totalStepCost)}</span>
            </div>
          </div>
          ${tagsHtml}
        `;
      } else {
        eventFeedEl.innerHTML = '<div class="sim-spotlight-empty">Belum ada langkah dijalankan. Klik <strong>Jalankan Model</strong> atau <strong>Next Step</strong>.</div>';
      }
    }

    if (resultCard) {
      resultCard.hidden = !done;
      if (done) {
        if (resultReason) resultReason.textContent = termReason || (sess.truncated ? 'truncated' : 'terminated');
        if (resultMetrics) {
          const metrics = [
            ['Saldo Akhir', formatIdr(obs.balance_idr ?? 0)],
            ['Kehadiran', `${((obs.attendance_rate_so_far ?? 1) * 100).toFixed(0)}%`],
            ['Total Reward', appState.simLogs.length ? cumulativeReward.toFixed(2) : '-'],
            ['Total Belanja', formatIdr(spendingTotal)],
            ['Step Terakhir', `${currentStep}/${totalSteps}`],
            ['Lokasi Akhir', gs.current_node_label || gs.current_node_id || '-'],
          ];
          resultMetrics.innerHTML = metrics.map(([label, val]) => `
            <div class="metric-box">
              <div class="metric-box-label">${label}</div>
              <div class="metric-box-value num">${escapeHtml(String(val))}</div>
            </div>`).join('');
        }
      }
    }

    const slotKey = gs.time_slot_name || 'siang';
    const isRaining = Boolean(gs.is_raining);
    if (graphStageEl) {
      graphStageEl.dataset.timeSlot = slotKey;
      graphStageEl.dataset.raining = String(isRaining);
    }

    const lastEdges = sess.info?.step_events?.traversed_edges || [];
    const agentRouteNodeIds = buildAgentRouteNodeIds(sess);
    atmosphere.setWorld(appState.worldConfig, lastEdges);
    atmosphere.setState({ timeSlot: slotKey, raining: isRaining });
    viewport.render(appState.worldConfig, {
      interactive: false,
      diorama: true,
      timeSlot: slotKey,
      agentNodeId: gs.current_node_id,
      agentState: { energy: obs.energy, mood: obs.mood },
      agentRouteNodeIds,
      agentAnimateMs: animateAgent && agentRouteNodeIds.length >= 2
        ? Math.min(850, Math.round(260 / playSpeedFactor))
        : 0,
      highlightedEdgeIds: lastEdges,
    });
    lastNodeId = gs.current_node_id || lastNodeId;
    updateModelPickerState();
    if (currentStep === 0 || lastConfigRef !== appState.worldConfig) {
      lastConfigRef = appState.worldConfig;
      requestAnimationFrame(() => viewport.fitToNodes(appState.worldConfig));
    }

    logTbody.innerHTML = appState.simLogs.slice(-30).reverse().map((row) => `
      <tr>
        <td class="num">${row.step}</td>
        <td>${escapeHtml(row.time)}</td>
        <td>${escapeHtml(row.location)}</td>
        <td>${escapeHtml(row.activity)}${row.tags?.length ? `<br><span class="event-tags">${row.tags.map((t) => `<span class="event-tag">${escapeHtml(t)}</span>`).join('')}</span>` : ''}</td>
        <td class="code-id">${escapeHtml(row.route)}</td>
        <td>${escapeHtml(row.meal)}</td>
        <td class="num">${formatIdr(row.balance)}</td>
        <td class="num ${row.reward >= 0 ? 'reward-pos' : 'reward-neg'}">${row.reward.toFixed(2)}</td>
      </tr>
    `).join('');
  }

  function pushLog(snap) {
    const ev = snap.info?.step_events || {};
    const gs = snap.graph_state || {};
    const sp = gs.spending_by_category_idr || snap.info?.spending_by_category_idr || {};
    const prev = lastSpendingSnapshot || {};
    const stepCost = {
      transport: Math.max(0, Number(sp.transport || 0) - Number(prev.transport || 0)),
      grocery: Math.max(0, Number(sp.grocery || 0) - Number(prev.grocery || 0)),
      external_food: Math.max(0, Number(sp.external_food || 0) - Number(prev.external_food || 0)),
      cafe: Math.max(0, Number(sp.cafe || 0) - Number(prev.cafe || 0)),
      minimarket_impulse: Math.max(0, Number(sp.minimarket_impulse || 0) - Number(prev.minimarket_impulse || 0)),
    };
    lastSpendingSnapshot = { ...sp };
    const actSpec = (appState.worldConfig?.activities || []).find((a) => a.id === ev.executed_activity);
    const entry = {
      step: gs.current_step ?? 0,
      time: `Hari ${gs.current_day ?? 1} · ${humanSlotName(gs.time_slot_name)}`,
      location: gs.current_node_label || gs.current_node_id || '-',
      activity: actSpec?.label || ev.executed_activity || '-',
      route: ev.executed_route || 'stay',
      meal: ev.executed_meal_mode || 'skip',
      balance: snap.observation?.balance_idr ?? 0,
      reward: snap.reward ?? 0,
      stepCost,
      tags: formatStepEventTags(ev),
    };
    appState.simLogs.push(entry);
    return entry;
  }

  function recordNewStep(snap) {
    const logEntry = pushLog(snap);
    simHistory.push({
      snap,
      logEntry,
      actionTaken: Array.isArray(snap.action_taken) ? [...snap.action_taken] : null,
    });
    historyIndex = simHistory.length - 1;
    appState.simSession = snap;
  }

  function applyHistoryFrame(targetIndex, { animateAgent = false } = {}) {
    if (simHistory.length === 0) return;
    const clamped = Math.max(0, Math.min(simHistory.length - 1, targetIndex));
    const prevNodeId = clamped > 0
      ? (simHistory[clamped - 1]?.snap?.graph_state?.current_node_id || null)
      : (simHistory[0]?.snap?.graph_state?.current_node_id || null);
    historyIndex = clamped;
    const frame = simHistory[historyIndex];
    appState.simSession = frame.snap;
    appState.simLogs = simHistory.slice(1, historyIndex + 1).map((h) => h.logEntry).filter(Boolean);
    lastSpendingSnapshot = { ...(frame.snap?.graph_state?.spending_by_category_idr || {}) };
    lastNodeId = animateAgent ? prevNodeId : (frame.snap?.graph_state?.current_node_id || null);
    renderSession({ animateAgent });
  }

  async function syncBackendToHistoryIndex() {
    if (historyIndex < 0 || historyIndex >= simHistory.length - 1) return;
    const sid = appState.simSession?.session_id || simHistory[0]?.snap?.session_id;
    if (!sid) return;
    let latest = await api.resetSimSession(sid, currentSeed);
    for (let i = 1; i <= historyIndex; i += 1) {
      const act = simHistory[i]?.actionTaken;
      if (!Array.isArray(act)) break;
      latest = await api.stepSimSession(sid, act);
    }
    simHistory = simHistory.slice(0, historyIndex + 1);
    simHistory[historyIndex] = { ...simHistory[historyIndex], snap: latest };
    appState.simSession = latest;
    lastSpendingSnapshot = { ...(latest.graph_state?.spending_by_category_idr || {}) };
  }

  function rewindOneStep() {
    if (isStepping || historyIndex <= 0) return;
    stopPlay();
    applyHistoryFrame(historyIndex - 1, { animateAgent: false });
    refreshDockAvailability();
  }

  async function rebuildSession() {
    stopPlay();
    if (appState.simSession?.session_id) {
      api.deleteSimSession(appState.simSession.session_id).catch(() => {});
    }
    currentSeed = Math.max(0, Math.round(Number(seedInput.value || 42)));
    const sess = await api.createSimSession({ config: appState.worldConfig, seed: currentSeed });
    appState.simSession = sess;
    appState.simStale = false;
    appState.simLogs = [];
    simHistory = [{ snap: sess, logEntry: null, actionTaken: null }];
    historyIndex = 0;
    lastNodeId = sess.graph_state?.current_node_id || null;
    lastSpendingSnapshot = { ...(sess.graph_state?.spending_by_category_idr || {}) };
    Object.keys(selectedActions).forEach((h) => delete selectedActions[h]);
    renderSession({ animateAgent: false });
  }

  async function ensureSession() {
    if (!appState.simSession) {
      await rebuildSession();
    }
  }

  async function doAutoStep() {
    if (isStepping) return;
    isStepping = true;
    refreshDockAvailability();
    try {
      await ensureSession();
      if (historyIndex >= 0 && historyIndex < simHistory.length - 1) {
        applyHistoryFrame(historyIndex + 1, { animateAgent: true });
        if (appState.simSession?.terminated || appState.simSession?.truncated) stopPlay();
        return;
      }
      if (appState.simSession.terminated || appState.simSession.truncated) {
        stopPlay();
        return;
      }
      const payload = debugHeuristic
        ? { mode: 'heuristic' }
        : { mode: 'model', run_id: runSel.value, checkpoint: ckptSel.value, deterministic: true };
      const snap = await api.autoStepSimSession(appState.simSession.session_id, payload);
      recordNewStep(snap);
      renderSession({ animateAgent: true });
      if (snap.terminated || snap.truncated) stopPlay();
    } finally {
      isStepping = false;
      refreshDockAvailability();
    }
  }

  function scheduleNextPlayStep() {
    if (!playRunning) return;
    if (playTimeout) {
      clearTimeout(playTimeout);
      playTimeout = null;
    }
    playTimeout = setTimeout(async () => {
      playTimeout = null;
      if (!playRunning) return;
      try {
        await doAutoStep();
        if (playRunning) scheduleNextPlayStep();
      } catch (err) {
        stopPlay();
        showToast(`Play dihentikan: ${err.message}`, 4500);
      }
    }, Math.round(260 / playSpeedFactor));
  }

  root.querySelectorAll('.sim-speed-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      playSpeedFactor = Number(btn.dataset.speedFactor) || 1;
      root.querySelectorAll('.sim-speed-btn').forEach((other) => {
        const isActive = other === btn;
        other.classList.toggle('is-active', isActive);
        other.setAttribute('aria-pressed', String(isActive));
      });
      if (playRunning && !isStepping) {
        scheduleNextPlayStep();
      }
    });
  });

  runSel.addEventListener('change', updateModelPickerState);
  ckptSel.addEventListener('change', updateModelPickerState);

  async function executeSingleManualStep() {
    if (isStepping) return;
    isStepping = true;
    refreshDockAvailability();
    try {
      await ensureSession();
      if (historyIndex >= 0 && historyIndex < simHistory.length - 1) {
        await syncBackendToHistoryIndex();
      }
      if (appState.simSession.terminated || appState.simSession.truncated) return;
      const heads = ['activity', 'route', 'meal_mode', 'cook_combo', 'bring_bekal', 'grocery_bundle'];
      const action = heads.map((h) => Number(selectedActions[h] ?? 0));
      const snap = await api.stepSimSession(appState.simSession.session_id, action);
      recordNewStep(snap);
      renderSession({ animateAgent: true });
    } finally {
      isStepping = false;
      refreshDockAvailability();
    }
  }

  rewindBtn?.addEventListener('click', () => {
    rewindOneStep();
  });

  resultRewindBtn?.addEventListener('click', () => {
    rewindOneStep();
  });

  stepBtn.addEventListener('click', () => {
    executeSingleManualStep().catch((err) => showToast(`Step manual gagal: ${err.message}`, 4500));
  });

  nextStepBtn?.addEventListener('click', () => {
    if (playRunning || isStepping) return;
    if (manualMode) {
      executeSingleManualStep().catch((err) => showToast(`Next step gagal: ${err.message}`, 4500));
    } else {
      doAutoStep()
        .then(() => refreshDockAvailability())
        .catch((err) => showToast(`Next step gagal: ${err.message}`, 4500));
    }
  });

  playBtn.addEventListener('click', () => {
    if (manualMode) return;
    if (playRunning) {
      stopPlay();
      refreshDockAvailability();
    } else {
      playRunning = true;
      refreshDockAvailability();
      scheduleNextPlayStep();
    }
  });

  root.querySelector('#btn-sim-reset').addEventListener('click', () => {
    rebuildSession().catch((err) => showToast(`Reset gagal: ${err.message}`));
  });
  quickResetBtn?.addEventListener('click', () => {
    rebuildSession().catch((err) => showToast(`Reset gagal: ${err.message}`));
  });
  resultResetBtn?.addEventListener('click', () => {
    rebuildSession().catch((err) => showToast(`Reset gagal: ${err.message}`));
  });
  root.querySelector('#btn-sim-apply-new').addEventListener('click', () => {
    rebuildSession().catch((err) => showToast(`Gagal menerapkan config: ${err.message}`));
  });

  return {
    async refresh() {
      const shaCandidates = new Set(
        [
          String(appState.activeMeta?.canonicalSha256 || '').slice(0, 12),
          String(appState.activeMeta?.sha256 || '').slice(0, 12),
        ].filter(Boolean),
      );
      const validRuns = (appState.runs || []).filter((r) => {
        const hasCheckpoint = r.has_best_checkpoint || r.has_final_checkpoint;
        const hasProgress = r.final_summary !== null || Number(r.eval_points_count || 0) > 1 || r.run_id === appState.replayRunId;
        return hasCheckpoint && hasProgress;
      });
      const compatRuns = validRuns.filter((r) => {
        if (shaCandidates.size === 0) return true;
        const sha12 = r.env_config_sha256 ? String(r.env_config_sha256).slice(0, 12) : '';
        return Boolean(sha12 && shaCandidates.has(sha12));
      });
      const otherRuns = validRuns.filter((r) => !compatRuns.includes(r));
      compatibleRunsCount = compatRuns.length;
      incompatibleRunsCount = otherRuns.length;
      const renderRunOption = (r) => `<option value="${escapeHtml(r.run_id)}">${escapeHtml(formatRunDisplayLabel(r))}</option>`;
      runSel.innerHTML = [
        compatRuns.length ? `<optgroup label="Cocok dengan config aktif">${compatRuns.map(renderRunOption).join('')}</optgroup>` : '',
        otherRuns.length ? `<optgroup label="Tidak kompatibel (config berbeda)" disabled>${otherRuns.map(renderRunOption).join('')}</optgroup>` : '',
        !compatRuns.length && !otherRuns.length ? '<option value="" disabled selected>Tidak ada model tersimpan</option>' : '',
      ].join('');

      if (appState.replayRunId && compatRuns.some((r) => r.run_id === appState.replayRunId)) {
        runSel.value = appState.replayRunId;
        debugHeuristic = false;
        syncSetupRunVisibility();
        appState.replayRunId = null;
        await rebuildSession();
        return;
      }

      syncSetupRunVisibility();
      try {
        await ensureSession();
        renderSession();
      } catch (err) {
        showStageError(err.message);
      }
    },
    onLeave() {
      stopPlay();
    },
  };
}
