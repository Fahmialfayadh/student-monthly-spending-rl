import { api } from '../api.js';
import { createSpatialGraphViewport } from '../graph_canvas.js';
import { appState, showToast } from '../state.js';
import { escapeHtml, formatIdr, formatRunDisplayLabel } from '../utils.js';

export function initSimulationPage(root) {
  const svg = root.querySelector('#sim-graph-svg');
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
  const metersEl = root.querySelector('#sim-meters');
  const actionFormEl = root.querySelector('#sim-action-form');
  const logTbody = root.querySelector('#sim-log-tbody');
  const seedInput = root.querySelector('#sim-seed-input');
  const runSel = root.querySelector('#sim-run-select');
  const ckptSel = root.querySelector('#sim-ckpt-select');
  const stepBtn = root.querySelector('#btn-sim-step');
  const autoStepBtn = root.querySelector('#btn-sim-autostep');
  const playBtn = root.querySelector('#btn-sim-play');
  const hudText = root.querySelector('#sim-hud-text');
  const hudReward = root.querySelector('#sim-hud-reward');
  const progressBar = root.querySelector('#sim-progress-bar');
  const progressFill = root.querySelector('#sim-progress-fill');
  const rewardSparkLine = root.querySelector('#sim-reward-line');
  const latestEventEl = root.querySelector('#sim-latest-event');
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
  let lastConfigRef = null;
  let lastNodeId = null;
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
    onCameraChange: ({ widthPx, label }) => {
      if (scaleLine) scaleLine.style.width = `${widthPx}px`;
      if (scaleLabel) scaleLabel.textContent = label;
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

  function updateModelPickerState() {
    runSel.disabled = debugHeuristic;
    ckptSel.disabled = debugHeuristic;
    if (!modelHint) return;
    modelHint.textContent = debugHeuristic
      ? 'Debug heuristik BC aktif'
      : compatibleRunsCount > 0
        ? `${compatibleRunsCount} cocok${incompatibleRunsCount > 0 ? ` · ${incompatibleRunsCount} tidak kompatibel` : ''}`
        : 'Tidak ada model kompatibel';
  }

  function showStageError(message) {
    if (stageErrorText) stageErrorText.textContent = message;
    if (stageError) stageError.hidden = false;
  }

  function hideStageError() {
    if (stageError) stageError.hidden = true;
  }

  root.querySelector('#btn-sim-retry')?.addEventListener('click', () => {
    rebuildSession().catch((err) => showStageError(err.message));
  });

  function updatePlayButtonLabel() {
    if (playRunning) return;
    playBtn.textContent = debugHeuristic ? '▶ Jalankan Heuristik (Debug)' : '▶ Jalankan Model';
  }

  function refreshDockAvailability() {
    const modelUnavailable = !debugHeuristic && compatibleRunsCount === 0;
    playBtn.disabled = episodeDone || modelUnavailable;
    autoStepBtn.disabled = episodeDone || modelUnavailable;
    playBtn.title = modelUnavailable ? 'Tidak ada run yang kompatibel dengan config aktif. Latih model dulu atau aktifkan mode debug heuristik di Pengaturan Episode.' : '';
  }

  const debugToggleBtn = root.querySelector('#btn-sim-debug-toggle');
  debugToggleBtn?.addEventListener('click', () => {
    debugHeuristic = !debugHeuristic;
    syncSetupRunVisibility();
  });

  setupToggleBtn?.addEventListener('click', () => {
    const opening = setupRegion.hidden;
    setupRegion.hidden = !opening;
    setupToggleBtn.setAttribute('aria-expanded', String(opening));
    setupToggleBtn.classList.toggle('is-active', opening);
  });

  takeoverBtn?.addEventListener('click', () => {
    const opening = manualDeck.hidden;
    manualDeck.hidden = !opening;
    takeoverBtn.setAttribute('aria-expanded', String(opening));
    takeoverBtn.classList.toggle('is-active', opening);
    takeoverBtn.textContent = opening ? '✕ Tutup Kendali' : '🎮 Ambil Kendali';
    if (opening) {
      manualDeck.querySelector('.action-card.is-selected:not(:disabled)')?.focus({ preventScroll: true });
    }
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

  function renderSession() {
    hideStageError();
    staleBanner.hidden = !appState.simStale;
    const sess = appState.simSession;
    if (!sess) return;

    const obs = sess.observation || {};
    const gs = sess.graph_state || {};
    const done = Boolean(sess.terminated || sess.truncated);
    const termReason = sess.info?.step_events?.termination_reason || '';

    subtitle.textContent = done
      ? `Episode selesai (${termReason || (sess.truncated ? 'truncated' : 'terminated')})`
      : `Lokasi: ${gs.current_node_label || gs.current_node_id || '-'}`;

    episodeDone = done;
    stepBtn.disabled = done;
    refreshDockAvailability();

    contextStrip.innerHTML = `
      <div class="stat-pill">
        <div class="stat-pill-label">Hari &amp; Slot</div>
        <div class="stat-pill-value">Hari ${gs.current_day ?? 1} · ${escapeHtml(humanSlotName(gs.time_slot_name))}${gs.time_slot_hours ? ` (${escapeHtml(gs.time_slot_hours)})` : ''}</div>
      </div>
      <div class="stat-pill">
        <div class="stat-pill-label">Cuaca</div>
        <div class="stat-pill-value">${gs.is_raining ? 'Hujan' : 'Cerah'}</div>
      </div>
      <div class="stat-pill">
        <div class="stat-pill-label">Jadwal Kuliah</div>
        <div class="stat-pill-value">${gs.is_class_scheduled_now ? 'Ada Kelas' : 'Kosong'}</div>
      </div>
    `;

    balanceVal.textContent = formatIdr(obs.balance_idr ?? 0);
    attendVal.textContent = `${((obs.attendance_rate_so_far ?? 1) * 100).toFixed(0)}%`;
    pantryVal.textContent = formatIdr(obs.pantry_inventory_value_idr ?? 0);

    const meterDefs = [
      ['Energi', obs.energy ?? 0, METER_ICONS.energy, (v) => v < 25],
      ['Lapar', obs.hunger ?? 0, METER_ICONS.hunger, (v) => v > 75],
      ['Mood', obs.mood ?? 0, METER_ICONS.mood, (v) => v < 25],
      ['Stres', obs.academic_stress ?? 0, METER_ICONS.stress, (v) => v > 75],
      ['Jenuh', obs.cafe_craving ?? 0, METER_ICONS.craving, (v) => v > 75],
    ];
    metersEl.innerHTML = meterDefs.map(([label, val, icon, isCritical]) => {
      const clamped = Math.max(0, Math.min(100, Number(val) || 0));
      const onCount = Math.round(clamped / 10);
      const segments = Array.from({ length: 10 }, (_, i) => `<span class="meter-seg${i < onCount ? ' is-on' : ''}"></span>`).join('');
      return `
      <div class="meter-row${isCritical(clamped) ? ' is-critical' : ''}" role="progressbar" aria-label="${label}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(clamped)}">
        <span class="meter-label">${icon}${label}</span>
        <div class="meter-segments">${segments}</div>
        <span class="num" style="text-align: right;">${clamped.toFixed(1)}</span>
      </div>`;
    }).join('');

    const sp = gs.spending_by_category_idr || sess.info?.spending_by_category_idr || {};
    const spendingTotal = ['transport', 'grocery', 'external_food', 'cafe', 'minimarket_impulse']
      .reduce((sum, key) => sum + Number(sp[key] || 0), 0);
    spendingStrip.innerHTML = `
      <div class="kv-panel-head">Pengeluaran Episode Berjalan</div>
      <div class="kv-row"><span class="kv-key">Transportasi</span><span class="kv-val">${formatIdr(sp.transport)}</span></div>
      <div class="kv-row"><span class="kv-key">Belanja Dapur</span><span class="kv-val">${formatIdr(sp.grocery)}</span></div>
      <div class="kv-row"><span class="kv-key">Makan Luar</span><span class="kv-val">${formatIdr(sp.external_food)}</span></div>
      <div class="kv-row"><span class="kv-key">Kafe &amp; Impulsif</span><span class="kv-val">${formatIdr((sp.cafe || 0) + (sp.minimarket_impulse || 0))}</span></div>
      <div class="kv-row kv-total"><span class="kv-key">Total</span><span class="kv-val">${formatIdr(spendingTotal)}</span></div>
    `;

    const pantry = gs.pantry || {};
    const ingsCfg = appState.worldConfig?.pantry_and_cooking?.ingredients || {};
    const readyLabels = { meal_prep: 'Meal Prep', packed_lunch: 'Bekal' };
    const pantrySlots = Object.entries(pantry)
      .map(([k, qty]) => ({
        label: readyLabels[k] || ingsCfg[k]?.label || k,
        qty: Number(qty || 0),
        isReadyMeal: Boolean(readyLabels[k]),
      }))
      .filter((slot) => slot.qty > 0 || slot.isReadyMeal);
    const slotsHtml = pantrySlots.length
      ? pantrySlots.map((slot) => `
          <div class="inventory-slot${slot.qty > 0 ? '' : ' is-empty'}" title="${escapeHtml(slot.label)}">
            <span class="inventory-slot-qty num">${slot.qty}</span>
            <span class="inventory-slot-label">${escapeHtml(slot.label)}</span>
          </div>`).join('')
      : '<div class="inventory-slot is-empty"><span class="inventory-slot-label">Dapur kosong</span></div>';
    pantryStrip.innerHTML = `
      <div class="kv-panel-head">Inventori Dapur</div>
      <div class="inventory-grid">${slotsHtml}</div>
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
              return `<button type="button" class="action-card${isSelected ? ' is-selected' : ''}" data-action-head="${h}" data-action-index="${idx}" ${allowed && !done ? '' : 'disabled'} aria-pressed="${isSelected}">${allowed ? '' : '<span class="action-card-lock" aria-hidden="true">Terkunci</span>'}${escapeHtml(lbl)}</button>`;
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
    if (hudText) hudText.textContent = `Hari ${gs.current_day ?? 1}/30 · ${humanSlotName(gs.time_slot_name)}${gs.time_slot_hours ? ` ${gs.time_slot_hours}` : ''} · Step ${currentStep}/${totalSteps}`;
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
    if (latestEventEl) {
      if (lastLog) {
        const tagText = lastLog.tags?.length ? ` · ${lastLog.tags.join(' · ')}` : '';
        latestEventEl.textContent = `Step ${lastLog.step} · ${lastLog.time} · ${lastLog.location} — ${lastLog.activity} · reward ${lastLog.reward.toFixed(2)}${tagText}`;
      } else {
        latestEventEl.textContent = 'Belum ada langkah dijalankan.';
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

    const lastEdges = sess.info?.step_events?.traversed_edges || [];
    const agentRouteNodeIds = buildAgentRouteNodeIds(sess);
    viewport.render(appState.worldConfig, {
      interactive: false,
      agentNodeId: gs.current_node_id,
      agentRouteNodeIds,
      agentAnimateMs: agentRouteNodeIds.length >= 2 ? Math.min(260, Math.round(260 / playSpeedFactor)) : 0,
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
    const actSpec = (appState.worldConfig?.activities || []).find((a) => a.id === ev.executed_activity);
    appState.simLogs.push({
      step: gs.current_step ?? 0,
      time: `Hari ${gs.current_day ?? 1} · ${humanSlotName(gs.time_slot_name)}`,
      location: gs.current_node_label || gs.current_node_id || '-',
      activity: actSpec?.label || ev.executed_activity || '-',
      route: ev.executed_route || 'stay',
      meal: ev.executed_meal_mode || 'skip',
      balance: snap.observation?.balance_idr ?? 0,
      reward: snap.reward ?? 0,
      tags: formatStepEventTags(ev),
    });
  }

  async function rebuildSession() {
    stopPlay();
    if (appState.simSession?.session_id) {
      api.deleteSimSession(appState.simSession.session_id).catch(() => {});
    }
    const seed = Math.max(0, Math.round(Number(seedInput.value || 42)));
    const sess = await api.createSimSession({ config: appState.worldConfig, seed });
    appState.simSession = sess;
    appState.simStale = false;
    appState.simLogs = [];
    lastNodeId = sess.graph_state?.current_node_id || null;
    Object.keys(selectedActions).forEach((h) => delete selectedActions[h]);
    renderSession();
  }

  async function ensureSession() {
    if (!appState.simSession) {
      await rebuildSession();
    }
  }

  async function doAutoStep() {
    if (isStepping) return;
    isStepping = true;
    try {
      await ensureSession();
      if (appState.simSession.terminated || appState.simSession.truncated) {
        stopPlay();
        return;
      }
      const payload = debugHeuristic
        ? { mode: 'heuristic' }
        : { mode: 'model', run_id: runSel.value, checkpoint: ckptSel.value, deterministic: true };
      const snap = await api.autoStepSimSession(appState.simSession.session_id, payload);
      appState.simSession = snap;
      pushLog(snap);
      renderSession();
      if (snap.terminated || snap.truncated) stopPlay();
    } finally {
      isStepping = false;
    }
  }

  function scheduleNextPlayStep() {
    if (!playRunning) return;
    playTimeout = setTimeout(async () => {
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
    });
  });

  runSel.addEventListener('change', updateModelPickerState);
  ckptSel.addEventListener('change', updateModelPickerState);

  stepBtn.addEventListener('click', async () => {
    if (isStepping) return;
    isStepping = true;
    try {
      await ensureSession();
      const heads = ['activity', 'route', 'meal_mode', 'cook_combo', 'bring_bekal', 'grocery_bundle'];
      const action = heads.map((h) => Number(selectedActions[h] ?? 0));
      const snap = await api.stepSimSession(appState.simSession.session_id, action);
      appState.simSession = snap;
      pushLog(snap);
      renderSession();
    } catch (err) {
      showToast(`Step gagal: ${err.message}`, 4500);
    } finally {
      isStepping = false;
    }
  });

  autoStepBtn.addEventListener('click', () => {
    doAutoStep().catch((err) => showToast(`Auto-step gagal: ${err.message}`, 4500));
  });

  playBtn.addEventListener('click', () => {
    if (playRunning) {
      stopPlay();
    } else {
      playRunning = true;
      playBtn.textContent = '⏸ Jeda';
      scheduleNextPlayStep();
    }
  });

  root.querySelector('#btn-sim-reset').addEventListener('click', () => {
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
