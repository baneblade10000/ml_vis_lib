import {
  createMLP, cloneMLP, applyMaskAndRewind, applyMaskAndReinit,
  trainEpochMLP, evaluateMLP, pruneStepMagnitude,
  drawNetworkGraph, drawDecisionField, drawMultiLineChart
} from './lottery.js';
import { token } from './palette.js';

const $ = id => document.getElementById(id);

// Цвета серий — токены: страница и канвасы живут на одной палитре.
const COLORS = {
  dense: token('--nn-accent'),
  ticket: token('--nn-green'),
  rand: token('--nn-crimson'),
};

const state = {
  shape: 'spiral',
  nSamples: 300,
  noise: 0.08,
  hiddenLayers: Array.of(16, 12),
  activation: 'tanh',
  optimizer: 'adam',
  regType: 'none',
  regLambda: 0.002,
  epochs: 80,
  lr: 0.03, // для Adam оптимальный старт ~0.02–0.04
  pruneRate: 0.25,
  X: [], y: [], isTest: [],

  // Состояние эксперимента LTH
  initW0: null,
  denseNet: null,
  ticketNet: null,
  randNet: null,
  currentMask: null,
  round: 0,
  history: [],

  // История по раундам IMP
  sparsityHistory: [],
  accDenseHistory: [],
  accTicketHistory: [],
  accRandHistory: [],
};

function generateData() {
  const X = [], y = [], isTest = [];
  for (let i = 0; i < state.nSamples; i++) {
    let x1, x2, label;
    if (state.shape === 'spiral') {
      const t = Math.random() * 3 * Math.PI;
      const r = 0.1 + (t / (3 * Math.PI)) * 0.9;
      label = Math.random() < 0.5 ? 1 : 0;
      const ang = t + (label ? Math.PI : 0);
      x1 = r * Math.cos(ang) + (Math.random() - 0.5) * 0.08;
      x2 = r * Math.sin(ang) + (Math.random() - 0.5) * 0.08;
    } else if (state.shape === 'circle') {
      x1 = Math.random() * 2 - 1;
      x2 = Math.random() * 2 - 1;
      label = x1 * x1 + x2 * x2 < 0.5 ? 1 : 0;
    } else if (state.shape === 'xor') {
      x1 = Math.random() * 2 - 1;
      x2 = Math.random() * 2 - 1;
      label = x1 * x2 > 0 ? 1 : 0;
    } else {
      const t = Math.random() * Math.PI;
      if (Math.random() < 0.5) {
        x1 = Math.cos(t) - 0.5; x2 = Math.sin(t) - 0.2; label = 0;
      } else {
        x1 = Math.cos(t + Math.PI) + 0.5; x2 = Math.sin(t + Math.PI) + 0.2; label = 1;
      }
      x1 += (Math.random() - 0.5) * 0.12;
      x2 += (Math.random() - 0.5) * 0.12;
    }
    X.push([x1, x2]);
    y.push(Math.random() < state.noise ? 1 - label : label);
    isTest.push(Math.random() < 0.25);
  }
  state.X = X; state.y = y; state.isTest = isTest;
  resetExperiment();
}

function getSplit() {
  const Xtr = [], ytr = [], Xte = [], yte = [];
  for (let i = 0; i < state.X.length; i++) {
    if (state.isTest[i]) { Xte.push(state.X[i]); yte.push(state.y[i]); }
    else { Xtr.push(state.X[i]); ytr.push(state.y[i]); }
  }
  return { Xtr, ytr, Xte, yte };
}

function getLayers() {
  return Array.of(2, ...state.hiddenLayers, 1);
}

function resetExperiment() {
  state.initW0 = null;
  state.denseNet = null;
  state.ticketNet = null;
  state.randNet = null;
  state.currentMask = null;
  state.round = 0;
  state.history = [];
  if ($('btnUndoPrune')) $('btnUndoPrune').disabled = true;
  state.sparsityHistory = [];
  state.accDenseHistory = [];
  state.accTicketHistory = [];
  state.accRandHistory = [];

  $('btnPruneStep').disabled = true;
  $('stRound').textContent = '0';
  $('stWeights').textContent = '—';
  $('stAccDense').textContent = '—';
  $('stAccTicket').textContent = '—';
  $('stAccRand').textContent = '—';
  $('badgeDense').textContent = 'не обучена';
  $('badgeTicket').textContent = 'ожидает обрезки';
  $('bFieldDense').textContent = '—';
  $('bFieldTicket').textContent = '—';
  $('bFieldRand').textContent = '—';

  renderAll([]);
}

function renderAll(lossCurves) {
  drawNetworkGraph($('cvGraphDense').getContext('2d'), 440, 210, state.denseNet);
  drawNetworkGraph($('cvGraphTicket').getContext('2d'), 440, 210, state.ticketNet);

  drawDecisionField($('cvFieldDense').getContext('2d'), 260, state.denseNet, state.X, state.y, state.isTest);
  drawDecisionField($('cvFieldTicket').getContext('2d'), 260, state.ticketNet, state.X, state.y, state.isTest);
  drawDecisionField($('cvFieldRand').getContext('2d'), 260, state.randNet, state.X, state.y, state.isTest);

  drawDecisionField($('cvDataPreview').getContext('2d'), 280, null, state.X, state.y, state.isTest);

  drawMultiLineChart($('cvChartLoss').getContext('2d'), 440, 150, lossCurves, { xLabel: 'эпоха', yMin: 0 });
  drawMultiLineChart($('cvChartSparsity').getContext('2d'), 440, 150, [
    { label: 'Dense', values: state.accDenseHistory, color: COLORS.dense },
    { label: 'Ticket (W₀)', values: state.accTicketHistory, color: COLORS.ticket },
    { label: 'Random (W₀\')', values: state.accRandHistory, color: COLORS.rand },
  ], { xLabel: 'раунд прунинга', yMin: 0.4, yMax: 1.0 });
}

// Снимки состояния для отката раундов прунинга
function saveSnapshot(lossCurves) {
  state.history.push({
    round: state.round,
    ticketNet: state.ticketNet ? cloneMLP(state.ticketNet) : null,
    randNet: state.randNet ? cloneMLP(state.randNet) : null,
    currentMask: state.currentMask.map(l => l.map(r => new Uint8Array(r))),
    sparsityHistory: [...state.sparsityHistory],
    accDenseHistory: [...state.accDenseHistory],
    accTicketHistory: [...state.accTicketHistory],
    accRandHistory: [...state.accRandHistory],
    lossCurves: lossCurves.map(c => ({ ...c, values: [...c.values] })),
    ui: {
      stRound: $('stRound').textContent,
      stWeights: $('stWeights').textContent,
      stAccTicket: $('stAccTicket').textContent,
      stAccRand: $('stAccRand').textContent,
      badgeTicket: $('badgeTicket').textContent,
      bFieldTicket: $('bFieldTicket').textContent,
      bFieldRand: $('bFieldRand').textContent,
    }
  });
  if ($('btnUndoPrune')) $('btnUndoPrune').disabled = state.history.length <= 1;
}

function restoreLastSnapshot() {
  if (state.history.length <= 1) return;
  state.history.pop(); // удаляем текущий шаг
  const prev = state.history[state.history.length - 1]; // берём предыдущий

  state.round = prev.round;
  state.ticketNet = prev.ticketNet ? cloneMLP(prev.ticketNet) : null;
  state.randNet = prev.randNet ? cloneMLP(prev.randNet) : null;
  state.currentMask = prev.currentMask.map(l => l.map(r => new Uint8Array(r)));
  state.sparsityHistory = [...prev.sparsityHistory];
  state.accDenseHistory = [...prev.accDenseHistory];
  state.accTicketHistory = [...prev.accTicketHistory];
  state.accRandHistory = [...prev.accRandHistory];

  $('stRound').textContent = prev.ui.stRound;
  $('stWeights').textContent = prev.ui.stWeights;
  $('stAccTicket').textContent = prev.ui.stAccTicket;
  $('stAccRand').textContent = prev.ui.stAccRand;
  $('badgeTicket').textContent = prev.ui.badgeTicket;
  $('bFieldTicket').textContent = prev.ui.bFieldTicket;
  $('bFieldRand').textContent = prev.ui.bFieldRand;

  if ($('btnUndoPrune')) $('btnUndoPrune').disabled = state.history.length <= 1;
  renderAll(prev.lossCurves);
}

// Шаг 1: Обучение исходной плотной сети (Dense)
$('btnTrainDense').onclick = () => {
  const { Xtr, ytr, Xte, yte } = getSplit();
  const layers = getLayers();

  state.initW0 = createMLP(layers, state.activation);
  state.denseNet = cloneMLP(state.initW0);
  state.currentMask = state.denseNet.mask.map(l => l.map(r => new Uint8Array(r)));
  state.ticketNet = null;
  state.randNet = null;
  state.round = 0;

  const trainOpts = {
    lr: state.lr,
    optimizer: state.optimizer,
    regType: state.regType,
    regLambda: state.regLambda
  };

  const lossHist = [];
  for (let ep = 0; ep < state.epochs; ep++) {
    trainEpochMLP(state.denseNet, Xtr, ytr, trainOpts);
    lossHist.push(evaluateMLP(state.denseNet, Xte, yte).loss);
  }

  const mDense = evaluateMLP(state.denseNet, Xte, yte);
  let totalWeights = 0;
  state.currentMask.forEach(l => l.forEach(r => totalWeights += r.length));

  state.sparsityHistory = Array.of(0);
  state.accDenseHistory = [mDense.acc];
  state.accTicketHistory = [mDense.acc];
  state.accRandHistory = [mDense.acc];

  $('stRound').textContent = '0 (Dense)';
  $('stWeights').textContent = `${totalWeights} / ${totalWeights} (100%)`;
  $('stAccDense').textContent = `${(mDense.acc * 100).toFixed(1)}%`;
  $('badgeDense').textContent = `100% весов`;
  $('bFieldDense').textContent = `Acc ${(mDense.acc * 100).toFixed(1)}%`;
  $('btnPruneStep').disabled = false;

  const denseCurves = Array.of({ label: 'Dense Loss', values: lossHist, color: COLORS.dense });
  state.history = [];
  saveSnapshot(denseCurves);
  renderAll(denseCurves);
};

// Шаг 2: Раунд обрезки и переобучения с откатом к W0 vs случайная инициализация
$('btnPruneStep').onclick = () => {
  if (!state.denseNet) return;
  const { Xtr, ytr, Xte, yte } = getSplit();
  const sourceForPruning = state.ticketNet || state.denseNet;

  const { mask, alive, total, sparsity } = pruneStepMagnitude(
    sourceForPruning, state.currentMask, state.pruneRate
  );
  if (alive < 2) {
    alert('Достигнут предел разреженности (осталось менее 2 связей).');
    return;
  }

  state.currentMask = mask;
  state.round++;

  // Выигрышный билет: откат к исходным весам W0 с наложением новой маски
  state.ticketNet = applyMaskAndRewind(state.initW0, mask);
  // Контрольная модель: та же маска, но случайные веса W0'
  state.randNet = applyMaskAndReinit(state.initW0.layers, mask, state.activation);

  const trainOpts = {
    lr: state.lr,
    optimizer: state.optimizer,
    regType: state.regType,
    regLambda: state.regLambda
  };

  const lossTicket = [], lossRand = [];
  for (let ep = 0; ep < state.epochs; ep++) {
    trainEpochMLP(state.ticketNet, Xtr, ytr, trainOpts);
    trainEpochMLP(state.randNet, Xtr, ytr, trainOpts);
    lossTicket.push(evaluateMLP(state.ticketNet, Xte, yte).loss);
    lossRand.push(evaluateMLP(state.randNet, Xte, yte).loss);
  }

  const mDense = evaluateMLP(state.denseNet, Xte, yte);
  const mTicket = evaluateMLP(state.ticketNet, Xte, yte);
  const mRand = evaluateMLP(state.randNet, Xte, yte);

  state.sparsityHistory.push(sparsity);
  state.accDenseHistory.push(mDense.acc);
  state.accTicketHistory.push(mTicket.acc);
  state.accRandHistory.push(mRand.acc);

  const pctAlive = ((alive / total) * 100).toFixed(1);
  $('stRound').textContent = `${state.round} (обрезка ${(sparsity * 100).toFixed(1)}%)`;
  $('stWeights').textContent = `${alive} / ${total} (${pctAlive}%)`;
  $('stAccTicket').textContent = `${(mTicket.acc * 100).toFixed(1)}%`;
  $('stAccRand').textContent = `${(mRand.acc * 100).toFixed(1)}%`;

  $('badgeTicket').textContent = `осталось ${pctAlive}% весов`;
  $('bFieldTicket').textContent = `Acc ${(mTicket.acc * 100).toFixed(1)}%`;
  $('bFieldRand').textContent = `Acc ${(mRand.acc * 100).toFixed(1)}%`;

  const roundCurves = Array.of(
    { label: 'Ticket (W₀)', values: lossTicket, color: COLORS.ticket },
    { label: 'Random (W₀\')', values: lossRand, color: COLORS.rand }
  );
  saveSnapshot(roundCurves);
  renderAll(roundCurves);
};

$('btnResetAll').onclick = resetExperiment;
$('btnRegen').onclick = generateData;
if ($('btnUndoPrune')) $('btnUndoPrune').onclick = restoreLastSnapshot;

// Привязка чипов выбора формы
$('shapeChips').onclick = e => {
  const chip = e.target.closest('.chip');
  if (!chip) return;
  document.querySelectorAll('#shapeChips .chip').forEach(c => c.classList.remove('active'));
  chip.classList.add('active');
  state.shape = chip.dataset.shape;
  generateData();
};

// Привязка ползунков
function bindControl(id, key, isFloat = false, regenOnChange = false) {
  const sl = $(id), num = $(id + 'Num');
  sl.oninput = () => {
    state[key] = isFloat ? parseFloat(sl.value) : parseInt(sl.value, 10);
    num.value = isFloat ? state[key].toFixed(2) : state[key];
    if (regenOnChange) generateData();
  };
  num.onchange = () => {
    let v = isFloat ? parseFloat(num.value.replace(',', '.')) : parseInt(num.value, 10);
    if (isNaN(v)) v = state[key];
    v = Math.max(+sl.min, Math.min(+sl.max, v));
    state[key] = v;
    sl.value = v;
    num.value = isFloat ? v.toFixed(2) : v;
    if (regenOnChange) generateData();
  };
}

bindControl('nSamples', 'nSamples', false, true);
bindControl('noise', 'noise', true, true);
bindControl('epochs', 'epochs', false, false);
bindControl('pruneRate', 'pruneRate', true, false);

// Привязка Learning rate (без ползунка)
if ($('lrNum')) {
  $('lrNum').onchange = () => {
    let v = parseFloat($('lrNum').value.replace(',', '.'));
    if (isNaN(v)) v = state.lr;
    v = Math.max(0.0001, Math.min(2.0, v));
    state.lr = v;
    $('lrNum').value = v;
  };
}

// Привязка коэффициента регуляризации λ (без ползунка)
if ($('regLambdaNum')) {
  $('regLambdaNum').onchange = () => {
    let v = parseFloat($('regLambdaNum').value.replace(',', '.'));
    if (isNaN(v)) v = state.regLambda;
    v = Math.max(0, Math.min(1.0, v));
    state.regLambda = v;
    $('regLambdaNum').value = v;
  };
}

// Привязка выбора активации / оптимизатора / регуляризации
if ($('actSelect')) {
  $('actSelect').onchange = e => {
    state.activation = e.target.value;
    resetExperiment();
  };
}
if ($('optSelect')) {
  $('optSelect').onchange = e => {
    state.optimizer = e.target.value;
    // Автоматически подсказываем комфортный lr при переключении между SGD и Adam
    if (state.optimizer === 'adam' || state.optimizer === 'rmsprop') {
      state.lr = 0.03;
    } else {
      state.lr = 0.08;
    }
    if ($('lrNum')) $('lrNum').value = state.lr;
    resetExperiment();
  };
}
if ($('regTypeSelect')) {
  $('regTypeSelect').onchange = e => {
    state.regType = e.target.value;
    resetExperiment();
  };
}

// Визуальный конструктор архитектуры (как в playground)
function renderArchBuilder() {
  const container = $('archBuilder');
  const countLabel = $('layerCountLabel');
  const btnAdd = $('btnAddLayer');
  const btnRem = $('btnRemoveLayer');
  if (!container) return;

  if (countLabel) countLabel.textContent = state.hiddenLayers.length;
  if (btnRem) btnRem.disabled = state.hiddenLayers.length <= 1;
  if (btnAdd) btnAdd.disabled = state.hiddenLayers.length >= 5;

  container.innerHTML = '';

  state.hiddenLayers.forEach((neurons, idx) => {
    const col = document.createElement('div');
    col.className = 'layer-col';

    const title = document.createElement('span');
    title.className = 'layer-title';
    title.textContent = `Слой ${idx + 1}`;
    col.appendChild(title);

    const btns = document.createElement('div');
    btns.className = 'neuron-btns';

    const btnMinus = document.createElement('button');
    btnMinus.className = 'n-btn';
    btnMinus.textContent = '−';
    btnMinus.disabled = neurons <= 1;
    btnMinus.onclick = () => {
      if (state.hiddenLayers[idx] > 1) {
        state.hiddenLayers[idx] -= 1;
        renderArchBuilder();
        resetExperiment();
      }
    };

    const val = document.createElement('span');
    val.className = 'n-val';
    val.textContent = neurons;

    const btnPlus = document.createElement('button');
    btnPlus.className = 'n-btn';
    btnPlus.textContent = '+';
    btnPlus.disabled = neurons >= 32;
    btnPlus.onclick = () => {
      if (state.hiddenLayers[idx] < 32) {
        state.hiddenLayers[idx] += 1;
        renderArchBuilder();
        resetExperiment();
      }
    };

    btns.appendChild(btnMinus);
    btns.appendChild(val);
    btns.appendChild(btnPlus);
    col.appendChild(btns);
    container.appendChild(col);
  });
}

if ($('btnAddLayer')) {
  $('btnAddLayer').onclick = () => {
    if (state.hiddenLayers.length < 5) {
      state.hiddenLayers.push(8);
      renderArchBuilder();
      resetExperiment();
    }
  };
}

if ($('btnRemoveLayer')) {
  $('btnRemoveLayer').onclick = () => {
    if (state.hiddenLayers.length > 1) {
      state.hiddenLayers.pop();
      renderArchBuilder();
      resetExperiment();
    }
  };
}

// ---------- вкладки ----------
const TAB_PANELS = {
  viz: 'tabViz', data: 'tabData',
};

// При открытии из каталога (#embedded) вкладки живут в его шапке, и выбранная
// приходит сюда сообщением; своя строка вкладок — для отдельного открытия.
function selectTab(which) {
  const panel = TAB_PANELS[which];
  if (!panel) return;
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.tab === which));
  for (const id of Object.values(TAB_PANELS)) $(id).style.display = 'none';
  $(panel).style.display = 'grid';

  if (which === 'viz') renderAll([]);
}

document.querySelectorAll('.tab').forEach(tab => {
  tab.onclick = () => selectTab(tab.dataset.tab);
});

window.addEventListener('message', (e) => {
  if (e.origin === location.origin && e.data?.type === 'ml-vis:tab') selectTab(e.data.id);
});

// Старт
renderArchBuilder();
generateData();
