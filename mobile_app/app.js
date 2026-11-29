/**
 * Fruitbox Mobile Application JavaScript Engine
 * Connects to Python Flask Dashboard Server over Wi-Fi
 */

// Default Server Host URL
let defaultOrigin = (window.location.origin && window.location.origin !== 'null' && !window.location.origin.startsWith('file://')) ? window.location.origin : 'http://192.168.4.1:5000';
let serverHost = localStorage.getItem('fruitbox_server_host') || defaultOrigin;
if (serverHost.endsWith('/')) serverHost = serverHost.slice(0, -1);

const $ = id => document.getElementById(id);
const nice = s => (s || '').replace('_', ' ');
const COLORS = { "FRESH": "#16a34a", "EARLY WARNING": "#f59e0b", "SPOILED": "#dc2626" };

let livePaused = false;
let gasChart = null;
let climChart = null;
let lastRatio = null;
let liveOK = false;

// ------------------------------------------------------------------ Logger
function logConsole(msg) {
  const box = $('mobile-log');
  if (!box) return;
  const timeStr = new Date().toLocaleTimeString();
  box.innerHTML = `[${timeStr}] ${msg}<br>` + box.innerHTML;
}

// ------------------------------------------------------------------ Tab Switcher
function initTabs() {
  const navItems = document.querySelectorAll('.nav-item');
  navItems.forEach(item => {
    item.addEventListener('click', () => {
      const tabTarget = item.getAttribute('data-tab');
      navItems.forEach(i => i.classList.remove('active'));
      item.classList.add('active');

      document.querySelectorAll('.tab-content').forEach(tab => {
        tab.classList.remove('active');
      });
      const activeTab = $(tabTarget);
      if (activeTab) activeTab.classList.add('active');
    });
  });
}

// ------------------------------------------------------------------ Server Host Settings
function initSettings() {
  const hostInput = $('server-host-input');
  if (hostInput) hostInput.value = serverHost;

  $('save-host-btn').onclick = () => {
    let newHost = hostInput.value.trim();
    if (!newHost) return;
    if (!newHost.startsWith('http://') && !newHost.startsWith('https://')) {
      newHost = 'http://' + newHost;
    }
    if (newHost.endsWith('/')) newHost = newHost.slice(0, -1);
    serverHost = newHost;
    localStorage.setItem('fruitbox_server_host', serverHost);
    alert('Saved Server Host: ' + serverHost);
    logConsole('Server Host updated to ' + serverHost);
    startLiveStream();
    fetchSysInfo();
  };
}

// ------------------------------------------------------------------ Live Stream
function startLiveStream() {
  const streamImg = $('mobile-stream');
  if (!streamImg) return;
  streamImg.src = `${serverHost}/stream.mjpg?t=${Date.now()}`;
  streamImg.onerror = () => {
    if (!livePaused) setTimeout(startLiveStream, 2000);
  };
}

// ------------------------------------------------------------------ System Info & Live API
async function fetchSysInfo() {
  try {
    const res = await fetch(`${serverHost}/api/sysinfo`);
    const data = await res.json();
    if ($('sys-dev')) $('sys-dev').textContent = (data.device || 'CPU').toUpperCase();
    if ($('sys-arch')) $('sys-arch').textContent = data.arch || 'FruitCNN';
    if ($('sys-params')) $('sys-params').textContent = data.total_params_formatted || '2.2M';
    if ($('sys-ip')) $('sys-ip').textContent = data.esp32_ip || '--';
    logConsole(`Connected to server at ${serverHost} (${data.arch} on ${data.device})`);
    $('status-text').textContent = 'ONLINE';
    $('dot-pulse').classList.remove('offline');
  } catch (e) {
    $('status-text').textContent = 'OFFLINE';
    $('dot-pulse').classList.add('offline');
    logConsole(`Connection warning: Unable to reach ${serverHost}`);
  }
}

async function pollLiveAPI() {
  if (livePaused) return;
  try {
    const res = await fetch(`${serverHost}/api/live`);
    const s = await res.json();

    if ($('livetime')) {
      if (s.age === null) {
        $('livetime').textContent = 'Connecting...';
        $('fps-badge').textContent = '-- FPS';
        if ($('sys-latency')) $('sys-latency').textContent = '-- ms';
      } else if (s.age > 3) {
        $('livetime').textContent = 'Camera reconnecting...';
        if (s.age > 15) liveOK = false;
      } else {
        $('livetime').textContent = 'Live - ' + new Date().toLocaleTimeString();
        $('fps-badge').textContent = `${s.cam_fps} Cam FPS | ${s.ai_fps} AI FPS`;
        if ($('sys-latency')) $('sys-latency').textContent = `${s.latency_ms || 0} ms`;
        updateStatusBanner(s);
      }
    }

    // Active Bounding Boxes Table
    const boxRows = $('mobile-box-rows');
    if (boxRows) {
      if (s.boxes && s.boxes.length > 0) {
        boxRows.innerHTML = s.boxes.map(b => {
          const badgeClass = b.is_rotten ? 'background:#dc2626;' : 'background:#16a34a;';
          const typeTxt = b.is_rotten ? 'Spoiled' : 'Fresh';
          return `<tr>
            <td style="font-weight:700">${nice(b.label)}</td>
            <td>${Math.round(b.conf * 100)}%</td>
            <td style="font-family:monospace">[${b.x1},${b.y1},${b.width},${b.height}]</td>
            <td><span class="badge-pill" style="${badgeClass}">${typeTxt}</span></td>
          </tr>`;
        }).join('');
      } else {
        boxRows.innerHTML = '<tr><td colspan="4" style="color:#94a3b8;text-align:center">No active detections</td></tr>';
      }
    }
  } catch (e) {
    $('status-text').textContent = 'DISCONNECTED';
    $('dot-pulse').classList.add('offline');
  }
}

function updateStatusBanner(s) {
  liveOK = true;
  let st, why = [];
  const labelLower = s.label ? s.label.toLowerCase() : '';
  const rotten = s.label && labelLower.includes('rotten');
  const notFruit = !s.label || labelLower.includes('not a fruit');

  if (notFruit) why.push('no fruit seen');
  else if (rotten) why.push('camera sees rot');

  if (lastRatio !== null && lastRatio >= 2.0) why.push('gas x' + lastRatio.toFixed(2));
  else if (lastRatio !== null && lastRatio >= 1.3) why.push('gas rising x' + lastRatio.toFixed(2));

  if ((!notFruit && rotten) || (lastRatio !== null && lastRatio >= 2.0)) st = 'SPOILED';
  else if (notFruit || (lastRatio !== null && lastRatio >= 1.3)) st = 'EARLY WARNING';
  else { st = 'FRESH'; why = ['looks fresh, gas normal']; }

  if ($('banner')) {
    $('banner').textContent = st;
    $('banner').style.background = COLORS[st] || '#64748b';
  }
  if ($('reason')) $('reason').textContent = why.join(', ');
  if ($('ai-label')) {
    $('ai-label').textContent = (s.label && !notFruit) ? nice(s.label) + ' (' + Math.round(s.conf * 100) + '% sure)' : 'no fruit seen';
  }
}

// ------------------------------------------------------------------ Charts & Historical Data
function initCharts() {
  if (!window.Chart) return;
  const gasCanvas = $('gasChartCanvas');
  const climCanvas = $('climChartCanvas');

  if (gasCanvas) {
    gasChart = new Chart(gasCanvas, {
      type: 'line',
      data: {
        labels: [],
        datasets: [
          { label: 'gas ratio', data: [], borderColor: '#2563eb', tension: 0.3, pointRadius: 0 },
          { label: 'warning 1.3', data: [], borderColor: '#f59e0b', borderDash: [6, 4], pointRadius: 0 },
          { label: 'spoiled 2.0', data: [], borderColor: '#dc2626', borderDash: [6, 4], pointRadius: 0 }
        ]
      },
      options: {
        animation: false,
        plugins: { legend: { labels: { color: '#94a3b8', boxWidth: 10 } } },
        scales: {
          x: { ticks: { color: '#94a3b8' } },
          y: { suggestedMin: 0.8, suggestedMax: 2.2, ticks: { color: '#94a3b8' } }
        }
      }
    });
  }

  if (climCanvas) {
    climChart = new Chart(climCanvas, {
      type: 'line',
      data: {
        labels: [],
        datasets: [
          { label: 'temp (°C)', data: [], borderColor: '#ef4444', tension: 0.3, pointRadius: 0, yAxisID: 'y' },
          { label: 'humid (%)', data: [], borderColor: '#0ea5e9', tension: 0.3, pointRadius: 0, yAxisID: 'y1' }
        ]
      },
      options: {
        animation: false,
        plugins: { legend: { labels: { color: '#94a3b8', boxWidth: 10 } } },
        scales: {
          x: { ticks: { color: '#94a3b8' } },
          y: { position: 'left', ticks: { color: '#94a3b8' } },
          y1: { position: 'right', grid: { drawOnChartArea: false }, ticks: { color: '#94a3b8' } }
        }
      }
    });
  }
}

const f1 = v => (v === '' || v == null || isNaN(+v)) ? '--' : (+v).toFixed(1);

async function refreshData() {
  try {
    const res = await fetch(`${serverHost}/api/data`);
    const d = await res.json();
    if (!d || !d.length) return;

    const r = d[d.length - 1];
    const st = (r.status || '').toUpperCase();
    lastRatio = r.gas_ratio ? +r.gas_ratio : null;

    if (!liveOK) {
      if ($('banner')) {
        $('banner').textContent = st || 'WAITING';
        $('banner').style.background = COLORS[st] || '#64748b';
      }
      if ($('reason')) $('reason').textContent = r.reasons || '';
    }

    if ($('tile-t')) $('t').textContent = f1(r.temperature);
    if ($('tile-h')) $('h').textContent = f1(r.humidity);
    if ($('tile-r')) $('r').textContent = r.gas_ratio ? 'x' + (+r.gas_ratio).toFixed(2) : '--';
    if ($('tile-g')) $('g').textContent = r.gas_raw || '--';

    if ($('last-sync')) $('last-sync').textContent = r.time || '--';

    // Update Charts
    const lab = d.map(x => (x.time || '').slice(11, 16));
    if (gasChart) {
      gasChart.data.labels = lab;
      gasChart.data.datasets[0].data = d.map(x => +x.gas_ratio || null);
      gasChart.data.datasets[1].data = d.map(() => 1.3);
      gasChart.data.datasets[2].data = d.map(() => 2.0);
      gasChart.update();
    }
    if (climChart) {
      climChart.data.labels = lab;
      climChart.data.datasets[0].data = d.map(x => +x.temperature || null);
      climChart.data.datasets[1].data = d.map(x => +x.humidity || null);
      climChart.update();
    }

    // Update History Table
    const histRows = $('mobile-history-rows');
    if (histRows) {
      histRows.innerHTML = d.slice(-10).reverse().map(x => {
        const statusVal = (x.status || '').toUpperCase();
        const pillBg = COLORS[statusVal] || '#64748b';
        return `<tr>
          <td>${(x.time || '').slice(11)}</td>
          <td>${nice(x.fruit_label) || '-'}</td>
          <td><span class="badge-pill" style="background:${pillBg}">${statusVal || '-'}</span></td>
          <td>${f1(x.temperature)}</td>
          <td>${f1(x.humidity)}</td>
          <td>${x.gas_raw || '-'} (x${x.gas_ratio || '?'})</td>
        </tr>`;
      }).join('');
    }
  } catch (e) {
    logConsole('Data refresh error: ' + e.message);
  }
}

// ------------------------------------------------------------------ Actions
async function clearLogsMobile() {
  if (!confirm('Are you sure you want to clear historical telemetry logs from mobile?')) return;
  try {
    const res = await fetch(`${serverHost}/api/clear_logs`, { method: 'POST' });
    const data = await res.json();
    alert(data.message || 'Logs cleared successfully.');
    logConsole('Cleared telemetry logs.');
    refreshData();
  } catch (e) {
    alert('Error clearing logs: ' + e.message);
  }
}

function exportCSVMobile() {
  window.location.href = `${serverHost}/api/download_logs`;
}

// ------------------------------------------------------------------ Initialization
window.addEventListener('DOMContentLoaded', () => {
  initTabs();
  initSettings();
  initCharts();

  $('pause-btn').onclick = () => {
    livePaused = !livePaused;
    $('pause-btn').textContent = livePaused ? 'Resume Stream' : 'Pause Stream';
    if (livePaused) {
      $('mobile-stream').src = '';
      if ($('livetime')) $('livetime').textContent = 'Paused';
    } else {
      startLiveStream();
    }
  };

  $('clear-log-btn').onclick = clearLogsMobile;
  $('export-csv-btn').onclick = exportCSVMobile;

  startLiveStream();
  fetchSysInfo();
  pollLiveAPI();
  refreshData();

  setInterval(pollLiveAPI, 1000);
  setInterval(refreshData, 8000);

  // Register PWA Service Worker
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.register('/sw.js').then(() => {
      logConsole('PWA Service Worker registered successfully.');
    }).catch(err => {
      console.log('SW registration failed:', err);
    });
  }
});
