// The sea behind the controls: waves rise with whoever is speaking, and the sun shows the state.

const SUN = { idle: 0.5, connecting: 0.52, ready: 0.52, listening: 0.52, hearing: 0.46, thinking: 0.5, speaking: 0.4 };
const WAVES = [["#1d7a80", 0.52, 9], ["#17646c", 0.57, 13], ["#0f4b55", 0.63, 17]];

export function startSea(canvas, getState, getLevel) {
  const ink = canvas.getContext("2d");
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  let sun = SUN.idle, swell = 0, time = 0, before = performance.now();

  function draw(now) {
    const w = canvas.clientWidth, h = canvas.clientHeight, dpr = devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ink.setTransform(dpr, 0, 0, dpr, 0, 0);
    const state = getState();
    time += Math.min(now - before, 100) * (state === "thinking" ? 2.4 : 1);
    before = now;
    sun += (SUN[state] - sun) * 0.05;
    swell += (Math.min(1, getLevel() * 7) - swell) * 0.18;

    const sky = ink.createLinearGradient(0, 0, 0, h * 0.6);
    sky.addColorStop(0, "#0b3b45");
    sky.addColorStop(1, "#3f8f93");
    ink.fillStyle = sky;
    ink.fillRect(0, 0, w, h);
    ink.fillStyle = "#f4ad3d";
    ink.beginPath();
    ink.arc(w * 0.66, h * sun, Math.min(w * 0.17, 64) * (1 + swell * 0.18), 0, 7);
    ink.fill();
    const t = still.matches ? 0 : time / 1000;
    WAVES.forEach(([color, top, size], i) => {
      ink.fillStyle = color;
      ink.beginPath();
      ink.moveTo(0, h);
      const height = size * (0.45 + (still.matches ? 0 : swell) * 2);
      for (let x = 0; x <= w + 8; x += 8) {
        ink.lineTo(x, h * top + Math.sin(x / (46 + i * 17) + t * (1.1 - i * 0.2) + i * 2) * height
          + Math.sin(x / 23 - t * 0.8 + i) * height * 0.3);
      }
      ink.lineTo(w, h);
      ink.fill();
    });
    requestAnimationFrame(draw);
  }
  requestAnimationFrame(draw);
}
