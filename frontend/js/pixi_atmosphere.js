/**
 * PixiJS v8 atmospheric world backdrop for the Simulation stage.
 * Renders smooth time-of-day sky transitions, celestial arc (sun/moon/stars),
 * drifting clouds, and pooled rain + puddle ripples using WebGL/Canvas.
 */

const PIXI_CDN_URL = 'https://cdn.jsdelivr.net/npm/pixi.js@8.6.6/dist/pixi.min.mjs';

const SLOT_THEMES = {
  pagi_awal: {
    sky: 0xf4e3c1,
    horizon: 0xfad6a5,
    sunX: 0.24,
    sunY: 0.26,
    sunColor: 0xffb347,
    cloudColor: 0xfff5e4,
    cloudAlpha: 0.72,
    nightAlpha: 0,
  },
  sesi_1: {
    sky: 0xdceefa,
    horizon: 0xedf6fc,
    sunX: 0.52,
    sunY: 0.14,
    sunColor: 0xffd166,
    cloudColor: 0xffffff,
    cloudAlpha: 0.78,
    nightAlpha: 0,
  },
  sesi_2: {
    sky: 0xd7ecfa,
    horizon: 0xebf5fc,
    sunX: 0.68,
    sunY: 0.16,
    sunColor: 0xffd166,
    cloudColor: 0xffffff,
    cloudAlpha: 0.75,
    nightAlpha: 0,
  },
  sesi_3: {
    sky: 0xf1c79c,
    horizon: 0xf7b281,
    sunX: 0.84,
    sunY: 0.28,
    sunColor: 0xff7f50,
    cloudColor: 0xffe4c4,
    cloudAlpha: 0.68,
    nightAlpha: 0.15,
  },
  malam: {
    sky: 0x1a2238,
    horizon: 0x26314d,
    sunX: 0.92,
    sunY: 1.15,
    sunColor: 0xff7f50,
    cloudColor: 0x3b486b,
    cloudAlpha: 0.32,
    nightAlpha: 1,
  },
};

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function lerpColor(c1, c2, t) {
  const r1 = (c1 >> 16) & 255;
  const g1 = (c1 >> 8) & 255;
  const b1 = c1 & 255;
  const r2 = (c2 >> 16) & 255;
  const g2 = (c2 >> 8) & 255;
  const b2 = c2 & 255;
  const r = Math.round(lerp(r1, r2, t));
  const g = Math.round(lerp(g1, g2, t));
  const b = Math.round(lerp(b1, b2, t));
  return (r << 16) | (g << 8) | b;
}

export function createPixiAtmosphere(containerEl) {
  let app = null;
  let resizeObserver = null;
  let destroyed = false;
  let targetSlot = 'sesi_1';
  let isRaining = false;

  const prefersReducedMotion = typeof window !== 'undefined'
    && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

  const current = {
    sky: SLOT_THEMES.sesi_1.sky,
    horizon: SLOT_THEMES.sesi_1.horizon,
    sunX: SLOT_THEMES.sesi_1.sunX,
    sunY: SLOT_THEMES.sesi_1.sunY,
    cloudAlpha: SLOT_THEMES.sesi_1.cloudAlpha,
    nightAlpha: 0,
    rainAlpha: 0,
  };

  async function init() {
    if (!containerEl || destroyed) return;
    let PIXI;
    try {
      PIXI = await import(PIXI_CDN_URL);
    } catch {
      return;
    }
    if (destroyed) return;

    const { Application, Container, Graphics } = PIXI;
    app = new Application();
    await app.init({
      resizeTo: containerEl,
      backgroundAlpha: 0,
      antialias: true,
      autoDensity: true,
      resolution: Math.min(2, window.devicePixelRatio || 1),
    });
    if (destroyed) {
      app.destroy(true, { children: true });
      return;
    }

    app.canvas.className = 'sim-pixi-canvas';
    app.canvas.setAttribute('aria-hidden', 'true');
    containerEl.insertBefore(app.canvas, containerEl.firstChild);

    const skyLayer = new Container();
    const celestialLayer = new Container();
    const cloudLayer = new Container();
    const rainLayer = new Container();
    app.stage.addChild(skyLayer, celestialLayer, cloudLayer, rainLayer);

    const skyBg = new Graphics();
    const horizonBand = new Graphics();
    skyLayer.addChild(skyBg, horizonBand);

    // Sun (built once, moved via position)
    const sunGroup = new Container();
    const sunGlow = new Graphics().circle(0, 0, 38).fill({ color: 0xffd166, alpha: 0.25 });
    const sunCore = new Graphics().circle(0, 0, 20).fill({ color: 0xffd166, alpha: 0.95 });
    sunGroup.addChild(sunGlow, sunCore);
    celestialLayer.addChild(sunGroup);

    // Night: Moon + twinkling stars
    const nightGroup = new Container();
    const moon = new Graphics()
      .circle(0, 0, 18)
      .fill({ color: 0xf4e8c1, alpha: 0.95 })
      .circle(7, -4, 15)
      .cut();
    nightGroup.addChild(moon);

    const stars = Array.from({ length: 42 }, (_, i) => {
      const star = new Graphics().circle(0, 0, (i % 3 === 0 ? 2.1 : 1.3)).fill(0xf8fafc);
      star._rx = ((i * 73) % 97) / 97;
      star._ry = ((i * 41) % 53) / 100;
      star._phase = i * 0.7;
      nightGroup.addChild(star);
      return star;
    });
    celestialLayer.addChild(nightGroup);

    // Drifting clouds (built once, animated via x)
    const clouds = Array.from({ length: 6 }, (_, i) => {
      const cg = new Graphics()
        .roundRect(0, 14, 92, 22, 11)
        .circle(26, 14, 16)
        .circle(54, 10, 20)
        .circle(74, 16, 13)
        .fill(0xffffff);
      cg._speed = 10 + (i % 3) * 6;
      cg._rx = (i / 6);
      cg._ry = 0.06 + (i % 3) * 0.08;
      cg.scale.set(0.75 + (i % 3) * 0.22);
      cloudLayer.addChild(cg);
      return cg;
    });

    // Pooled raindrops + puddle ripples
    const drops = Array.from({ length: 85 }, (_, i) => {
      const d = new Graphics()
        .moveTo(0, 0)
        .lineTo(-5, 18)
        .stroke({ width: 1.5, color: 0x7dd3fc, alpha: 0.65 });
      d._rx = (i * 19 % 100) / 100;
      d._ry = (i * 31 % 100) / 100;
      d._speed = 380 + (i % 5) * 75;
      rainLayer.addChild(d);
      return d;
    });

    const ripples = Array.from({ length: 10 }, (_, i) => {
      const r = new Graphics()
        .ellipse(0, 0, 14, 5)
        .stroke({ width: 1.3, color: 0xbae6fd, alpha: 0.5 });
      r._life = (i / 10);
      r._rx = ((i * 29) % 90 + 5) / 100;
      r._ry = 0.65 + ((i * 17) % 30) / 100;
      rainLayer.addChild(r);
      return r;
    });

    let width = app.screen.width || 820;
    let height = app.screen.height || 520;

    function layout(w, h) {
      width = Math.max(100, w);
      height = Math.max(100, h);
      skyBg.clear().rect(0, 0, width, height).fill(current.sky);
      horizonBand.clear().rect(0, height * 0.62, width, height * 0.38).fill({ color: current.horizon, alpha: 0.55 });
      moon.position.set(width * 0.82, height * 0.16);
      stars.forEach((s) => s.position.set(s._rx * width, s._ry * height));
      clouds.forEach((c) => {
        if (c.x === 0) c.x = c._rx * width;
        c.y = c._ry * height;
      });
      drops.forEach((d) => {
        if (d.x === 0 && d.y === 0) {
          d.x = d._rx * width;
          d.y = d._ry * height;
        }
      });
      ripples.forEach((r) => r.position.set(r._rx * width, r._ry * height));
    }

    layout(width, height);
    app.renderer.on('resize', layout);
    resizeObserver = new ResizeObserver(() => app?.queueResize());
    resizeObserver.observe(containerEl);

    let elapsed = 0;
    function tick(deltaMS) {
      const dtSec = Math.min(0.05, deltaMS / 1000);
      elapsed += dtSec;
      const target = SLOT_THEMES[targetSlot] || SLOT_THEMES.sesi_1;
      const smooth = prefersReducedMotion ? 1 : Math.min(1, dtSec * 3.5);

      const prevSky = current.sky;
      current.sky = lerpColor(current.sky, target.sky, smooth);
      current.horizon = lerpColor(current.horizon, target.horizon, smooth);
      current.sunX = lerp(current.sunX, target.sunX, smooth);
      current.sunY = lerp(current.sunY, target.sunY, smooth);
      current.cloudAlpha = lerp(current.cloudAlpha, target.cloudAlpha, smooth);
      current.nightAlpha = lerp(current.nightAlpha, target.nightAlpha, smooth);
      current.rainAlpha = lerp(current.rainAlpha, isRaining ? 1 : 0, smooth);

      if (current.sky !== prevSky) {
        skyBg.clear().rect(0, 0, width, height).fill(current.sky);
        horizonBand.clear().rect(0, height * 0.62, width, height * 0.38).fill({ color: current.horizon, alpha: 0.55 });
      }

      sunGroup.position.set(current.sunX * width, current.sunY * height);
      sunGroup.alpha = 1 - current.nightAlpha;
      sunCore.tint = target.sunColor;
      sunGlow.tint = target.sunColor;

      nightGroup.alpha = current.nightAlpha;
      if (!prefersReducedMotion && current.nightAlpha > 0.05) {
        stars.forEach((s) => {
          s.alpha = 0.35 + 0.65 * (0.5 + 0.5 * Math.sin(elapsed * 2.2 + s._phase));
        });
      }

      cloudLayer.alpha = current.cloudAlpha;
      clouds.forEach((c) => {
        c.tint = target.cloudColor;
        if (!prefersReducedMotion) {
          c.x += c._speed * dtSec;
          if (c.x > width + 40) c.x = -130;
        }
      });

      rainLayer.alpha = current.rainAlpha;
      rainLayer.visible = current.rainAlpha > 0.02;
      if (rainLayer.visible && !prefersReducedMotion) {
        drops.forEach((d) => {
          d.x -= (d._speed * 0.28) * dtSec;
          d.y += d._speed * dtSec;
          if (d.y > height + 20) {
            d.y = -24;
            d.x = Math.random() * (width + 80);
          }
        });
        ripples.forEach((r) => {
          r._life += dtSec * 1.4;
          if (r._life >= 1) {
            r._life = 0;
            r.x = (0.08 + Math.random() * 0.84) * width;
            r.y = (0.58 + Math.random() * 0.36) * height;
          }
          r.scale.set(0.4 + r._life * 1.1);
          r.alpha = (1 - r._life) * 0.55;
        });
      }
    }

    if (prefersReducedMotion) {
      app.stop();
      tick(16);
      app.render();
    } else {
      app.ticker.add((t) => tick(t.deltaMS));
    }
  }

  const initPromise = init();

  return {
    setState({ timeSlot, raining }) {
      if (timeSlot) targetSlot = timeSlot;
      isRaining = Boolean(raining);
      if (prefersReducedMotion && app) {
        app.render();
      }
    },
    destroy() {
      destroyed = true;
      resizeObserver?.disconnect();
      initPromise.then(() => {
        app?.destroy({ removeView: true, releaseGlobalResources: false }, { children: true });
        app = null;
      });
    },
  };
}
