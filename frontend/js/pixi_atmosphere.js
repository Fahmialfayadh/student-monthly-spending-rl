/**
 * PixiJS v8 Top-Down Living World Renderer for the Simulation stage.
 *
 * Syncs 1:1 with the spatial graph camera (viewBox) to render:
 *  - Seamless camera-locked top-down cartographic street/parcel grid (day & night tiles)
 *  - Procedural neighborhood rooftops, campus parks, urban plazas & swaying trees around locations
 *  - Dynamic directional cast shadows shifting across morning / day / evening / night
 *  - Moving top-down ambient traffic & pedestrians along the exact road Bézier curves (with night headlights)
 *  - Flowing directional pulses along the agent's latest traversed route
 *  - Warm additive streetlights & building window halos blooming at dusk & night
 *  - Drifting ground-level cloud shadows in daytime and top-down rain streaks + puddle ripples when raining
 */

const PIXI_CDN_URL = 'https://cdn.jsdelivr.net/npm/pixi.js@8.6.6/dist/pixi.min.mjs';

const SLOT_THEMES = {
  pagi_awal: {
    bg: 0xf1e6cf,
    dayTileTint: 0xfbf0da,
    nightMix: 0.0,
    lightMix: 0.12,
    shadowX: -12,
    shadowY: 5,
    shadowAlpha: 0.22,
    cloudShadowAlpha: 0.055,
    washColor: 0xffd394,
    washAlpha: 0.16,
    washDir: 'east',
    treeTint: 0x6fb37a,
    roofTint: 0xe6d4bc,
    parkTint: 0xcbe4be,
  },
  sesi_1: {
    bg: 0xeaf0f5,
    dayTileTint: 0xf6f9fc,
    nightMix: 0.0,
    lightMix: 0.0,
    shadowX: -4,
    shadowY: 6,
    shadowAlpha: 0.16,
    cloudShadowAlpha: 0.065,
    washColor: 0xffffff,
    washAlpha: 0.0,
    washDir: 'none',
    treeTint: 0x5ca874,
    roofTint: 0xdbe3ec,
    parkTint: 0xc7e6ce,
  },
  sesi_2: {
    bg: 0xe8eff5,
    dayTileTint: 0xf5f9fc,
    nightMix: 0.0,
    lightMix: 0.0,
    shadowX: 3,
    shadowY: 5,
    shadowAlpha: 0.15,
    cloudShadowAlpha: 0.07,
    washColor: 0xfff8e6,
    washAlpha: 0.04,
    washDir: 'none',
    treeTint: 0x56a36e,
    roofTint: 0xd8e1eb,
    parkTint: 0xc4e4cc,
  },
  sesi_3: {
    bg: 0xebd3b9,
    dayTileTint: 0xf7dfc6,
    nightMix: 0.18,
    lightMix: 0.45,
    shadowX: 13,
    shadowY: 6,
    shadowAlpha: 0.24,
    cloudShadowAlpha: 0.05,
    washColor: 0xff9a52,
    washAlpha: 0.20,
    washDir: 'west',
    treeTint: 0x6b945e,
    roofTint: 0xd9bca6,
    parkTint: 0xc8cfa8,
  },
  malam: {
    bg: 0x141b2d,
    dayTileTint: 0x26314a,
    nightMix: 1.0,
    lightMix: 1.0,
    shadowX: 2,
    shadowY: 4,
    shadowAlpha: 0.08,
    cloudShadowAlpha: 0.0,
    washColor: 0x1c2c52,
    washAlpha: 0.18,
    washDir: 'night',
    treeTint: 0x23423d,
    roofTint: 0x253048,
    parkTint: 0x1b2f34,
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
  return (Math.round(lerp(r1, r2, t)) << 16)
    | (Math.round(lerp(g1, g2, t)) << 8)
    | Math.round(lerp(b1, b2, t));
}

function hash01(seed) {
  const x = Math.sin(seed * 127.1 + 311.7) * 43758.5453123;
  return x - Math.floor(x);
}

function quadPoint(p1, cx, cy, p2, t) {
  const mt = 1 - t;
  return {
    x: mt * mt * p1.x + 2 * mt * t * cx + t * t * p2.x,
    y: mt * mt * p1.y + 2 * mt * t * cy + t * t * p2.y,
  };
}

function quadTangentAngle(p1, cx, cy, p2, t) {
  const dx = 2 * (1 - t) * (cx - p1.x) + 2 * t * (p2.x - cx);
  const dy = 2 * (1 - t) * (cy - p1.y) + 2 * t * (p2.y - cy);
  return Math.atan2(dy, dx);
}

function distToSegment(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len2 = dx * dx + dy * dy || 1;
  const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / len2));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

export function createPixiAtmosphere(containerEl) {
  let app = null;
  let PIXI = null;
  let resizeObserver = null;
  let destroyed = false;

  let targetSlot = 'sesi_1';
  let isRaining = false;
  let activeWorldConfig = null;
  let worldSignature = '';
  let highlightedEdgesSet = new Set();
  let cameraView = { x: 0, y: 0, w: 820, h: 520 };
  let cameraScaleS = 1;

  const prefersReducedMotion = typeof window !== 'undefined'
    && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

  const current = {
    bg: SLOT_THEMES.sesi_1.bg,
    dayTileTint: SLOT_THEMES.sesi_1.dayTileTint,
    nightMix: 0,
    lightMix: 0,
    shadowX: SLOT_THEMES.sesi_1.shadowX,
    shadowY: SLOT_THEMES.sesi_1.shadowY,
    shadowAlpha: SLOT_THEMES.sesi_1.shadowAlpha,
    cloudShadowAlpha: SLOT_THEMES.sesi_1.cloudShadowAlpha,
    washColor: SLOT_THEMES.sesi_1.washColor,
    washAlpha: 0,
    treeTint: SLOT_THEMES.sesi_1.treeTint,
    roofTint: SLOT_THEMES.sesi_1.roofTint,
    parkTint: SLOT_THEMES.sesi_1.parkTint,
    rainMix: 0,
  };

  // Scene references populated after async init
  let bgBaseGraphics = null;
  let dayTiling = null;
  let nightTiling = null;
  let worldContainer = null;
  let districtLayer = null;
  let roadBedLayer = null;
  let worldShadowLayer = null;
  let rooftopLayer = null;
  let treeCanopyLayer = null;
  let nightWindowLayer = null;
  let trafficLayer = null;
  let routePulseLayer = null;
  let nightLightsLayer = null;
  let cloudShadowLayer = null;
  let lightWashLayer = null;
  let rainOverlayLayer = null;

  // Shared baked textures
  let glowTex = null;
  let headlightTex = null;
  let cloudShadowTex = null;
  let raindropTex = null;
  let rippleTex = null;
  let dayTileTex = null;
  let nightTileTex = null;

  // Animated entity pools
  let swayingTrees = [];
  let districtParks = [];
  let neighborRoofs = [];
  let roadBedPaths = [];
  let trafficAgents = [];
  let routePulses = [];
  let streetLights = [];
  let cloudShadows = [];
  let raindrops = [];
  let ripples = [];
  let rainDimBg = null;
  let washEastSprite = null;
  let washWestSprite = null;
  let washNightSprite = null;

  let width = 820;
  let height = 520;

  function bakeCartographicTile(isNight) {
    const { Graphics, Rectangle } = PIXI;
    const TILE = 256;
    const g = new Graphics();

    const baseFill = isNight ? 0x151e30 : 0xf4f7fa;
    const blockA = isNight ? 0x1a253b : 0xedf2f6;
    const blockB = isNight ? 0x182236 : 0xf1f5f9;
    const streetMinor = isNight ? 0x101727 : 0xfdfefe;
    const streetMajor = isNight ? 0x0d1320 : 0xffffff;
    const parcelLine = isNight ? 0x243350 : 0xdde5ee;
    const lotFootprint = isNight ? 0x1f2c45 : 0xe4ebf2;

    g.rect(0, 0, TILE, TILE).fill(baseFill);

    // Finer 4x4 neighborhood block grid (64u blocks) for crisp cartographic scale
    for (let r = 0; r < 4; r += 1) {
      for (let c = 0; c < 4; c += 1) {
        const bx = c * 64 + 4;
        const by = r * 64 + 4;
        const bw = 56;
        const bh = 56;
        const col = (r + c) % 2 === 0 ? blockA : blockB;
        g.roundRect(bx, by, bw, bh, 4).fill(col);
        g.roundRect(bx, by, bw, bh, 4).stroke({ width: 0.75, color: parcelLine, alpha: 0.5 });

        // Subtle miniature parcel footprints inside each block
        const seed = r * 11 + c * 7;
        const pad = 6;
        if (seed % 3 === 0) {
          g.roundRect(bx + pad, by + pad, 20, 16, 2).fill({ color: lotFootprint, alpha: isNight ? 0.55 : 0.68 });
          g.roundRect(bx + 30, by + pad, 18, 22, 2).fill({ color: lotFootprint, alpha: isNight ? 0.5 : 0.62 });
          g.roundRect(bx + pad, by + 28, 26, 20, 2).fill({ color: lotFootprint, alpha: isNight ? 0.5 : 0.62 });
        } else if (seed % 3 === 1) {
          g.roundRect(bx + pad, by + pad, 42, 16, 2).fill({ color: lotFootprint, alpha: isNight ? 0.52 : 0.64 });
          g.roundRect(bx + pad, by + 28, 18, 20, 2).fill({ color: lotFootprint, alpha: isNight ? 0.5 : 0.6 });
          g.roundRect(bx + 28, by + 28, 20, 20, 2).fill({ color: lotFootprint, alpha: isNight ? 0.55 : 0.66 });
        } else {
          g.roundRect(bx + pad, by + pad, 18, 42, 2).fill({ color: lotFootprint, alpha: isNight ? 0.5 : 0.6 });
          g.roundRect(bx + 29, by + pad, 19, 18, 2).fill({ color: lotFootprint, alpha: isNight ? 0.55 : 0.66 });
          g.roundRect(bx + 29, by + 30, 19, 18, 2).fill({ color: lotFootprint, alpha: isNight ? 0.48 : 0.58 });
        }
      }
    }

    // Secondary neighborhood streets (at 64, 128, 192) & primary avenues (at 0)
    for (const pos of [64, 128, 192]) {
      g.rect(0, pos - 2, TILE, 4).fill(streetMinor);
      g.rect(pos - 2, 0, 4, TILE).fill(streetMinor);
    }
    g.rect(0, 0, TILE, 6).fill(streetMajor);
    g.rect(0, 0, 6, TILE).fill(streetMajor);

    // Subtle avenue dashed centerlines
    for (let d = 10; d < TILE; d += 18) {
      g.moveTo(d, 3).lineTo(d + 7, 3).stroke({ width: 0.9, color: parcelLine, alpha: 0.5 });
      g.moveTo(3, d).lineTo(3, d + 7).stroke({ width: 0.9, color: parcelLine, alpha: 0.5 });
    }

    const tex = app.renderer.generateTexture({ target: g, frame: new Rectangle(0, 0, TILE, TILE) });
    g.destroy();
    return tex;
  }

  function bakeRadialGlowTexture(size, innerColor, outerColor) {
    const { Graphics, FillGradient, Rectangle } = PIXI;
    const r = size / 2;
    const grad = new FillGradient({
      type: 'radial',
      center: { x: r, y: r },
      innerRadius: 0,
      outerCenter: { x: r, y: r },
      outerRadius: r,
      textureSpace: 'global',
      colorStops: [
        { offset: 0, color: innerColor },
        { offset: 0.45, color: outerColor },
        { offset: 1, color: 'rgba(0,0,0,0)' },
      ],
    });
    const g = new Graphics().circle(r, r, r).fill(grad);
    const tex = app.renderer.generateTexture({ target: g, frame: new Rectangle(0, 0, size, size) });
    g.destroy();
    return tex;
  }

  function bakeHeadlightTexture() {
    const { Graphics, FillGradient, Rectangle } = PIXI;
    const w = 48;
    const h = 28;
    const grad = new FillGradient({
      start: { x: 0, y: h / 2 },
      end: { x: w, y: h / 2 },
      textureSpace: 'global',
      colorStops: [
        { offset: 0, color: 'rgba(255, 244, 200, 0.9)' },
        { offset: 0.55, color: 'rgba(255, 224, 150, 0.35)' },
        { offset: 1, color: 'rgba(255, 220, 140, 0)' },
      ],
    });
    const g = new Graphics()
      .moveTo(0, h / 2 - 2)
      .lineTo(w, 2)
      .lineTo(w, h - 2)
      .lineTo(0, h / 2 + 2)
      .closePath()
      .fill(grad);
    const tex = app.renderer.generateTexture({ target: g, frame: new Rectangle(0, 0, w, h) });
    g.destroy();
    return tex;
  }

  function bakeDirectionalWashTexture(dir) {
    const { Graphics, FillGradient, Rectangle } = PIXI;
    const size = 256;
    let start = { x: 0, y: 0 };
    let end = { x: size, y: 0 };
    let stops = [
      { offset: 0, color: 'rgba(255,255,255,0)' },
      { offset: 1, color: 'rgba(255,255,255,0.85)' },
    ];
    if (dir === 'west') {
      stops = [
        { offset: 0, color: 'rgba(255,255,255,0.85)' },
        { offset: 0.65, color: 'rgba(255,255,255,0.18)' },
        { offset: 1, color: 'rgba(255,255,255,0)' },
      ];
    } else if (dir === 'east') {
      stops = [
        { offset: 0, color: 'rgba(255,255,255,0)' },
        { offset: 0.35, color: 'rgba(255,255,255,0.18)' },
        { offset: 1, color: 'rgba(255,255,255,0.85)' },
      ];
    } else {
      // subtle cool ambient vignette at night
      const grad = new FillGradient({
        type: 'radial',
        center: { x: size / 2, y: size / 2 },
        innerRadius: size * 0.15,
        outerCenter: { x: size / 2, y: size / 2 },
        outerRadius: size * 0.72,
        textureSpace: 'global',
        colorStops: [
          { offset: 0, color: 'rgba(255,255,255,0)' },
          { offset: 1, color: 'rgba(255,255,255,0.85)' },
        ],
      });
      const g = new Graphics().rect(0, 0, size, size).fill(grad);
      const tex = app.renderer.generateTexture({ target: g, frame: new Rectangle(0, 0, size, size) });
      g.destroy();
      return tex;
    }
    const grad = new FillGradient({ start, end, textureSpace: 'global', colorStops: stops });
    const g = new Graphics().rect(0, 0, size, size).fill(grad);
    const tex = app.renderer.generateTexture({ target: g, frame: new Rectangle(0, 0, size, size) });
    g.destroy();
    return tex;
  }

  function bakeSimpleTextures() {
    const { Graphics, Rectangle } = PIXI;
    dayTileTex = bakeCartographicTile(false);
    nightTileTex = bakeCartographicTile(true);

    glowTex = bakeRadialGlowTexture(96, 'rgba(255, 214, 130, 0.95)', 'rgba(255, 178, 72, 0.38)');
    headlightTex = bakeHeadlightTexture();
    cloudShadowTex = bakeRadialGlowTexture(180, 'rgba(15, 23, 42, 0.78)', 'rgba(15, 23, 42, 0.25)');

    const rg = new Graphics()
      .moveTo(7, 0)
      .lineTo(0, 22)
      .stroke({ width: 1.5, color: 0xbfe4ff, alpha: 0.85, cap: 'round' });
    raindropTex = app.renderer.generateTexture({ target: rg, frame: new Rectangle(0, 0, 10, 24) });
    rg.destroy();

    const pg = new Graphics()
      .circle(16, 16, 13)
      .stroke({ width: 1.6, color: 0xd0ecff, alpha: 0.8 });
    rippleTex = app.renderer.generateTexture({ target: pg, frame: new Rectangle(0, 0, 32, 32) });
    pg.destroy();
  }

  function syncCameraTransform() {
    if (!app || !worldContainer) return;
    const vw = Math.max(10, cameraView.w || width);
    const scale = width / vw;
    worldContainer.scale.set(scale);
    worldContainer.position.set(-cameraView.x * scale, -cameraView.y * scale);

    if (dayTiling && nightTiling) {
      dayTiling.tileScale.set(scale);
      dayTiling.tilePosition.set(-cameraView.x * scale, -cameraView.y * scale);
      nightTiling.tileScale.set(scale);
      nightTiling.tilePosition.set(-cameraView.x * scale, -cameraView.y * scale);
    }
  }

  function clearContainer(c) {
    if (!c) return;
    const removed = c.removeChildren();
    for (const child of removed) {
      child.destroy({ children: true, texture: false, textureSource: false });
    }
  }

  function computeWorldEdges(worldConfig) {
    const nodes = worldConfig?.world_graph?.locations || [];
    const edges = worldConfig?.world_graph?.edges || [];
    const nodeMap = new Map(nodes.map((n) => [n.id, n]));
    const pairCounts = new Map();
    const out = [];

    for (const edge of edges) {
      const src = nodeMap.get(edge.source);
      const dst = nodeMap.get(edge.target);
      if (!src?.ui_position || !dst?.ui_position || edge.source === edge.target) continue;

      const key = [edge.source, edge.target].sort().join('::');
      const idx = pairCounts.get(key) || 0;
      pairCounts.set(key, idx + 1);
      const offset = idx === 0 ? 0 : (idx % 2 === 1 ? 1 : -1) * Math.ceil(idx / 2) * (24 * cameraScaleS);

      const p1 = src.ui_position;
      const p2 = dst.ui_position;
      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;
      const len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len;
      const ny = dx / len;
      const cx = (p1.x + p2.x) / 2 + nx * offset;
      const cy = (p1.y + p2.y) / 2 + ny * offset;

      out.push({ edge, p1, p2, cx, cy, len });
    }
    return { nodes, edges: out };
  }

  function rebuildWorldGeometry() {
    if (!app || !PIXI || !activeWorldConfig?.world_graph) return;
    const { Container, Graphics, Sprite } = PIXI;

    clearContainer(districtLayer);
    clearContainer(roadBedLayer);
    clearContainer(worldShadowLayer);
    clearContainer(rooftopLayer);
    clearContainer(treeCanopyLayer);
    clearContainer(nightWindowLayer);
    clearContainer(trafficLayer);
    clearContainer(routePulseLayer);
    clearContainer(nightLightsLayer);

    swayingTrees = [];
    districtParks = [];
    neighborRoofs = [];
    roadBedPaths = [];
    trafficAgents = [];
    routePulses = [];
    streetLights = [];

    const { nodes, edges } = computeWorldEdges(activeWorldConfig);
    if (nodes.length === 0) return;

    const isClearOfNodesAndRoads = (x, y, minNodeDist = 52, minRoadDist = 26) => {
      for (const n of nodes) {
        if (Math.hypot(x - n.ui_position.x, y - n.ui_position.y) < minNodeDist) return false;
      }
      for (const e of edges) {
        if (distToSegment(x, y, e.p1.x, e.p1.y, e.p2.x, e.p2.y) < minRoadDist) return false;
      }
      return true;
    };

    const addTree = (x, y, r, seed) => {
      // Organic 3-lobe canopy shadow + foliage
      const a1 = hash01(seed + 1) * Math.PI * 2;
      const lx1 = Math.cos(a1) * r * 0.42;
      const ly1 = Math.sin(a1) * r * 0.42;
      const lx2 = Math.cos(a1 + 2.2) * r * 0.38;
      const ly2 = Math.sin(a1 + 2.2) * r * 0.38;

      const shadow = new Graphics()
        .circle(x, y, r * 0.92)
        .circle(x + lx1, y + ly1, r * 0.68)
        .circle(x + lx2, y + ly2, r * 0.62)
        .fill(0x0f172a);
      worldShadowLayer.addChild(shadow);

      const tree = new Container();
      tree.position.set(x, y);
      const canopy = new Graphics()
        .circle(0, 0, r * 0.88)
        .circle(lx1, ly1, r * 0.66)
        .circle(lx2, ly2, r * 0.60)
        .fill(0xffffff)
        .circle(-r * 0.18, -r * 0.18, r * 0.46)
        .fill({ color: 0xffffff, alpha: 0.24 });
      canopy.tint = current.treeTint;
      tree.addChild(canopy);
      treeCanopyLayer.addChild(tree);
      swayingTrees.push({
        container: tree,
        canopy,
        baseX: x,
        baseY: y,
        phase: hash01(seed) * Math.PI * 2,
        amp: 0.75 + hash01(seed + 9) * 0.85,
      });
    };

    const ROOF_ACCENT_VARIANTS = [0xffffff, 0xf6ece0, 0xeef2f7, 0xf3e4d8];
    const addNeighborBuilding = (x, y, w, h, rot, seed) => {
      const sh = new Graphics()
        .rotateTransform(rot)
        .translateTransform(x, y)
        .roundRect(-w / 2, -h / 2, w, h, 3)
        .fill(0x0f172a);
      worldShadowLayer.addChild(sh);

      const roof = new Graphics()
        .rotateTransform(rot)
        .translateTransform(x, y)
        .roundRect(-w / 2, -h / 2, w, h, 3)
        .fill(0xffffff)
        .roundRect(-w / 2, -h / 2, w, h, 3)
        .stroke({ width: 0.9, color: 0x0f172a, alpha: 0.16 })
        .moveTo(-w / 2 + 2.5, 0)
        .lineTo(w / 2 - 2.5, 0)
        .stroke({ width: 1.2, color: 0x0f172a, alpha: 0.18 });
      const variant = ROOF_ACCENT_VARIANTS[Math.floor(hash01(seed + 13) * ROOF_ACCENT_VARIANTS.length)];
      roof.tint = lerpColor(current.roofTint, variant, 0.22);
      rooftopLayer.addChild(roof);
      neighborRoofs.push(roof);

      // Tiny warm window glow on some neighboring roofs at night
      if (hash01(seed + 4) > 0.35) {
        const win = new Graphics()
          .circle(x + (hash01(seed + 7) - 0.5) * w * 0.4, y + (hash01(seed + 11) - 0.5) * h * 0.4, 2.2)
          .fill(0xffd27d);
        nightWindowLayer.addChild(win);
      }
    };

    // 1. District parks, plazas, landmark cast shadows, neighbor rooftops & trees around each node
    nodes.forEach((node, nIdx) => {
      const { x, y } = node.ui_position;

      // Ground district pad (organic park lawn for campus, warm courtyard plaza for others)
      const isCampus = node.zone === 'campus';
      const padW = isCampus ? 168 : 122;
      const padH = isCampus ? 128 : 96;
      const pad = new Graphics()
        .roundRect(x - padW / 2, y - padH / 2, padW, padH, isCampus ? 32 : 20)
        .fill({ color: 0xffffff, alpha: isCampus ? 0.85 : 0.48 });
      pad.tint = isCampus ? current.parkTint : current.roofTint;
      districtLayer.addChild(pad);
      if (isCampus) districtParks.push(pad);
      else neighborRoofs.push(pad);

      // Directional shadow plinth beneath the SVG landmark card
      const landmarkShadow = new Graphics()
        .roundRect(x - 28, y - 24, 56, 48, 12)
        .fill(0x0f172a);
      worldShadowLayer.addChild(landmarkShadow);

      // Warm landmark ground light pool at night
      const lmGlow = new Sprite(glowTex);
      lmGlow.anchor.set(0.5);
      lmGlow.position.set(x, y);
      lmGlow.scale.set(isCampus ? 2.45 : 2.05);
      lmGlow.blendMode = 'add';
      lmGlow.tint = node.zone === 'third_place' ? 0xffb35c : (isCampus ? 0xffe49e : 0xffca7a);
      nightLightsLayer.addChild(lmGlow);
      streetLights.push({ sprite: lmGlow, baseAlpha: 0.90, phase: nIdx * 1.1 });

      // Cluster contextual world props around each node (strictly outside roads/node)
      const propCount = isCampus ? 10 : 8;
      for (let i = 0; i < propCount; i += 1) {
        const seed = nIdx * 101 + i * 17;
        const angle = (i / propCount) * Math.PI * 2 + hash01(seed) * 0.55;
        const radius = (isCampus ? 64 : 58) + hash01(seed + 1) * 44;
        const px = x + Math.cos(angle) * radius;
        const py = y + Math.sin(angle) * radius;
        if (!isClearOfNodesAndRoads(px, py, 50, 24)) continue;

        if (isCampus || hash01(seed + 2) > 0.52) {
          addTree(px, py, 8 + hash01(seed + 3) * 6, seed);
        } else {
          const bw = 18 + hash01(seed + 5) * 14;
          const bh = 12 + hash01(seed + 6) * 10;
          const rot = (hash01(seed + 8) > 0.5 ? 0 : Math.PI / 2) + (hash01(seed + 9) - 0.5) * 0.2;
          addNeighborBuilding(px, py, bw, bh, rot, seed);
        }
      }
    });

    // 2. Ambient park groves & neighborhood clusters in outer world margins
    const xs = nodes.map((n) => n.ui_position.x);
    const ys = nodes.map((n) => n.ui_position.y);
    const minX = Math.min(...xs) - 180;
    const maxX = Math.max(...xs) + 180;
    const minY = Math.min(...ys) - 150;
    const maxY = Math.max(...ys) + 150;

    for (let i = 0; i < 24; i += 1) {
      const seed = 700 + i * 29;
      const gx = lerp(minX, maxX, hash01(seed));
      const gy = lerp(minY, maxY, hash01(seed + 1));
      if (!isClearOfNodesAndRoads(gx, gy, 76, 36)) continue;

      if (i % 3 === 0) {
        const grove = new Graphics()
          .ellipse(gx, gy, 32 + hash01(seed + 2) * 24, 24 + hash01(seed + 3) * 18)
          .fill({ color: 0xffffff, alpha: 0.72 });
        grove.tint = current.parkTint;
        districtLayer.addChild(grove);
        districtParks.push(grove);
        addTree(gx - 8, gy - 4, 10, seed + 4);
        addTree(gx + 10, gy + 5, 8.5, seed + 5);
      } else {
        addNeighborBuilding(
          gx,
          gy,
          20 + hash01(seed + 6) * 14,
          13 + hash01(seed + 7) * 9,
          hash01(seed + 8) > 0.5 ? 0 : Math.PI / 2,
          seed,
        );
      }
    }

    // 3. Roadbeds + Streetlights + Moving Top-Down Ambient Traffic + Active Route Pulses along edges
    edges.forEach((e, eIdx) => {
      const isWalk = e.edge.mode === 'walk';
      const isTransit = e.edge.mode === 'public_transit';

      // Stylized top-down road corridor drawn BELOW trafficLayer so vehicles drive cleanly ON the road
      const curb = new Graphics()
        .moveTo(e.p1.x, e.p1.y)
        .quadraticCurveTo(e.cx, e.cy, e.p2.x, e.p2.y)
        .stroke({ width: isWalk ? 9 : 14.5, color: 0x0f172a, alpha: 0.14, cap: 'round' });
      const surface = new Graphics()
        .moveTo(e.p1.x, e.p1.y)
        .quadraticCurveTo(e.cx, e.cy, e.p2.x, e.p2.y)
        .stroke({ width: isWalk ? 7 : 12, color: 0xffffff, alpha: 0.94, cap: 'round' });
      roadBedLayer.addChild(curb, surface);
      roadBedPaths.push({ surface, isWalk });

      // Place warm streetlamps evenly along road curves
      const lampCount = Math.max(2, Math.min(5, Math.floor(e.len / 75)));
      for (let i = 1; i <= lampCount; i += 1) {
        const t = i / (lampCount + 1);
        const pt = quadPoint(e.p1, e.cx, e.cy, e.p2, t);
        const lamp = new Sprite(glowTex);
        lamp.anchor.set(0.5);
        lamp.position.set(pt.x, pt.y);
        lamp.scale.set(isWalk ? 0.85 : 1.15);
        lamp.blendMode = 'add';
        lamp.tint = 0xffbe63;
        nightLightsLayer.addChild(lamp);
        streetLights.push({ sprite: lamp, baseAlpha: 0.76, phase: eIdx * 0.7 + i * 0.9 });
      }

      // Spawn ambient top-down vehicles / pedestrians gliding smoothly along each road
      const agentCount = isWalk ? 2 : 3;
      for (let k = 0; k < agentCount; k += 1) {
        const dir = (e.edge.bidirectional !== false && k % 2 === 1) ? -1 : 1;
        const unit = new Container();

        // Forward headlight beam for vehicles (illuminates smoothly at dusk/night)
        let beam = null;
        if (!isWalk) {
          beam = new Sprite(headlightTex);
          beam.anchor.set(0, 0.5);
          beam.position.set(4, 0);
          beam.scale.set(0.75, 0.65);
          beam.blendMode = 'add';
          beam.alpha = 0;
          unit.addChild(beam);
        }

        const body = new Graphics();
        if (isWalk) {
          body.circle(0, 0, 2.6).fill(0x64748b);
        } else if (isTransit) {
          body.roundRect(-6.5, -3.2, 13, 6.4, 2.2).fill(0x3b82f6).stroke({ width: 1, color: 0xffffff, alpha: 0.8 });
        } else {
          const scooterCol = k % 2 === 0 ? 0x10b981 : 0x475569;
          body.roundRect(-4.2, -2.3, 8.4, 4.6, 2).fill(scooterCol).stroke({ width: 0.9, color: 0xffffff, alpha: 0.85 });
        }
        unit.addChild(body);
        trafficLayer.addChild(unit);

        trafficAgents.push({
          unit,
          beam,
          edge: e,
          dir,
          t: (k / agentCount + hash01(eIdx * 31 + k) * 0.25) % 1,
          speed: (isWalk ? 20 : isTransit ? 48 : 66) / Math.max(80, e.len),
        });
      }

      // Active traversed route pulse markers (shown when edge is in highlightedEdgesSet)
      for (let p = 0; p < 3; p += 1) {
        const pulse = new Graphics()
          .circle(0, 0, 4.2)
          .fill(0x38bdf8)
          .circle(0, 0, 7.5)
          .fill({ color: 0x38bdf8, alpha: 0.28 });
        pulse.visible = false;
        routePulseLayer.addChild(pulse);
        routePulses.push({
          graphic: pulse,
          edge: e,
          edgeId: e.edge.id,
          t: p / 3,
          speed: 0.55,
        });
      }
    });
  }

  function layout(w, h) {
    width = Math.max(100, w);
    height = Math.max(100, h);

    if (bgBaseGraphics) {
      bgBaseGraphics.clear().rect(0, 0, width, height).fill(current.bg);
    }
    if (dayTiling && nightTiling) {
      dayTiling.width = width;
      dayTiling.height = height;
      nightTiling.width = width;
      nightTiling.height = height;
    }
    if (washEastSprite && washWestSprite && washNightSprite) {
      washEastSprite.width = width;
      washEastSprite.height = height;
      washWestSprite.width = width;
      washWestSprite.height = height;
      washNightSprite.width = width;
      washNightSprite.height = height;
    }
    if (rainDimBg) {
      rainDimBg.clear().rect(0, 0, width, height).fill({ color: 0x334155, alpha: 0.16 });
    }
    cloudShadows.forEach((cs, idx) => {
      if (cs.x === 0 && cs.y === 0) {
        cs.x = (idx / cloudShadows.length) * width;
        cs.y = ((idx * 0.37) % 1) * height;
      }
    });
    raindrops.forEach((rd, idx) => {
      if (rd.x === 0 && rd.y === 0) {
        rd.x = hash01(idx * 13) * width;
        rd.y = hash01(idx * 23) * height;
      }
    });
    syncCameraTransform();
  }

  async function init() {
    if (!containerEl || destroyed) return;
    try {
      PIXI = await import(PIXI_CDN_URL);
    } catch {
      return;
    }
    if (destroyed) return;

    const { Application, Container, Graphics, Sprite, TilingSprite } = PIXI;
    app = new Application();
    await app.init({
      resizeTo: containerEl,
      backgroundAlpha: 1,
      background: SLOT_THEMES.sesi_1.bg,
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

    bakeSimpleTextures();

    width = Math.max(100, app.screen.width || containerEl.clientWidth || 820);
    height = Math.max(100, app.screen.height || containerEl.clientHeight || 520);

    // 1. Base & Camera-Synced Top-Down Cartographic Tiling Grid
    bgBaseGraphics = new Graphics().rect(0, 0, width, height).fill(current.bg);
    dayTiling = new TilingSprite({ texture: dayTileTex, width, height });
    nightTiling = new TilingSprite({ texture: nightTileTex, width, height });
    nightTiling.alpha = 0;
    app.stage.addChild(bgBaseGraphics, dayTiling, nightTiling);

    // 2. World-Space Container (1:1 locked to SVG map camera)
    worldContainer = new Container();
    districtLayer = new Container();
    roadBedLayer = new Container();
    worldShadowLayer = new Container();
    rooftopLayer = new Container();
    treeCanopyLayer = new Container();
    nightWindowLayer = new Container();
    trafficLayer = new Container();
    routePulseLayer = new Container();
    nightLightsLayer = new Container();
    worldContainer.addChild(
      districtLayer,
      roadBedLayer,
      worldShadowLayer,
      rooftopLayer,
      treeCanopyLayer,
      nightWindowLayer,
      trafficLayer,
      routePulseLayer,
      nightLightsLayer,
    );
    app.stage.addChild(worldContainer);

    // 3. Drifting Top-Down Ground Cloud Shadows (NOT sky clouds!)
    cloudShadowLayer = new Container();
    cloudShadows = Array.from({ length: 5 }, (_, i) => {
      const sp = new Sprite(cloudShadowTex);
      sp.anchor.set(0.5);
      sp.scale.set(2.2 + (i % 3) * 0.9, 1.4 + (i % 2) * 0.65);
      sp.rotation = -0.25 + (i % 3) * 0.14;
      sp._vx = 14 + (i % 3) * 6;
      sp._vy = 6 + (i % 2) * 4;
      sp.x = (i / 5) * width;
      sp.y = ((i * 0.37) % 1) * height;
      cloudShadowLayer.addChild(sp);
      return sp;
    });
    app.stage.addChild(cloudShadowLayer);

    // 4. Directional Time-of-Day Sunlight / Night Vignette Wash
    lightWashLayer = new Container();
    washEastSprite = new Sprite(bakeDirectionalWashTexture('east'));
    washWestSprite = new Sprite(bakeDirectionalWashTexture('west'));
    washNightSprite = new Sprite(bakeDirectionalWashTexture('night'));
    washEastSprite.alpha = 0;
    washWestSprite.alpha = 0;
    washNightSprite.alpha = 0;
    lightWashLayer.addChild(washEastSprite, washWestSprite, washNightSprite);
    app.stage.addChild(lightWashLayer);

    // 5. Top-Down Rain & Expanding Ground Puddle Ripples
    rainOverlayLayer = new Container();
    rainOverlayLayer.visible = false;
    rainDimBg = new Graphics().rect(0, 0, width, height).fill({ color: 0x334155, alpha: 0.16 });
    rainOverlayLayer.addChild(rainDimBg);

    raindrops = Array.from({ length: 105 }, (_, i) => {
      const rd = new Sprite(raindropTex);
      rd.x = hash01(i * 13) * width;
      rd.y = hash01(i * 23) * height;
      rd.scale.set(0.75 + hash01(i * 7) * 0.55);
      rd._speed = 460 + (i % 6) * 85;
      rainOverlayLayer.addChild(rd);
      return rd;
    });

    ripples = Array.from({ length: 18 }, (_, i) => {
      const rp = new Sprite(rippleTex);
      rp.anchor.set(0.5);
      rp.x = hash01(i * 41) * width;
      rp.y = hash01(i * 53) * height;
      rp._life = i / 18;
      rp._rate = 1.1 + hash01(i * 17) * 0.6;
      rainOverlayLayer.addChild(rp);
      return rp;
    });
    app.stage.addChild(rainOverlayLayer);

    if (activeWorldConfig) rebuildWorldGeometry();
    layout(width, height);

    app.renderer.on('resize', layout);
    resizeObserver = new ResizeObserver(() => app?.queueResize());
    resizeObserver.observe(containerEl);

    let elapsed = 0;
    function tick(deltaMS) {
      const dtSec = Math.min(0.05, deltaMS / 1000);
      elapsed += dtSec;

      const theme = SLOT_THEMES[targetSlot] || SLOT_THEMES.sesi_1;
      const smooth = prefersReducedMotion ? 1 : Math.min(1, dtSec * 3.8);

      const prevBg = current.bg;
      current.bg = lerpColor(current.bg, theme.bg, smooth);
      current.dayTileTint = lerpColor(current.dayTileTint, theme.dayTileTint, smooth);
      current.nightMix = lerp(current.nightMix, theme.nightMix, smooth);
      current.lightMix = lerp(current.lightMix, theme.lightMix, smooth);
      current.shadowX = lerp(current.shadowX, theme.shadowX, smooth);
      current.shadowY = lerp(current.shadowY, theme.shadowY, smooth);
      current.shadowAlpha = lerp(current.shadowAlpha, isRaining ? theme.shadowAlpha * 0.5 : theme.shadowAlpha, smooth);
      current.cloudShadowAlpha = lerp(current.cloudShadowAlpha, isRaining ? 0 : theme.cloudShadowAlpha, smooth);
      current.washColor = lerpColor(current.washColor, theme.washColor, smooth);
      current.washAlpha = lerp(current.washAlpha, theme.washAlpha, smooth);
      current.treeTint = lerpColor(current.treeTint, theme.treeTint, smooth);
      current.roofTint = lerpColor(current.roofTint, theme.roofTint, smooth);
      current.parkTint = lerpColor(current.parkTint, theme.parkTint, smooth);
      current.rainMix = lerp(current.rainMix, isRaining ? 1 : 0, smooth);

      if (current.bg !== prevBg) {
        bgBaseGraphics.clear().rect(0, 0, width, height).fill(current.bg);
      }

      // Seamless Day <-> Night top-down cartographic grid crossfade
      dayTiling.tint = current.dayTileTint;
      dayTiling.alpha = 1 - current.nightMix;
      nightTiling.alpha = current.nightMix;

      // Dynamic directional cast shadows (real sun movement without cartoon sun)
      worldShadowLayer.position.set(current.shadowX, current.shadowY);
      worldShadowLayer.alpha = current.shadowAlpha;

      // Update terrain/foliage/roof/road tones + gentle breeze sway on top-down trees
      for (const park of districtParks) park.tint = current.parkTint;
      for (const roof of neighborRoofs) roof.tint = current.roofTint;
      const roadDayCol = isRaining ? 0xdbe4ee : 0xfafcff;
      const roadNightCol = isRaining ? 0x1e2b42 : 0x26334c;
      const roadTint = lerpColor(roadDayCol, roadNightCol, current.nightMix);
      const walkTint = lerpColor(0xf1eadc, 0x293446, current.nightMix);
      for (const rb of roadBedPaths) {
        rb.surface.tint = rb.isWalk ? walkTint : roadTint;
      }

      const windFreq = isRaining ? 3.4 : 1.5;
      const windAmp = isRaining ? 1.8 : 1.0;
      for (const t of swayingTrees) {
        t.canopy.tint = current.treeTint;
        if (!prefersReducedMotion) {
          t.container.position.set(
            t.baseX + Math.sin(elapsed * windFreq + t.phase) * t.amp * windAmp,
            t.baseY + Math.cos(elapsed * windFreq * 0.7 + t.phase) * t.amp * 0.45 * windAmp,
          );
        }
      }

      // Warm window dots & glowing streetlights at dusk/night
      nightWindowLayer.alpha = current.lightMix;
      nightLightsLayer.visible = current.lightMix > 0.02;
      if (nightLightsLayer.visible) {
        for (const lamp of streetLights) {
          const breathe = prefersReducedMotion ? 1 : (0.94 + 0.06 * Math.sin(elapsed * 2.1 + lamp.phase));
          lamp.sprite.alpha = lamp.baseAlpha * current.lightMix * breathe;
        }
      }

      // Moving top-down traffic & pedestrians along exact Bézier roads
      for (const ta of trafficAgents) {
        if (!prefersReducedMotion) {
          ta.t += ta.speed * dtSec * ta.dir;
          if (ta.t > 1) ta.t -= 1;
          if (ta.t < 0) ta.t += 1;
        }
        const pt = quadPoint(ta.edge.p1, ta.edge.cx, ta.edge.cy, ta.edge.p2, ta.t);
        let angle = quadTangentAngle(ta.edge.p1, ta.edge.cx, ta.edge.cy, ta.edge.p2, ta.t);
        if (ta.dir < 0) angle += Math.PI;
        // Slight lane offset so opposite-direction vehicles don't overlap
        const laneOff = ta.dir * 2.2;
        ta.unit.position.set(
          pt.x - Math.sin(angle) * laneOff,
          pt.y + Math.cos(angle) * laneOff,
        );
        ta.unit.rotation = angle;
        if (ta.beam) {
          ta.beam.alpha = current.lightMix * 0.85;
        }
      }

      // Flowing route pulses along the agent's highlighted traversed edges
      for (const rp of routePulses) {
        const active = highlightedEdgesSet.has(rp.edgeId);
        rp.graphic.visible = active;
        if (!active) continue;
        if (!prefersReducedMotion) {
          rp.t = (rp.t + rp.speed * dtSec) % 1;
        }
        const pt = quadPoint(rp.edge.p1, rp.edge.cx, rp.edge.cy, rp.edge.p2, rp.t);
        rp.graphic.position.set(pt.x, pt.y);
      }

      // Drifting top-down ground cloud shadows
      cloudShadowLayer.visible = current.cloudShadowAlpha > 0.005;
      cloudShadowLayer.alpha = current.cloudShadowAlpha;
      if (cloudShadowLayer.visible && !prefersReducedMotion) {
        for (const cs of cloudShadows) {
          cs.x += cs._vx * dtSec;
          cs.y += cs._vy * dtSec;
          if (cs.x > width + 240) cs.x = -240;
          if (cs.y > height + 180) cs.y = -180;
        }
      }

      // Directional sunlight / dusk / night ambient wash
      washEastSprite.tint = current.washColor;
      washWestSprite.tint = current.washColor;
      washNightSprite.tint = current.washColor;
      washEastSprite.alpha = lerp(washEastSprite.alpha, theme.washDir === 'east' ? theme.washAlpha : 0, smooth);
      washWestSprite.alpha = lerp(washWestSprite.alpha, theme.washDir === 'west' ? theme.washAlpha : 0, smooth);
      washNightSprite.alpha = lerp(washNightSprite.alpha, theme.washDir === 'night' ? theme.washAlpha : 0, smooth);

      // Top-down rain streaks & ground puddle ripples
      rainOverlayLayer.visible = current.rainMix > 0.02;
      rainOverlayLayer.alpha = current.rainMix;
      if (rainOverlayLayer.visible && !prefersReducedMotion) {
        for (const rd of raindrops) {
          rd.x -= rd._speed * 0.30 * dtSec;
          rd.y += rd._speed * dtSec;
          if (rd.y > height + 30) {
            rd.y = -28;
            rd.x = Math.random() * (width + 120);
          }
        }
        for (const rp of ripples) {
          rp._life += dtSec * rp._rate;
          if (rp._life >= 1) {
            rp._life = 0;
            rp.x = Math.random() * width;
            rp.y = Math.random() * height;
          }
          rp.scale.set(0.25 + rp._life * 1.15);
          rp.alpha = (1 - rp._life) * 0.55;
        }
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
    setCamera({ view, scale }) {
      if (view) {
        cameraView = { ...view };
      }
      if (Number.isFinite(scale) && Math.abs(scale - cameraScaleS) > 0.05) {
        cameraScaleS = scale;
        if (activeWorldConfig) rebuildWorldGeometry();
      }
      syncCameraTransform();
      if (prefersReducedMotion && app) app.render();
    },
    setWorld(worldConfig, highlightedEdgeIds = []) {
      highlightedEdgesSet = new Set(highlightedEdgeIds || []);
      if (!worldConfig?.world_graph) return;
      const locs = worldConfig.world_graph.locations || [];
      const edges = worldConfig.world_graph.edges || [];
      const sig = `${locs.map((n) => `${n.id}:${n.ui_position?.x},${n.ui_position?.y},${n.zone}`).join('|')}#${edges.map((e) => `${e.id}:${e.source}-${e.target}:${e.mode}`).join('|')}`;
      activeWorldConfig = worldConfig;
      if (sig !== worldSignature) {
        worldSignature = sig;
        if (app) rebuildWorldGeometry();
      }
      if (prefersReducedMotion && app) app.render();
    },
    setState({ timeSlot, raining }) {
      if (timeSlot) targetSlot = timeSlot;
      isRaining = Boolean(raining);
      if (prefersReducedMotion && app) app.render();
    },
    destroy() {
      destroyed = true;
      resizeObserver?.disconnect();
      initPromise.then(() => {
        app?.destroy(
          { removeView: true, releaseGlobalResources: false },
          { children: true, texture: true, textureSource: true },
        );
        app = null;
      });
    },
  };
}
