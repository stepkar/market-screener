import { useCallback, useEffect, useRef, useState } from "react";

export type LaserMode = "fade" | "hold" | "pin";
export type LaserColorId = "red" | "cyan" | "amber";

interface LaserColor {
  id: LaserColorId;
  label: string;
  hex: string;
  rgb: [number, number, number];
}

const COLORS: LaserColor[] = [
  { id: "red", label: "Красный", hex: "#ff2a55", rgb: [255, 42, 85] },
  { id: "cyan", label: "Бирюзовый", hex: "#22d3ee", rgb: [34, 211, 238] },
  { id: "amber", label: "Янтарный", hex: "#fbbf24", rgb: [251, 191, 36] },
];

const MODES: { id: LaserMode; label: string; title: string }[] = [
  { id: "fade", label: "Авто 2.5с", title: "Обводка держится ~1.2с и плавно исчезает к 2.5с" },
  { id: "hold", label: "Зажим Alt", title: "Держится на 100%, пока зажат Alt/Option; отпустил — исчезла" },
  { id: "pin", label: "До Esc", title: "Остаётся на экране после отпускания Alt; очистка по Esc" },
];

const FADE_LIFETIME_MS = 2500;
const RELEASE_FADE_MS = 350;
const RIPPLE_DURATION_MS = 380;
const MIN_POINT_DIST_SQ = 9; // 3px
const STORAGE_KEY = "ms-laser-prefs-v1";

interface StrokePoint {
  x: number;
  y: number;
  time: number;
}

interface Stroke {
  points: StrokePoint[];
  mode: LaserMode;
  rgb: [number, number, number];
  fadeStart: number | null; // задаётся при отпускании Alt (hold) или по Esc (pin)
}

interface Ripple {
  x: number;
  y: number;
  start: number;
  rgb: [number, number, number];
}

interface SavedPrefs {
  mode: LaserMode;
  color: LaserColorId;
  hideCursor: boolean;
}

function loadPrefs(): SavedPrefs {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { mode: "fade", color: "red", hideCursor: false };
    const parsed = JSON.parse(raw) as Partial<SavedPrefs>;
    const mode: LaserMode =
      parsed.mode === "fade" || parsed.mode === "hold" || parsed.mode === "pin"
        ? parsed.mode
        : "fade";
    const color: LaserColorId =
      parsed.color === "red" || parsed.color === "cyan" || parsed.color === "amber"
        ? parsed.color
        : "red";
    return { mode, color, hideCursor: Boolean(parsed.hideCursor) };
  } catch {
    return { mode: "fade", color: "red", hideCursor: false };
  }
}

function isEditableTarget(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el) return false;
  const tag = el.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable;
}

function isInsideHud(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  return Boolean(el?.closest?.("[data-laser-hud='true']"));
}

function findSpotlightTarget(x: number, y: number): HTMLElement | null {
  const el = document.elementFromPoint(x, y) as HTMLElement | null;
  if (!el || isInsideHud(el)) return null;
  const match = el.closest(".card, .table-wrap, .banner, .pill") as HTMLElement | null;
  return match;
}

function drawSmoothPath(ctx: CanvasRenderingContext2D, pts: StrokePoint[]) {
  if (pts.length === 0) return;
  ctx.beginPath();
  if (pts.length === 1) {
    ctx.moveTo(pts[0].x, pts[0].y);
    ctx.lineTo(pts[0].x + 0.1, pts[0].y + 0.1);
    return;
  }
  ctx.moveTo(pts[0].x, pts[0].y);
  for (let i = 1; i < pts.length - 1; i++) {
    const mx = (pts[i].x + pts[i + 1].x) * 0.5;
    const my = (pts[i].y + pts[i + 1].y) * 0.5;
    ctx.quadraticCurveTo(pts[i].x, pts[i].y, mx, my);
  }
  const last = pts[pts.length - 1];
  ctx.lineTo(last.x, last.y);
}

function strokeLayered(
  ctx: CanvasRenderingContext2D,
  rgb: [number, number, number],
  alpha: number,
  drawPath: () => void
) {
  if (alpha <= 0.005) return;
  const [r, g, b] = rgb;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  // Внешний ореол
  drawPath();
  ctx.strokeStyle = `rgba(${r},${g},${b},${(alpha * 0.14).toFixed(3)})`;
  ctx.lineWidth = 14;
  ctx.stroke();

  // Среднее свечение
  drawPath();
  ctx.strokeStyle = `rgba(${r},${g},${b},${(alpha * 0.34).toFixed(3)})`;
  ctx.lineWidth = 7.5;
  ctx.stroke();

  // Основная линия
  drawPath();
  ctx.strokeStyle = `rgba(${r},${g},${b},${(alpha * 0.96).toFixed(3)})`;
  ctx.lineWidth = 3.6;
  ctx.stroke();

  // Яркий центр
  drawPath();
  ctx.strokeStyle = `rgba(255,255,255,${(alpha * 0.85).toFixed(3)})`;
  ctx.lineWidth = 1.4;
  ctx.stroke();
}

function fadeAlpha(ageMs: number): number {
  if (ageMs >= FADE_LIFETIME_MS) return 0;
  const holdPhase = FADE_LIFETIME_MS * 0.48;
  if (ageMs <= holdPhase) return 1;
  const t = (ageMs - holdPhase) / (FADE_LIFETIME_MS - holdPhase);
  return (1 - t) * (1 - t);
}

interface Props {
  active: boolean;
  onToggle: () => void;
  resetKey: string;
}

export function LaserPointer({ active, onToggle, resetKey }: Props) {
  const [prefs, setPrefs] = useState<SavedPrefs>(loadPrefs);
  const [hasPinned, setHasPinned] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dotRef = useRef<HTMLDivElement | null>(null);
  const spotlightRef = useRef<HTMLDivElement | null>(null);

  const strokesRef = useRef<Stroke[]>([]);
  const activeStrokeRef = useRef<Stroke | null>(null);
  const ripplesRef = useRef<Ripple[]>([]);
  const rafRef = useRef<number | null>(null);
  const pointerRef = useRef<{ x: number; y: number; visible: boolean }>({
    x: -100,
    y: -100,
    visible: false,
  });
  const altHeldRef = useRef(false);
  const shiftHeldRef = useRef(false);
  const prefsRef = useRef(prefs);
  prefsRef.current = prefs;

  const colorObj = COLORS.find((c) => c.id === prefs.color) ?? COLORS[0];
  const colorRef = useRef(colorObj);
  colorRef.current = colorObj;

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
    } catch {
      // игнорируем ошибки хранилища
    }
  }, [prefs]);

  const clearSpotlight = useCallback(() => {
    const el = spotlightRef.current;
    if (el) el.style.opacity = "0";
  }, []);

  const updateSpotlight = useCallback((x: number, y: number) => {
    const box = spotlightRef.current;
    if (!box) return;
    if (!shiftHeldRef.current) {
      box.style.opacity = "0";
      return;
    }
    const target = findSpotlightTarget(x, y);
    if (!target) {
      box.style.opacity = "0";
      return;
    }
    const rect = target.getBoundingClientRect();
    box.style.transform = `translate3d(${rect.left - 3}px, ${rect.top - 3}px, 0)`;
    box.style.width = `${rect.width + 6}px`;
    box.style.height = `${rect.height + 6}px`;
    box.style.opacity = "1";
  }, []);

  const renderFrame = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) {
      rafRef.current = null;
      return;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      rafRef.current = null;
      return;
    }

    const now = performance.now();
    const w = window.innerWidth;
    const h = window.innerHeight;
    ctx.clearRect(0, 0, w, h);

    // Фильтруем и рисуем штрихи
    const nextStrokes: Stroke[] = [];
    for (const s of strokesRef.current) {
      if (s.mode === "fade") {
        // Удаляем устаревшие начальные точки
        while (s.points.length > 0 && now - s.points[0].time >= FADE_LIFETIME_MS) {
          s.points.shift();
        }
        if (s.points.length === 0) continue;
        nextStrokes.push(s);

        // Рисуем плавные квадратичные кривые по сегментам с отдельной прозрачностью затухания
        const pts = s.points;
        if (pts.length === 1) {
          const a = fadeAlpha(now - pts[0].time);
          strokeLayered(ctx, s.rgb, a, () => drawSmoothPath(ctx, pts));
        } else {
          for (let i = 1; i < pts.length; i++) {
            const p0 = i > 1 ? pts[i - 2] : pts[i - 1];
            const p1 = pts[i - 1];
            const p2 = pts[i];
            const mx1 = (p0.x + p1.x) * 0.5;
            const my1 = (p0.y + p1.y) * 0.5;
            const mx2 = (p1.x + p2.x) * 0.5;
            const my2 = (p1.y + p2.y) * 0.5;
            const a = fadeAlpha(now - p2.time);
            strokeLayered(ctx, s.rgb, a, () => {
              ctx.beginPath();
              if (i === 1) {
                ctx.moveTo(p1.x, p1.y);
                ctx.lineTo(mx2, my2);
              } else if (i === pts.length - 1) {
                ctx.moveTo(mx1, my1);
                ctx.quadraticCurveTo(p1.x, p1.y, p2.x, p2.y);
              } else {
                ctx.moveTo(mx1, my1);
                ctx.quadraticCurveTo(p1.x, p1.y, mx2, my2);
              }
            });
          }
        }
      } else {
        // режимы "hold" и "pin"
        let alpha = 1;
        if (s.fadeStart !== null) {
          const elapsed = now - s.fadeStart;
          if (elapsed >= RELEASE_FADE_MS) continue;
          const t = elapsed / RELEASE_FADE_MS;
          alpha = (1 - t) * (1 - t);
        }
        nextStrokes.push(s);
        strokeLayered(ctx, s.rgb, alpha, () => drawSmoothPath(ctx, s.points));
      }
    }
    strokesRef.current = nextStrokes;

    // Рисуем круги от кликов
    const nextRipples: Ripple[] = [];
    for (const rp of ripplesRef.current) {
      const elapsed = now - rp.start;
      if (elapsed >= RIPPLE_DURATION_MS) continue;
      nextRipples.push(rp);
      const t = elapsed / RIPPLE_DURATION_MS;
      const eased = 1 - Math.pow(1 - t, 3);
      const radius = 8 + eased * 28;
      const alpha = (1 - t) * 0.85;
      const [r, g, b] = rp.rgb;
      ctx.beginPath();
      ctx.arc(rp.x, rp.y, radius, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(${r},${g},${b},${alpha.toFixed(3)})`;
      ctx.lineWidth = 2.5 * (1 - t * 0.5);
      ctx.stroke();
    }
    ripplesRef.current = nextRipples;

    const hasStaticOnly =
      nextRipples.length === 0 &&
      nextStrokes.length > 0 &&
      nextStrokes.every((s) => s.mode !== "fade" && s.fadeStart === null);

    if ((nextStrokes.length > 0 && !hasStaticOnly) || nextRipples.length > 0) {
      rafRef.current = requestAnimationFrame(renderFrame);
    } else {
      rafRef.current = null;
    }
  }, []);

  const ensureLoop = useCallback(() => {
    if (rafRef.current === null) {
      rafRef.current = requestAnimationFrame(renderFrame);
    }
  }, [renderFrame]);

  const clearAllStrokes = useCallback(
    (smooth = true) => {
      const now = performance.now();
      activeStrokeRef.current = null;
      if (smooth) {
        for (const s of strokesRef.current) {
          if (s.fadeStart === null) s.fadeStart = now;
        }
        ensureLoop();
      } else {
        strokesRef.current = [];
        renderFrame();
      }
      setHasPinned(false);
    },
    [ensureLoop, renderFrame]
  );

  // Очищаем штрихи при переключении вкладки
  useEffect(() => {
    if (active) {
      clearAllStrokes(false);
      clearSpotlight();
    }
  }, [resetKey, active, clearAllStrokes, clearSpotlight]);

  // Классы body для скрытия курсора и блокировки выделения при рисовании
  useEffect(() => {
    if (active && prefs.hideCursor) {
      document.body.classList.add("laser-hide-cursor");
    } else {
      document.body.classList.remove("laser-hide-cursor");
    }
    return () => {
      document.body.classList.remove("laser-hide-cursor");
    };
  }, [active, prefs.hideCursor]);

  // Глобальная горячая клавиша "L" для переключения лазера
  useEffect(() => {
    const onGlobalKey = (e: KeyboardEvent) => {
      if (isEditableTarget(e.target)) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.code === "KeyL" && !e.repeat) {
        e.preventDefault();
        onToggle();
      }
    };
    window.addEventListener("keydown", onGlobalKey);
    return () => window.removeEventListener("keydown", onGlobalKey);
  }, [onToggle]);

  // Основные обработчики лазера (только в активном режиме)
  useEffect(() => {
    if (!active) {
      strokesRef.current = [];
      activeStrokeRef.current = null;
      ripplesRef.current = [];
      altHeldRef.current = false;
      shiftHeldRef.current = false;
      document.body.classList.remove("laser-drawing");
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      setHasPinned(false);
      return;
    }

    const resize = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = window.innerWidth;
      const h = window.innerHeight;
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      const ctx = canvas.getContext("2d");
      if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      renderFrame();
    };
    resize();

    const updateDot = (x: number, y: number, visible: boolean, drawing: boolean) => {
      const dot = dotRef.current;
      if (!dot) return;
      dot.style.opacity = visible ? "1" : "0";
      dot.style.transform = `translate3d(${x}px, ${y}px, 0) translate(-50%, -50%) scale(${drawing ? 1.35 : 1})`;
    };

    const startStroke = (x: number, y: number) => {
      const now = performance.now();
      const stroke: Stroke = {
        points: [{ x, y, time: now }],
        mode: prefsRef.current.mode,
        rgb: colorRef.current.rgb,
        fadeStart: null,
      };
      strokesRef.current.push(stroke);
      activeStrokeRef.current = stroke;
      if (stroke.mode === "pin") setHasPinned(true);
      ensureLoop();
    };

    const releaseAlt = () => {
      if (!altHeldRef.current) return;
      altHeldRef.current = false;
      document.body.classList.remove("laser-drawing");
      activeStrokeRef.current = null;
      const now = performance.now();
      let needFade = false;
      for (const s of strokesRef.current) {
        if (s.mode === "hold" && s.fadeStart === null) {
          s.fadeStart = now;
          needFade = true;
        }
      }
      if (needFade) ensureLoop();
      updateDot(pointerRef.current.x, pointerRef.current.y, pointerRef.current.visible, false);
    };

    const onMouseMove = (e: MouseEvent) => {
      const x = e.clientX;
      const y = e.clientY;
      pointerRef.current = { x, y, visible: true };

      // Синхронизируем модификаторы, если нажатие произошло вне окна
      if (e.altKey && !altHeldRef.current) {
        altHeldRef.current = true;
        document.body.classList.add("laser-drawing");
      } else if (!e.altKey && altHeldRef.current) {
        releaseAlt();
      }

      if (e.shiftKey !== shiftHeldRef.current) {
        shiftHeldRef.current = e.shiftKey;
      }

      updateDot(x, y, true, altHeldRef.current);
      updateSpotlight(x, y);

      if (altHeldRef.current && !isInsideHud(e.target)) {
        const cur = activeStrokeRef.current;
        const now = performance.now();
        if (!cur) {
          startStroke(x, y);
        } else {
          const last = cur.points[cur.points.length - 1];
          const dx = x - last.x;
          const dy = y - last.y;
          if (dx * dx + dy * dy >= MIN_POINT_DIST_SQ) {
            cur.points.push({ x, y, time: now });
            ensureLoop();
          }
        }
      }
    };

    const onMouseDown = (e: MouseEvent) => {
      if (e.button !== 0 || isInsideHud(e.target)) return;
      ripplesRef.current.push({
        x: e.clientX,
        y: e.clientY,
        start: performance.now(),
        rgb: colorRef.current.rgb,
      });
      ensureLoop();
    };

    const onMouseLeave = () => {
      pointerRef.current.visible = false;
      updateDot(pointerRef.current.x, pointerRef.current.y, false, false);
      clearSpotlight();
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (isEditableTarget(e.target)) return;

      if (e.key === "Alt" && !altHeldRef.current) {
        altHeldRef.current = true;
        document.body.classList.add("laser-drawing");
        if (pointerRef.current.visible) {
          updateDot(pointerRef.current.x, pointerRef.current.y, true, true);
        }
        return;
      }

      if (e.key === "Shift" && !shiftHeldRef.current) {
        shiftHeldRef.current = true;
        if (pointerRef.current.visible) {
          updateSpotlight(pointerRef.current.x, pointerRef.current.y);
        }
        return;
      }

      if (e.key === "Escape") {
        if (strokesRef.current.length > 0) {
          e.preventDefault();
          clearAllStrokes(true);
        }
        return;
      }

      if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;

      if (e.code === "KeyM") {
        e.preventDefault();
        setPrefs((p) => {
          const idx = MODES.findIndex((m) => m.id === p.mode);
          return { ...p, mode: MODES[(idx + 1) % MODES.length].id };
        });
      } else if (e.code === "KeyC") {
        e.preventDefault();
        setPrefs((p) => {
          const idx = COLORS.findIndex((c) => c.id === p.color);
          return { ...p, color: COLORS[(idx + 1) % COLORS.length].id };
        });
      } else if (e.code === "KeyH") {
        e.preventDefault();
        setPrefs((p) => ({ ...p, hideCursor: !p.hideCursor }));
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === "Alt") {
        releaseAlt();
      } else if (e.key === "Shift") {
        shiftHeldRef.current = false;
        clearSpotlight();
      }
    };

    const onScroll = () => {
      if (shiftHeldRef.current && pointerRef.current.visible) {
        updateSpotlight(pointerRef.current.x, pointerRef.current.y);
      }
    };

    const onBlur = () => {
      releaseAlt();
      shiftHeldRef.current = false;
      clearSpotlight();
      pointerRef.current.visible = false;
      updateDot(-100, -100, false, false);
    };

    window.addEventListener("resize", resize);
    window.addEventListener("mousemove", onMouseMove, { passive: true });
    window.addEventListener("mousedown", onMouseDown, { passive: true });
    document.addEventListener("mouseleave", onMouseLeave);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("blur", onBlur);

    return () => {
      window.removeEventListener("resize", resize);
      window.removeEventListener("mousemove", onMouseMove);
      window.removeEventListener("mousedown", onMouseDown);
      document.removeEventListener("mouseleave", onMouseLeave);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("blur", onBlur);
      document.body.classList.remove("laser-drawing");
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [active, clearAllStrokes, clearSpotlight, ensureLoop, renderFrame, updateSpotlight]);

  if (!active) return null;

  const [r, g, b] = colorObj.rgb;
  const dotShadow = `0 0 12px 4px rgba(${r},${g},${b},0.85), 0 0 24px 6px rgba(${r},${g},${b},0.35), 0 0 3px 1px #fff`;

  return (
    <>
      <canvas ref={canvasRef} className="laser-canvas" aria-hidden="true" />
      <div
        ref={spotlightRef}
        className="laser-spotlight"
        style={{
          borderColor: colorObj.hex,
          boxShadow: `0 0 0 1px rgba(${r},${g},${b},0.5), 0 0 24px rgba(${r},${g},${b},0.38), inset 0 0 18px rgba(${r},${g},${b},0.10)`,
        }}
        aria-hidden="true"
      />
      <div
        ref={dotRef}
        className="laser-dot"
        style={{
          background: colorObj.hex,
          boxShadow: dotShadow,
        }}
        aria-hidden="true"
      />

      <div className="laser-hud" data-laser-hud="true">
        <div className="laser-hud-group" role="group" aria-label="Режим обводки">
          {MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              className={`laser-hud-btn ${prefs.mode === m.id ? "active" : ""}`}
              title={m.title}
              onClick={() => setPrefs((p) => ({ ...p, mode: m.id }))}
            >
              {m.label}
            </button>
          ))}
        </div>

        <span className="laser-hud-sep" />

        <div className="laser-hud-group" role="group" aria-label="Цвет лазера">
          {COLORS.map((c) => (
            <button
              key={c.id}
              type="button"
              className={`laser-color-btn ${prefs.color === c.id ? "active" : ""}`}
              title={`${c.label} (C)`}
              onClick={() => setPrefs((p) => ({ ...p, color: c.id }))}
              style={{ background: c.hex }}
              aria-label={c.label}
            />
          ))}
        </div>

        <span className="laser-hud-sep" />

        <button
          type="button"
          className={`laser-hud-btn ${prefs.hideCursor ? "active" : ""}`}
          title="Скрыть системную стрелку мыши (H)"
          onClick={() => setPrefs((p) => ({ ...p, hideCursor: !p.hideCursor }))}
        >
          {prefs.hideCursor ? "Без стрелки" : "Со стрелкой"}
        </button>

        {hasPinned && (
          <button
            type="button"
            className="laser-hud-btn"
            title="Очистить обводки (Esc)"
            onClick={() => clearAllStrokes(true)}
          >
            Очистить
          </button>
        )}

        <span className="laser-hud-hint">Alt: обводка · Shift: блок · L: выкл</span>
      </div>
    </>
  );
}
