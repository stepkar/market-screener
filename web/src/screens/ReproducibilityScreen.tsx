import { AlertTriangle, CheckCircle2, Copy, Terminal, Users } from "lucide-react";
import { useState } from "react";
import type { ScreenId } from "../types/data";

interface Props {
  onNavigate: (id: ScreenId) => void;
}

const COMMANDS = [
  { label: "Полная проверка (ruff + mypy + 2 558 pytest)", cmd: "make check" },
  { label: "Clean-room обучение в Docker с нуля (5 мин 57 с)", cmd: "make docker-train" },
  { label: "Поднять локальный контур (:8000 + :9000)", cmd: "make up" },
  { label: "Сквозное демо доставки и идемпотентности", cmd: "make demo" },
  { label: "Запустить этот дашборд", cmd: "make web" },
  { label: "Откат версии модели без пересборки образа", cmd: "ACTIVE_MODEL_VERSION=ds-1m-20261216-44c2a3fb make up" },
];

const CHECKLIST = [
  { title: "reproduce-check.json", value: "pass: true", detail: "коммит 6627433, все 13 шагов пайплайна" },
  { title: "Время переобучения в Docker", value: "5 мин 57 с", detail: "пик RAM 7.87 GiB (Docker Desktop ≥ 12 GB)" },
  { title: "Бит-в-бит идентичность модели", value: "SHA e7de36d6…", detail: "661 дерево, val raw 0.340514, full 0.3995" },
  { title: "Автотесты и покрытие", value: "2 558 passed", detail: "покрытие 96.36%, ruff + mypy 0 ошибок" },
  { title: "Сквозное демо make demo", value: "9 пришло / 0 дублей", detail: "проверены OK, WARMUP, STALE, GAP, NaN, DUPLICATE" },
  { title: "Готовый архив модели", value: "SHA 17e05b22…", detail: "dist/ds-1m-20261214-b4f13d2e.tar.gz" },
];

const TEAM: { role: string; focus: string; screen: ScreenId; screenLabel: string }[] = [
  { role: "1. Архитектура, фронт и итог", focus: "Постановка задачи, сквозной план, дашборд, воспроизводимость и ограничения", screen: "overview", screenLabel: "Экраны 1 и 8" },
  { role: "2. Аудит данных и EDA", focus: "5 698 файлов, 8.18M строк, дыры, сброс RD в полночь, опережение RD и universe 146", screen: "data", screenLabel: "Экран 2" },
  { role: "3. Разметка и признаки", focus: "Сетка из 54 комбинаций (v2: 15/0.5/0.6/3), 64×6 → 56 фич, rd_lag = 5, parity", screen: "labeling", screenLabel: "Экран 3" },
  { role: "4. ML-пайплайн и метрики", focus: "Split + purge/embargo, Model Zoo (6 семейств), ablation, test 0.4057 и вне universe 0.4060", screen: "results", screenLabel: "Экраны 4 и 5" },
  { role: "5. Сервис FastAPI", focus: "POST /v1/windows, p95 0.61 мс, все 7 защитных отказов, идемпотентность, /ready", screen: "live", screenLabel: "Экран 6" },
  { role: "6. Docker и контур доставки", focus: "SQLite outbox + retry, mock-receiver (0 дублей), 3 профиля Compose, clean-room 5м 57с", screen: "contour", screenLabel: "Экран 7" },
];

export function ReproducibilityScreen({ onNavigate }: Props) {
  const [copied, setCopied] = useState<string | null>(null);

  const copyCmd = (cmd: string) => {
    navigator.clipboard?.writeText(cmd);
    setCopied(cmd);
    window.setTimeout(() => setCopied(null), 1500);
  };

  return (
    <div className="stack">
      <div className="screen-header">
        <div>
          <h1 className="screen-title">Воспроизводимость, ограничения и команда</h1>
          <p className="screen-subtitle">
            Все результаты проверены чистой пересборкой в Docker без доступа к сети, без ручных правок и с фиксацией SHA-256 всех артефактов.
          </p>
        </div>
        <span className="badge badge-buy">
          <CheckCircle2 size={13} /> reproduce-check: PASS
        </span>
      </div>

      {/* Checklist */}
      <div className="grid grid-3">
        {CHECKLIST.map((item) => (
          <div key={item.title} className="card card-green">
            <div className="kpi-label">{item.title}</div>
            <div className="kpi-value text-green" style={{ fontSize: 21 }}>
              {item.value}
            </div>
            <div className="kpi-sub">{item.detail}</div>
          </div>
        ))}
      </div>

      {/* Launch Commands + Honest Limitations */}
      <div className="grid grid-2">
        <div className="card">
          <div className="card-title">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
              <Terminal size={15} className="text-accent" />
              Команды воспроизведения из корня репозитория
            </span>
          </div>
          <div className="stack" style={{ gap: 8 }}>
            {COMMANDS.map((c) => (
              <div
                key={c.cmd}
                className="stat-mini"
                style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10 }}
              >
                <div style={{ minWidth: 0 }}>
                  <div className="stat-mini-label">{c.label}</div>
                  <div className="mono text-accent" style={{ fontSize: 12.5, marginTop: 2 }}>
                    {c.cmd}
                  </div>
                </div>
                <button className="btn btn-sm" onClick={() => copyCmd(c.cmd)}>
                  <Copy size={12} />
                  {copied === c.cmd ? "OK" : "Коп."}
                </button>
              </div>
            ))}
          </div>
        </div>

        <div className="card card-amber">
          <div className="card-title">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
              <AlertTriangle size={15} className="text-amber" />
              Три честных ограничения проекта
            </span>
          </div>
          <div className="stack mt-sm">
            <div className="stat-mini">
              <div className="badge badge-warn">1. Горизонт данных — 1 месяц</div>
              <p className="muted" style={{ margin: "6px 0 0", fontSize: 12.5 }}>
                Весь архив покрывает 26 дней октября 2026. Перенос модели на другие рыночные режимы (сильный тренд / экстремальная волатильность) требует дообучения и мониторинга дрейфа на новых месяцах.
              </p>
            </div>
            <div className="stat-mini">
              <div className="badge badge-warn">2. Архивный rd_value ≠ живой API</div>
              <p className="muted" style={{ margin: "6px 0 0", fontSize: 12.5 }}>
                Мы консервативно сдвинули RD на 5 баров из-за опережения в архиве. При подключении к живому API (и переходе на RD v2 без полуночных сбросов) нужен живой чек-лист сверки и fallback-модель <span className="mono">no_rd (0.3406)</span> уже готова.
              </p>
            </div>
            <div className="stat-mini">
              <div className="badge badge-warn">3. Только Часть 1 (direction_state / 1m)</div>
              <p className="muted" style={{ margin: "6px 0 0", fontSize: 12.5 }}>
                Внешний живой API-стенд заказчика локально не развёрнут (проверено на <span className="mono">mock-receiver</span>). Задачи Частей 2–5 (доп. таймфреймы, мультизадачность) вынесены за рамки сдачи Части 1.
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Team Roles */}
      <div className="card">
        <div className="card-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
            <Users size={15} className="text-accent" />
            Команда и распределение выступления (6 человек)
          </span>
        </div>
        <div className="grid grid-3 mt-sm">
          {TEAM.map((m) => (
            <div key={m.role} className="stat-mini" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: 8 }}>
              <div>
                <div style={{ fontWeight: 600, fontSize: 13 }}>{m.role}</div>
                <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>{m.focus}</div>
              </div>
              <div>
                <button className="btn btn-sm" onClick={() => onNavigate(m.screen)}>
                  Перейти: {m.screenLabel}
                </button>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
