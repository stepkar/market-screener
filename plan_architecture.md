# MarketScreener: определение направления тренда и разворотов. План и архитектура

> Кейс 2 (партнёр 2engine). Данных пока нет, поэтому все решения ниже параметризованы:
> после получения данных меняются конфиги, а не код.
> Железо для обучения: MacBook Pro M5 Max (18 CPU / 40 GPU), 128 GB RAM.

---

## 0. TL;DR

- **Стек:** Python 3.12, `uv`, pandas, scikit-learn, **LightGBM + CatBoost + XGBoost**, **PyTorch (MPS)**, **Optuna**, **MLflow** (локально), **ONNX Runtime**, pydantic v2, FastAPI, Typer, Docker.
- **Архитектура:** модульный монолит, «порты и адаптеры» в облегчённом виде. Ядро — чистые типизированные функции и `Protocol`-интерфейсы. Ансамбли и каскады — **композиты**, которые реализуют тот же `Model`-протокол, что и одиночные модели. Поэтому сервис, оценка и registry не знают, что внутри: одна модель или десять.
- **Модели — по лестнице сложности:** бейзлайны → линейная → GBM → зоопарк GBM + seed-bagging → sequence-DL (TCN/GRU/PatchTST) → стекинг и каскады. Каждая ступень остаётся в финале, **только если** статистически значимо обходит предыдущую на walk-forward. Иначе она идёт в отчёт как ablation.
- **Каскады:** иерархическое направление (тренд/флэт → вверх/вниз); развороты «кандидат → подтверждение»; мульти-ТФ сверху вниз (прогнозы старшего ТФ становятся признаками младшего).
- **Главный инвариант:** обучение и инференс используют **один и тот же** код признаков (`FeaturePipeline`). Все признаки **каузальные**, это проверяется тестом. Стекинг учится **только на OOF-предсказаниях**.
- **Валидация:** только по времени: holdout в конце + walk-forward (8–10 фолдов, железо позволяет) с purge/embargo. Holdout трогаем один раз.
- **Железо:** обучение GBM на 18 CPU-ядрах (Metal-бэкенда у GBM-библиотек нет), DL на 40-ядерном GPU через MPS, всё держим в 128 GB RAM. **Инференс — только CPU:** Docker на macOS не видит GPU. Поэтому DL экспортируем в ONNX, у сервиса два профиля: `lite` и `full`.
- **Стандарты:** `ruff`, `mypy --strict`, `pytest` с покрытием ≥ 80% (ядро ≥ 90%), `pre-commit`, CI-гейт `make check`.
- **Приоритет:** этап 1 (направление на 1m) на **одиночном LightGBM** закрывается полностью **до** любой «тяжёлой артиллерии». Тяжёлые модели — улучшения поверх рабочей версии.

---

## 1. Понимание задачи

### 1.1 Этапы кейса → что сдаём

| # | Этап | Артефакт |
|---|------|----------|
| 1 | Направление на 1m + сравнение с бейзлайнами на отложенном периоде | модель, отчёт по метрикам, `/v1/direction` |
| 2 | Агрегация 1m → 5m, 15m, 1h, 4h, 1D, адаптация направления | модели/конфиги по таймфреймам, сравнительная таблица |
| 3 | Развороты на 1m | модель разворотов, event-метрики и задержка |
| 4 | Развороты на старших ТФ | таблица «качество × задержка × ТФ» |
| 5 | Итоговый сигнал (fusion) + передача в тестовом контуре | `/v1/signal`, publisher, docker-compose, e2e-тест |

Каждый этап защищается отдельно, поэтому у каждого свой Definition of Done (см. §4.4).

### 1.2 Допущения (проверить, когда придут данные)

- Вход — OHLCV-бары 1m: `timestamp, open, high, low, close, volume`, возможно `symbol`.
- Один или несколько инструментов. Если инструментов несколько, обучаем общую модель с нормированными признаками. Для DL возможен learnable embedding инструмента.
- Время в UTC. Пропуски минут возможны.
- Объём: от месяцев до лет минуток (~0.5 млн баров в год при 24/7). Всё целиком, со всеми ТФ и сотнями признаков, помещается в RAM.

### 1.3 Открытые вопросы к партнёру (задать в первый час)

1. Что значит «текущее направление»: **прогноз** на горизонт H или **классификация состояния** тренда «сейчас»? От ответа зависит разметка (§2.5).
2. Какой горизонт важен для каждого ТФ? Какая задержка детекции разворота допустима?
3. Формат входа MarketScreener: батч или стрим? Как сигнал уходит обратно: REST pull, webhook, очередь?
4. Какие метрики для них главные: точность, полнота разворотов, ложные срабатывания в день?
5. Требования к инференсу: латентность, где будет крутиться сервис (CPU/GPU, ограничения по памяти)?
6. Состав инструментов и рынок (крипта 24/7 или биржа с сессиями).

### 1.4 Что даёт железо, а что нет

**Согласен, серьёзное обучение позволить себе можем, но с оговоркой.** На рыночных данных ограничитель не вычисления, а **низкое отношение сигнал/шум и нестационарность**. Миллион минуток — это мало информации, а не много данных. Большая модель на таких данных в первую очередь лучше **запоминает шум**.

Поэтому железо тратим не на одну огромную модель, а на то, что реально повышает качество и надёжность выводов:

| На что тратим мощность | Зачем |
|------------------------|-------|
| 8–10 фолдов walk-forward вместо 4–5 | устойчивые оценки, видно разброс по времени |
| Optuna: сотни trials на модель, параллельно | честный подбор гиперпараметров на inner-фолдах |
| Зоопарк GBM × несколько seed | разнообразие ансамбля, снижение дисперсии |
| Sequence-DL на MPS (TCN/GRU/PatchTST) | модели, которые учат паттерны из сырых окон, а не из ручных признаков |
| Стекинг и каскады на OOF | объединение сильных сторон разных моделей |
| Широкий набор признаков (сотни) + отбор | перебор гипотез без ожидания |
| Block-bootstrap доверительные интервалы | статистически доказываем, что прирост — не шум |
| Все ТФ × обе задачи × все модели за ночь | полная таблица ablation к защите |

**Ограничения железа, которые влияют на архитектуру:**
- LightGBM / XGBoost / CatBoost **не умеют в Apple GPU**. Они учатся на CPU, и 18 ядер для них — отлично.
- MPS в PyTorch: часть операций не поддерживается, нужен `PYTORCH_ENABLE_MPS_FALLBACK=1`. Детерминизм на MPS не гарантирован: воспроизводимость DL задаётся с допуском, финальные веса фиксируются в артефакте.
- **Docker на macOS не видит GPU.** Тестовый контур и, скорее всего, прод партнёра — CPU. Значит, инференс обязан укладываться в CPU-бюджет: DL экспортируется в ONNX, есть профиль `lite`.

---

## 2. Архитектура

### 2.1 Принципы

1. **Contract-first.** Сначала фиксируются типы и интерфейсы (`core/`), потом реализация.
2. **Ядро чистое.** Признаки, разметка и метрики — функции `DataFrame -> DataFrame/Series` без I/O и глобального состояния.
3. **Расширение через `Protocol` + реестр.** Новая модель, разметка или блок признаков — новый класс, ядро не меняется.
4. **Композиция моделей.** Ансамбль и каскад — тоже `Model` (паттерн Composite). Вложенность любая: например, стекинг из каскадов.
5. **Конфиги вместо констант.** Горизонты, пороги, состав ансамбля, пространства поиска Optuna — в YAML с pydantic-валидацией.
6. **Один пайплайн для train и inference.** Пайплайн признаков сериализуется вместе с моделью.
7. **Лестница сложности.** Модель усложняется, только если прирост на walk-forward больше разброса между фолдами и подтверждён bootstrap-CI.
8. **Device-agnostic.** Код обучения выбирает устройство (`mps` → `cpu`) через одну функцию, инференс всегда работает на CPU.
9. **Воспроизводимость.** Seed, `uv.lock`, хэши данных и конфига, git SHA и ID MLflow-run записываются в метаданные артефакта.
10. **Типизация везде.** `mypy --strict`, без `Any` в публичных сигнатурах.

### 2.2 Поток данных

```mermaid
flowchart LR
    RAW[Raw 1m OHLCV] --> VAL[data: load + validate]
    VAL --> RS[resample<br/>1m→5m…1D]
    RS --> FE[FeaturePipeline<br/>каузальные + кэш parquet]
    RS --> LB[labeling]
    FE --> SPLIT[walk-forward<br/>purge/embargo + holdout]
    LB --> SPLIT
    SPLIT --> TUNE[Optuna<br/>inner folds]
    TUNE --> BASE[базовые модели<br/>GBM zoo × seeds, DL на MPS]
    BASE --> OOF[(OOF store)]
    OOF --> ENS[стекинг / каскады<br/>калибровка]
    ENS --> EVAL[evaluation<br/>метрики, задержка, bootstrap CI, ablation]
    ENS --> EXP[export<br/>ONNX для DL]
    EXP --> ART[(artifacts + MLflow)]
    ART --> PRED[Predictor CPU<br/>профиль lite/full]
    PRED --> FUS[signal.fusion]
    FUS --> API[FastAPI]
    FUS --> PUB[publishers]
    MS[MarketScreener] -- 1m bars --> API
    API -- signal --> MS
```

### 2.3 Структура репозитория

```
hackaton/
├── pyproject.toml            # зависимости (runtime / train / dev) + ruff/mypy/pytest
├── uv.lock
├── Makefile                  # make check / train / tune / reproduce / serve
├── Dockerfile                # только runtime-зависимости, без torch
├── docker-compose.yml        # тестовый контур: service + mock-consumer
├── .pre-commit-config.yaml
├── .github/workflows/ci.yml
├── configs/
│   ├── base.yaml             # seed, пути, compute (threads, device)
│   ├── direction/{1m,5m,15m,1h,4h,1d}.yaml
│   ├── reversal/{1m,...}.yaml
│   ├── models/               # гиперпараметры по умолчанию + search spaces Optuna
│   ├── ensembles/            # состав стекинга/каскадов
│   └── signal.yaml           # пороги fusion
├── src/ms_trend/
│   ├── core/
│   │   ├── types.py          # Timeframe, Direction, ReversalType, Task, Device, Profile, SignalLabel
│   │   ├── domain.py         # AnalyticSignal (внутренний доменный объект)
│   │   ├── schemas.py        # pydantic: Bar, BarsRequest, *Response (HTTP-граница)
│   │   ├── config.py         # pydantic-модели конфигов + load_config (с `extends`) + config_hash
│   │   ├── protocols.py      # FeatureBlock, Labeler, Model, Publisher, Tracker
│   │   ├── logging.py        # configure_logging
│   │   └── errors.py
│   ├── data/
│   │   ├── loader.py, validation.py, resample.py
│   │   ├── splits.py         # holdout, WalkForwardSplit(purge, embargo), nested
│   │   └── synthetic.py      # генератор цены с режимами
│   ├── features/
│   │   ├── returns.py, volatility.py, technical.py, volume.py, calendar.py, regime.py
│   │   ├── mtf.py            # контекст старших ТФ (только закрытые бары)
│   │   ├── selection.py      # отбор: permutation importance на фолдах, корреляционный фильтр
│   │   ├── cache.py          # parquet-кэш по хэшу (данные + конфиг пайплайна)
│   │   └── pipeline.py
│   ├── labeling/
│   │   ├── direction.py      # ForwardReturn, TripleBarrier, TrendSlope
│   │   └── reversal.py       # ZigZagReversalLabeler
│   ├── models/
│   │   ├── baselines.py      # Majority, Persistence, MACrossover, Momentum, RSIReversal
│   │   ├── linear.py         # LogisticRegression
│   │   ├── gbm/              # lightgbm.py, catboost.py, xgboost.py — обёртки под Protocol
│   │   ├── nn/
│   │   │   ├── device.py     # select_device(): mps | cpu
│   │   │   ├── windows.py    # каузальные окна (sliding_window_view, без копий), маска разрывов
│   │   │   ├── architectures/  # tcn.py, gru.py, patchtst.py
│   │   │   ├── trainer.py    # цикл обучения, early stopping, class weights, AMP (опц.)
│   │   │   ├── wrapper.py    # TorchSequenceModel: реализует Model Protocol
│   │   │   └── export.py     # ONNX-экспорт + проверка паритета
│   │   ├── ensemble/
│   │   │   ├── bagging.py    # SeedBagging: N seed одной модели
│   │   │   ├── blending.py   # усреднение / веса, оптимизированные по OOF log-loss
│   │   │   ├── stacking.py   # мета-модель на OOF-вероятностях
│   │   │   ├── cascade.py    # HierarchicalDirection, CandidateConfirmCascade
│   │   │   └── calibration.py # temperature / isotonic
│   │   ├── factory.py        # сборка модели (в т.ч. композитов) из YAML
│   │   └── registry.py       # save/load рекурсивно для композитов + metadata.json
│   ├── tuning/
│   │   ├── objective.py      # цель = mean(metric) − λ·std по фолдам, pruning по фолдам
│   │   └── runner.py         # Optuna study, SQLite storage, параллельные воркеры
│   ├── tracking/
│   │   └── mlflow_tracker.py # Tracker Protocol → MLflow (локальный file store); NullTracker для тестов
│   ├── evaluation/
│   │   ├── metrics.py        # классификация, event-based, задержка
│   │   ├── oof.py            # сбор и хранение OOF-предсказаний
│   │   ├── backtest.py       # walk-forward прогон, параллельно по фолдам
│   │   ├── significance.py   # block bootstrap CI, сравнение с бейзлайном
│   │   └── report.py         # markdown/json, ablation-таблица по лестнице
│   ├── signal/
│   │   └── fusion.py         # правила v1 / мета-модель v2 → AnalyticSignal
│   ├── inference/
│   │   ├── predictor.py      # загрузка артефактов, профили lite/full, CPU only
│   │   ├── service.py        # FastAPI app factory
│   │   └── publishers.py     # Stdout, Webhook, (RedisStream)
│   └── cli.py                # typer: validate-data, features, train, tune, evaluate, export, report, serve
├── tests/
│   ├── unit/, property/, integration/, perf/
├── notebooks/                # только EDA
├── reports/                  # сгенерированные отчёты (коммитятся)
├── mlruns/                   # MLflow (gitignored)
├── data/                     # gitignored
└── artifacts/                # gitignored
```

### 2.4 Ключевые контракты (`core/`)

```python
# core/types.py
class Timeframe(StrEnum):
    M1 = "1m"; M5 = "5m"; M15 = "15m"; H1 = "1h"; H4 = "4h"; D1 = "1d"
    @property
    def pandas_rule(self) -> str: ...
    @property
    def minutes(self) -> int: ...

class Direction(IntEnum):
    DOWN = -1; FLAT = 0; UP = 1

class ReversalType(IntEnum):
    NONE = 0; TOP = 1; BOTTOM = 2

class Device(StrEnum):
    CPU = "cpu"; MPS = "mps"
```

```python
# core/protocols.py
class FeatureBlock(Protocol):
    name: str
    @property
    def warmup(self) -> int: ...
    def transform(self, bars: pd.DataFrame) -> pd.DataFrame: ...   # строго каузально

class Labeler(Protocol):
    @property
    def horizon(self) -> int: ...                                  # для purge
    def label(self, bars: pd.DataFrame) -> pd.Series: ...

class Model(Protocol):
    """Одиночная модель, ансамбль и каскад реализуют один и тот же контракт."""
    @property
    def classes_(self) -> Sequence[int]: ...
    @property
    def warmup(self) -> int: ...          # сколько строк истории нужно (окно DL, лаги)
    def fit(self, X: pd.DataFrame, y: pd.Series, *, eval_set: tuple[pd.DataFrame, pd.Series] | None = None,
            sample_weight: pd.Series | None = None) -> Self: ...
    def predict_proba(self, X: pd.DataFrame) -> npt.NDArray[np.float32]: ...
    def save(self, path: Path) -> None: ...
    @classmethod
    def load(cls, path: Path) -> Self: ...

class Tracker(Protocol):
    def log_params(self, params: Mapping[str, object]) -> None: ...
    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None: ...
    def log_artifact(self, path: Path) -> None: ...

class Publisher(Protocol):
    async def publish(self, signal: AnalyticSignal) -> None: ...
```

`X` для всех моделей — один и тот же time-indexed DataFrame признаков. DL-обёртка сама нарезает из него **каузальные окна** длины L: строка \(t\) → строки \(t-L+1..t\). Окна, пересекающие дыры в данных, маскируются. Поэтому DL встраивается в бэктест, стекинг и сервис без особых случаев.

```python
# core/domain.py (в core, т.к. на него ссылается Publisher; создаётся в signal/fusion.py)
@dataclass(frozen=True, slots=True)
class AnalyticSignal:
    symbol: str
    timeframe: Timeframe
    timestamp: datetime
    direction: Direction
    direction_proba: Mapping[Direction, float]
    reversal: ReversalType
    reversal_proba: float
    label: SignalLabel   # STRONG_UP | UP | NEUTRAL | DOWN | STRONG_DOWN | REVERSAL_UP | REVERSAL_DOWN
    confidence: float
    model_versions: Mapping[str, str]
```

### 2.5 Разметка

Разметчики подключаются через конфиг, сравниваем 2–3 варианта.

**Направление** (по умолчанию `ForwardReturnLabeler`):

\[
r_t = \ln\frac{C_{t+H}}{C_t},\qquad \theta_t = k\cdot\sigma_t\sqrt{H},\qquad
y_t = \begin{cases}\text{UP}, & r_t > \theta_t\\ \text{DOWN}, & r_t < -\theta_t\\ \text{FLAT}, & \text{иначе}\end{cases}
\]

Альтернативы: `TripleBarrierLabeler` (López de Prado); `TrendSlopeLabeler` (наклон OLS + t-stat, центрированное окно — если направление понимается как «состояние»).

**Разворот** (`ZigZagReversalLabeler`): ZigZag с порогом \(k\cdot\text{ATR}\) находит pivot TOP/BOTTOM. Бар \(t\) получает метку, если \(t \in [p, p+\text{tol}]\). Задача — **детекция** с минимальной задержкой, а не предсказание ровно в экстремуме. Разворотов ~1–3%, это главный аргумент за каскад (§2.8).

### 2.6 Валидация без утечек

```
|─────────────── train + val (walk-forward, 8–10 фолдов) ───────────────|purge|── holdout ──|
 [tr₁][v₁]
 [tr₂───][v₂]                                    ← внешние фолды: оценка + OOF для стекинга
 [tr₃──────][v₃]
   └ inner split внутри tr_k → Optuna            ← подбор гиперпараметров не видит v_k
```

- **Holdout:** последние ~15–20%. Только финальный отчёт.
- **Walk-forward:** expanding window. Purge = horizon разметчика, плюс embargo.
- **Nested-схема для тюнинга:** Optuna оптимизирует метрику на inner-фолдах внутри train. Внешние фолды дают честную оценку, а OOF с них идёт в стекинг. Это дороже в 3–5 раз, и именно тут нужно железо.
- **OOF-дисциплина для стекинга:** мета-модель учится только на предсказаниях, сделанных моделями, которые эти строки **не видели**. Отдельный тест сверяет индексы.
- **Цель Optuna:** `mean(metric) − λ·std(metric)` по фолдам. Штрафуем нестабильность, иначе Optuna найдёт конфиг, который случайно хорош на одном периоде.
- **Множественное тестирование:** число trials логируется. Итоговое сравнение с бейзлайном — block bootstrap CI на holdout (блоки ≥ горизонта, чтобы не ломать автокорреляцию).
- **Тест каузальности** признаков и DL-окон: меняем бары после \(t\), выход на \(t\) не должен измениться.

### 2.7 Модели: лестница сложности

| Ступень | Направление | Разворот | Где учится |
|---------|-------------|----------|------------|
| L0. Бейзлайны | Majority, Persistence, MA-crossover, Momentum | «Никогда», RSI-экстремумы, MACD-cross, пробой Дончиана | CPU |
| L1. Линейная | LogisticRegression (multinomial) | то же, class_weight | CPU |
| L2. GBM | **LightGBM** — эталон этапа 1 | LightGBM (NONE/TOP/BOTTOM) | CPU, 18 потоков |
| L3. GBM-зоопарк | LightGBM + CatBoost + XGBoost, каждый × 5 seed, тюнинг Optuna | то же | CPU, параллельно по фолдам |
| L4. Sequence-DL | **TCN** (основной), GRU, PatchTST по окну 128–512 баров нормированных OHLCV + ключевых признаков; мульти-ТФ вход (параллельные окна 1m/15m/1h) | TCN/GRU как подтверждающая модель каскада | **GPU (MPS)** |
| L5. Ансамбль | стекинг: мета-модель (multinomial LR) на OOF-вероятностях L2–L4 + режимные признаки; калибровка | каскад «кандидат → подтверждение» | CPU |

**Правило перехода между ступенями:** ступень \(L_{n+1}\) принимается, если прирост основной метрики на внешних фолдах > 1 std между фолдами **и** нижняя граница bootstrap-CI на holdout > 0. Всё, что не прошло, остаётся в ablation-таблице — это тоже результат для защиты.

**Почему TCN, а не большой трансформер:** каузальные свёртки (без утечки по построению), быстро учатся на MPS, мало параметров (меньше переобучения), легко экспортируются в ONNX. PatchTST — как «модный» кандидат для сравнения, если позволит время. LLM и foundation-модели временных рядов — вне скоупа: польза на минутных рыночных данных сомнительна, а риск утечки и цена инференса высокие.

**Признаки** (каузальные, нормированы на волатильность): лог-доходности на лагах {1, 3, 5, 15, 60, 240}, rolling vol (несколько окон), ATR, RSI, MACD, Bollinger %b, расстояние до EMA в σ, наклоны EMA, z-score объёма, range, позиция close в баре, **режимные признаки** (vol-regime, Hurst/efficiency ratio, ADX), календарь, **контекст старших ТФ** (только закрытые бары, `merge_asof`, `allow_exact_matches=False`). Сотни кандидатов → отбор по permutation importance на фолдах.

### 2.8 Каскады и ансамбли

Все реализованы как композиты `Model` в `models/ensemble/`, собираются из YAML через `factory.py`.

**1. `HierarchicalDirection`** (направление):
- Ступень A: `trend vs flat` (бинарная).
- Ступень B: `up vs down` (бинарная, учится только на трендовых барах).
- Итог: \(p_{up} = p_{trend}\cdot p_{up|trend}\), \(p_{flat} = 1 - p_{trend}\). Две простые задачи часто решаются лучше одной трёхклассовой: FLAT и «тренд» отличаются волатильностью, а направление — моментумом.

**2. `CandidateConfirmCascade`** (развороты):
- Ступень A (кандидаты): лёгкий LightGBM или правила, порог подобран на **recall ≥ 0.9**. Отсекает ~90% баров.
- Ступень B (подтверждение): тяжёлая модель (GBM-зоопарк + TCN по окну вокруг кандидата) учится **только на кандидатах**. Дисбаланс падает с ~1:50 до ~1:3–1:5.
- Итог: \(p = p_A \cdot p_{B|A}\). Вне кандидатов ответ «нет разворота». Бонус: тяжёлая модель запускается редко, поэтому инференс дешевле.

**3. `TopDownMTF`** (мульти-ТФ):
- Прогнозы моделей старшего ТФ (1h, 15m) — признаки для младшего (1m). На обучении берутся **OOF-прогнозы** старшего ТФ (иначе утечка), выровненные по закрытию старшего бара. На инференсе — реальные прогнозы.

**4. Стекинг / блендинг:**
- `SeedBagging` — усреднение N seed одной модели (дешёвое снижение дисперсии).
- `Blending` — веса моделей, минимизирующие OOF log-loss (`scipy.optimize`, симплекс).
- `Stacking` — мета-модель (multinomial LR, сильная регуляризация) на OOF-вероятностях. Стекинг сам оценивается walk-forward по OOF: первые фолды OOF идут на обучение меты, последние на её проверку.
- `Calibration` — temperature scaling / isotonic на последнем фолде. Пороги fusion работают с вероятностями, поэтому калибровка обязательна.

### 2.9 Метрики

**Направление:** macro-F1 (основная), balanced accuracy, MCC, log-loss, Brier, reliability diagram (калибровка), confusion matrix. Экономический прокси (hit-rate, доходность по сигналу без комиссий) — с оговоркой.

**Разворот (event-based):** precision / recall / F1 событий в окне `[pivot, pivot+tol]`, **задержка** (медиана, p90, в барах и минутах), ложные срабатывания в сутки, PR-AUC.

**Статистика:** для каждой метрики — среднее ± std по фолдам и 95% block-bootstrap CI на holdout. Для разницы «модель − лучший бейзлайн» — отдельный CI.

**Ablation-таблица** (обязательна в каждом отчёте): L0 → L5, метрика, CI, время обучения, латентность инференса. Видно, что даёт каждая ступень сложности и сколько она стоит.

### 2.10 Мультитаймфрейм (этапы 2 и 4)

- `resample`: `first/max/min/last/sum`, `label="left", closed="left"`, незакрытый бар отбрасывается. Инварианты проверяются через hypothesis.
- Адаптация к ТФ — только через конфиг: H, W, k, tol, **и допустимая ступень лестницы**.
- **Данных на старших ТФ мало:** 1h ≈ 8.7k баров/год, 4h ≈ 2.2k, 1D ≈ 365. DL на 4h/1D запрещён конфигом. На 1D — L0–L2 с сильной регуляризацией. Сложность модели масштабируется по данным, а не по железу.
- Итог этапа 4: «ТФ × event-F1 × медианная задержка в минутах» плюс вклад `TopDownMTF`.

### 2.11 Итоговый сигнал (этап 5)

**v1, правила** (прозрачно): `reversal_proba ≥ τ_rev` → REVERSAL; иначе уверенное направление **и** согласие старшего ТФ → STRONG; иначе слабое → UP/DOWN; иначе NEUTRAL. `confidence` — взвешенное согласие ТФ. Пороги τ подбираются на OOF.

**v2, мета-модель:** вход — калиброванные OOF-вероятности направления и разворота по всем ТФ, выход — `SignalLabel`. Принимается по тому же правилу лестницы против v1.

### 2.12 Сервис инференса

- FastAPI, app factory, артефакты загружаются в `lifespan`. Сервис stateless, **CPU only**.
- **Профили** (`MS_PROFILE=lite|full`):
  - `lite` — LightGBM по ТФ + правила fusion. Минимальная латентность, без ONNX-зависимостей тяжёлых моделей.
  - `full` — ансамбли и каскады; DL через **ONNX Runtime** (CPU). PyTorch в runtime-образ не входит.
- Вход — 1m-бары, старшие ТФ сервис собирает сам тем же `resample`. Если истории меньше `required_history` (max warmup признаков и DL-окон × минуты ТФ), сервис отвечает 422.
- **Бюджет латентности** фиксируется после замеров (ориентир p95 < 200 мс на `/v1/signal` для профиля `full`) и проверяется тестом в `tests/perf/`.

| Метод | Путь | Что делает |
|-------|------|------------|
| GET | `/health` | liveness, профиль, загруженные модели |
| GET | `/v1/models` | версии, состав ансамблей, метрики из metadata |
| POST | `/v1/direction` | направление по ТФ |
| POST | `/v1/reversal` | разворот по ТФ |
| POST | `/v1/signal` | итоговый сигнал + публикация через `Publisher` |

```json
// POST /v1/signal
{ "symbol": "BTCUSDT", "timeframes": ["1m", "15m", "1h"],
  "bars": [{"timestamp": "2026-12-03T13:00:00Z", "open": 1.0, "high": 1.1, "low": 0.9, "close": 1.05, "volume": 123.0}, "..."] }
```

**Тестовый контур:** `docker-compose up` поднимает `service` и `mock-consumer`. E2e-тест шлёт бары и проверяет, что consumer получил валидный сигнал. Реальный формат MarketScreener — новый адаптер `Publisher`.

### 2.13 Вычисления и эксперименты

- **CPU-параллелизм:** `n_parallel_folds × threads_per_model ≤ 16` (2 ядра оставляем системе). Задаётся в `configs/base.yaml`, иначе получим oversubscription и замедление.
- **GPU (MPS):** DL учится в float32 (AMP опционально, после проверки стабильности). Пока GPU учит DL, CPU параллельно гоняет GBM/Optuna — это два независимых пула.
- **RAM:** признаки хранятся в float32, DL-окна — через `sliding_window_view` без копирования. Всё живёт в памяти, кэш признаков лежит в parquet по хэшу.
- **Optuna:** SQLite-storage (`optuna.db`), несколько воркеров, `MedianPruner` по фолдам, лимит по времени на study.
- **MLflow:** локальный file store, у каждого run есть параметры, метрики по фолдам и ссылка на артефакт. `mlflow ui` — общий дашборд экспериментов для команды.
- **Если машина одна на команду:** очередь тяжёлых задач (`make tune-*` / `make train-dl` в tmux). Долгие прогоны (Optuna, DL, полный `reproduce`) запускаются **на ночь**, днём машина отдана интерактивной работе. Один владелец очереди — A.

### 2.14 Артефакты и воспроизводимость

```
artifacts/{task}/{timeframe}/{version}/
├── model/                 # для композита — рекурсивно: model/<child_name>/...
│   ├── *.txt | *.cbm | *.ubj | *.onnx | *.pt
│   └── spec.json          # тип модели + параметры (для factory)
├── pipeline.json          # конфиг FeaturePipeline
├── thresholds.json        # пороги + калибровка
└── metadata.json          # data_sha256, config_sha256, git_sha, seeds, mlflow_run_id, optuna_trials,
                           # train-период, метрики (фолды + holdout + CI), латентность, профиль
```

`make reproduce` — полный пайплайн. Детерминизм: GBM — бит-в-бит при фиксированных seed и потоках, DL на MPS — с допуском (метрика ± ε). Финальные веса хранятся в артефакте, переобучать для защиты не нужно.

---

## 3. Стандарты работы

### 3.1 Инструменты и гейты

| Что | Инструмент | Гейт |
|-----|-----------|------|
| Форматирование | `ruff format` | pre-commit + CI |
| Линтинг | `ruff check` | 0 ошибок |
| Типы | `mypy --strict` | 0 ошибок, `# type: ignore[code]` только с причиной |
| Тесты | `pytest` | все зелёные; `slow`/`e2e`/`perf` отдельно |
| Покрытие | `pytest-cov` (branch) | ≥ 80% всего, ≥ 90% для `core/`, `data/`, `features/`, `labeling/`, `evaluation/`, `models/ensemble/` |
| Зависимости | `uv` + `uv.lock` | lock закоммичен |

`make check` = `ruff format --check && ruff check && mypy && pytest -m "not slow and not e2e and not perf"`. Пока она красная, PR не мержится. `make check-all` дополнительно гоняет `slow`, `e2e` и `perf`, обязателен перед сдачей этапа.

### 3.2 Конфиг (`pyproject.toml`, фрагмент)

```toml
[project]
name = "ms-trend"
requires-python = ">=3.12"
dependencies = [   # runtime: то, что нужно сервису
  "numpy>=2.0", "pandas>=2.2", "pyarrow>=17", "scikit-learn>=1.5", "scipy>=1.13",
  "lightgbm>=4.5", "catboost>=1.2", "xgboost>=2.1", "onnxruntime>=1.19",
  "pydantic>=2.8", "pydantic-settings>=2.4", "pyyaml>=6",
  "fastapi>=0.115", "uvicorn[standard]>=0.30", "httpx>=0.27", "typer>=0.12",
]

[project.optional-dependencies]
train = ["torch>=2.5", "optuna>=4.0", "mlflow>=2.17", "onnx>=1.17"]

[dependency-groups]
dev = ["ruff>=0.7", "mypy>=1.13", "pytest>=8", "pytest-cov>=5", "pytest-xdist>=3",
       "hypothesis>=6", "pandas-stubs", "types-PyYAML", "pre-commit>=4"]

[tool.ruff]
line-length = 100
target-version = "py312"
src = ["src", "tests"]

[tool.ruff.lint]
select = ["E", "W", "F", "I", "N", "UP", "B", "A", "C4", "SIM", "RET", "PTH",
          "PL", "RUF", "ANN", "S", "T20", "PD", "NPY", "TC", "ERA", "PT"]
ignore = ["PD901"]

[tool.ruff.lint.per-file-ignores]
"tests/**" = ["S101", "PLR2004", "ANN"]

[tool.mypy]
python_version = "3.12"
strict = true
warn_unreachable = true
plugins = ["pydantic.mypy"]
files = ["src", "tests"]

[[tool.mypy.overrides]]
module = ["lightgbm.*", "catboost.*", "xgboost.*", "sklearn.*", "joblib.*",
          "onnxruntime.*", "onnx.*", "mlflow.*"]
ignore_missing_imports = true

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra --strict-markers --cov=ms_trend --cov-branch --cov-report=term-missing --cov-fail-under=80"
markers = ["slow: долгие тесты", "integration: API/пайплайн", "e2e: docker-контур",
           "perf: латентность", "mps: требует Apple GPU (skip, если недоступен)"]

[tool.coverage.report]
exclude_also = ["if TYPE_CHECKING:", "raise NotImplementedError", "@overload", "^\\s*\\.\\.\\.$"]
```

### 3.3 Правила кода

- **Типы:** публичные функции полностью аннотированы, `Any` в публичном API запрещён. Аргументы — `Sequence`/`Mapping`, возвращаемые значения — конкретные типы. Доменные значения — `StrEnum`/`IntEnum`. Массивы — `npt.NDArray[np.float32]`, тензоры — `torch.Tensor`.
- **Данные:** pydantic на границах, `@dataclass(frozen=True, slots=True)` внутри.
- **Устройство:** никаких `.cuda()` / `.to("mps")` в коде моделей, только `select_device()` из конфига. Тесты DL идут на CPU.
- **Функции** маленькие и чистые, `logging` вместо `print`, seed передаётся явно.
- **Эксперимент без трекинга не существует:** любой train/tune пишет run в MLflow. Цифры в отчёте ссылаются на run_id.
- **Ноутбуки** — только EDA. Логика из отчёта переносится в `src/` с тестом.
- **Секреты и данные** в git не попадают.

### 3.4 Тесты: что обязательно

- **Unit:** блоки признаков, разметчики, метрики, ресемплинг, сплиттер, каждый композит.
- **Property (hypothesis):** инварианты OHLC; **каузальность признаков и DL-окон**; отсутствие пересечений train/test с purge; OOF-индексы мета-модели не пересекаются с train базовых.
- **Golden:** event-F1 и задержка на ручном примере.
- **Models:** `fit → save → load → predict_proba` совпадает для каждой модели и **рекурсивно для композитов**; DL — overfit-one-batch и проверка формы выхода; **паритет ONNX ↔ PyTorch** (`atol=1e-4`).
- **Integration:** полный пайплайн на синтетике (мини-модели, секунды); API: схема, 422, детерминизм, профили `lite` и `full`.
- **Perf** (маркер `perf`): латентность `/v1/signal` в пределах бюджета.
- **E2e** (маркер `e2e`): docker-compose контур.

### 3.5 Git-процесс

- `main` защищён, ветки `feat/<area>-<short>`, Conventional Commits.
- PR ≤ ~300 строк, 1 ревьюер, зелёный `make check`.
- Изменение контрактов в `core/` — только через владельца ядра.
- Конфиги финальных моделей (`configs/models/*`, `configs/ensembles/*`) меняются через PR со ссылкой на MLflow run.

---

## 4. План работ

### 4.1 Роли (4 человека)

| Роль | Зона ответственности |
|------|----------------------|
| **A. Tech lead / Core, Infra & Service** | каркас, `core/`, CI, `FeaturePipeline`, registry (вкл. композиты), factory, tuning- и tracking-обвязка, ONNX-экспорт, `inference/`, Docker, перф-тесты, **очередь тяжёлых задач** |
| **B. Data, Labeling & Features** | EDA, валидация, resample, разметка, синтетика, **широкий набор признаков + отбор**, режимные и мульти-ТФ признаки, кэш |
| **C. Direction ML** | бейзлайны, LightGBM (этап 1), GBM-зоопарк + Optuna, **TCN/GRU для направления**, `HierarchicalDirection`, стекинг, этапы 1–2 |
| **D. Reversal ML & Signal** | разметка и модель разворотов, **`CandidateConfirmCascade`**, DL-подтверждение, event-метрики, этапы 3–4, fusion v1/v2, этап 5 |

**Для 3 человек:** A без изменений; B+C объединяются в «Data & Direction»; D без изменений и берёт себе разметку разворотов. DL — **опциональный трек**: его берёт тот, кто первым закрыл свой этап. Если DL никто не взял, лестница заканчивается на L3 + стекинге. Это нормально.

### 4.2 Фазы

Фазы даны в долях времени, длительность хакатона неизвестна. Этап 1 на L2 закрывается до старта тяжёлых моделей. 🌙 — прогон на ночь / в фоне.

| Фаза | Доля | Цель | A | B | C | D |
|------|------|------|---|---|---|---|
| **0. До данных** | ~10% | каркас, контракты, синтетика | repo, CI, `core/`, скелет сервиса, registry, MLflow-обвязка | синтетика, loader, validation, resample | бейзлайны + метрики направления на синтетике | ZigZag, event-метрики, golden-тесты |
| **1. Этап 1 на L0–L2** | ~25% | **базовый результат зафиксирован** | FeaturePipeline, `/v1/direction` (lite), интеграционные тесты | EDA, отчёт о данных, выбор разметки, базовые признаки | LightGBM, walk-forward, **отчёт этапа 1 v1** | датасет разворотов, L0–L2 для разворотов 1m |
| **2. Ширина + глубина** | ~30% | этапы 2–3, старт L3–L4 | Optuna-runner, ONNX-экспорт, профиль `full`, очередь 🌙 | признаки v2 (сотни), отбор, мульти-ТФ признаки | направление 5m…1D; GBM-зоопарк + Optuna 🌙; TCN 🌙 | каскад разворотов 1m, задержка, подбор порогов |
| **3. Ансамбли + сигнал** | ~25% | этапы 4–5, L5 | publishers, docker-compose, e2e, perf, `/v1/signal` | `TopDownMTF` (OOF старших ТФ) | стекинг/калибровка направления, ablation | развороты на старших ТФ, fusion v1 → v2, τ на OOF |
| **4. Финал** | ~10% | упаковка | README, `make reproduce` с нуля 🌙, финальные артефакты | отчёт по данным | итоговые отчёты + ablation | слайды, демо сигнала |

**Code freeze** — за ~10% до конца. Последний «тяжёлый» прогон 🌙 — не позже ночи перед freeze.

### 4.3 Синхронизация

- Стендап каждые 3–4 часа, по 5 минут. **Вечерний стендап планирует ночную очередь:** что запускаем, с какими лимитами, кто смотрит утром.
- `main` всегда рабочий: сервис поднимается, `make check` зелёный.
- Контракты замораживаются в конце фазы 0.
- Решения «принять ступень лестницы» — по ablation-таблице и CI, не на ощущениях.

### 4.4 Definition of Done для каждого этапа

1. Код в `main`, `make check-all` зелёный, покрытие не ниже порога.
2. Модель обучается одной командой и воспроизводимо, run залогирован в MLflow.
3. `reports/stage_N.md`: данные и период, разметка, сплит, **ablation L0→Lmax** с CI на holdout, задержка (для разворотов), выводы и ограничения.
4. Модель доступна через endpoint в профиле `lite` (и `full`, если L3+ принята), есть интеграционный тест, латентность в бюджете.
5. README обновлён.

### 4.5 Риски

| Риск | Митигация |
|------|-----------|
| Формат данных неизвестен | loader с маппингом колонок; до данных — синтетика |
| Неясное определение «направления» | несколько разметчиков за интерфейсом; вопрос партнёру в первый час |
| Утечка будущего | тест каузальности (признаки + DL-окна), purge/embargo, OOF-дисциплина, holdout один раз |
| **Переобучение на валидацию через массовый тюнинг** | nested walk-forward, штраф за std, лимит trials, bootstrap CI, число trials в отчёте |
| **Сложность без прироста** | лестница сложности, ablation; простая модель в финале — валидный исход |
| **DL съедает всё время** | DL — опциональный трек с таймбоксом; этап 1 закрыт на L2 до старта DL |
| **MPS: неподдерживаемые операции, недетерминизм** | `PYTORCH_ENABLE_MPS_FALLBACK=1`, fallback на CPU, допуск на воспроизводимость |
| **Инференс тяжёлого ансамбля не влезает в CPU-бюджет** | профили `lite/full`, ONNX, каскад запускает тяжёлую модель редко, perf-тест |
| Конкуренция за одну машину | очередь и ночные прогоны, лимиты потоков в конфиге |
| Мало данных на старших ТФ | сложность ограничена конфигом по ТФ |
| Неизвестный протокол интеграции | `Publisher` как порт, mock-consumer |
| Не успеваем всё | этапы независимы; этап 1 первым и полностью |

---

## 5. Ядро, которое делаю я (следующий шаг, не сейчас)

1. Каркас: `pyproject.toml` (runtime/train/dev), `Makefile`, pre-commit, CI, Dockerfile (без torch), docker-compose.
2. `core/`: типы, протоколы, схемы, конфиги, ошибки.
3. `data/`: loader, validation, resample, splits (walk-forward + purge + nested), synthetic.
4. `features/`: pipeline, базовые блоки, кэш, тест каузальности.
5. `labeling/`: ForwardReturn, ZigZag.
6. `models/`: обёртки бейзлайнов, LightGBM/CatBoost/XGBoost; `nn/` (device, causal windows, TCN, trainer, wrapper, ONNX-экспорт); `ensemble/` (bagging, blending, stacking, оба каскада, калибровка); factory; рекурсивный registry.
7. `tuning/` + `tracking/`: Optuna-runner с nested-целью, MLflow-трекер, NullTracker.
8. `evaluation/`: метрики, OOF store, параллельный backtest, bootstrap CI, генератор отчёта с ablation.
9. `inference/`: Predictor с профилями, FastAPI, publishers; `signal/fusion` v1.
10. `cli.py` + интеграционные тесты на синтетике (вкл. композиты и паритет ONNX).

После этого команда добавляет признаки, архитектуры и конфиги ансамблей и пишет отчёты, не трогая ядро.
