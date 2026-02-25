# Архитектура мультиагентной системы

## Граф пайплайна

```
START
  ↓
[Ресерчер] ──(ошибка, есть попытки)──→ [Ресерчер] (retry)
  │
  └──(успех или попытки исчерпаны)──→ [Персона]
                                           │
                                           ↓
                                       [Аналитик]
                                           │
                    (confidence < 40, первый раз)──→ [Ресерчер]
                                           │
                                  (иначе)──→ END
```

Реализован через **LangGraph StateGraph** с `MemorySaver` для checkpointing и `stream_mode="updates"` для потоковых обновлений UI.

## Состояние пайплайна (`PipelineState`)

```python
target_audience: str
product_description: str
hypothesis: str
session_id: str

research_data: Optional[str]
researcher_retries: int

persona_response: Optional[dict]

analysis: Optional[dict]
analyst_loops: int

error: Optional[str]
```

## Агенты

Все три агента используют `create_react_agent` из LangGraph. Паттерн ReAct: **THOUGHT → ACTION → OBSERVATION → повтор → финальный ответ**.

---

### Агент-Ресерчер

**Файл:** `agents/researcher.py`
**Модель:** `openai/gpt-oss-120b:free`
**Температура:** 0.3

**Инструменты:**
- `TavilySearchResults` — реальный веб-поиск

**Поведение:**
- Обязан использовать поиск; ответ "из головы" отклоняется
- Минимум 3-4 разных поисковых запроса
- Поиск на языке аудитории, с учётом страны
- Фокус на данных 2024-2026
- Цитирует источники с URL

**Выход:** структурированный markdown с разделами: демографика, психографика, поведенческие паттерны, отношение к рекламе, тренды, кейсы, риски и красные флаги, ключевые инсайты.

---

### Агент-Симулятор Персоны

**Файл:** `agents/persona_simulator.py`
**Модель:** `meta-llama/llama-3.3-70b-instruct:free`
**Температура:** 0.8

**Инструменты:**
- `analyze_audience_profile(research_data)` — LLM sub-call (температура 0.2)
  Строит психологический профиль аудитории: ценности и мотивации, страхи и боли, триггеры доверия, красные флаги, медиа-поведение, уровень скептицизма к рекламе.

**Ключевой принцип:** реакция персоны полностью определяется профилем аудитории. Доверчивая аудитория реагирует иначе, чем циничная — нет универсального фильтра скептика.

**Выход JSON:**

| Поле | Описание |
|---|---|
| `persona_name` | Имя, возраст, краткая биография |
| `initial_reaction` | Первая эмоциональная реакция (цитата от первого лица) |
| `inner_monologue` | Внутренний монолог, 5-7 предложений |
| `emotional_angle` | Эмоциональная оценка |
| `rational_angle` | Рациональная оценка: факты, выгода, скрытые расходы |
| `social_angle` | Социальная оценка: тренд/кринж, репосты |
| `critical_angle` | Критический разбор: противоречия, кому выгодно |
| `naive_angle` | Взгляд новичка: простые вопросы |
| `contradictions_spotted` | Список замеченных противоречий (массив) |
| `key_objections` | Возражения с аргументацией (массив) |
| `what_works` | Что реально работает (массив) |
| `social_reaction` | Что напишет в соцсетях / скажет друзьям |
| `trust_level` | Уровень доверия 0-100 с объяснением |

---

### Агент-Аналитик

**Файл:** `agents/analyst.py`
**Модель:** `mistralai/mistral-small-3.1-24b-instruct:free`
**Температура:** 0.3

**Инструменты:**
- `assess_hypothesis_evidence(hypothesis, persona_response_json, research_data)` — LLM sub-call
  Взвешивает свидетельства за/против гипотезы. Возвращает вердикт, уровень уверенности 0-100, главные аргументы за и против, уровень риска.

- `generate_actionable_recommendations(target_audience, product_description, persona_response_json, verdict)` — LLM sub-call
  Генерирует конкретные рекомендации по трём направлениям: месседж (что убрать/усилить/переформулировать), тон голоса (стиль, чего избегать, примеры), каналы (платформы, форматы, таргетинг).

**Выход JSON:**

| Поле | Описание |
|---|---|
| `verdict` | ПОДТВЕРЖДЕНА / ЧАСТИЧНО / НЕ ПОДТВЕРЖДЕНА |
| `risk_level` | Низкий / Средний / Высокий |
| `recommendations.message` | Рекомендации по тексту и концепции |
| `recommendations.tone_of_voice` | Как говорить с аудиторией |
| `recommendations.channel_hint` | Где и как размещать |
| `confidence_score` | Уверенность в анализе 0-100 |

---

## Поток данных

```
target_audience + product_description + hypothesis
          ↓
    [Ресерчер]
    TavilySearch × 3-4
          ↓ research_data
    [Персона]
    analyze_audience_profile(research_data)
          ↓ persona_response (JSON)
    [Аналитик]
    assess_hypothesis_evidence(...)
    generate_actionable_recommendations(...)
          ↓ analysis (JSON)
    _format_result() → финальный результат
```

## Обработка ошибок и fallback

- **Ресерчер:** при исключении возвращает строку с префиксом `_RESEARCH_ERROR_PREFIX`; conditional edge запускает retry
- **Персона:** при исключении возвращает заглушку с `trust_level: 50`
- **Аналитик:** при исключении возвращает заглушку с `confidence_score: 0`
- **Инструменты (sub-calls):** каждый обёрнут в `try/except` — при ошибке возвращает текстовое сообщение, чтобы главный агент мог продолжить рассуждение

## Технологии

| Технология | Роль |
|---|---|
| LangGraph StateGraph | Оркестрация агентов, conditional edges, checkpointing |
| LangGraph `create_react_agent` | ReAct агенты для всех трёх ролей |
| LangChain `ChatOpenAI` | Унифицированный клиент LLM |
| OpenRouter | Провайдер LLM (бесплатные тиры) |
| Tavily | Веб-поиск для ресерчера |
| Streamlit | UI с live-обновлениями через `st.empty()` |
| MemorySaver | Checkpointing состояния пайплайна |
