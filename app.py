"""Streamlit приложение для AI-симулятора потребителя"""
import streamlit as st
import json
import time
import uuid
import config

# Проверка конфигурации
if not config.OPENROUTER_API_KEY or config.OPENROUTER_API_KEY == "your_openrouter_api_key_here":
    st.error("Не настроен OPENROUTER_API_KEY. Пожалуйста, создайте файл .env и укажите ваш API ключ.")
    st.stop()

if not config.TAVILY_API_KEY or config.TAVILY_API_KEY == "your_tavily_api_key_here":
    st.error("Не настроен TAVILY_API_KEY. Пожалуйста, создайте файл .env и укажите ваш API ключ.")
    st.stop()

from pipeline import stream_request

# Настройка страницы
st.set_page_config(
    page_title="AI-симулятор потребителя",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI-симулятор потребителя")
st.markdown("""
**Протестируйте ваши маркетинговые гипотезы с помощью симулированной целевой аудитории**

Этот инструмент позволяет "поговорить" с виртуальным потребителем и получить инсайты за минуты вместо недель.
""")

# ── Константы для отображения ──────────────────────────────────────────

PERSONA_LABELS = [
    "Эмоциональная",
    "Рациональная",
    "Социальная",
    "Критическая",
    "Лояльная",
]

# ── Инициализация session state ────────────────────────────────────────

if "results" not in st.session_state:
    st.session_state.results = None
if "processing" not in st.session_state:
    st.session_state.processing = False

# ── Форма ввода ────────────────────────────────────────────────────────

with st.form("research_form"):
    st.subheader("📝 Описание исследования")

    target_audience = st.text_area(
        "Опишите вашу целевую аудиторию:",
        placeholder="Например: Девушки 22-30 лет, Москва/СПб, доход средний, интересуются экологией и йогой, устали от навязчивой рекламы",
        height=100
    )

    product_description = st.text_area(
        "Что вы хотите протестировать? (Вставьте текст рекламы/опишите продукт):",
        placeholder="Вставьте текст рекламы, описание продукта или концепцию упаковки...",
        height=150
    )

    hypothesis = st.text_input(
        "Главная гипотеза/вопрос:",
        placeholder="Например: Сработает ли наш эко-месседж или покажется 'зеленым пиаром'?"
    )

    submitted = st.form_submit_button("🚀 Запустить анализ", use_container_width=True)


# ── Вспомогательные функции для отображения шагов ──────────────────────


def _render_step_header(label: str, status: str) -> str:
    """Рендерит строку шага с иконкой статуса."""
    icons = {"pending": "⏳", "running": "🔄", "completed": "✅"}
    return f"{icons.get(status, '⏳')} {label}"


def _render_steps(container, steps: list[dict]):
    """Перерисовывает весь блок шагов в контейнере."""
    with container:
        for step in steps:
            header = _render_step_header(step["label"], step["status"])
            st.markdown(f"### {header}")

            if step["node"] == "persona" and step["data"]:
                with st.expander("Показать реакцию персоны", expanded=False):
                    st.json(step["data"])

            elif step["status"] == "completed" and step["data"] is not None:
                with st.expander("Показать ответ", expanded=False):
                    if step["node"] == "researcher":
                        st.markdown(step["data"].get("research_data", ""))
                    elif step["node"] == "analyst":
                        st.json(step["data"].get("analysis", {}))
                    else:
                        st.json(step["data"])

            elif step["status"] == "running":
                st.caption("Выполняется...")


# ── Обработка формы (streaming) ────────────────────────────────────────

if submitted:
    if not target_audience or not product_description:
        st.error("⚠️ Пожалуйста, заполните все обязательные поля")
    else:
        st.session_state.processing = True
        st.session_state.results = None

        st.divider()
        st.header("⚙️ Выполнение пайплайна")

        # Состояние шагов для live-обновления
        steps = [
            {"node": "researcher", "label": "🔍 Ресерчер: поиск информации о ЦА", "status": "pending", "data": None},
            {"node": "persona", "label": "👤 Персона: симуляция реакции", "status": "pending", "data": None},
            {"node": "analyst", "label": "📊 Аналитик: формирование рекомендаций", "status": "pending", "data": None},
        ]

        # Контейнер для шагов — перерисовывается при каждом обновлении
        steps_container = st.empty()
        researcher_attempt = 0
        final_result = None

        try:
            # Помечаем первый шаг как running
            steps[0]["status"] = "running"
            _render_steps(steps_container.container(), steps)

            thread_id = str(uuid.uuid4())[:8]

            for event in stream_request(
                target_audience=target_audience,
                product_description=product_description,
                hypothesis=hypothesis,
                thread_id=thread_id,
            ):
                node = event["node"]

                if node == "__end__":
                    final_result = event["result"]
                    break

                data = event["data"]

                if node == "researcher":
                    researcher_attempt += 1
                    steps[0]["data"] = data
                    steps[0]["status"] = "completed"
                    if researcher_attempt > 1:
                        steps[0]["label"] = f"🔍 Ресерчер: поиск информации о ЦА (попытка {researcher_attempt})"
                    # Пометить персон как running
                    steps[1]["status"] = "running"

                elif node == "persona":
                    steps[1]["data"] = data.get("persona_response", {})
                    steps[1]["status"] = "completed"
                    steps[2]["status"] = "running"

                elif node == "analyst":
                    steps[2]["data"] = data
                    steps[2]["status"] = "completed"

                # Перерисовываем шаги
                _render_steps(steps_container.container(), steps)

            # Если аналитик вернул назад к ресерчеру (low confidence loop),
            # шаги уже отражают это через повторные события

            st.session_state.results = final_result
            st.session_state.processing = False
            st.rerun()

        except Exception as e:
            st.error(f"❌ Ошибка при обработке: {str(e)}")
            st.session_state.processing = False


# ── Отображение финальных результатов ──────────────────────────────────

if st.session_state.results:
    result = st.session_state.results

    st.divider()
    st.header("📊 Результаты анализа")

    # Основные метрики
    col1, col2, col3 = st.columns(3)

    with col1:
        verdict = result.get("verdict", "")
        verdict_emoji = "✅" if "ПОДТВЕРЖДЕНА" in verdict else "❌" if "НЕ ПОДТВЕРЖДЕНА" in verdict else "⚠️"
        st.metric("Вердикт", f"{verdict_emoji} {verdict}")

    with col2:
        risk_colors = {"Низкий": "🟢", "Средний": "🟡", "Высокий": "🔴"}
        risk_level = result.get("risk_level", "")
        risk_emoji = risk_colors.get(risk_level, "⚪")
        st.metric("Уровень риска", f"{risk_emoji} {risk_level}")

    with col3:
        st.metric("Уверенность анализа", f"{result.get('confidence_score', 50)}/100")

    # ── Реакция персоны ────────────────────────────────────────────────

    st.subheader("👤 Реакция симулированного потребителя")

    persona = result.get("persona_response", {})

    if persona.get("persona_name"):
        st.caption(f"Персона: {persona.get('persona_name')}")

    st.markdown("**Первая реакция:**")
    st.info(persona.get("initial_reaction", ""))

    if persona.get("inner_monologue"):
        st.markdown("**Внутренний монолог:**")
        st.write(persona.get("inner_monologue", ""))

    col_angles1, col_angles2 = st.columns(2)

    with col_angles1:
        if persona.get("emotional_angle"):
            st.markdown("**😊 Эмоциональный взгляд:**")
            st.write(persona.get("emotional_angle", ""))
        if persona.get("rational_angle"):
            st.markdown("**🧮 Рациональный взгляд:**")
            st.write(persona.get("rational_angle", ""))
        if persona.get("naive_angle"):
            st.markdown("**🌱 Взгляд новичка:**")
            st.write(persona.get("naive_angle", ""))

    with col_angles2:
        if persona.get("social_angle"):
            st.markdown("**📱 Социальный взгляд:**")
            st.write(persona.get("social_angle", ""))
        if persona.get("critical_angle"):
            st.markdown("**🔍 Критический взгляд:**")
            st.write(persona.get("critical_angle", ""))

    if persona.get("contradictions_spotted"):
        st.markdown("**⚠️ Замеченные противоречия:**")
        for i, item in enumerate(persona["contradictions_spotted"], 1):
            st.error(f"{i}. {item}")

    if persona.get("key_objections"):
        st.markdown("**Ключевые возражения:**")
        for i, objection in enumerate(persona["key_objections"], 1):
            st.warning(f"{i}. {objection}")

    if persona.get("what_works"):
        st.markdown("**Что работает:**")
        for item in persona["what_works"]:
            st.success(f"✓ {item}")

    if persona.get("social_reaction"):
        st.markdown("**Реакция в соцсетях:**")
        st.caption(persona.get("social_reaction", ""))

    st.metric("Уровень доверия", f"{persona.get('trust_level', 50)}/100")

    # ── Рекомендации ───────────────────────────────────────────────────

    st.subheader("💡 Рекомендации")

    recommendations = result.get("recommendations", {})

    st.markdown("**По месседжу:**")
    st.write(recommendations.get("message", "Нет рекомендаций"))

    st.markdown("**По тону голоса:**")
    st.write(recommendations.get("tone_of_voice", "Нет рекомендаций"))

    st.markdown("**По каналам коммуникации:**")
    st.write(recommendations.get("channel_hint", "Нет рекомендаций"))

    # ── Дополнительная информация ──────────────────────────────────────

    with st.expander("🔧 Дополнительная информация (для отладки)"):
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Попыток ресерчера", result.get("researcher_retries", 0))
        with col_b:
            st.metric("Итераций аналитика", result.get("analyst_loops", 0))

        st.markdown("**Данные ресерчера:**")
        with st.expander("Показать"):
            st.markdown(result.get("_research_data", ""))

        st.markdown("**Реакция персоны (JSON):**")
        with st.expander("Показать"):
            st.json(result.get("persona_response", {}))

        st.markdown("**Полный результат (JSON):**")
        with st.expander("Показать"):
            st.json(result)

    # Кнопка для нового анализа
    if st.button("🔄 Новый анализ", use_container_width=True):
        st.session_state.results = None
        st.rerun()

# ── Сайдбар ────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("ℹ️ О системе")
    st.markdown("""
    **Мультиагентная система (LangGraph):**

    1. 🔍 **Ресерчер** — ищет информацию о ЦА (retry при ошибках)
    2. 👥 **5 Персон** — параллельная симуляция реакций
    3. 📊 **Аналитик** — итоговые рекомендации (re-research при низком confidence)

    **Технологии:**
    - LangGraph StateGraph для оркестрации
    - LangGraph create_react_agent для агентов
    - MemorySaver для checkpointing
    - OpenRouter для LLM
    - Tavily для поиска
    """)

    st.divider()

    st.markdown("**Настройки:**")
    if st.button("Очистить кэш"):
        st.cache_data.clear()
        st.success("Кэш очищен")
