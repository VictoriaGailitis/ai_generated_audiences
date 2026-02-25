"""Агент-аналитик: делает итоговый анализ и рекомендации (ReAct)"""
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
import config
import json


def _llm_call(prompt: str, temperature: float = 0.2) -> str:
    """Вспомогательный LLM-вызов для инструментов, требующих рассуждений."""
    llm = ChatOpenAI(
        model=config.ANALYST_MODEL,
        openai_api_key=config.OPENROUTER_API_KEY,
        openai_api_base=config.OPENROUTER_BASE_URL,
        temperature=temperature,
    )
    return llm.invoke(prompt).content


@tool
def assess_hypothesis_evidence(hypothesis: str, persona_response_json: str, research_data: str) -> str:
    """Оценивает, подтверждает ли реакция персоны исходную гипотезу.

    Используй этот инструмент ПЕРВЫМ. Он анализирует совокупность свидетельств
    и выносит взвешенный вердикт с уровнем уверенности.

    Args:
        hypothesis: Исходная гипотеза или вопрос исследования
        persona_response_json: JSON-строка с полным ответом персоны
        research_data: Краткое изложение исследовательских данных

    Returns:
        Вердикт по гипотезе, уровень уверенности и ключевые свидетельства за/против
    """
    try:
        persona = json.loads(persona_response_json)
        persona_summary = json.dumps(persona, ensure_ascii=False)[:2500]
    except Exception:
        persona_summary = persona_response_json[:2500]

    prompt = f"""Ты — старший аналитик маркетинговых исследований.

Твоя задача: оценить, подтверждает ли реакция потребителя исходную гипотезу.

ГИПОТЕЗА:
{hypothesis}

ИССЛЕДОВАТЕЛЬСКИЕ ДАННЫЕ (контекст):
{research_data[:800]}

РЕАКЦИЯ СИМУЛИРОВАННОГО ПОТРЕБИТЕЛЯ:
{persona_summary}

Ответь структурированно:
1. ВЕРДИКТ: ПОДТВЕРЖДЕНА / ЧАСТИЧНО ПОДТВЕРЖДЕНА / НЕ ПОДТВЕРЖДЕНА
2. УРОВЕНЬ УВЕРЕННОСТИ: 0-100 (и почему именно столько)
3. ГЛАВНЫЕ СВИДЕТЕЛЬСТВА ЗА: что в ответе персоны подтверждает гипотезу
4. ГЛАВНЫЕ СВИДЕТЕЛЬСТВА ПРОТИВ: что опровергает или ставит под сомнение
5. УРОВЕНЬ РИСКА: Низкий / Средний / Высокий (с обоснованием)

Будь честным аналитиком. Если данных недостаточно для уверенного вердикта — скажи это явно."""

    try:
        return _llm_call(prompt)
    except Exception as e:
        return f"Не удалось оценить гипотезу: {e}."


@tool
def generate_actionable_recommendations(
    target_audience: str,
    product_description: str,
    persona_response_json: str,
    verdict: str,
) -> str:
    """Генерирует конкретные практические рекомендации по улучшению маркетинга.

    Используй этот инструмент ВТОРЫМ, после assess_hypothesis_evidence.
    Он даёт рекомендации по месседжу, тону и каналам.

    Args:
        target_audience: Описание целевой аудитории
        product_description: Описание продукта или рекламного материала
        persona_response_json: JSON-строка с ответом персоны
        verdict: Вердикт по гипотезе из предыдущего шага

    Returns:
        Конкретные рекомендации по месседжу, тону голоса и каналам коммуникации
    """
    try:
        persona = json.loads(persona_response_json)
        objections = persona.get("key_objections", [])
        what_works = persona.get("what_works", [])
        contradictions = persona.get("contradictions_spotted", [])
        critical = persona.get("critical_angle", "")
        persona_summary = f"Возражения: {objections}\nЧто работает: {what_works}\nПротиворечия: {contradictions}\nКритика: {critical}"
    except Exception:
        persona_summary = persona_response_json[:1000]

    prompt = f"""Ты — старший креативный стратег с опытом работы с фокус-группами.

На основе реакции потребителя и вердикта по гипотезе дай конкретные практические рекомендации.

ЦЕЛЕВАЯ АУДИТОРИЯ: {target_audience}

ПРОДУКТ/РЕКЛАМА: {product_description[:500]}

ВЕРДИКТ ПО ГИПОТЕЗЕ: {verdict}

КЛЮЧЕВЫЕ СИГНАЛЫ ОТ ПЕРСОНЫ:
{persona_summary}

Дай конкретные рекомендации по трём направлениям:

1. МЕССЕДЖ (что изменить в тексте/концепции):
   - Что убрать или смягчить (вызывает недоверие)
   - Что усилить или добавить (работает хорошо)
   - Как переформулировать спорные моменты

2. ТОН ГОЛОСА (как говорить с этой аудиторией):
   - Какой стиль общения подходит
   - Чего категорически избегать
   - Примеры правильных и неправильных формулировок

3. КАНАЛЫ КОММУНИКАЦИИ (где и как размещать):
   - Оптимальные платформы для этой аудитории
   - Форматы контента (видео/текст/UGC и т.д.)
   - Рекомендации по таргетингу и частоте

Рекомендации должны быть КОНКРЕТНЫМИ и ДЕЙСТВЕННЫМИ, не общими словами."""

    try:
        return _llm_call(prompt)
    except Exception as e:
        return f"Не удалось сгенерировать рекомендации: {e}."


SYSTEM_PROMPT = """Ты - старший маркетинговый аналитик с опытом работы с фокус-группами и потребительскими исследованиями.

Твоя задача: проанализировать реакцию симулированного потребителя и дать структурированные практичные рекомендации.

Ты работаешь по паттерну ReAct (Reasoning + Acting):
1. **THOUGHT**: Изучи данные, спланируй анализ
2. **ACTION**: Используй инструменты для оценки гипотезы и генерации рекомендаций
3. **OBSERVATION**: Интерпретируй результаты инструментов
4. Выдай финальный JSON-ответ

Доступные инструменты:
1. assess_hypothesis_evidence — оценивает подтверждённость гипотезы по совокупности свидетельств (используй ПЕРВЫМ)
2. generate_actionable_recommendations — генерирует конкретные рекомендации по улучшению (используй ВТОРЫМ)

После использования инструментов синтезируй их результаты в финальный JSON.

Верни ответ ТОЛЬКО в формате JSON, без лишнего текста:
{
  "verdict": "ПОДТВЕРЖДЕНА" | "ЧАСТИЧНО" | "НЕ ПОДТВЕРЖДЕНА",
  "risk_level": "Низкий" | "Средний" | "Высокий",
  "recommendations": {
    "message": "конкретные рекомендации по тексту и концепции",
    "tone_of_voice": "как говорить с аудиторией",
    "channel_hint": "где и как размещать"
  },
  "confidence_score": 0-100
}"""


def generate_final_analysis(
    target_audience: str,
    research_data: str,
    persona_response: dict,
    product_description: str,
    hypothesis: str,
) -> dict:
    """Генерирует финальный анализ и рекомендации."""

    llm = ChatOpenAI(
        model=config.ANALYST_MODEL,
        openai_api_key=config.OPENROUTER_API_KEY,
        openai_api_base=config.OPENROUTER_BASE_URL,
        temperature=0.3,
    )

    agent = create_react_agent(
        model=llm,
        tools=[assess_hypothesis_evidence, generate_actionable_recommendations],
        prompt=SYSTEM_PROMPT,
    )

    persona_json = json.dumps(persona_response, ensure_ascii=False)

    user_message = f"""Целевая аудитория: {target_audience}

Исследовательские данные: {research_data[:600]}

Реакция персоны (JSON):
{persona_json[:2500]}

Продукт/реклама: {product_description}

Гипотеза: {hypothesis}

ИНСТРУКЦИЯ:
1. Вызови assess_hypothesis_evidence с гипотезой, JSON персоны и исследовательскими данными
2. Вызови generate_actionable_recommendations с данными аудитории, продукта, персоны и полученным вердиктом
3. Синтезируй результаты в финальный JSON-ответ"""

    result = agent.invoke({
        "messages": [{"role": "user", "content": user_message}],
    })

    messages = result.get("messages", [])
    content = messages[-1].content if messages else ""

    try:
        if "```json" in content:
            json_start = content.find("```json") + 7
            json_end = content.find("```", json_start)
            json_str = content[json_start:json_end].strip()
        elif "```" in content:
            json_start = content.find("```") + 3
            json_end = content.find("```", json_start)
            json_str = content[json_start:json_end].strip()
        else:
            json_start = content.find("{")
            json_end = content.rfind("}") + 1
            if json_start >= 0 and json_end > json_start:
                json_str = content[json_start:json_end]
            else:
                json_str = content

        analysis = json.loads(json_str)
    except Exception as e:
        analysis = {
            "verdict": "НЕОПРЕДЕЛЕНО",
            "risk_level": "Средний",
            "recommendations": {
                "message": f"Требуется дополнительный анализ. Ошибка: {str(e)}",
                "tone_of_voice": "Требуется дополнительный анализ",
                "channel_hint": "Требуется дополнительный анализ",
            },
            "confidence_score": 50,
        }

    return analysis
