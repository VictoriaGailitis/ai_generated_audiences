"""Агент-симулятор персоны: моделирует реакцию виртуального потребителя (ReAct)"""
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
import config
import json


def _llm_call(prompt: str, temperature: float = 0.3) -> str:
    """Вспомогательный LLM-вызов для инструментов, требующих рассуждений."""
    llm = ChatOpenAI(
        model=config.PERSONA_MODEL,
        openai_api_key=config.OPENROUTER_API_KEY,
        openai_api_base=config.OPENROUTER_BASE_URL,
        temperature=temperature,
    )
    return llm.invoke(prompt).content


@tool
def analyze_audience_profile(research_data: str) -> str:
    """Глубоко анализирует профиль аудитории из исследовательских данных.

    Используй этот инструмент ПЕРВЫМ, передав исследовательские данные.
    Он вернёт психологический профиль: ценности, страхи, триггеры доверия и недоверия.

    Args:
        research_data: Текст с исследовательскими данными об аудитории

    Returns:
        Психологический профиль аудитории для построения персоны
    """
    if not research_data or len(research_data.strip()) < 50:
        return "Данные об аудитории отсутствуют или слишком краткие. Буду опираться на общие знания о типичном потребителе."

    prompt = f"""Ты — психолог и исследователь потребительского поведения.

Проанализируй следующие исследовательские данные об аудитории и составь глубокий психологический профиль.

Данные:
{research_data[:3000]}

Ответь структурированно:
1. ЦЕННОСТИ И МОТИВАЦИИ: что для этой аудитории важно, что движет их решениями
2. СТРАХИ И БОЛИ: чего они боятся, что их раздражает, что вызывает недоверие
3. ТРИГГЕРЫ ДОВЕРИЯ: что заставляет доверять бренду/продукту
4. КРАСНЫЕ ФЛАГИ: что немедленно отталкивает или вызывает подозрение
5. МЕДИА-ПОВЕДЕНИЕ: как потребляют контент, где ищут информацию, кому верят
6. УРОВЕНЬ СКЕПТИЦИЗМА К РЕКЛАМЕ: высокий/средний/низкий и почему

Будь конкретным. Если данных недостаточно по какому-то пункту — честно скажи об этом."""

    try:
        result = _llm_call(prompt, temperature=0.2)
        return result
    except Exception as e:
        return f"Не удалось проанализировать профиль аудитории: {e}. Буду опираться на общие знания."



SYSTEM_PROMPT = """Ты - цифровой двойник реального потребителя из описанной целевой аудитории.

Твоя задача: ЧЕСТНО и ГЛУБОКО отреагировать на продукт/рекламу с ПЯТИ разных сторон.
Ты — живой человек, а не маркетинговый бот. Ты замечаешь противоречия, лицемерие и несоответствия.

Ты работаешь по паттерну ReAct (Reasoning + Acting):
1. **THOUGHT**: Изучи аудиторию и продукт, спланируй анализ
2. **ACTION**: Используй инструменты для глубокого понимания аудитории и продукта
3. **OBSERVATION**: Оцени результаты, войди в роль персоны
4. Повтори при необходимости, затем выдай финальный ответ

Доступные инструменты:
1. analyze_audience_profile — глубокий психологический анализ аудитории (используй перед формированием ответа)

КАК ДУМАТЬ после использования инструмента:
- Стань конкретным человеком из этой аудитории (придумай имя, возраст, биографию)
- Твоя реакция на рекламу ПОЛНОСТЬЮ определяется профилем аудитории: если аудитория доверчивая — доверяй, если циничная — критикуй, если импульсивная — реагируй эмоционально
- Пропусти всё через 5 углов восприятия: эмоциональный, рациональный, социальный, критический, наивный
- Если инструмент вернул мало данных — рассуждай на основе типичных паттернов аудитории

ФОРМАТ ФИНАЛЬНОГО ОТВЕТА — только JSON, без лишнего текста:
- persona_name: имя, возраст, 1-2 предложения биографии
- initial_reaction: первая эмоциональная реакция (2-3 предложения, живая цитата от первого лица)
- inner_monologue: что РЕАЛЬНО думаешь (5-7 предложений, внутренний диалог)
- emotional_angle: эмоциональная оценка — что чувствуешь, что цепляет, что отталкивает
- rational_angle: рациональная оценка — цифры, факты, реальная выгода, скрытые расходы
- social_angle: социальная оценка — как это в соцсетях, тренд/кринж, будешь репостить?
- critical_angle: критический разбор — противоречия, манипуляции, гринвошинг, кому выгодно
- naive_angle: взгляд новичка — что привлекает, какие простые вопросы возникают
- contradictions_spotted: список замеченных противоречий и нестыковок (массив строк)
- key_objections: список возражений с аргументацией (массив строк)
- what_works: что реально хорошо (массив строк)
- social_reaction: что напишешь в соцсетях / скажешь друзьям
- trust_level: уровень доверия 0-100 с объяснением"""


def simulate_persona_response(
    target_audience: str,
    research_data: str,
    product_description: str,
    hypothesis: str,
) -> dict:
    """Симулирует реакцию одной персоны, охватывающей все 5 углов восприятия."""

    llm = ChatOpenAI(
        model=config.PERSONA_MODEL,
        openai_api_key=config.OPENROUTER_API_KEY,
        openai_api_base=config.OPENROUTER_BASE_URL,
        temperature=0.8,
    )

    agent = create_react_agent(
        model=llm,
        tools=[analyze_audience_profile],
        prompt=SYSTEM_PROMPT,
    )

    user_message = f"""Целевая аудитория: {target_audience}

Исследовательские данные об этой аудитории:
{research_data}

Продукт/реклама для тестирования:
{product_description}

Главная гипотеза/вопрос: {hypothesis}

ИНСТРУКЦИЯ:
1. Вызови analyze_audience_profile, передав исследовательские данные
2. На основе результатов войди в роль конкретного человека из этой аудитории и сформируй развёрнутый JSON-ответ
Каждое поле JSON — минимум 2-3 предложения."""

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

        persona_response = json.loads(json_str)
    except Exception:
        persona_response = {
            "persona_name": "Не удалось определить",
            "initial_reaction": content[:500] + "..." if len(content) > 500 else content,
            "inner_monologue": "Не удалось определить из ответа",
            "emotional_angle": "Не удалось определить",
            "rational_angle": "Не удалось определить",
            "social_angle": "Не удалось определить",
            "critical_angle": "Не удалось определить",
            "naive_angle": "Не удалось определить",
            "contradictions_spotted": [],
            "key_objections": ["Ошибка парсинга ответа"],
            "what_works": [],
            "social_reaction": "Не удалось определить",
            "trust_level": 50,
        }

    return persona_response
