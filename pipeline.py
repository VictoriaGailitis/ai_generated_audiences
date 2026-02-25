"""Основной пайплайн обработки запроса — Мультиагентная система на LangGraph StateGraph.

Граф:
    START → researcher ─┬─(success)─→ persona → analyst
                        │                         │
                        └─(fail, retries < max)   │
                              → researcher     ┌──┤
                                               │  ▼
                                (low conf,  ◄──┘  END
                                 1st time)
                                  → researcher
"""
import uuid
from typing import TypedDict, Optional

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

import config
from agents.researcher import research_audience
from agents.persona_simulator import simulate_persona_response
from agents.analyst import generate_final_analysis


# ── Маркер ошибки ресерчера ────────────────────────────────────────────

_RESEARCH_ERROR_PREFIX = "Не удалось получить данные из интернета."


# ── Состояние пайплайна ───────────────────────────────────────────────


class PipelineState(TypedDict):
    """Общее состояние мультиагентного пайплайна."""
    target_audience: str
    product_description: str
    hypothesis: str
    session_id: str

    # Результат ресерчера
    research_data: Optional[str]
    researcher_retries: int

    # Результат персоны (одна комплексная)
    persona_response: Optional[dict]

    # Результат аналитика
    analysis: Optional[dict]
    analyst_loops: int  # сколько раз analyst уже возвращал на доработку

    error: Optional[str]


# ── Узлы графа ─────────────────────────────────────────────────────────


def researcher_node(state: PipelineState) -> dict:
    """Ресерчер: ищет информацию о ЦА. Поддерживает retry."""
    retries = state.get("researcher_retries", 0)
    attempt = retries + 1
    print(f"🔍 Агент-ресерчер ищет информацию (попытка {attempt})...")

    try:
        research_data = research_audience(
            state["target_audience"],
            state.get("product_description", ""),
            state.get("hypothesis", ""),
        )
    except Exception as e:
        print(f"Ошибка в ресерчере (попытка {attempt}): {e}")
        research_data = f"{_RESEARCH_ERROR_PREFIX} Ошибка: {str(e)}"

    return {
        "research_data": research_data,
        "researcher_retries": attempt,
    }


def persona_node(state: PipelineState) -> dict:
    """Персона: симулирует комплексную реакцию потребителя."""
    print("👤 Персона анализирует реакцию...")

    try:
        response = simulate_persona_response(
            target_audience=state["target_audience"],
            research_data=state["research_data"],
            product_description=state["product_description"],
            hypothesis=state["hypothesis"],
        )
    except Exception as e:
        print(f"Ошибка в персоне: {e}")
        response = {
            "persona_name": "Ошибка",
            "initial_reaction": f"Ошибка при симуляции: {str(e)}",
            "inner_monologue": "Не удалось определить",
            "key_objections": ["Ошибка обработки"],
            "what_works": [],
            "trust_level": 50,
        }

    return {"persona_response": response}


def analyst_node(state: PipelineState) -> dict:
    """Аналитик: формирует итоговые рекомендации на базе реакции персоны."""
    loops = state.get("analyst_loops", 0)
    print(f"📊 Агент-аналитик формирует рекомендации (итерация {loops + 1})...")

    persona = state.get("persona_response", {})

    try:
        analysis = generate_final_analysis(
            target_audience=state["target_audience"],
            research_data=state["research_data"],
            persona_response=persona,
            product_description=state["product_description"],
            hypothesis=state["hypothesis"],
        )
    except Exception as e:
        print(f"Ошибка в аналитике: {e}")
        analysis = {
            "verdict": "ОШИБКА",
            "risk_level": "Не определен",
            "recommendations": {
                "message": f"Ошибка при анализе: {str(e)}",
                "tone_of_voice": "Требуется дополнительный анализ",
                "channel_hint": "Требуется дополнительный анализ",
            },
            "confidence_score": 0,
        }

    return {
        "analysis": analysis,
        "analyst_loops": loops + 1,
    }


# ── Условные маршруты (conditional edges) ──────────────────────────────


def after_researcher(state: PipelineState) -> str:
    """После ресерчера: retry при ошибке, иначе запуск персон последовательно."""
    research_data = state.get("research_data", "")
    retries = state.get("researcher_retries", 0)

    # Ошибка + ещё есть попытки → retry
    if (
        research_data.startswith(_RESEARCH_ERROR_PREFIX)
        and retries < config.MAX_RESEARCHER_RETRIES
    ):
        print(f"⚠️ Ресерчер вернул ошибку, повторная попытка ({retries}/{config.MAX_RESEARCHER_RETRIES})...")
        return "researcher"

    # Успех (или исчерпаны попытки) → персона
    print("✅ Ресерчер завершён, запуск персоны...")
    return "persona"


def after_analyst(state: PipelineState) -> str:
    """После аналитика: если confidence низкий и ещё не делали re-research → назад."""
    analysis = state.get("analysis") or {}
    confidence = analysis.get("confidence_score", 100)
    loops = state.get("analyst_loops", 0)

    if confidence < config.LOW_CONFIDENCE_THRESHOLD and loops <= 1:
        print(
            f"⚠️ Confidence ({confidence}) ниже порога ({config.LOW_CONFIDENCE_THRESHOLD}), "
            f"отправляем ресерчера на повторное исследование..."
        )
        return "researcher"

    return END


# ── Сборка графа ───────────────────────────────────────────────────────


def build_pipeline():
    """Собирает и компилирует LangGraph StateGraph пайплайн."""

    graph = StateGraph(PipelineState)

    # Узлы
    graph.add_node("researcher", researcher_node)
    graph.add_node("persona", persona_node)
    graph.add_node("analyst", analyst_node)

    # Рёбра
    graph.add_edge(START, "researcher")

    # После ресерчера: conditional → retry ИЛИ персона
    graph.add_conditional_edges(
        "researcher",
        after_researcher,
        {"researcher": "researcher", "persona": "persona"},
    )

    # Персона → аналитик
    graph.add_edge("persona", "analyst")

    # После аналитика: conditional → END ИЛИ обратно к ресерчеру
    graph.add_conditional_edges(
        "analyst",
        after_analyst,
        ["researcher", END],
    )

    return graph


# Компилируем граф с checkpointer для поддержки resumable sessions
_memory = MemorySaver()
_pipeline = build_pipeline().compile(checkpointer=_memory)


# ── Публичный API ──────────────────────────────────────────────────────


def _make_initial_state(
    target_audience: str,
    product_description: str,
    hypothesis: str,
    session_id: str,
) -> PipelineState:
    return {
        "target_audience": target_audience,
        "product_description": product_description,
        "hypothesis": hypothesis,
        "session_id": session_id,
        "research_data": None,
        "researcher_retries": 0,
        "persona_response": None,
        "analysis": None,
        "analyst_loops": 0,
        "error": None,
    }


def _format_result(final_state: dict, session_id: str) -> dict:
    """Формирует итоговый результат из финального состояния графа."""
    analysis = final_state.get("analysis") or {}
    persona = final_state.get("persona_response") or {}
    research_data = final_state.get("research_data") or ""

    return {
        "synthetic_session_id": session_id,
        "verdict": analysis.get("verdict", "НЕОПРЕДЕЛЕНО"),
        "risk_level": analysis.get("risk_level", "Средний"),
        "persona_response": persona,
        "recommendations": analysis.get("recommendations", {
            "message": "",
            "tone_of_voice": "",
            "channel_hint": "",
        }),
        "confidence_score": analysis.get("confidence_score", 50),
        "researcher_retries": final_state.get("researcher_retries", 0),
        "analyst_loops": final_state.get("analyst_loops", 0),
        "_research_data": research_data,
    }


def stream_request(
    target_audience: str,
    product_description: str,
    hypothesis: str,
    thread_id: str | None = None,
):
    """
    Потоковая обработка запроса — генератор, который yield-ит событие
    после завершения каждого узла графа.

    Каждый yield — dict:
        {
            "node": "researcher" | "persona" | "analyst",
            "data": {<выход узла>},
        }

    Последний yield:
        {
            "node": "__end__",
            "result": {<итоговый результат>},
        }
    """
    session_id = thread_id or str(uuid.uuid4())[:8]
    initial_state = _make_initial_state(
        target_audience, product_description, hypothesis, session_id,
    )
    invoke_config = {"configurable": {"thread_id": session_id}}

    # Собираем финальное состояние по мере стриминга
    accumulated_state = dict(initial_state)

    for event in _pipeline.stream(
        initial_state, config=invoke_config, stream_mode="updates",
    ):
        for node_name, node_output in event.items():
            # Обновляем accumulated_state
            for key, value in node_output.items():
                accumulated_state[key] = value

            yield {
                "node": node_name,
                "data": node_output,
            }

    yield {
        "node": "__end__",
        "result": _format_result(accumulated_state, session_id),
    }


def process_request(
    target_audience: str,
    product_description: str,
    hypothesis: str,
    thread_id: str | None = None,
) -> dict:
    """Блокирующая обёртка над stream_request() для обратной совместимости."""
    result = None
    for event in stream_request(
        target_audience, product_description, hypothesis, thread_id,
    ):
        if event["node"] == "__end__":
            result = event["result"]
    return result
