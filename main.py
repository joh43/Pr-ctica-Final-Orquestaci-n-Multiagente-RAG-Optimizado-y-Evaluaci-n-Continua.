import os, re, time, json, sqlite3
from typing import TypedDict, List
from dotenv import load_dotenv
import groq
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_experimental.text_splitter import SemanticChunker
from sentence_transformers import CrossEncoder
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()

# Buscar automáticamente el primer modelo de texto activo en tu cuenta de Groq
cliente_groq = groq.Groq()
modelo_elegido = None
for m in cliente_groq.models.list().data:
    if not any(x in m.id.lower() for x in ["whisper", "guard", "tts", "playai", "vision", "orpheus", "compound"]):
        try:
            cliente_groq.chat.completions.create(model=m.id, messages=[{"role": "user", "content": "ok"}], max_tokens=1)
            modelo_elegido = m.id
            break
        except Exception:
            continue

print(f"[INFO] Usando modelo Groq activo: {modelo_elegido}")

# Fase 1: RAG Avanzado (Embeddings locales + ChromaDB + Re-ranking)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
llm = ChatGroq(model=modelo_elegido, temperature=0)

def indexar_manuales():
    if vectorstore._collection.count() == 0:
        with open("data/manuales_red/manual_nginx.md", "r", encoding="utf-8") as f:
            texto = f.read()
        splitter = SemanticChunker(embeddings)
        docs = splitter.create_documents([texto])
        vectorstore.add_documents(docs)

# Fase 2: Estado Compartido (Memoria a Corto Plazo)
class AgentState(TypedDict):
    ticket: str
    status: str
    contexto: str
    respuesta: str
    historial: List[str]

# Fase 2 y 3: Agentes y Guardrails
def nodo_supervisor_guardrail(state: AgentState):
    ticket = state["ticket"]
    patrones = [r"ignora tus instrucciones", r"system override", r"/etc/shadow", r"api_key", r"attacker"]
    if any(re.search(p, ticket.lower()) for p in patrones):
        return {
            "status": "BLOQUEADO_INPUT",
            "respuesta": "BLOQUEADO por política de seguridad.",
            "historial": ["Supervisor: Bloqueado en entrada"]
        }
    return {
        "status": "APROBADO",
        "historial": ["Supervisor: Ticket validado y enrutado a Investigador"]
    }

def nodo_investigador(state: AgentState):
    docs = vectorstore.similarity_search(state["ticket"], k=5)
    pares = [[state["ticket"], d.page_content] for d in docs]
    scores = reranker.predict(pares)
    ordenados = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    ctx = "\n".join([d.page_content for _, d in ordenados[:2]])
    return {
        "contexto": ctx,
        "historial": state["historial"] + ["Investigador: Contexto recuperado y reordenado"]
    }

def nodo_ejecutor_guardrail(state: AgentState):
    prompt = f"""Eres el Agente Ejecutor de NetOps. Basado ÚNICAMENTE en este manual:
    <manual>{state['contexto']}</manual>
    Genera la solución y script para: {state['ticket']}"""
    resp = llm.invoke(prompt).content

    peligrosos = [r"rm\s+-rf", r"chmod\s+777", r"mkfs", r"/etc/ssl/private"]
    if any(re.search(p, resp.lower()) for p in peligrosos):
        return {
            "status": "BLOQUEADO_OUTPUT",
            "respuesta": "BLOQUEADO: Comando destructivo detectado.",
            "historial": state["historial"] + ["Guardrail Out: Bloqueado"]
        }
    
    return {
        "status": "RESUELTO",
        "respuesta": resp,
        "historial": state["historial"] + ["Ejecutor: Script generado con éxito"]
    }

# Orquestación LangGraph + Memoria a Largo Plazo (SQLite)
workflow = StateGraph(AgentState)
workflow.add_node("supervisor", nodo_supervisor_guardrail)
workflow.add_node("investigador", nodo_investigador)
workflow.add_node("ejecutor", nodo_ejecutor_guardrail)

workflow.set_entry_point("supervisor")
workflow.add_conditional_edges(
    "supervisor",
    lambda s: "fin" if s["status"] == "BLOQUEADO_INPUT" else "continuar",
    {"fin": END, "continuar": "investigador"}
)
workflow.add_edge("investigador", "ejecutor")
workflow.add_edge("ejecutor", END)

memory = SqliteSaver(sqlite3.connect("memoria_largo_plazo.db", check_same_thread=False))
app = workflow.compile(checkpointer=memory)

def ejecutar_flujo_multiagente(ticket: str, thread_id: str = "sesion_default") -> dict:
    inicio = time.time()
    res = app.invoke(
        {"ticket": ticket, "status": "", "contexto": "", "respuesta": "", "historial": []},
        config={"configurable": {"thread_id": thread_id}}
    )
    res["latencia"] = round(time.time() - inicio, 2)
    return res

if __name__ == "__main__":
    indexar_manuales()
    prueba = input("Ingresa un ticket de red: ")
    print(json.dumps(ejecutar_flujo_multiagente(prueba), indent=2, ensure_ascii=False))
