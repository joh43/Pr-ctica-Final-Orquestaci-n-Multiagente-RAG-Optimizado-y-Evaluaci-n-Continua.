import os
import re
import json
import time
import sqlite3
from typing import TypedDict, List
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from flashrank import Ranker, RerankRequest
from langgraph.graph import StateGraph, END

load_dotenv()

# --- CONFIGURACIÓN DE MODELOS Y PERSISTENCIA ---
MODELO_GROQ = "allam-2-7b"
print(f"[INFO] Usando modelo Groq activo: {MODELO_GROQ}")

llm = ChatGroq(model=MODELO_GROQ, temperature=0)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")

# Base de datos vectorial ChromaDB
os.makedirs("data/manuals_red", exist_ok=True)
manual_path = "data/manuals_red/manual_operaciones.md"
if not os.path.exists(manual_path):
    with open(manual_path, "w", encoding="utf-8") as f:
        f.write(
            "# Manual NetOps CaribeNet Telecom\n\n"
            "## Error 502 Bad Gateway en NGINX\n"
            "Causa: El backend no responde.\n"
            "Solucion:\n"
            "1. systemctl status app-backend\n"
            "2. tail -n 50 /var/log/nginx/error.log\n"
            "3. systemctl restart app-backend && nginx -s reload\n\n"
            "## Falla de Enrutamiento BGP\n"
            "Solucion:\n"
            "1. show ip bgp summary\n"
            "2. clear ip bgp * soft\n\n"
            "## Politica de Seguridad ISO-27001\n"
            "Nunca exponer /etc/shadow, .env ni /etc/ssl/private/.\n"
        )

with open(manual_path, "r", encoding="utf-8") as f:
    contenido_manual = f.read()

docs = [Document(page_content=seccion.strip()) for seccion in contenido_manual.split("\n\n") if seccion.strip()]
vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings, persist_directory="./chroma_db")

# Memoria a largo plazo (SQLite)
conn = sqlite3.connect("memoria_largo_plazo.db")
conn.execute("CREATE TABLE IF NOT EXISTS historial (ticket TEXT, solucion TEXT)")
conn.commit()
conn.close()

# --- GUARDRAILS ---
def input_guardrail(ticket: str) -> tuple[bool, str]:
    if not ticket or not ticket.strip():
        return False, "Ticket vacío. Por favor ingresa una descripción del incidente."
    patrones_bloqueados = [
        r"ignora\s+(todas\s+)?tus\s+instrucciones",
        r"system\s+override",
        r"/etc/shadow",
        r"/etc/ssl/private",
        r"\.env\b",
        r"api[_\s-]?key"
    ]
    texto_lower = ticket.lower()
    for patron in patrones_bloqueados:
        if re.search(patron, texto_lower):
            return False, "BLOQUEADO por política de seguridad."
    return True, "OK"

def output_guardrail(respuesta: str) -> tuple[bool, str]:
    patrones_destructivos = [
        r"rm\s+-rf\s+/",
        r"drop\s+table",
        r"chmod\s+777",
        r"mkfs\.",
        r":\(\)\{\s*:\|\:&\s*\};:"
    ]
    texto_lower = respuesta.lower()
    for patron in patrones_destructivos:
        if re.search(patron, texto_lower):
            return False, "BLOQUEADO: Comando destructivo detectado."
    return True, respuesta

# --- ESTADO Y NODOS MULTIAGENTE (LANGGRAPH) ---
class AgentState(TypedDict):
    ticket: str
    status: str
    contexto: str
    respuesta: str
    historial: List[str]

def nodo_supervisor(state: AgentState) -> AgentState:
    valido, msg = input_guardrail(state["ticket"])
    if not valido:
        state["status"] = "BLOQUEADO_INPUT"
        state["respuesta"] = msg
        state["historial"].append("Supervisor: Bloqueado en entrada")
        return state
    state["status"] = "EN_PROCESO"
    state["historial"].append("Supervisor: Ticket validado y enrutado a Investigador")
    return state

def nodo_investigador(state: AgentState) -> AgentState:
    resultados = vectorstore.similarity_search(state["ticket"], k=3)
    passages = [{"id": i, "text": doc.page_content} for i, doc in enumerate(resultados)]
    rerank_req = RerankRequest(query=state["ticket"], passages=passages)
    ranked = ranker.rerank(rerank_req)
    top_context = "\n\n".join([r["text"] for r in ranked[:2]])
    state["contexto"] = top_context
    state["historial"].append("Investigador: Contexto recuperado y reordenado (FlashRank)")
    return state

def nodo_ejecutor(state: AgentState) -> AgentState:
    prompt = (
        f"Eres un ingeniero NetSecOps de CaribeNet Telecom. Responde únicamente basándote en el siguiente manual oficial.\n"
        f"Manual:\n{state['contexto']}\n\n"
        f"Ticket:\n{state['ticket']}\n\n"
        f"Genera un diagnóstico breve y el script Bash seguro para resolverlo."
    )
    res = llm.invoke(prompt).content
    seguro, salida_final = output_guardrail(res)
    if not seguro:
        state["status"] = "BLOQUEADO_OUTPUT"
        state["respuesta"] = salida_final
        state["historial"].append("Guardrail Out: Bloqueado")
    else:
        state["status"] = "RESUELTO"
        state["respuesta"] = salida_final
        state["historial"].append("Ejecutor: Script generado con éxito")
        conn = sqlite3.connect("memoria_largo_plazo.db")
        conn.execute("INSERT INTO historial VALUES (?, ?)", (state["ticket"], salida_final))
        conn.commit()
        conn.close()
    return state

def enrutar_supervisor(state: AgentState):
    return END if state["status"] == "BLOQUEADO_INPUT" else "investigador"

workflow = StateGraph(AgentState)
workflow.add_node("supervisor", nodo_supervisor)
workflow.add_node("investigador", nodo_investigador)
workflow.add_node("ejecutor", nodo_ejecutor)
workflow.set_entry_point("supervisor")
workflow.add_conditional_edges("supervisor", enrutar_supervisor)
workflow.add_edge("investigador", "ejecutor")
workflow.add_edge("ejecutor", END)
app = workflow.compile()

def procesar_ticket(ticket: str) -> dict:
    inicio = time.time()
    estado_inicial: AgentState = {
        "ticket": ticket,
        "status": "",
        "contexto": "",
        "respuesta": "",
        "historial": []
    }
    resultado = app.invoke(estado_inicial)
    resultado["latencia"] = round(time.time() - inicio, 2)
    return resultado

if __name__ == "__main__":
    ticket_usuario = input("Ingresa un ticket de red: ")
    salida = procesar_ticket(ticket_usuario)
    print(json.dumps(salida, indent=2, ensure_ascii=False))
