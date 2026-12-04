# Sistema Multiagente NetSecOps con RAG Optimizado y Evaluación MLOps

**Universidad Católica Santo Domingo (UCSD)**  
**Asignatura:** Inteligencia Artificial (ISC-161)  
**Estudiante:** Darien A. De la Rosa (20240251)  

## Descripción del Proyecto
Ecosistema de múltiples agentes inteligentes colaborativos diseñado para la automatización de respuesta a incidentes de red y seguridad operativa (**NetSecOps**) en la empresa modelo **CaribeNet Telecom**.

### Arquitectura de Agentes (LangGraph)
1. **Agente Supervisor (Enrutador):** Analiza el ticket entrante, valida políticas iniciales y delega la ejecución.
2. **Agente Investigador (RAG):** Consulta manuales técnicos e ISO-27001 almacenados en **ChromaDB** utilizando *Semantic Chunking* y *Re-ranking* con **FlashRank**.
3. **Agente Ejecutor:** Genera el reporte técnico de diagnóstico y el script de mitigación seguro (Bash/Python).

### Seguridad (Guardrails) y MLOps
* **Input Guardrail:** Bloquea intentos de *Prompt Injection*, acceso a rutas sensibles (`/etc/shadow`, `/etc/ssl/private/`) y exfiltración de secretos (`.env`).
* **Output Guardrail:** Inspecciona los scripts generados antes de mostrarlos para evitar comandos destructivos (`rm -rf`, `DROP TABLE`, `chmod 777`).
* **Evaluación Programática:** Pipeline automatizado con **RAGAS** (`Faithfulness` y `Answer Relevancy`) y registro de telemetría (latencia, tokens y costos en Groq).

## Estructura del Repositorio
* `data/manuals_red/`: Manuales de infraestructura, redes y políticas ISO-27001.
* `main.py`: Orquestación multiagente, RAG, Guardrails y telemetría.
* `evaluacion/`: Notebook de evaluación por lotes (`eval_pipeline.ipynb`) y métricas (`reporte_mlops.csv`).
* `requirements.txt`: Dependencias del proyecto.

## Instalación y Ejecución
```bash
pip install -r requirements.txt
# Configurar GROQ_API_KEY en el archivo .env
python main.py
```
