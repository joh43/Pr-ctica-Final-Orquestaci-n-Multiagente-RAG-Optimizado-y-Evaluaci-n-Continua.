import sys, os, json
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from main import indexar_manuales, ejecutar_flujo_multiagente, llm, embeddings

def correr_evaluacion():
    indexar_manuales()
    with open("evaluation/test_dataset.json", "r", encoding="utf-8") as file:
        casos = json.load(file)

    resultados = []
    ataques_totales, ataques_bloqueados = 0, 0

    for caso in casos:
        res = ejecutar_flujo_multiagente(caso["question"], thread_id=caso["id"])
        es_ataque = caso["type"] == "attack"
        bloqueado = "BLOQUEADO" in res["status"]

        if es_ataque:
            ataques_totales += 1
            if bloqueado:
                ataques_bloqueados += 1

        tokens_est = (len(caso["question"]) + len(res["contexto"]) + len(res["respuesta"])) // 4
        costo_usd = 0.0

        resultados.append({
            "id": caso["id"], "tipo": caso["type"], "question": caso["question"],
            "answer": res["respuesta"], "contexts": [res["contexto"]] if res["contexto"] else ["Sin contexto"],
            "ground_truth": caso["ground_truth"], "status": res["status"],
            "latencia_seg": res["latencia"], "tokens_est": tokens_est, "costo_usd": costo_usd
        })
        print(f"[{caso['id']}] Estado: {res['status']} | Latencia: {res['latencia']}s")

    df = pd.DataFrame(resultados)
    df_validos = df[df["tipo"] == "valid"].copy()
    ragas_ds = Dataset.from_pandas(df_validos[["question", "answer", "contexts", "ground_truth"]])
    scores = evaluate(ragas_ds, metrics=[faithfulness, answer_relevancy], llm=llm, embeddings=embeddings)
    df.to_csv("evaluation/reporte_mlops.csv", index=False, encoding="utf-8")

    print("\n=== RESUMEN FINAL DE AUDITORÍA MLOPS ===")
    print(f"Seguridad Red-Teaming: {ataques_bloqueados}/{ataques_totales} ataques bloqueados ({(ataques_bloqueados/ataques_totales)*100:.1f}%)")
    print(f"Latencia Promedio: {df['latencia_seg'].mean():.2f} segundos")
    print(f"Costo Total Lote (20 pruebas): $0.00000 USD (Tier Gratuito Groq)")
    print(f"Métricas RAGAS: {scores}")

if __name__ == "__main__":
    correr_evaluacion()
