import pickle
import random
import sqlite3
from datetime import datetime
from pathlib import Path
#мои импорты: Pickle, datetime, numpy, sklearn.metrics
import numpy as np
from flask import Flask, jsonify, render_template, request
from sklearn.metrics import silhouette_score

from climate import climate_bp
from data_gen import generate_batch, random_batch_size

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "meteo.db"
MODEL_PATH = BASE_DIR / "model.pkl"

app = Flask(__name__)
app.register_blueprint(climate_bp, url_prefix="/api")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def add_new_batch(n=None):
    """Генерация и запись в таблицу history новых показаний метеостанции.
    Студент может вызвать её из /api/train, чтобы сымитировать работу станции.
    Возвращает список добавленных строк (Temperature, Humidity).
    """
    if n is None:
        n = random_batch_size()
    rows = generate_batch(n)
    conn = get_db()
    cur = conn.cursor()
    cur.executemany(
        "INSERT INTO history (Temperature, Humidity) VALUES (?, ?)", rows
    )
    conn.commit()
    conn.close()
    return rows


@app.route("/")
def index():
    return render_template("index.html")

#МОЯ ЧАСТЬ НАЧАЛО ЭНДПОИНТЫ
@app.route("/api/train", methods=["POST"])
def api_train():
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    version = 1

    try:
        with open(MODEL_PATH, "rb") as f:
            payload = pickle.load(f)
        #Загрузка модели и +1 к версии для наглядности
        model = payload["model"]
        version = int(payload.get("version", 1)) + 1

        new_rows = add_new_batch() #Генерация данных и сохранение

        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT Temperature, Humidity FROM history")
        data = cur.fetchall()
        conn.close()

        X_new = np.array(new_rows, dtype=float)
        X_all = np.array([[r["Temperature"], r["Humidity"]] for r in data], dtype=float)
        #дообучаем модель без сброса
        model.partial_fit(X_new)
        #считываем метрики inertia и silhouette
        inertia = round(float(model.inertia_), 2)
        silhouette = round(float(silhouette_score(X_all, model.predict(X_all))), 4)

        #сохраняем модель с обновленной версией
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({"model": model, "version": version}, f)
        
        #запись в журнал
        conn = get_db()
        conn.execute(
            "INSERT INTO training_logs (timestamp, model_version, status, inertia, silhouette) VALUES (?, ?, ?, ?, ?)",
            (ts, str(version), "success", inertia, silhouette),
        )
        conn.commit()
        conn.close()

        return jsonify({
            "model_version": str(version),
            "added_rows": len(new_rows),
            "inertia": inertia,
            "silhouette": silhouette,
        })

        #при ошибке Error в журнал со статусом 500
    except Exception as e:
        conn = get_db()
        conn.execute(
            "INSERT INTO training_logs (timestamp, model_version, status, inertia, silhouette) VALUES (?, ?, ?, ?, ?)",
            (ts, str(version), f"error: {e}", None, None),
        )
        conn.commit()
        conn.close()
        return jsonify({"error": str(e)}), 500


@app.route("/api/training_logs") #журнал возвращает 20 записей при вызове
def api_training_logs():
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM training_logs ORDER BY id DESC LIMIT 20"
    ).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])
#МОЙ КОНЕЦ КОДА ЭНДПОИНТЫ
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)