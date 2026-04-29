import asyncio
import json
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import List, Optional

import bcrypt
import mysql.connector
import paho.mqtt.client as mqtt
from fastapi import Cookie, Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# DB connection
def get_db():
    conn = mysql.connector.connect(
        host=os.environ["DB_HOST"],
        user=os.environ.get("DB_USER", "root"),
        password=os.environ["DB_PASSWORD"],
        database=os.environ["DB_NAME"],
    )
    try:
        yield conn
    finally:
        conn.close()

# AUTH
def get_current_user(session_token: str | None = Cookie(None), conn=Depends(get_db)):
    if not session_token:
        raise HTTPException(status_code=401, detail="Not authenticated")

    cursor = conn.cursor(dictionary=True)
    cursor.execute(
        "SELECT users.id, users.username FROM sessions "
        "JOIN users ON sessions.user_id = users.id "
        "WHERE sessions.session_token = %s",
        (session_token,),
    )
    user = cursor.fetchone()
    cursor.close()

    if not user:
        raise HTTPException(status_code=401, detail="Invalid session")

    return user


def get_user_from_session_token(session_token: str | None):
    if not session_token:
        return None

    conn = mysql.connector.connect(
        host=os.environ["DB_HOST"],
        user=os.environ.get("DB_USER", "root"),
        password=os.environ["DB_PASSWORD"],
        database=os.environ["DB_NAME"],
    )

    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT users.id, users.username FROM sessions "
            "JOIN users ON sessions.user_id = users.id "
            "WHERE sessions.session_token = %s",
            (session_token,),
        )
        user = cursor.fetchone()
        cursor.close()
        return user
    finally:
        conn.close()


def create_session(conn, user_id: int) -> str:
    session_token = str(uuid.uuid4())
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO sessions (user_id, session_token) VALUES (%s, %s)",
        (user_id, session_token),
    )
    conn.commit()
    cursor.close()
    return session_token


async def read_credentials(request: Request) -> tuple[str, str]:
    content_type = request.headers.get("content-type", "")

    username = ""
    password = ""

    if "application/json" in content_type:
        data = await request.json()
        username = str(data.get("username", "")).strip()
        password = str(data.get("password", ""))
    else:
        form = await request.form()
        username = str(form.get("username", "")).strip()
        password = str(form.get("password", ""))

    if not username or not password:
        raise HTTPException(status_code=400, detail="username and password required")

    return username, password


def auth_page_html() -> str:
    return """
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>LensLife Login</title>

  <style>
    body {
      margin: 0;
      height: 100vh;
      font-family: Arial;
      display: flex;
      justify-content: center;
      align-items: center;
      background: linear-gradient(135deg,#dff7ff,#ffffff);
    }

    .box {
      background: white;
      padding: 40px;
      border-radius: 16px;
      width: 320px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.1);
    }

    h1 {
      text-align: center;
      color: #0f3d5e;
    }

    input {
      width: 100%;
      padding: 10px;
      margin: 8px 0;
      border-radius: 8px;
      border: 1px solid #ccc;
    }

    button {
      width: 100%;
      padding: 10px;
      margin-top: 10px;
      background: #0f87a8;
      color: white;
      border: none;
      border-radius: 8px;
    }

    .alt {
      background: #0f3d5e;
    }
  </style>
</head>

<body>

<div class="box">
  <h1>LensLife</h1>

  <h3>Login</h3>
  <form method="post" action="/login">
    <input name="username" placeholder="Username" required/>
    <input name="password" type="password" placeholder="Password" required/>
    <button>Login</button>
  </form>

  <h3>Create Account</h3>
  <form method="post" action="/register">
    <input name="username" placeholder="Username" required/>
    <input name="password" type="password" placeholder="Password" required/>
    <button class="alt">Register</button>
  </form>
</div>

</body>
</html>
"""

# WebSocket manager
class ConnectionManager:
    def __init__(self):
        self.active: List[WebSocket] = []
        self.lock = threading.Lock()

    async def connect(self, ws: WebSocket):
        await ws.accept()
        with self.lock:
            self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        with self.lock:
            if ws in self.active:
                self.active.remove(ws)

    async def broadcast_json(self, data: dict):
        msg = json.dumps(data)
        with self.lock:
            targets = list(self.active)

        dead = []
        for ws in targets:
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)

        for ws in dead:
            self.disconnect(ws)


manager = ConnectionManager()
MAIN_LOOP: Optional[asyncio.AbstractEventLoop] = None


# Pydantic models
class CommandRequest(BaseModel):
    command: str


class ReadingCreate(BaseModel):
    mac_address: str
    pixels: List[float] = Field(..., min_length=64, max_length=64)
    thermistor: float
    prediction: str
    confidence: float


# DB init + store helpers
def ensure_tables():
    conn = mysql.connector.connect(
        host=os.environ["DB_HOST"],
        user=os.environ.get("DB_USER", "root"),
        password=os.environ["DB_PASSWORD"],
        database=os.environ["DB_NAME"],
    )
    try:
        cursor = conn.cursor()
        with open("init.sql", "r", encoding="utf-8") as f:
            for stmt in f.read().split(";"):
                stmt = stmt.strip()
                if stmt:
                    cursor.execute(stmt)
        conn.commit()
        cursor.close()
    finally:
        conn.close()


def store_reading_to_db(reading: dict):
    conn = mysql.connector.connect(
        host=os.environ["DB_HOST"],
        user=os.environ.get("DB_USER", "root"),
        password=os.environ["DB_PASSWORD"],
        database=os.environ["DB_NAME"],
    )
    try:
        cursor = conn.cursor()

        cursor.execute(
            "INSERT IGNORE INTO devices (mac_address) VALUES (%s)",
            (reading["mac_address"],),
        )

        cursor.execute(
            """
            INSERT INTO readings (mac_address, thermistor_temp, prediction, confidence, pixels)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (
                reading["mac_address"],
                float(reading["thermistor_temp"]),
                str(reading["prediction"]),
                float(reading["confidence"]),
                json.dumps([float(x) for x in reading["pixels"]]),
            ),
        )
        conn.commit()
        reading["id"] = cursor.lastrowid
        cursor.close()
    finally:
        conn.close()


# MQTT publisher 
MQTT_PUB_CLIENT: Optional[mqtt.Client] = None
MQTT_TOPIC_PREFIX: Optional[str] = None


def init_mqtt_publisher():
    global MQTT_PUB_CLIENT, MQTT_TOPIC_PREFIX

    broker = os.environ.get("MQTT_BROKER", "broker.emqx.io")
    MQTT_TOPIC_PREFIX = os.environ.get("MQTT_TOPIC", "ece140a/ta7/aram")

    pub = mqtt.Client()
    pub.connect(broker, 1883, 60)
    pub.loop_start()

    MQTT_PUB_CLIENT = pub
    print("[MQTT-PUB] ready")


def publish_command(cmd: str):
    if MQTT_PUB_CLIENT is None or MQTT_TOPIC_PREFIX is None:
        raise RuntimeError("MQTT publisher not initialized")

    topic = f"{MQTT_TOPIC_PREFIX}/command"
    MQTT_PUB_CLIENT.publish(topic, cmd)
    print("[MQTT-PUB] published", cmd, "to", topic)


# MQTT subscriber
def start_mqtt_background():
    broker = os.environ.get("MQTT_BROKER", "broker.emqx.io")
    topic_prefix = os.environ.get("MQTT_TOPIC", "ece140a/ta7/aram")
    readings_topic = f"{topic_prefix}/readings"

    def on_connect(client, userdata, flags, rc):
        print("[MQTT] connected rc =", rc)
        client.subscribe(readings_topic)
        print("[MQTT] subscribed to", readings_topic)

    def on_message(client, userdata, msg):
        global MAIN_LOOP
        try:
            payload = msg.payload.decode("utf-8")
            data = json.loads(payload)
        except Exception as e:
            print("[MQTT] bad json:", e)
            return

        try:
            reading = {
                "mac_address": str(data["mac_address"]),
                "thermistor_temp": float(data.get("thermistor", data.get("thermistor_temp"))),
                "prediction": str(data["prediction"]),
                "confidence": float(data["confidence"]),
                "pixels": [float(x) for x in data["pixels"]],
            }
        except Exception as e:
            print("[MQTT] missing/invalid fields:", e)
            return

        if len(reading["pixels"]) != 64:
            print("[MQTT] pixels not 64")
            return

        try:
            store_reading_to_db(reading)
        except Exception as e:
            print("[DB] store failed:", e)

        try:
            if MAIN_LOOP is not None:
                asyncio.run_coroutine_threadsafe(manager.broadcast_json(reading), MAIN_LOOP)
        except Exception as e:
            print("[WS] broadcast failed:", e)

    def mqtt_thread():
        client = mqtt.Client()
        client.on_connect = on_connect
        client.on_message = on_message

        print("[MQTT] connecting to", broker)
        client.connect(broker, 1883, 60)
        client.loop_forever()

    threading.Thread(target=mqtt_thread, daemon=True).start()


# FastAPI 
@asynccontextmanager
async def lifespan(app: FastAPI):
    global MAIN_LOOP

    for _ in range(30):
        try:
            ensure_tables()
            break
        except Exception:
            time.sleep(1)

    MAIN_LOOP = asyncio.get_running_loop()

    init_mqtt_publisher()
    start_mqtt_background()

    yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")

# HOME / LOGIN PAGE
@app.get("/", response_class=HTMLResponse)
def root(session_token: str | None = Cookie(None)):
    user = get_user_from_session_token(session_token)
    if not user:
        return RedirectResponse("/login", status_code=303)

    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/login", response_class=HTMLResponse)
def login_page(session_token: str | None = Cookie(None)):
    user = get_user_from_session_token(session_token)
    if user:
        return RedirectResponse("/", status_code=303)
    return auth_page_html()


@app.get("/register", response_class=HTMLResponse)
def register_page(session_token: str | None = Cookie(None)):
    user = get_user_from_session_token(session_token)
    if user:
        return RedirectResponse("/", status_code=303)
    return auth_page_html()


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(current_user=Depends(get_current_user)):
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()

# REGISTER
@app.post("/register")
async def register_browser(request: Request, conn=Depends(get_db)):
    username, password = await read_credentials(request)
    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt())

    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO users (username, password_hash) VALUES (%s, %s)",
            (username, hashed.decode()),
        )
        conn.commit()
    except mysql.connector.IntegrityError:
        cursor.close()
        raise HTTPException(status_code=409, detail="Username already exists")

    user_id = cursor.lastrowid
    cursor.close()

    session_token = create_session(conn, user_id)
    response = RedirectResponse("/", status_code=303)
    response.set_cookie(
        key="session_token",
        value=session_token,
        httponly=True,
        secure=False,
        samesite="lax",
    )
    return response

@app.post("/login")
async def login_browser(request: Request, conn=Depends(get_db)):
    username, password = await read_credentials(request)
    cursor = conn.cursor(dictionary=True)
    cursor.execute(
        "SELECT id, password_hash FROM users WHERE username = %s",
        (username,),
    )
    user = cursor.fetchone()
    cursor.close()

    if not user:
        raise HTTPException(status_code=401, detail="Invalid login")

    if not bcrypt.checkpw(password.encode(), user["password_hash"].encode()):
        raise HTTPException(status_code=401, detail="Invalid login")

    session_token = create_session(conn, user["id"])
    response = RedirectResponse("/", status_code=303)
    response.set_cookie(
        key="session_token",
        value=session_token,
        httponly=True,
        secure=False,
        samesite="lax",
    )
    return response
@app.post("/logout")
def logout_browser(session_token: str | None = Cookie(None), conn=Depends(get_db)):
    if session_token:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM sessions WHERE session_token = %s", (session_token,))
        conn.commit()
        cursor.close()

    response = RedirectResponse("/login", status_code=303)
    response.delete_cookie("session_token")
    return response

# API AUTH ROUTES
@app.post("/api/register")
async def register_api(request: Request, conn=Depends(get_db)):
    username, password = await read_credentials(request)

    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt())

    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO users (username, password_hash) VALUES (%s, %s)",
            (username, hashed.decode()),
        )
        conn.commit()
    except mysql.connector.IntegrityError:
        cursor.close()
        raise HTTPException(status_code=409, detail="Username already exists")

    user_id = cursor.lastrowid
    cursor.close()

    session_token = create_session(conn, user_id)

    response = JSONResponse(
        status_code=201,
        content={"status": "registered", "username": username},
    )
    response.set_cookie(
        key="session_token",
        value=session_token,
        httponly=True,
        secure=False,
        samesite="lax",
    )
    return response


@app.post("/api/login")
async def login_api(request: Request, conn=Depends(get_db)):
    username, password = await read_credentials(request)

    cursor = conn.cursor(dictionary=True)
    cursor.execute(
        "SELECT id, password_hash FROM users WHERE username = %s",
        (username,),
    )
    user = cursor.fetchone()
    cursor.close()

    if not user:
        raise HTTPException(status_code=401, detail="Invalid login")

    if not bcrypt.checkpw(password.encode(), user["password_hash"].encode()):
        raise HTTPException(status_code=401, detail="Invalid login")

    session_token = create_session(conn, user["id"])

    response = JSONResponse(
        status_code=200,
        content={"status": "logged_in", "username": username},
    )
    response.set_cookie(
        key="session_token",
        value=session_token,
        httponly=True,
        secure=False,
        samesite="lax",
    )
    return response

# LOGOUT
@app.post("/api/logout")
def logout_api(session_token: str | None = Cookie(None), conn=Depends(get_db)):
    if session_token:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM sessions WHERE session_token = %s", (session_token,))
        conn.commit()
        cursor.close()

    response = JSONResponse(status_code=200, content={"status": "logged_out"})
    response.delete_cookie("session_token")
    return response


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    session_token = ws.cookies.get("session_token")
    user = get_user_from_session_token(session_token)

    if not user:
        await ws.close(code=1008)
        return

    await manager.connect(ws)
    try:
        while True:
            await asyncio.sleep(30)
    except WebSocketDisconnect:
        manager.disconnect(ws)
    except Exception:
        manager.disconnect(ws)


# API ROUTES
@app.post("/api/command")
def api_command(req: CommandRequest, current_user=Depends(get_current_user)):
    cmd = req.command.strip()
    if cmd not in {"get_one", "start_continuous", "stop"}:
        raise HTTPException(status_code=400, detail="Unknown command")

    publish_command(cmd)
    return {"status": "ok", "published": cmd}


@app.post("/api/readings")
def create_reading(r: ReadingCreate, conn=Depends(get_db), current_user=Depends(get_current_user)):
    if len(r.pixels) != 64:
        raise HTTPException(status_code=400, detail="pixels must be exactly 64 floats")

    cursor = conn.cursor()
    cursor.execute("INSERT IGNORE INTO devices (mac_address) VALUES (%s)", (r.mac_address,))
    cursor.execute(
        """
        INSERT INTO readings (mac_address, thermistor_temp, prediction, confidence, pixels)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (
            r.mac_address,
            float(r.thermistor),
            r.prediction,
            float(r.confidence),
            json.dumps([float(x) for x in r.pixels]),
        ),
    )
    conn.commit()
    reading_id = cursor.lastrowid
    cursor.close()
    return {"id": int(reading_id)}


@app.get("/api/readings")
def list_readings(
    device_mac: Optional[str] = Query(default=None),
    conn=Depends(get_db),
    current_user=Depends(get_current_user),
):
    cursor = conn.cursor(dictionary=True)
    if device_mac:
        cursor.execute(
            "SELECT id, mac_address, thermistor_temp, prediction, confidence, pixels "
            "FROM readings WHERE mac_address = %s ORDER BY id ASC",
            (device_mac,),
        )
    else:
        cursor.execute(
            "SELECT id, mac_address, thermistor_temp, prediction, confidence, pixels "
            "FROM readings ORDER BY id ASC"
        )
    rows = cursor.fetchall()
    cursor.close()

    out = []
    for row in rows:
        px = json.loads(row["pixels"])
        out.append(
            {
                "id": int(row["id"]),
                "mac_address": row["mac_address"],
                "thermistor_temp": float(row["thermistor_temp"]),
                "prediction": row["prediction"],
                "confidence": float(row["confidence"]),
                "pixels": [float(x) for x in px],
            }
        )
    return out


@app.delete("/api/readings/{reading_id}")
def delete_reading(reading_id: int, conn=Depends(get_db), current_user=Depends(get_current_user)):
    cursor = conn.cursor()
    cursor.execute("DELETE FROM readings WHERE id = %s", (reading_id,))
    conn.commit()
    deleted = cursor.rowcount
    cursor.close()
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Reading not found")
    return {"status": "deleted"}


@app.get("/api/devices")
def list_devices(conn=Depends(get_db), current_user=Depends(get_current_user)):
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT mac_address FROM devices ORDER BY mac_address ASC")
    rows = cursor.fetchall()
    cursor.close()
    return rows