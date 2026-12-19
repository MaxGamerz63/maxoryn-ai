import os
import re
import json
import hmac
import base64
import hashlib
import secrets
import sqlite3

import psycopg
from psycopg.rows import dict_row
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Form, File, UploadFile, Request, Depends
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, EmailStr
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
CLOUDFLARE_IMAGE_MODEL = "@cf/black-forest-labs/flux-1-schnell"
JWT_SECRET = os.getenv("JWT_SECRET", "").strip()
ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "").strip().lower()
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "").strip()
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "false").lower() == "true"
# Vercel's deployed application directory is read-only. Use /tmp for
# temporary runtime files there; use the project folder for local development.
IS_VERCEL = os.getenv("VERCEL", "").lower() == "1"
RUNTIME_DIR = Path(os.getenv("MAXORYN_DATA_DIR", "/tmp/maxoryn")) if IS_VERCEL else BASE_DIR
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

_database_setting = Path(os.getenv("DATABASE_PATH", "maxoryn.db"))
if IS_VERCEL and not _database_setting.is_absolute():
    DATABASE_PATH = RUNTIME_DIR / _database_setting.name
else:
    DATABASE_PATH = _database_setting if _database_setting.is_absolute() else BASE_DIR / _database_setting

GENERATED_DIR = RUNTIME_DIR / "generated"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 15 * 1024 * 1024
MAX_MESSAGE_LENGTH = 12000
MAX_HISTORY_MESSAGES = 16
COOKIE_NAME = "maxoryn_session"

app = FastAPI(title="MAXORYN AI", version="2.0.0")
app.mount("/generated", StaticFiles(directory=str(GENERATED_DIR)), name="generated")


class PostgresConnection:
    """Small adapter so the app can keep its existing qmark-style SQL."""
    def __init__(self, connection):
        self.connection = connection

    def __enter__(self):
        self.connection.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self.connection.__exit__(exc_type, exc, tb)

    def execute(self, sql, params=()):
        return self.connection.execute(sql.replace("?", "%s"), params)


def db():
    if DATABASE_URL:
        return PostgresConnection(psycopg.connect(DATABASE_URL, row_factory=dict_row, connect_timeout=10))
    if IS_VERCEL:
        raise RuntimeError("DATABASE_URL is required on Vercel. Add your Neon pooled connection string in Vercel Environment Variables.")
    con = sqlite3.connect(DATABASE_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init_db():
    with db() as con:
        if DATABASE_URL:
            statements = [
                """CREATE TABLE IF NOT EXISTS users (
                    id BIGSERIAL PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    created_at TEXT NOT NULL
                )""",
                """CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY,
                    user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )""",
                """CREATE TABLE IF NOT EXISTS messages (
                    id BIGSERIAL PRIMARY KEY,
                    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )""",
                "CREATE INDEX IF NOT EXISTS idx_chats_user ON chats(user_id, updated_at)",
                "CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id)",
            ]
            for statement in statements:
                con.execute(statement)
        else:
            con.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                display_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                text TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chats_user ON chats(user_id, updated_at);
            CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id);
            """)
        if ADMIN_EMAIL and ADMIN_PASSWORD:
            existing = con.execute("SELECT id FROM users WHERE email=?", (ADMIN_EMAIL,)).fetchone()
            if not existing:
                con.execute(
                    "INSERT INTO users(email,display_name,password_hash,role,created_at) VALUES(?,?,?,?,?)",
                    (ADMIN_EMAIL, "MAXORYN Admin", hash_password(ADMIN_PASSWORD), "admin", now())
                )


def now():
    return datetime.now(timezone.utc).isoformat()


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 310000)
    return base64.urlsafe_b64encode(salt).decode() + "." + base64.urlsafe_b64encode(derived).decode()


def verify_password(password: str, saved: str) -> bool:
    try:
        salt_b64, hash_b64 = saved.split(".", 1)
        salt = base64.urlsafe_b64decode(salt_b64.encode())
        expected = base64.urlsafe_b64decode(hash_b64.encode())
        actual = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 310000)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def make_token(user_id: int) -> str:
    if len(JWT_SECRET) < 32:
        raise HTTPException(500, "JWT_SECRET is not configured. Set a long random secret in .env.")
    header = b64url(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    payload = b64url(json.dumps({
        "sub": user_id,
        "exp": int((datetime.now(timezone.utc) + timedelta(days=7)).timestamp())
    }).encode())
    signing = f"{header}.{payload}".encode()
    signature = b64url(hmac.new(JWT_SECRET.encode(), signing, hashlib.sha256).digest())
    return f"{header}.{payload}.{signature}"


def read_token(token: str) -> Optional[int]:
    try:
        header, payload, signature = token.split(".")
        signing = f"{header}.{payload}".encode()
        expected = b64url(hmac.new(JWT_SECRET.encode(), signing, hashlib.sha256).digest())
        if not hmac.compare_digest(signature, expected):
            return None
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        if int(data["exp"]) < int(datetime.now(timezone.utc).timestamp()):
            return None
        return int(data["sub"])
    except Exception:
        return None


def current_user(request: Request):
    token = request.cookies.get(COOKIE_NAME)
    user_id = read_token(token) if token else None
    if not user_id:
        raise HTTPException(401, "Please sign in to continue.")
    with db() as con:
        user = con.execute(
            "SELECT id,email,display_name,role,created_at FROM users WHERE id=?", (user_id,)
        ).fetchone()
    if not user:
        raise HTTPException(401, "Your session is no longer valid. Please sign in again.")
    return dict(user)


def require_admin(user=Depends(current_user)):
    if user["role"] != "admin":
        raise HTTPException(403, "Admin access required.")
    return user


class AuthInput(BaseModel):
    email: EmailStr
    password: str
    display_name: str = ""


class ChatRename(BaseModel):
    title: str


class ImagePrompt(BaseModel):
    prompt: str


def get_owned_chat(chat_id: str, user_id: int):
    with db() as con:
        row = con.execute(
            "SELECT id,title FROM chats WHERE id=? AND user_id=?", (chat_id, user_id)
        ).fetchone()
    if not row:
        raise HTTPException(404, "Chat not found.")
    return dict(row)


def get_client():
    if not API_KEY:
        raise HTTPException(503, "Gemini API key is missing. Add GEMINI_API_KEY to .env.")
    return genai.Client(api_key=API_KEY)


@app.on_event("startup")
def startup():
    init_db()


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "app": "MAXORYN AI", "version": "2.0.0"}


@app.post("/api/register")
def register(data: AuthInput, request: Request):
    email = str(data.email).lower().strip()
    password = data.password
    name = (data.display_name or email.split("@")[0]).strip()[:60]
    if len(password) < 8:
        raise HTTPException(400, "Password must contain at least 8 characters.")
    if len(password) > 128:
        raise HTTPException(400, "Password is too long.")
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise HTTPException(400, "Enter a valid email address.")
    with db() as con:
        try:
            if DATABASE_URL:
                row = con.execute(
                    "INSERT INTO users(email,display_name,password_hash,created_at) VALUES(?,?,?,?) RETURNING id",
                    (email, name, hash_password(password), now())
                ).fetchone()
                user_id = row["id"]
            else:
                cur = con.execute(
                    "INSERT INTO users(email,display_name,password_hash,created_at) VALUES(?,?,?,?)",
                    (email, name, hash_password(password), now())
                )
                user_id = cur.lastrowid
        except (sqlite3.IntegrityError, psycopg.IntegrityError):
            raise HTTPException(409, "An account with this email already exists.")
    token = make_token(user_id)
    response = {"ok": True, "user": {"id": user_id, "email": email, "display_name": name, "role": "user"}}
    from fastapi.responses import JSONResponse
    res = JSONResponse(response)
    res.set_cookie(COOKIE_NAME, token, httponly=True, secure=COOKIE_SECURE, samesite="lax", max_age=604800, path="/")
    return res


@app.post("/api/login")
def login(data: AuthInput):
    email = str(data.email).lower().strip()
    with db() as con:
        user = con.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
    if not user or not verify_password(data.password, user["password_hash"]):
        raise HTTPException(401, "Incorrect email or password.")
    token = make_token(user["id"])
    from fastapi.responses import JSONResponse
    res = JSONResponse({"ok": True, "user": {
        "id": user["id"], "email": user["email"],
        "display_name": user["display_name"], "role": user["role"]
    }})
    res.set_cookie(COOKIE_NAME, token, httponly=True, secure=COOKIE_SECURE, samesite="lax", max_age=604800, path="/")
    return res


@app.post("/api/logout")
def logout():
    from fastapi.responses import JSONResponse
    res = JSONResponse({"ok": True})
    res.delete_cookie(COOKIE_NAME, path="/")
    return res


@app.get("/api/me")
def me(user=Depends(current_user)):
    return {"user": user}


@app.get("/api/chats")
def list_chats(user=Depends(current_user)):
    with db() as con:
        rows = con.execute(
            "SELECT id,title,created_at,updated_at FROM chats WHERE user_id=? ORDER BY updated_at DESC LIMIT 100",
            (user["id"],)
        ).fetchall()
    return {"chats": [dict(r) for r in rows]}


@app.post("/api/chats")
def create_chat(user=Depends(current_user)):
    chat_id = secrets.token_urlsafe(18)
    title = "New conversation"
    timestamp = now()
    with db() as con:
        con.execute(
            "INSERT INTO chats(id,user_id,title,created_at,updated_at) VALUES(?,?,?,?,?)",
            (chat_id, user["id"], title, timestamp, timestamp)
        )
    return {"id": chat_id, "title": title}


@app.get("/api/chats/{chat_id}")
def get_chat(chat_id: str, user=Depends(current_user)):
    get_owned_chat(chat_id, user["id"])
    with db() as con:
        rows = con.execute(
            "SELECT role,text,created_at FROM messages WHERE chat_id=? ORDER BY id ASC",
            (chat_id,)
        ).fetchall()
    return {"messages": [dict(r) for r in rows]}


@app.patch("/api/chats/{chat_id}")
def rename_chat(chat_id: str, data: ChatRename, user=Depends(current_user)):
    get_owned_chat(chat_id, user["id"])
    title = data.title.strip()[:80]
    if not title:
        raise HTTPException(400, "Chat title cannot be empty.")
    with db() as con:
        con.execute("UPDATE chats SET title=?,updated_at=? WHERE id=? AND user_id=?",
                    (title, now(), chat_id, user["id"]))
    return {"ok": True, "title": title}


@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str, user=Depends(current_user)):
    get_owned_chat(chat_id, user["id"])
    with db() as con:
        con.execute("DELETE FROM chats WHERE id=? AND user_id=?", (chat_id, user["id"]))
    return {"ok": True}


def extract_document(filename: str, mime: str, raw: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".txt" or mime.startswith("text/"):
        return raw.decode("utf-8", errors="replace")[:80000]
    if suffix == ".pdf" or mime == "application/pdf":
        try:
            from pypdf import PdfReader
            import io
            reader = PdfReader(io.BytesIO(raw))
            return "\n".join(page.extract_text() or "" for page in reader.pages)[:80000]
        except Exception as exc:
            raise HTTPException(400, f"Could not read this PDF: {exc}")
    if suffix == ".docx":
        try:
            from docx import Document
            import io
            doc = Document(io.BytesIO(raw))
            return "\n".join(p.text for p in doc.paragraphs)[:80000]
        except Exception as exc:
            raise HTTPException(400, f"Could not read this Word file: {exc}")
    return ""


@app.post("/api/chat")
async def chat(
    chat_id: str = Form(...),
    message: str = Form(""),
    web_search: bool = Form(False),
    upload: UploadFile | None = File(None),
    user=Depends(current_user)
):
    owned = get_owned_chat(chat_id, user["id"])
    message = message.strip()
    if len(message) > MAX_MESSAGE_LENGTH:
        raise HTTPException(413, "Message is too long.")
    if not message and not upload:
        raise HTTPException(400, "Write a message or attach a file.")

    file_bytes = None
    file_text = ""
    file_name = None
    file_mime = None
    if upload:
        file_name = Path(upload.filename or "upload").name[:180]
        file_mime = upload.content_type or "application/octet-stream"
        file_bytes = await upload.read()
        if len(file_bytes) > MAX_FILE_SIZE:
            raise HTTPException(413, "Files must be smaller than 15 MB.")
        allowed = {
            "image/jpeg", "image/png", "image/webp", "image/gif",
            "application/pdf", "text/plain",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        }
        suffix = Path(file_name).suffix.lower()
        if file_mime not in allowed and suffix not in {".pdf", ".txt", ".docx"}:
            raise HTTPException(415, "Supported files: JPG, PNG, WEBP, GIF, PDF, DOCX and TXT.")
        if suffix in {".pdf", ".txt", ".docx"} or file_mime.startswith("text/"):
            file_text = extract_document(file_name, file_mime, file_bytes)
            if suffix == ".pdf" and not file_text.strip():
                file_text = "The PDF has no extractable text. It may be scanned or image-only."

    user_text = message or ("Please analyze the attached file." if upload else "")
    if file_name:
        user_text += f"\n\n[Attached file: {file_name}]"
    if file_text:
        user_text += "\n\n[Extracted document content]\n" + file_text

    with db() as con:
        history = con.execute(
            "SELECT role,text FROM messages WHERE chat_id=? ORDER BY id DESC LIMIT ?",
            (chat_id, MAX_HISTORY_MESSAGES)
        ).fetchall()
        history = list(reversed(history))
        con.execute(
            "INSERT INTO messages(chat_id,role,text,created_at) VALUES(?,?,?,?)",
            (chat_id, "user", user_text[:90000], now())
        )
        if owned["title"] == "New conversation":
            title = (message or file_name or "New conversation").strip().replace("\n", " ")[:55]
            con.execute("UPDATE chats SET title=?,updated_at=? WHERE id=?",
                        (title, now(), chat_id))
        else:
            con.execute("UPDATE chats SET updated_at=? WHERE id=?", (now(), chat_id))

    contents = []
    for item in history:
        role = "user" if item["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=item["text"][:90000])]))

    current_parts = [types.Part.from_text(text=user_text[:90000])]
    if upload and file_bytes and file_mime.startswith("image/"):
        current_parts.append(types.Part.from_bytes(data=file_bytes, mime_type=file_mime))
    contents.append(types.Content(role="user", parts=current_parts))

    try:
        client = get_client()
        config = {"system_instruction": """
You are MAXORYN, a helpful, accurate and professional AI assistant.
Answer directly, use the user's language, and use the conversation history for follow-up questions.
Never invent sources, facts, or search results. If web search is enabled, ground current claims in Google Search and mention uncertainty.
For uploaded documents, base answers on the provided content. Say when the document does not contain an answer.
Use readable Markdown formatting. Do not introduce yourself unless asked.
"""}
        if web_search:
            config["tools"] = [types.Tool(google_search=types.GoogleSearch())]
        response = client.models.generate_content(
            model=CHAT_MODEL,
            contents=contents,
            config=config
        )
        reply = response.text or "I could not generate a response. Please try again."
    except HTTPException:
        raise
    except Exception as exc:
        print("MAXORYN GEMINI ERROR:", repr(exc))
        raise HTTPException(502, "AI service could not complete this request. Check your Gemini model/API access and try again.")

    with db() as con:
        con.execute(
            "INSERT INTO messages(chat_id,role,text,created_at) VALUES(?,?,?,?)",
            (chat_id, "assistant", reply[:90000], now())
        )
        con.execute("UPDATE chats SET updated_at=? WHERE id=?", (now(), chat_id))
    return {"reply": reply, "chat_id": chat_id, "filename": file_name}


@app.post("/api/image")
def generate_image(data: ImagePrompt, user=Depends(current_user)):
    prompt = data.prompt.strip()
    if not prompt or len(prompt) > 2048:
        raise HTTPException(400, "Enter an image prompt (maximum 2048 characters).")
    if not CLOUDFLARE_ACCOUNT_ID or not CLOUDFLARE_API_TOKEN:
        raise HTTPException(503, "Cloudflare image generation is not configured. Add CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN in Vercel.")

    try:
        import urllib.request
        import urllib.error

        url = (
            "https://api.cloudflare.com/client/v4/accounts/"
            + CLOUDFLARE_ACCOUNT_ID
            + "/ai/run/"
            + CLOUDFLARE_IMAGE_MODEL
        )
        payload = json.dumps({"prompt": prompt, "steps": 4}).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Authorization": "Bearer " + CLOUDFLARE_API_TOKEN,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=120) as result:
            response_body = result.read()
            content_type = result.headers.get("Content-Type", "").lower()

        # Cloudflare image responses may be JSON/base64 or raw image bytes.
        if "application/json" in content_type or response_body.lstrip().startswith(b"{"):
            response_data = json.loads(response_body.decode("utf-8"))
            if not response_data.get("success", True):
                errors = response_data.get("errors") or []
                message = errors[0].get("message", "Cloudflare image generation failed.") if errors else "Cloudflare image generation failed."
                print("MAXORYN CLOUDFLARE IMAGE ERROR:", message)
                raise HTTPException(502, "Cloudflare could not generate this image. Check the Workers AI token permissions and usage limit.")

            model_result = response_data.get("result") or {}
            image_b64 = model_result.get("image") if isinstance(model_result, dict) else model_result
            if not image_b64:
                raise HTTPException(502, "Cloudflare returned no image. Please try again.")
            image_bytes = base64.b64decode(image_b64, validate=True)
            extension = ".jpg"
        elif response_body and content_type.startswith("image/"):
            image_bytes = response_body
            extension = ".png" if "png" in content_type else ".jpg"
        else:
            raise HTTPException(502, "Cloudflare returned an unsupported image response. Please try again.")

        filename = f"{secrets.token_hex(16)}{extension}"
        target = GENERATED_DIR / filename
        target.write_bytes(image_bytes)
        return {"image_url": f"/generated/{filename}", "prompt": prompt}

    except HTTPException:
        raise
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")[:1500]
        print("MAXORYN CLOUDFLARE HTTP ERROR:", exc.code, error_body)
        if exc.code in (401, 403):
            raise HTTPException(502, "Cloudflare rejected the API token. Check its Workers AI permissions.")
        if exc.code == 429:
            raise HTTPException(429, "Cloudflare Workers AI usage limit reached. Please try again later.")
        raise HTTPException(502, "Cloudflare image service could not complete the request. Please try again.")
    except Exception as exc:
        print("MAXORYN CLOUDFLARE IMAGE ERROR:", repr(exc))
        raise HTTPException(502, "Cloudflare image generation failed. Please try again.")


@app.get("/api/admin/stats")
def admin_stats(user=Depends(require_admin)):
    with db() as con:
        users = con.execute("SELECT COUNT(*) AS n FROM users").fetchone()["n"]
        chats = con.execute("SELECT COUNT(*) AS n FROM chats").fetchone()["n"]
        messages = con.execute("SELECT COUNT(*) AS n FROM messages").fetchone()["n"]
        latest = con.execute("SELECT email,display_name,created_at FROM users ORDER BY id DESC LIMIT 20").fetchall()
    return {"users": users, "chats": chats, "messages": messages, "latest_users": [dict(r) for r in latest]}


@app.get("/api/admin/users")
def admin_users(user=Depends(require_admin)):
    with db() as con:
        rows = con.execute("SELECT id,email,display_name,role,created_at FROM users ORDER BY id DESC LIMIT 200").fetchall()
    return {"users": [dict(r) for r in rows]}
