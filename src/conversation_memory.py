import sqlite3
import uuid
from datetime import datetime


DATABASE_PATH = "data/chat_history.db"


def initialize_chat_database():

    connection = sqlite3.connect(DATABASE_PATH)

    cursor = connection.cursor()

    # Create conversations table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            conversation_id TEXT PRIMARY KEY,
            title TEXT,
            created_at TEXT
        )
    """)

    # Create messages table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            message_id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT,
            role TEXT,
            content TEXT,
            timestamp TEXT,
            FOREIGN KEY (conversation_id)
            REFERENCES conversations(conversation_id)
        )
    """)

    connection.commit()
    connection.close()

    print("Chat database initialized successfully!")


def create_conversation(title="New Conversation"):

    conversation_id = str(uuid.uuid4())

    connection = sqlite3.connect(DATABASE_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO conversations
        (conversation_id, title, created_at)
        VALUES (?, ?, ?)
    """, (
        conversation_id,
        title,
        datetime.now().isoformat()
    ))

    connection.commit()
    connection.close()

    return conversation_id


def save_message(conversation_id, role, content):

    connection = sqlite3.connect(DATABASE_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO messages
        (conversation_id, role, content, timestamp)
        VALUES (?, ?, ?, ?)
    """, (
        conversation_id,
        role,
        content,
        datetime.now().isoformat()
    ))

    connection.commit()
    connection.close()


def get_conversation_history(conversation_id):

    connection = sqlite3.connect(DATABASE_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        SELECT role, content, timestamp
        FROM messages
        WHERE conversation_id = ?
        ORDER BY message_id ASC
    """, (conversation_id,))

    history = cursor.fetchall()

    connection.close()

    return history


def get_all_conversations():

    connection = sqlite3.connect(DATABASE_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        SELECT conversation_id, title, created_at
        FROM conversations
        ORDER BY created_at DESC
    """)

    conversations = cursor.fetchall()

    connection.close()

    return conversations
