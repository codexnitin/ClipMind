import re
import sqlite3
import tempfile

import chromadb

from core import history_store, vector_store


def test_generate_analysis_id_is_valid_chroma_name():
    aid, col = history_store.generate_analysis_id()
    assert len(aid) == 12
    assert re.fullmatch(r"[a-z0-9][a-z0-9_]{1,61}[a-z0-9]", col)


def test_sqlite_crud_and_chat_cascade(tmp_path):
    db_path = str(tmp_path / "clipsage.db")
    id1, col1 = history_store.generate_analysis_id()
    id2, col2 = history_store.generate_analysis_id()

    history_store.save_analysis(
        analysis_id=id1,
        title="Video One",
        source="https://youtu.be/111",
        source_type="youtube",
        language="english",
        collection_name=col1,
        transcript="[00:00] First",
        segments=[{"start": 0.0, "end": 2.0, "text": "First"}],
        summary="Sum 1",
        action_items="Act 1",
        key_decisions="Dec 1",
        open_questions="Q 1",
        db_path=db_path,
    )
    history_store.save_analysis(
        analysis_id=id2,
        title="Video Two",
        source="talk.mp4",
        source_type="file",
        language="hinglish",
        collection_name=col2,
        transcript="[00:00] Second",
        segments=[],
        summary="Sum 2",
        action_items="Act 2",
        key_decisions="Dec 2",
        open_questions="Q 2",
        db_path=db_path,
    )

    items = history_store.list_analyses(db_path=db_path)
    assert [item["id"] for item in items] == [id2, id1]
    assert "transcript" not in items[0]

    sources = [{"label": "00:00", "start_seconds": 0.0, "url": "https://www.youtube.com/watch?v=111&t=0s"}]
    history_store.save_chat_message(id1, "user", "What is this?", db_path=db_path)
    history_store.save_chat_message(id1, "assistant", "It is Video One.", sources=sources, db_path=db_path)

    messages = history_store.get_chat_messages(id1, db_path=db_path)
    assert len(messages) == 2
    assert messages[1]["sources"][0]["label"] == "00:00"

    deleted = history_store.delete_analysis_record(id1, db_path=db_path)
    assert deleted["collection_name"] == col1
    assert history_store.get_analysis(id1, db_path=db_path) is None
    assert history_store.get_chat_messages(id1, db_path=db_path) == []

    history_store.save_chat_message(id2, "user", "Hi", db_path=db_path)
    history_store.clear_chat_messages(id2, db_path=db_path)
    assert history_store.get_chat_messages(id2, db_path=db_path) == []


def test_sqlite_phase3_to_phase4_migration(tmp_path):
    db_path = str(tmp_path / "legacy.db")
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE analyses (id TEXT PRIMARY KEY, title TEXT NOT NULL, source TEXT NOT NULL, "
        "source_type TEXT NOT NULL, language TEXT NOT NULL, collection_name TEXT NOT NULL UNIQUE, "
        "transcript TEXT NOT NULL, summary TEXT NOT NULL, action_items TEXT NOT NULL, "
        "key_decisions TEXT NOT NULL, open_questions TEXT NOT NULL, created_at TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE chat_messages (id INTEGER PRIMARY KEY AUTOINCREMENT, analysis_id TEXT NOT NULL, "
        "role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL)"
    )
    conn.commit()
    conn.close()

    aid, col = history_store.generate_analysis_id()
    history_store.save_analysis(
        analysis_id=aid,
        title="Legacy",
        source="legacy.mp4",
        source_type="file",
        language="english",
        collection_name=col,
        transcript="[00:10] Migrated",
        segments=[{"start": 10.0, "end": 12.0, "text": "Migrated"}],
        summary="S",
        action_items="A",
        key_decisions="D",
        open_questions="Q",
        db_path=db_path,
    )
    loaded = history_store.get_analysis(aid, db_path=db_path)
    assert loaded["segments"][0]["start"] == 10.0


def test_chroma_collection_isolation_and_delete():
    # Use mkdtemp without strict auto-rmtree because Chroma keeps chroma.sqlite3 open on Windows.
    chroma_dir = tempfile.mkdtemp(prefix="clipsage_chroma_test_")
    _, col1 = history_store.generate_analysis_id()
    _, col2 = history_store.generate_analysis_id()

    client = chromadb.PersistentClient(path=chroma_dir)
    client.get_or_create_collection(name=col1)
    client.get_or_create_collection(name=col2)

    assert vector_store.collection_exists(col1, persist_directory=chroma_dir)
    assert vector_store.collection_exists(col2, persist_directory=chroma_dir)

    assert vector_store.delete_collection(col1, persist_directory=chroma_dir) is True
    assert not vector_store.collection_exists(col1, persist_directory=chroma_dir)
    assert vector_store.collection_exists(col2, persist_directory=chroma_dir)
    assert vector_store.delete_collection("clipsage_missing", persist_directory=chroma_dir) is False
