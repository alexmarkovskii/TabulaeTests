import asyncio
import os
import re
import socket
import time
from datetime import timedelta

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@127.0.0.1/test")
os.environ.setdefault("SECRET_KEY", "pytest-special-backend-secret-key-32-bytes")

import httpx
import pytest
import uvicorn
import websockets
from fastapi import FastAPI

from app.dependencies import get_current_user
from app.models.database import get_db
from app.models.product import Product
from app.models.stock_move import StockMove
from app.models.stock_move_line import StockMoveLine
from app.models.user import User
from app.models.warehouse import Warehouse
from app.routers import stock_moves, websocket
from app.utils.authentication import create_access_token


LOAD_STAGES = [(10, 20), (20, 40), (30, 60), (40, 80), (50, 100)]
MOVEMENT_ID_PATTERN = re.compile(r"^New stock movement recorded: (\d+) \(incoming\)$")


class FakeScalars:
    def __init__(self, values):
        self.values = values

    def all(self):
        return list(self.values)

    def first(self):
        return self.values[0] if self.values else None


class FakeResult:
    def __init__(self, values):
        self.values = values

    def scalars(self):
        return FakeScalars(self.values)


class FakeDb:
    def __init__(self):
        self.added = []
        self.commits = 0
        self.rollbacks = 0
        self._next_movement_id = 1

    async def execute(self, statement):
        entity = statement.column_descriptions[0]["entity"]
        if entity is Warehouse:
            return FakeResult([1])
        if entity is Product:
            return FakeResult([1])
        raise AssertionError(f"Unexpected database query for {entity}")

    def add(self, value):
        self.added.append(value)

    async def flush(self):
        for value in self.added:
            if isinstance(value, StockMove) and value.id is None:
                value.id = self._next_movement_id
                self._next_movement_id += 1

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        self.rollbacks += 1

    async def refresh(self, value):
        return None


class FakeUserSession:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    async def execute(self, statement):
        return FakeResult([ACTIVE_USER])


ACTIVE_USER = User(
    id=1,
    name="Load Test User",
    email="load-test@example.com",
    password="unused",
    role="user",
    is_active=True,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("client_count", "movement_count"), LOAD_STAGES)
async def test_S01_websocket_load_broadcasts_every_movement_within_two_seconds(
    monkeypatch, client_count, movement_count
):
    db = FakeDb()
    manager = websocket.ConnectionManager()
    monkeypatch.setattr(websocket, "manager", manager)
    monkeypatch.setattr(stock_moves, "manager", manager)
    monkeypatch.setattr(websocket, "AsyncSessionLocal", FakeUserSession)

    app = FastAPI()
    app.include_router(stock_moves.router)
    app.include_router(websocket.router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_current_user] = lambda: ACTIVE_USER

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", lifespan="off")
    )
    server_task = asyncio.create_task(server.serve())
    clients = []
    consumers = []
    received = asyncio.Queue()
    token = create_access_token({"sub": "1", "role": "user"}, timedelta(minutes=30))
    base_url = f"http://127.0.0.1:{port}"
    websocket_url = f"ws://127.0.0.1:{port}/ws/stock-moves"

    async def consume(client_id, connection):
        try:
            async for message in connection:
                await received.put((client_id, message, time.monotonic()))
        except websockets.ConnectionClosed:
            return

    try:
        for _ in range(100):
            if server.started:
                break
            if server_task.done():
                server_task.result()
            await asyncio.sleep(0.05)
        assert server.started, "Local ASGI server did not start"

        for client_id in range(client_count):
            connection = await websockets.connect(websocket_url)
            clients.append(connection)
            await connection.send(token)
            consumers.append(asyncio.create_task(consume(client_id, connection)))

        for _ in range(100):
            if len(manager.active_connections) == client_count:
                break
            await asyncio.sleep(0.01)
        assert len(manager.active_connections) == client_count

        async with httpx.AsyncClient(base_url=base_url, timeout=10) as client:
            stage_start = time.monotonic()
            observed_deliveries = 0
            for index in range(movement_count):
                scheduled_at = stage_start + (index + 1) * 60 / movement_count
                await asyncio.sleep(max(0, scheduled_at - time.monotonic()))
                created_at = time.monotonic()
                response = await client.post(
                    "/stock-movements/",
                    json={
                        "move_type": "incoming",
                        "lines": [
                            {
                                "warehouse_id": 1,
                                "product_id": 1,
                                "quantity": 1,
                            }
                        ],
                    },
                )
                assert response.status_code == 201, response.text
                movement_id = response.json()["id"]
                delivered_to = set()
                deadline = created_at + 2

                while len(delivered_to) < client_count:
                    remaining = deadline - time.monotonic()
                    assert remaining > 0, (
                        f"Movement {movement_id} was not delivered to all "
                        f"{client_count} clients within 2 seconds"
                    )
                    client_id, message, received_at = await asyncio.wait_for(
                        received.get(), timeout=remaining
                    )
                    match = MOVEMENT_ID_PATTERN.fullmatch(message)
                    assert match, f"Unexpected WebSocket message: {message!r}"
                    assert int(match.group(1)) == movement_id
                    assert received_at - created_at <= 2
                    assert client_id not in delivered_to, (
                        f"Client {client_id} received movement {movement_id} more than once"
                    )
                    delivered_to.add(client_id)
                    observed_deliveries += 1

        assert observed_deliveries == client_count * movement_count
        assert db.commits == movement_count
        assert db.rollbacks == 0
        assert len([item for item in db.added if isinstance(item, StockMove)]) == movement_count
        assert len([item for item in db.added if isinstance(item, StockMoveLine)]) == movement_count
    finally:
        for connection in clients:
            await connection.close()
        for task in consumers:
            task.cancel()
        if consumers:
            await asyncio.gather(*consumers, return_exceptions=True)
        server.should_exit = True
        await asyncio.wait_for(server_task, timeout=10)
