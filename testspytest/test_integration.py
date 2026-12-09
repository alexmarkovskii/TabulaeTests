from types import SimpleNamespace

import httpx
import pytest

from app.dependencies import get_current_user, require_admin
from app.main import app
from app.models.database import get_db
from app.models.product_category import ProductCategory
from app.models.user import User


class FakeScalars:
    def __init__(self, values=()):
        self.values = list(values)

    def first(self):
        return self.values[0] if self.values else None

    def all(self):
        return list(self.values)


class FakeResult:
    def __init__(self, scalars=(), rows=None):
        self._scalars = list(scalars)
        self._rows = list(rows) if rows is not None else list(scalars)

    def scalars(self):
        return FakeScalars(self._scalars)

    def all(self):
        return list(self._rows)


class IntegrationDb:
    def __init__(self, execute_results=()):
        self.execute_results = list(execute_results)
        self.added = []
        self.commits = 0
        self.rollbacks = 0
        self.refreshes = 0

    async def execute(self, statement):
        return self.execute_results.pop(0) if self.execute_results else FakeResult()

    async def get(self, model, identifier):
        for value in reversed(self.added):
            if isinstance(value, model) and value.id == identifier:
                return value
        return None

    def add(self, value):
        self.added.append(value)

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        self.rollbacks += 1

    async def refresh(self, value):
        self.refreshes += 1
        if isinstance(value, ProductCategory) and value.id is None:
            value.id = 1
        elif hasattr(value, "id") and value.id is None:
            value.id = 101

    async def flush(self):
        for value in self.added:
            if hasattr(value, "id") and value.id is None:
                value.id = 101


def admin_user():
    return User(id=1, name="Admin", email="admin@example.com", password="x", role="admin", is_active=True)


def regular_user():
    return User(id=7, name="Ivan Petrov", email="ivan@example.com", password="x", role="user", is_active=True)


@pytest.fixture(autouse=True)
def clear_dependency_overrides():
    app.dependency_overrides.clear()
    yield
    app.dependency_overrides.clear()


async def request(method, path, **kwargs):
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.request(method, path, **kwargs)


@pytest.mark.asyncio
async def test_I01_root_route_returns_api_status():
    response = await request("GET", "/")
    assert response.status_code == 200
    assert response.json() == {"message": "API running successfully"}


@pytest.mark.asyncio
async def test_I02_register_user_over_http_persists_hashed_record():
    db = IntegrationDb()

    async def db_override():
        return db

    app.dependency_overrides[get_db] = db_override
    response = await request(
        "POST",
        "/auth/register",
        json={"name": "Ivan Petrov", "email": "integration.user@example.com", "password": "Tabulae#2026"},
    )
    body = response.json()
    assert response.status_code == 201
    assert body["id"] == 101 and body["role"] == "user" and "password" not in body
    assert len(db.added) == 1 and db.added[0].password != "Tabulae#2026" and db.added[0].is_active is False


@pytest.mark.asyncio
async def test_I03_category_then_product_are_created_over_http():
    db = IntegrationDb(execute_results=[FakeResult()])

    async def db_override():
        return db

    async def admin_override():
        return admin_user()

    app.dependency_overrides[get_db] = db_override
    app.dependency_overrides[require_admin] = admin_override
    category_response = await request("POST", "/categories/", json={"name": "  café  "})
    product_response = await request(
        "POST",
        "/products/",
        json={"sku": "MILK01", "short_name": "Milk", "description": "Whole milk", "category_id": 1},
    )
    assert category_response.status_code == 201 and category_response.json()["name"] == "Cafe"
    assert product_response.status_code == 201
    assert product_response.json()["sku"] == "MILK01" and product_response.json()["category_name"] == "Cafe"
    assert len(db.added) == 2 and db.commits == 2


@pytest.mark.asyncio
async def test_I04_movement_with_inactive_warehouse_returns_400():
    db = IntegrationDb(execute_results=[FakeResult([])])

    async def db_override():
        return db

    async def user_override():
        return regular_user()

    app.dependency_overrides[get_db] = db_override
    app.dependency_overrides[get_current_user] = user_override
    response = await request(
        "POST",
        "/stock-movements/",
        json={"move_type": "outgoing", "lines": [{"warehouse_id": 9, "product_id": 2, "quantity": 1}]},
    )
    assert response.status_code == 400
    assert "9" in response.json()["detail"]
    assert db.added == [] and db.commits == 0
