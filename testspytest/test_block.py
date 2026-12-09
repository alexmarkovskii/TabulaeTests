from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException, Response
from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError

from app.dependencies import get_current_user, require_admin
from app.models.product import Product
from app.models.product_category import ProductCategory
from app.models.stock_move import StockMove
from app.models.stock_move_line import StockMoveLine
from app.models.user import User
from app.models.warehouse import Warehouse
from app.routers import product_categories, products, stock, stock_moves, users, warehouses
from app.routers.auth import login, register
from app.routers.websocket import ConnectionManager
from app.schemas.product import ProductCreate, ProductUpdate
from app.schemas.product_category import ProductCategoryCreate
from app.schemas.stock_move import StockMoveCreate
from app.schemas.stock_move_line import StockMoveLineCreate
from app.schemas.user import UserAdminCreate, UserSelfRegister
from app.schemas.warehouse import WarehouseCreate, WarehouseUpdate
from app.services import stock_move_service
from app.utils.authentication import create_access_token, create_refresh_token, decode_access_token, hash_password, verify_password


class FakeScalars:
    def __init__(self, values):
        self.values = list(values)

    def first(self):
        return self.values[0] if self.values else None

    def all(self):
        return list(self.values)


class FakeResult:
    def __init__(self, scalars=(), rows=None, scalar_value=None):
        self._scalars = list(scalars)
        self._rows = list(rows) if rows is not None else list(scalars)
        self._scalar_value = scalar_value

    def scalars(self):
        return FakeScalars(self._scalars)

    def all(self):
        return list(self._rows)

    def first(self):
        return self._rows[0] if self._rows else None

    def scalar(self):
        return self._scalar_value if self._scalar_value is not None else (self._scalars[0] if self._scalars else None)


class FakeDb:
    def __init__(self, execute_results=(), get_values=None):
        self.execute_results = list(execute_results)
        self.get_values = dict(get_values or {})
        self.statements = []
        self.added = []
        self.deleted = []
        self.commits = 0
        self.rollbacks = 0
        self.flushes = 0
        self.refreshes = 0

    async def execute(self, statement):
        self.statements.append(statement)
        value = self.execute_results.pop(0) if self.execute_results else FakeResult()
        if isinstance(value, Exception):
            raise value
        return value

    async def get(self, model, identifier):
        return self.get_values.get((model, identifier))

    def add(self, value):
        self.added.append(value)

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        self.rollbacks += 1

    async def refresh(self, value):
        self.refreshes += 1
        if hasattr(value, "id") and value.id is None:
            value.id = 100

    async def flush(self):
        self.flushes += 1
        for value in self.added:
            if isinstance(value, StockMove) and value.id is None:
                value.id = 100

    async def delete(self, value):
        self.deleted.append(value)


def exc_status(call):
    with pytest.raises(HTTPException) as error:
        call()
    return error.value


def admin():
    return User(id=1, name="Admin", email="admin@example.com", password="x", role="admin", is_active=True)


def user(user_id=7, active=True):
    return User(id=user_id, name="Ivan Petrov", email=f"ivan{user_id}@example.com", password="x", role="user", is_active=active)


def test_B01_hash_password_creates_salted_hash():
    first = hash_password("Tabulae#2026")
    second = hash_password("Tabulae#2026")
    assert first != "Tabulae#2026" and first != second and second


def test_B02_verify_password_accepts_matching_hash():
    assert verify_password("Tabulae#2026", hash_password("Tabulae#2026")) is True


@pytest.mark.asyncio
async def test_B03_register_duplicate_email_returns_409():
    db = FakeDb()
    duplicate = IntegrityError("insert", {}, Exception("duplicate"))

    async def fail_commit():
        raise duplicate

    db.commit = fail_commit
    data = UserSelfRegister(name="Ivan Petrov", email="ivan.duplicate@example.com", password="Tabulae#2026")
    with pytest.raises(HTTPException) as error:
        await register(data, db)
    assert error.value.status_code == 409 and db.rollbacks == 1


def test_B04_access_token_contains_required_claims():
    token = create_access_token({"sub": "42", "role": "admin"}, timedelta(minutes=30))
    payload = decode_access_token(token, expected_type="access")
    assert payload["sub"] == "42" and payload["role"] == "admin" and payload["type"] == "access"
    assert payload["jti"] and payload["exp"] > datetime.now(timezone.utc).timestamp()


def test_B05_refresh_token_contains_refresh_claim():
    payload = decode_access_token(create_refresh_token({"sub": "42"}, timedelta(days=7)), expected_type="refresh")
    assert payload["sub"] == "42" and payload["type"] == "refresh" and payload["jti"]


def test_B06_decode_rejects_expired_token():
    error = exc_status(lambda: decode_access_token(create_access_token({"sub": "42"}, timedelta(seconds=-60))))
    assert error.status_code == 401 and error.detail == "Token has expired"


def test_B07_decode_rejects_wrong_token_type():
    token = create_refresh_token({"sub": "42"}, timedelta(days=1))
    error = exc_status(lambda: decode_access_token(token, expected_type="access"))
    assert error.status_code == 401 and error.detail == "Invalid token"


@pytest.mark.asyncio
async def test_B08_get_current_user_returns_active_user():
    current = user()
    db = FakeDb(execute_results=[FakeResult([current])])
    token = create_access_token({"sub": "7", "role": "user"}, timedelta(minutes=30))
    result = await get_current_user(token, db)
    assert result.id == 7


@pytest.mark.asyncio
async def test_B09_get_current_user_rejects_inactive_user():
    db = FakeDb(execute_results=[FakeResult([user(active=False)])])
    token = create_access_token({"sub": "7", "role": "user"}, timedelta(minutes=30))
    with pytest.raises(HTTPException) as error:
        await get_current_user(token, db)
    assert error.value.status_code == 403 and "inactive" in error.value.detail


@pytest.mark.asyncio
async def test_B10_require_admin_rejects_regular_user():
    with pytest.raises(HTTPException) as error:
        await require_admin(user())
    assert error.value.status_code == 403


@pytest.mark.asyncio
async def test_B11_register_sets_user_defaults_and_hashes_password():
    db = FakeDb()
    data = UserSelfRegister(name="Ivan Petrov", email="ivan.new@example.com", password="Tabulae#2026")
    result = await register(data, db)
    assert result.role == "user" and result.is_active is False and result.password != data.password


@pytest.mark.asyncio
async def test_B12_login_returns_access_token_and_refresh_cookie():
    current = User(id=7, name="Active", email="active@example.com", password=hash_password("Tabulae#2026"), role="user", is_active=True)
    db = FakeDb(execute_results=[FakeResult([current])])
    form = SimpleNamespace(username="active@example.com", password="Tabulae#2026")
    response = Response()
    result = await login(response, form, db)
    assert result["token_type"] == "bearer" and decode_access_token(result["access_token"], expected_type="access")["sub"] == "7"
    assert "refresh_token=" in response.headers["set-cookie"]


@pytest.mark.asyncio
async def test_B13_admin_create_user_assigns_role_and_hash():
    data = UserAdminCreate(name="Admin Created", email="created@example.com", password="Tabulae#2026", role="admin", is_active=True)
    result = await users.create_user(data, FakeDb(execute_results=[FakeResult()]), admin())
    assert result.role == "admin" and result.is_active is True and result.password != data.password


@pytest.mark.asyncio
async def test_B14_get_user_allows_own_profile():
    current = user()
    result = await users.get_user(7, FakeDb(execute_results=[FakeResult([current])]), current)
    assert result.id == 7


@pytest.mark.asyncio
async def test_B15_get_user_forbids_other_profile():
    target = user(8)
    with pytest.raises(HTTPException) as error:
        await users.get_user(8, FakeDb(execute_results=[FakeResult([target])]), user())
    assert error.value.status_code == 403


@pytest.mark.asyncio
async def test_B16_bulk_status_skips_current_admin():
    current = admin()
    other = user(8)
    db = FakeDb(execute_results=[FakeResult([current, other])])
    result = await users.bulk_update_user_status(SimpleNamespace(ids=[1, 8], is_active=False), db, current)
    assert current.is_active is True and other.is_active is False
    assert result == {"message": "1 users updated", "skipped": 1}


@pytest.mark.asyncio
async def test_B17_create_category_normalizes_name():
    db = FakeDb()
    result = await product_categories.create_category(ProductCategoryCreate(name="  café  "), db, admin())
    assert result.name == "Cafe" and db.commits == 1


@pytest.mark.asyncio
async def test_B18_delete_category_with_product_is_rejected():
    category = ProductCategory(id=3, name="Cafe")
    product = Product(id=4, sku="MILK01", short_name="Milk", category_id=3, is_active=True)
    db = FakeDb(execute_results=[FakeResult([product])], get_values={(ProductCategory, 3): category})
    with pytest.raises(HTTPException) as error:
        await product_categories.delete_category(3, db, admin())
    assert error.value.status_code == 400 and not db.deleted


def test_B19_product_schema_rejects_invalid_sku():
    with pytest.raises(ValidationError) as error:
        ProductCreate(sku="milk-01", short_name="Milk", category_id=1)
    assert any(item["loc"] == ("sku",) for item in error.value.errors())


@pytest.mark.asyncio
async def test_B20_create_product_returns_category_name():
    category = ProductCategory(id=1, name="Dairy")
    data = ProductCreate(sku="MILK01", short_name="Milk", description="Whole milk", category_id=1)
    db = FakeDb(execute_results=[FakeResult()], get_values={(ProductCategory, 1): category})
    result = await products.create_product(data, db, admin())
    assert result["sku"] == "MILK01" and result["category_name"] == "Dairy"


@pytest.mark.asyncio
async def test_B21_create_product_rejects_duplicate_sku():
    existing = Product(id=5, sku="MILK01", short_name="Milk", category_id=1, is_active=True)
    data = ProductCreate(sku="MILK01", short_name="Milk New", category_id=1)
    db = FakeDb(execute_results=[FakeResult([existing])])
    with pytest.raises(HTTPException) as error:
        await products.create_product(data, db, admin())
    assert error.value.status_code == 400 and not db.added


@pytest.mark.asyncio
async def test_B22_update_product_with_stock_cannot_deactivate():
    product = Product(id=1, sku="MILK01", short_name="Milk", category_id=1, is_active=True)
    category = ProductCategory(id=1, name="Dairy")
    db = FakeDb(execute_results=[FakeResult([product]), FakeResult([5])], get_values={(ProductCategory, 1): category})
    with pytest.raises(HTTPException) as error:
        await products.update_product(1, ProductUpdate(is_active=False), db, admin())
    assert error.value.status_code == 400 and product.is_active is True


@pytest.mark.asyncio
async def test_B23_create_warehouse_defaults_to_active():
    result = await warehouses.create_warehouse(WarehouseCreate(name="Северный склад"), FakeDb(), admin())
    assert result.name == "Северный склад" and result.is_active is True


@pytest.mark.asyncio
async def test_B24_update_warehouse_changes_name():
    warehouse = Warehouse(id=1, name="Старый склад", is_active=True)
    db = FakeDb(get_values={(Warehouse, 1): warehouse})
    result = await warehouses.update_warehouse(1, WarehouseUpdate(name="Новый склад"), db, admin())
    assert result.name == "Новый склад" and db.commits == 1


@pytest.mark.asyncio
async def test_B25_update_warehouse_rejects_nonempty_deactivation():
    warehouse = Warehouse(id=1, name="Склад", is_active=True)
    db = FakeDb(execute_results=[FakeResult([SimpleNamespace(quantity=2)])], get_values={(Warehouse, 1): warehouse})
    with pytest.raises(HTTPException) as error:
        await warehouses.update_warehouse(1, WarehouseUpdate(is_active=False), db, admin())
    assert error.value.status_code == 403 and warehouse.is_active is True


@pytest.mark.asyncio
async def test_B26_get_warehouses_returns_paged_response():
    rows = [Warehouse(id=1, name="Северный склад", is_active=True), Warehouse(id=2, name="Южный склад", is_active=True)]
    db = FakeDb(execute_results=[FakeResult(rows), FakeResult([3])])
    result = await warehouses.get_warehouses(db, user(), 2, 1, "Склад", True)
    assert result["data"] == rows and result["total"] == 3 and result["limit"] == 2 and result["offset"] == 1


def test_B27_stock_row_is_converted_to_response():
    row = SimpleNamespace(warehouse_id=1, name="Северный склад", product_id=2, short_name="Молоко", sku="MILK01", lot="LOT-01", expiration_date=date(2027, 1, 4), quantity=5)
    result = stock._row_to_stock_response(row)
    assert result.model_dump()["quantity"] == 5 and result.model_dump()["warehouse_name"] == "Северный склад"


def test_B28_stock_history_row_is_converted_to_response():
    row = SimpleNamespace(id=15, created_at=datetime(2026, 12, 5, 10, tzinfo=timezone.utc), move_type="incoming", warehouse_id=1, product_id=2, sku="MILK01", lot="LOT-01", quantity=5, user_name="Ivan Petrov")
    result = stock._row_to_stock_history(row)
    assert result.move_id == 15 and result.user_name == "Ivan Petrov" and result.quantity == 5


@pytest.mark.asyncio
async def test_B29_get_all_stock_returns_paged_data():
    row = SimpleNamespace(warehouse_id=1, name="Северный склад", product_id=2, short_name="Молоко", sku="MILK01", lot="LOT-01", expiration_date=date(2027, 1, 4), quantity=5)
    db = FakeDb(execute_results=[FakeResult(rows=[row]), FakeResult([1])])
    result = await stock.get_all_stock(db, user(), 10, 0)
    assert result.total == 1 and result.data[0].sku == "MILK01" and result.limit == 10 and result.offset == 0


@pytest.mark.asyncio
async def test_B30_expiration_query_requires_filter():
    with pytest.raises(HTTPException) as error:
        await stock.get_stock_by_expiration(None, None, None, FakeDb(), user(), 10, 0)
    assert error.value.status_code == 400 and "No expiration filter" in error.value.detail


@pytest.mark.asyncio
async def test_B31_expiration_query_rejects_unknown_preset():
    with pytest.raises(HTTPException) as error:
        await stock.get_stock_by_expiration("unknown", None, None, FakeDb(), user(), 10, 0)
    assert error.value.status_code == 400 and "Valid values" in error.value.detail


@pytest.mark.asyncio
async def test_B32_available_lots_uses_no_lot_default():
    row = SimpleNamespace(lot=None, expiration_date=date(2027, 1, 4), quantity=5)
    result = await stock.get_available_lots(2, 1, FakeDb(execute_results=[FakeResult(rows=[row])]), user())
    assert result[0].lot == "NO_LOT" and result[0].quantity == 5


@pytest.mark.asyncio
async def test_B33_stock_by_product_returns_summary():
    row = SimpleNamespace(product_id=2, warehouse_id=1, warehouse_name="Северный склад", total_quantity=12)
    db = FakeDb(execute_results=[FakeResult(rows=[row]), FakeResult([1])])
    result = await stock.get_stock_by_product(2, db, user(), 10, 0)
    assert result.data[0].total_quantity == 12 and result.total == 1


def test_B34_movement_without_lines_is_rejected():
    error = exc_status(lambda: stock_move_service._validate_movement_input(StockMoveCreate(move_type="outgoing", lines=[])))
    assert error.status_code == 400 and "at least one line" in error.detail


def test_B35_movement_with_more_than_100_lines_is_rejected():
    line = StockMoveLineCreate(warehouse_id=1, product_id=2, quantity=1)
    error = exc_status(lambda: stock_move_service._validate_movement_input(StockMoveCreate(move_type="outgoing", lines=[line] * 101)))
    assert error.status_code == 400 and "maximum number" in error.detail


def test_B36_incoming_movement_with_today_expiration_is_rejected():
    line = StockMoveLineCreate(warehouse_id=1, product_id=2, lot="LOT-01", quantity=1, expiration_date=date.today())
    error = exc_status(lambda: stock_move_service._validate_movement_input(StockMoveCreate(move_type="incoming", lines=[line])))
    assert error.status_code == 400 and "expired or same-day" in error.detail


@pytest.mark.asyncio
async def test_B37_inactive_warehouse_is_rejected():
    with pytest.raises(HTTPException) as error:
        await stock_move_service._validate_active_warehouses(FakeDb(execute_results=[FakeResult([1])]), [1, 2])
    assert error.value.status_code == 400 and "2" in error.value.detail


@pytest.mark.asyncio
async def test_B38_inactive_product_is_rejected():
    with pytest.raises(HTTPException) as error:
        await stock_move_service._validate_active_products(FakeDb(execute_results=[FakeResult([2])]), [2, 3])
    assert error.value.status_code == 400 and "3" in error.value.detail


@pytest.mark.asyncio
async def test_B39_create_stock_movement_persists_one_line():
    db = FakeDb(execute_results=[FakeResult([1]), FakeResult([2])])
    line = StockMoveLineCreate(warehouse_id=1, product_id=2, lot="LOT-01", quantity=5, expiration_date=date.today() + timedelta(days=30))
    movement, lines = await stock_move_service.create_stock_movement(StockMoveCreate(move_type="incoming", lines=[line]), 7, db)
    assert movement.id == 100 and movement.move_type == "incoming" and len(lines) == 1
    assert lines[0].line_id == 1 and lines[0].quantity == 5 and db.commits == 1 and db.flushes == 1


@pytest.mark.asyncio
async def test_B40_get_movement_forbids_other_user():
    movement = StockMove(id=15, user_id=8, move_type="incoming")
    db = FakeDb(execute_results=[FakeResult(rows=[(movement, "Other")])])
    with pytest.raises(HTTPException) as error:
        await stock_moves.get_movement(15, db, user())
    assert error.value.status_code == 403


@pytest.mark.asyncio
async def test_B41_get_movement_returns_lines_and_unknown_user_name():
    movement = StockMove(id=15, user_id=7, move_type="incoming", created_at=datetime.now(timezone.utc))
    line = StockMoveLine(move_id=15, line_id=1, warehouse_id=1, product_id=2, lot="LOT-01", quantity=5)
    db = FakeDb(execute_results=[FakeResult(rows=[(movement, None)]), FakeResult([line])])
    result = await stock_moves.get_movement(15, db, user())
    assert result.id == 15 and result.user_name == "Unknown" and result.lines[0].line_id == 1 and result.lines[0].quantity == 5


@pytest.mark.asyncio
async def test_B42_broadcast_sends_and_removes_dead_connections():
    manager = ConnectionManager()
    live, dead = AsyncMock(), AsyncMock()
    dead.send_text.side_effect = Exception("Connection lost")
    manager.active_connections = [live, dead]
    await manager.broadcast("stock move 15 created")
    live.send_text.assert_awaited_once_with("stock move 15 created")
    assert manager.active_connections == [live]

