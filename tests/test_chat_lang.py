"""Russian and Kazakh chat commands. Run: uv run --with pytest pytest tests"""
import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chat_lang as cl  # noqa: E402

COMMANDS = [
    # message, tool, first lookup name (None = current area)
    ("Покажи NDVI в Костанае", "ndvi", "Костанай"),
    ("покажи ндви в павлодаре", "ndvi", "Павлодар"),
    ("Классифицируй культуры", "cropmap", None),
    ("классифицируй посевы в Акмолинской области", "cropmap", "Акмолинская область"),
    ("Карта культур", "cropmap", None),
    ("Определи культуры на этом участке", "cropmap", None),
    ("Построй временной ряд NDVI", "timeseries", None),
    ("динамика NDVI в Караганде", "timeseries", "Караганда"),
    ("Покажи изменения NDVI", "change", None),
    ("Сравни 2020 и 2023", "change", None),
    ("Найди изменения в Туркестане", "change", "Туркестан"),
    ("Покажи спутниковый снимок Астаны", "preview", "Астана"),
    ("Загрузи снимок в июле", "preview", None),
    ("Выдели поле", "sam", None),
    ("Запусти сегментацию", "sam", None),
    ("Можешь показать NDVI в Астане?", "ndvi", "Астана"),
    ("Привет! Покажи NDVI в Алматы", "ndvi", "Алматы"),
    ("Покажи NDVI в Есильском районе", "ndvi", "Есильский район"),
    ("Покажи NDVI в этом районе", "ndvi", None),
    ("Покажи NDVI пшеницы", "ndvi", None),
    ("NDVI көрсет", "ndvi", None),
    ("Қостанайда NDVI көрсет", "ndvi", "Костанай"),
    ("Павлодарда дақылдарды жікте", "cropmap", "Павлодар"),
    ("Дақылдар картасы", "cropmap", None),
    ("NDVI уақыт қатарын көрсет", "timeseries", None),
    ("Өзгерістерді көрсет", "change", None),
    ("Жерсерік суретін көрсет", "preview", None),
    ("Алқапты сегментте", "sam", None),
    ("Ақмола облысында NDVI есепте", "ndvi", "Ақмола облысы"),
    ("Осы жерде NDVI көрсет", "ndvi", None),
    ("Покажи NDVI в Москве", "ndvi", "Москв"),
    ("Покажи снимок в Мартуке", "preview", "Мартук"),
    ("Шығыс Қазақстан облысында NDVI көрсет", "ndvi", "Шығыс Қазақстан облысы"),
    ("Покажи NDVI в Восточно-Казахстанской области", "ndvi", "Восточно-Казахстанская область"),
    ("Астанада NDVI көрсете аласыз ба?", "ndvi", "Астана"),
]

QUESTIONS = [
    "Что такое NDVI?", "Что ты умеешь?", "Как работает классификация культур?",
    "Почему NDVI такой низкий", "Какие культуры растут в Костанае?", "Объясни изменения",
    "Расскажи про временной ряд", "Мне нравится это поле, оно очень зелёное",
    "NDVI дегеніміз не?", "Дақылдарды қалай жіктейсің?", "Бұл нені білдіреді", "Нәтижені түсіндір",
]

SMALLTALK = ["Привет", "Здравствуйте!", "Добрый день", "Спасибо большое", "Привет, как дела?",
             "Сәлем", "Сәлеметсіз бе", "Қайырлы күн", "Рахмет", "Көп рахмет!"]

PLACES = [
    ("Астана", "Астана"), ("костанай", "Костанай"), ("Покажи Костанай", "Костанай"),
    ("Перейди в Павлодар", "Павлодар"), ("Открой Караганду", "Караганда"),
    ("Хочу посмотреть Туркестанскую область", "Туркестанская область"),
    ("Привет, покажи мне Семей", "Семей"), ("Покажи Париж", "Париж"),
    ("Қостанайды көрсет", "Костанай"), ("Алматыға өт", "Алматы"), ("Қостанай облысы", "Қостанай облысы"),
    ("Есіл ауданын көрсет", "Есіл ауданы"),
]


@pytest.mark.parametrize("text,tool,place", COMMANDS)
def test_command(text, tool, place):
    assert cl.detect_analysis(text) == tool
    names, _ = cl.place_in_command(text)
    assert (names[0] if names else None) == place


@pytest.mark.parametrize("text", QUESTIONS + SMALLTALK)
def test_goes_to_the_model(text):
    assert cl.detect_analysis(text) is None
    assert cl.navigation_target(text) is None
    assert cl.place_names(text) == ([], False)


@pytest.mark.parametrize("text,name", PLACES)
def test_place(text, name):
    assert cl.detect_analysis(text) is None
    names, _ = cl.place_names(text, cl.navigation_target(text))
    assert names[0] == name


@pytest.mark.parametrize("inflected,name", [
    ("Париже", "Париж"), ("Москве", "Москва"), ("Москву", "Москва"), ("Твери", "Тверь"), ("Есіл", "Есіл")])
def test_dictionary_form_is_tried(inflected, name):
    assert name in cl._nominative(inflected)


@pytest.fixture
def server(monkeypatch):
    import server
    calls = []

    async def fake(names, only_kz=False, lang="ru"):
        calls.append(names)
        return ([1, 2, 3, 4], names[0]) if names and names[0] != "Неттакогоместа" else (None, None)
    monkeypatch.setattr(server, "_geocode_names", fake)
    server.calls = calls
    return server


def resolve(server, text):
    return asyncio.run(server._resolve_chat(server.ChatRequest(message=text)))


def test_replies(server):
    r = resolve(server, "Покажи NDVI в Костанае")
    assert (r["action"], r["bbox"], r["response"]) == ("ndvi", [1, 2, 3, 4], "Запускаю: карта NDVI — Костанай…")
    r = resolve(server, "Классифицируй культуры")
    assert r["action"] == "cropmap" and "bbox" not in r
    r = resolve(server, "Қостанайда NDVI көрсет")
    assert r["action"] == "ndvi" and r["response"].startswith("Іске қосылды")
    assert resolve(server, "Привет") is None
    assert resolve(server, "Что такое NDVI?") is None


def test_unknown_place_does_not_run_elsewhere(server):
    r = resolve(server, "Покажи NDVI в Неттакогоместа")
    assert r["action"] is None and "Не нашёл" in r["response"]


def test_english_still_works(server, monkeypatch):
    async def fake(text, force=False):
        return ([5, 6, 7, 8], "Pavlodar") if "avlodar" in text else (None, None)
    monkeypatch.setattr(server, "_geocode_region", fake)
    r = resolve(server, "classify crops in Pavlodar")
    assert (r["action"], r["region_name"]) == ("cropmap", "Pavlodar")
    assert resolve(server, "what is ndvi?") is None


@pytest.mark.parametrize("text,name,lat,lon", [
    ("Покажи NDVI в Костанае", "Костанай", 53.2, 63.6), ("Қостанайда NDVI көрсет", "Қостанай", 53.2, 63.6),
    ("Покажи NDVI в Костанайской области", "Костанайская область", 52.1, 62.9),
    ("Ақмола облысында NDVI есепте", "Ақмола облысы", 51.9, 69.9), ("Алматыға өт", "Алматы", 43.2, 76.9),
    ("ВКО", "Восточно-Казахстанская область", 49.1, 84.8)])
def test_known_places_need_no_network(monkeypatch, text, name, lat, lon):
    import httpx
    import server

    def offline(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(httpx, "AsyncClient", offline)
    r = resolve(server, text)
    w, s, e, n = r["bbox"]
    assert r["region_name"] == name and abs((s + n) / 2 - lat) < 0.1 and abs((w + e) / 2 - lon) < 0.1


def test_every_stem_leads_to_a_known_place():
    assert all(cl.known_place(name) for _, name in cl._KZ_PLACES)
