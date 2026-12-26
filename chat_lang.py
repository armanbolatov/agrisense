"""Russian and Kazakh chat commands: intent, place names, reply texts.

The English rules live in server.py. This module handles any message that contains
Cyrillic, where names are inflected ("в Костанае", "Павлодарда") and the geocoder only
knows the dictionary form.
"""

import re

_KAZAKH_LETTERS = re.compile(r"[әғқңөұүһі]", re.IGNORECASE)
_CYRILLIC = re.compile(r"[а-яёәғқңөұүһі]", re.IGNORECASE)


def language(text):
    """'kk', 'ru' or 'en'. Kazakh is recognised by its own letters."""
    if _KAZAKH_LETTERS.search(text):
        return "kk"
    return "ru" if _CYRILLIC.search(text) else "en"


def _words(text):
    return re.findall(r"[\w-]+", text.lower())


# ---------------------------------------------------------------------------
# Intent
# ---------------------------------------------------------------------------

_SMALLTALK = set("""
привет приветик здравствуйте здравствуй здрасте добрый доброе добрая день утро вечер ночи
салют хай алло спасибо благодарю пожалуйста пока свидания до да нет ага ок окей хорошо
отлично понятно ясно супер класс круто тест проверка всем вам большое
сәлем сәлеметсіз сәлеметсіздер сәлеметсің бе ме салам ассалаумағалейкум қайырлы күн таң кеш
рахмет рақмет көп сау болыңыз бол иә ия жоқ жарайды жақсы керемет түсінікті
""".split())

# Requests phrased as questions: "можешь показать ...?", "көрсете аласың ба?"
_POLITE = re.compile(
    r"^\s*(а\s+)?(ты\s+|вы\s+)?(не\s+)?(можешь|можете|мог(ли|ла)?\s+бы|можно)\s+(ли\s+)?(ты\s+|вы\s+)?"
    r"|\s+(аласы[ңз]\w*|алама|бересі[ңз]\w*)\s*(ба|бе|ма|ме)?\s*\??\s*$", re.IGNORECASE)

_QUESTION = re.compile(
    r"(?<!\w)(что|чего|чем|как|какой|какая|какое|какие|каких|каков\w*|почему|зачем|отчего|когда|где|"
    r"куда|откуда|кто|сколько|объясни\w*|расскаж\w*|опиши\w*|интерпретир\w*|значит|означа\w*|"
    r"помоги\w*|подскаж\w*|посоветуй\w*|"
    r"не|нені|неде|ненің|қалай|неге|неліктен|қашан|қайда|қандай|қанша|кім|түсіндір\w*|дегеніміз|деген|айтып|"
    r"көмектес\w*)(?!\w)", re.IGNORECASE)

_VERB = re.compile(
    r"(?<!\w)(покаж\w*|показ(ать|ывай)\w*|сдела\w*|запус\w*|посчита\w*|рассчита\w*|вычисл\w*|постро\w*|"
    r"классифиц\w*|сегментир\w*|выдел\w*|определ\w*|найди\w*|найти|сравн\w*|обнаруж\w*|вывед\w*|"
    r"отобраз\w*|дай\w*|получи\w*|откро\w*|созда\w*|провед\w*|выполни\w*|проанализир\w*|загруз\w*|"
    r"хочу|нужн\w*|"
    r"көрсет\w*|жаса\w*|есепте\w*|қос(ыңыз|шы|у)?|жікте\w*|сегментте\w*|анықта\w*|салыстыр\w*|құр\w*|аш|ашыңыз|"
    r"бер|беріңіз|талда\w*|шығар\w*|жүкте\w*|керек)(?!\w)", re.IGNORECASE)

# (tool, topic, may run without a verb). Ordered, most specific first.
_TOPICS = [
    ("change", r"изменени\w*|разниц\w*|сравн\w*.*\d{4}|өзгеріс\w*|айырма\w*|салыстыр\w*.*\d{4}|\d{4}.*салыстыр\w*", False),
    ("timeseries", r"временн\w+\s+ряд\w*|динамик\w*|сезонн\w+\s+профил\w*|фенолог\w*|уақыт\w*\s+қатар\w*|маусымдық\s+\w+", True),
    ("cropmap", r"карт\w+\s+(с/?х\s+)?культур\w*|классификаци\w+\s+(культур|посев)\w*|дақыл\w*\s+карта\w*", True),
    ("sam", r"сегмент\w*|sam|сэм|контур\w*|границ\w+\s+пол\w*|выдел\w*\s+(\w+\s+)?пол[еяй]\w*|алқап\w*\s+бөл\w*", False),
    ("ndvi", r"ndvi|ндви|вегетаци\w*\s+индекс\w*|вегетационн\w+\s+индекс\w*|индекс\w*\s+(вегетаци|растительност)\w*|өсімдік\w*\s+индекс\w*", False),
    ("cropmap", r"культур\w*|посев\w*|дақыл\w*|егіс\w*|егін\w*", False),
    ("preview", r"спутник\w*|снимок|снимк\w*|космоснимок|космоснимк\w*|жерсерік\w*|сурет\w*|түсірілім\w*", False),
]
_TOPICS = [(tool, re.compile(rf"(?<!\w)({rx})(?!\w)", re.IGNORECASE), bare) for tool, rx, bare in _TOPICS]


def is_smalltalk(text):
    words = _words(text)
    return bool(words) and all(w in _SMALLTALK for w in words)


def _request(text):
    """The text without a polite wrapper, or None if it is a real question."""
    plain, n = _POLITE.subn("", text)
    if n:
        plain = plain.rstrip(" ?")
    if plain.rstrip().endswith("?") or _QUESTION.search(plain):
        return None
    return plain


def detect_analysis(text):
    """Tool name for an analysis command, else None."""
    plain = _request(text)
    if plain is None:
        return None
    verb = _VERB.search(text)
    for tool, topic, bare in _TOPICS:
        if topic.search(plain) and (verb or bare):
            return tool
    return None


# ---------------------------------------------------------------------------
# Places
# ---------------------------------------------------------------------------

# Stem of any inflected form -> name to look up in Kazakhstan.
_KZ_PLACES = [(re.compile(rf"(?<!\w)({rx})", re.IGNORECASE), name) for rx, name in [
    (r"вко(?!\w)|шқо(?!\w)", "Восточно-Казахстанская область"),
    (r"ско(?!\w)|сқо(?!\w)", "Северо-Казахстанская область"),
    (r"зко(?!\w)|бқо(?!\w)", "Западно-Казахстанская область"),
    (r"акмол|ақмола", "Акмолинская область"),
    (r"астан[аеуыо]|нур-?султан", "Астана"),
    (r"алмат[ыеау]", "Алматы"),
    (r"костана[йеяю]|қостанай", "Костанай"),
    (r"павлодар", "Павлодар"),
    (r"караганд|қарағанды", "Караганда"),
    (r"актоб|актюбинск|ақтөбе", "Актобе"),
    (r"атырау", "Атырау"),
    (r"актау|ақтау", "Актау"),
    (r"шымкент", "Шымкент"),
    (r"тараз(?!\w{3})", "Тараз"),
    (r"туркестан|түркістан", "Туркестан"),
    (r"кызылорд|қызылорда", "Кызылорда"),
    (r"петропавл", "Петропавл"),
    (r"кокшетау|көкшетау", "Кокшетау"),
    (r"семе[йеяю](?!\w)|семей(де|ді|ге|дің)", "Семей"),
    (r"усть-?\s?каменогорск|өскемен", "Усть-Каменогорск"),
    (r"уральск|орал(да|ды|ға|дың)(?!\w)", "Уральск"),
    (r"талдыкорган|талдықорған", "Талдыкорган"),
    (r"конаев|қонаев|капчага|қапшағай", "Қонаев"),
    (r"жезказган|жезқазған", "Жезказган"),
    (r"экибастуз|екібастұз", "Экибастуз"),
    (r"темиртау|теміртау", "Темиртау"),
    (r"рудн(ый|ом|ого)(?!\w)", "Рудный"),
    (r"аркалык|арқалық", "Аркалык"),
    (r"балхаш|балқаш", "Балхаш"),
]]

# Cities and regions of Kazakhstan (Russian name, Kazakh name, lat, lon; OpenStreetMap).
# Kept here so that the usual requests do not depend on the public geocoder, which
# refuses service after a burst of queries.
_KNOWN = [
    ("Астана", "Астана", 51.1283, 71.4305),
    ("Алматы", "Алматы", 43.2364, 76.9457),
    ("Костанай", "Қостанай", 53.2147, 63.6326),
    ("Павлодар", "Павлодар", 52.2858, 76.9455),
    ("Караганда", "Қарағанды", 49.8422, 73.1063),
    ("Актобе", "Ақтөбе", 50.2837, 57.2298),
    ("Атырау", "Атырау", 47.1067, 51.9139),
    ("Актау", "Ақтау", 43.6353, 51.1682),
    ("Шымкент", "Шымкент", 42.3147, 69.5883),
    ("Тараз", "Тараз", 42.8778, 71.352),
    ("Туркестан", "Түркістан", 43.3019, 68.2704),
    ("Кызылорда", "Қызылорда", 44.8427, 65.5036),
    ("Петропавл", "Петропавл", 54.8668, 69.1335),
    ("Кокшетау", "Көкшетау", 53.2852, 69.3815),
    ("Семей", "Семей", 50.4044, 80.2497),
    ("Усть-Каменогорск", "Өскемен", 49.9484, 82.6275),
    ("Уральск", "Орал", 51.2041, 51.3708),
    ("Талдыкорган", "Талдықорған", 45.0177, 78.382),
    ("Қонаев", "Қонаев", 43.8552, 77.0615),
    ("Жезказган", "Жезқазған", 47.8043, 67.7146),
    ("Экибастуз", "Екібастұз", 51.7276, 75.3289),
    ("Темиртау", "Теміртау", 50.0588, 72.9536),
    ("Рудный", "Рудный", 52.9645, 63.1335),
    ("Аркалык", "Арқалық", 50.2533, 66.915),
    ("Балхаш", "Балқаш", 46.8433, 74.9773),
    ("Акмолинская область", "Ақмола облысы", 51.8742, 69.8582),
    ("Актюбинская область", "Ақтөбе облысы", 48.8078, 58.2342),
    ("Алматинская область", "Алматы облысы", 43.6137, 77.1358),
    ("Атырауская область", "Атырау облысы", 47.6606, 50.8062),
    ("Восточно-Казахстанская область", "Шығыс Қазақстан облысы", 49.0974, 84.7658),
    ("Жамбылская область", "Жамбыл облысы", 44.4168, 72.1342),
    ("Западно-Казахстанская область", "Батыс Қазақстан облысы", 49.5568, 50.2227),
    ("Карагандинская область", "Қарағанды облысы", 49.1767, 74.1811),
    ("Костанайская область", "Қостанай облысы", 52.0616, 62.9373),
    ("Кызылординская область", "Қызылорда облысы", 45.2059, 63.9155),
    ("Мангистауская область", "Маңғыстау облысы", 43.7362, 53.1681),
    ("Павлодарская область", "Павлодар облысы", 51.8112, 76.4285),
    ("Северо-Казахстанская область", "Солтүстік Қазақстан облысы", 53.9797, 69.0451),
    ("Туркестанская область", "Түркістан облысы", 42.4267, 68.0029),
    ("Абайская область", "Абай облысы", 48.8935, 80.5327),
    ("Жетысуская область", "Жетісу облысы", 45.6961, 78.9757),
    ("Улытауская область", "Ұлытау облысы", 47.5696, 68.2121),
]
_KNOWN_BY_NAME = {name.lower(): row for row in _KNOWN for name in row[:2]}


def known_place(name, lang="ru"):
    """(lat, lon, display name) of a city or region from the built-in table, or None."""
    row = _KNOWN_BY_NAME.get(name.lower())
    return (row[2], row[3], row[1] if lang == "kk" else row[0]) if row else None


_OBLAST_RU = re.compile(r"(?<!\w)([\w-]+?[сц]к)(ая|ой|ую)\s+обл\w*", re.IGNORECASE)
_DISTRICT_RU = re.compile(r"(?<!\w)([\w-]+?[сц]к)(ий|ом|ого|ому)\s+район\w*", re.IGNORECASE)
_OBLAST_KK = re.compile(r"(?<!\w)((?:(?:шығыс|солтүстік|батыс)\s+)?[\w-]+)\s+(облыс|аудан)\w*", re.IGNORECASE)

# Words that can follow "в" or carry a Kazakh ending without naming a place.
_NOT_PLACES = re.compile(
    r"^(эт(о|от|а|у|ом|ой|ого|их|и)|так(ой|ом|ую|ого)|то[мйт]|выбранн\w+|текущ\w+|данн(ой|ом|ую|ый|ая)|"
    r"сво(ей|ём|ем|й|ю)|наш(ей|ем|у|а)?|мо(ей|ём|ем|й|ю|я)|все(х|м|й|го)?|вс[её]|весь|"
    r"район\w*|област\w*|регион\w*|участ(ок|к\w+)|мест(о|е|а|у)|пол(е|я|ю|ях|ей|ем)|зон(а|е|у|ы)|"
    r"карт(а|е|у|ы)|сезон\w*|год(у|а|ы)?|лет(о|ом|а)?|целом|основном|"
    r"вид(е|у)|цвет(е|ах)|формат\w*|динамик\w*|сравнени\w*|"
    r"январ[еья]|феврал[еья]|март(е|а)?|апрел[еья]|ма[йея]|июн[еья]|июл[еья]|август(е|а)?|"
    r"сентябр[еья]|октябр[еья]|ноябр[еья]|декабр[еья]|весн(а|ой|у|ы)|осен(ь|ью|и)|зим(а|ой|у|ы)|"
    r"пшениц\w*|рис(а)?|хлопк\w*|кукуруз\w*|"
    r"осы|сол|бұл|мына|таңдалған|жер(де|дің|ді|ге|дегі)?|аймақ\w*|облыс\w*|аудан\w*|алқап\w*|алаң\w*|"
    r"карта(да|сын|сы|ны)|жыл\w*|маусым\w*|қаңтар\w*|ақпан\w*|наурызда|сәуір\w*|мамырда|шілде\w*|"
    r"тамыз\w*|қыркүйек\w*|қазанда|қарашада|желтоқсан\w*|дақыл\w*|егіс\w*|егін(ді|де)?|сурет\w*|"
    r"өзгеріс\w*|индекс\w*|қатар\w*|\d+\w*)$", re.IGNORECASE)

_AFTER_PREPOSITION = re.compile(
    r"(?<!\w)(?:[Вв]о?|[Оо]коло|[Вв]озле|близ|под|рядом\s+с)\s+([\w-]+(?:\s+[А-ЯЁӘҒҚҢӨҰҮҺІ][\w-]+)?)")
_KK_CASE = re.compile(r"(дағы|дегі|тағы|тегі|нда|нде|да|де|та|те|ды|ді|ты|ті|ны|ні|ға|ге|қа|ке)$", re.IGNORECASE)
_KK_LOCATIVE = re.compile(r"[\w-]{2,}(дағы|дегі|тағы|тегі|да|де|та|те)$", re.IGNORECASE)

_GREETING_PREFIX = re.compile(
    r"^\s*((привет\w*|здравствуй\w*|добрый\s+(день|вечер)|доброе\s+утро|пожалуйста|давай\w*|ну|а|"
    r"я\s+хочу|хочу|хотел\w*\s+бы|сәлем\w*|өтінемін)[\s,!.]+)*", re.IGNORECASE)
_NAV_RU = re.compile(
    r"^(покаж\w*|показать|посмотреть|увидеть|перейд\w*|перейти|откро\w*|открыть|найд\w*|найти|выбер\w*|выбрать|"
    r"приблиз\w*|перемест\w*|лети\w*|отправ\w*)\s+(мне\s+)?((?:на\s+карте|карту)\s+)?(в\s+|во\s+|на\s+|к\s+)?",
    re.IGNORECASE)
_NAV_KK = re.compile(
    r"\s+(көрсет\w*|өт|өтіңіз|бар|барыңыз|апар\w*|тап|табыңыз|таңда\w*|аш|ашыңыз)[\s.!]*$", re.IGNORECASE)


def _nominative(name, kazakh=False):
    """Dictionary forms the inflected name may come from, itself included."""
    name = name.strip(" .,!?-")
    if not name or _NOT_PLACES.match(name):
        return []
    forms = []
    if kazakh or _KAZAKH_LETTERS.search(name):
        base = _KK_CASE.sub("", name)
        if len(base) >= 3 and base != name:
            forms.append(base)
    low = name.lower()
    if re.search(r"[аеоу]е$", low):                       # Костанае, Семее
        forms.append(name[:-1] + "й")
    elif re.search(r"[бвгджзклмнпрстфхцчшщ][еу]$", low):  # Париже, Москве, Москву
        forms += [name[:-1], name[:-1] + "а"]
    elif re.search(r"[бвгджзклмнпрстфхцчшщ]и$", low):     # Твери
        forms.append(name[:-1] + "ь")
    return forms + [name]


def _named_place(text):
    """Places recognisable anywhere in a phrase: (lookup names, only in Kazakhstan)."""
    m = _OBLAST_RU.search(text)
    if m:
        return [f"{m[1]}ая область"], True
    m = _DISTRICT_RU.search(text)
    if m:
        return [f"{m[1]}ий район"], True
    m = _OBLAST_KK.search(text)
    if m and not _NOT_PLACES.match(m[1]):
        return [f"{m[1]} {'облысы' if m[2].lower() == 'облыс' else 'ауданы'}"], True
    for stem, name in _KZ_PLACES:
        if stem.search(text):
            return [name], True
    return [], False


def place_in_command(text):
    """Place named inside an analysis command, e.g. 'покажи NDVI в Костанае'."""
    names, kz = _named_place(text)
    if names:
        return names, kz
    for m in _AFTER_PREPOSITION.finditer(text):
        forms = _nominative(m[1])
        if forms:
            return forms, False
    if language(text) == "kk":
        for word in re.findall(r"[\w-]+", text):
            if _KK_LOCATIVE.fullmatch(word) and not _NOT_PLACES.match(word) and not _VERB.fullmatch(word):
                return _nominative(word, kazakh=True), False
    return [], False


def navigation_target(text):
    """The rest of an explicit 'show/go to <place>' command, or None."""
    plain = _request(text)
    if plain is None:
        return None
    plain = _GREETING_PREFIX.sub("", plain, count=1).strip(" .,!")
    for rx in (_NAV_RU, _NAV_KK):
        rest, n = rx.subn("", plain, count=1)
        if n and rest.strip(" .,!"):
            return rest.strip(" .,!")
    return None


def place_names(text, target=None):
    """Lookup names for a navigation target or for a message that is just a place."""
    if target is None:
        if is_smalltalk(text) or _request(text) is None or len(_words(text)) > 3 or _VERB.search(text):
            return [], False
    phrase = target or text.strip(" .,!")
    names, kz = _named_place(phrase)
    if names:
        return names, kz
    if len(_words(phrase)) > 4:
        return [], False
    return _nominative(phrase, kazakh=language(text) == "kk"), False


# ---------------------------------------------------------------------------
# Replies
# ---------------------------------------------------------------------------

TOOL_NAMES = {
    "ru": {"ndvi": "карта NDVI", "timeseries": "временной ряд NDVI", "cropmap": "классификация культур",
           "preview": "спутниковый снимок", "sam": "сегментация SAM", "change": "изменения NDVI"},
    "kk": {"ndvi": "NDVI картасы", "timeseries": "NDVI уақыттық қатары", "cropmap": "дақылдарды жіктеу",
           "preview": "жерсерік суреті", "sam": "SAM сегментациясы", "change": "NDVI өзгерістері"},
}
REPLIES = {
    "ru": {"running": "Запускаю: {tool}{place}…",
           "selected": "Выбрано: {place}. Запустите любой анализ или задайте вопрос.",
           "not_found": "Не нашёл такое место. Попробуйте название города или области."},
    "kk": {"running": "Іске қосылды: {tool}{place}…",
           "selected": "Таңдалды: {place}. Кез келген талдауды іске қосыңыз немесе сұрақ қойыңыз.",
           "not_found": "Мұндай жер табылмады. Қаланың немесе облыстың атауын жазып көріңіз."},
}
