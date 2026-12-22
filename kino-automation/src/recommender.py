from __future__ import annotations

import asyncio
import html
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from src.gemini_analyzer import MovieIdentification
from src.matching import display_site_title, normalize_name, parse_site_title, result_similarity
from src.recommender_store import RecommenderStore

logger = logging.getLogger(__name__)

SESSION_TTL_SEC = 3 * 3600
MIN_ANSWERS_FOR_EARLY_RESULT = 4  # format, company, mood, genre


# ============================================================================ UI modellari
@dataclass
class Btn:
    text: str
    cb: str | None = None
    url: str | None = None


@dataclass
class View:
    text: str
    rows: list[list[Btn]] = field(default_factory=list)


@dataclass
class Reply:
    main: View | None = None
    extra: list[View] = field(default_factory=list)
    alert: str | None = None  # callback.answer() uchun qisqa xabar (eskirgan tugma va h.k.)
    new_message: bool = False  # main yangi xabar sifatida yuborilsin (aks holda tahrirlanadi)


# ============================================================================ Savollar
@dataclass(frozen=True)
class Opt:
    label: str
    value: str


@dataclass
class Question:
    id: str
    text: str
    kind: str  # "single" | "multi"
    options: list[Opt]
    hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "kind": self.kind,
            "hint": self.hint,
            "options": [{"label": o.label, "value": o.value} for o in self.options],
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> Question:
        return Question(
            id=data["id"],
            text=data["text"],
            kind=data.get("kind", "single"),
            hint=data.get("hint", ""),
            options=[Opt(o["label"], o["value"]) for o in data["options"]],
        )


def _q(qid: str, text: str, kind: str, options: list[tuple[str, str]], hint: str = "") -> Question:
    return Question(qid, text, kind, [Opt(label, value) for label, value in options], hint)


MULTI_HINT = "Bir nechtasini tanlang, so'ng «Davom etish» ni bosing."

GENRES: list[tuple[str, str]] = [
    ("💥 Jangari", "action"),
    ("😂 Komediya", "comedy"),
    ("🎭 Drama", "drama"),
    ("🚀 Fantastika", "scifi"),
    ("🐉 Fentezi", "fantasy"),
    ("😰 Triller", "thriller"),
    ("🕵️ Detektiv", "detective"),
    ("😱 Qo'rqinchli", "horror"),
    ("💘 Romantik", "romance"),
    ("🏛 Tarixiy", "historical"),
    ("🪖 Urush", "war"),
    ("🔫 Jinoyat", "crime"),
    ("🧩 Mistika / sirli", "mystery"),
    ("🦸 Superqahramon", "superhero"),
    ("🌋 Apokalipsis", "apocalypse"),
    ("🧭 Sarguzasht", "adventure"),
    ("👨‍👩‍👧 Oilaviy", "family"),
    ("🏅 Sport", "sport"),
    ("🎵 Musiqiy", "musical"),
    ("📖 Biografiya", "biography"),
    ("🎥 Hujjatli", "documentary"),
    ("🤠 Vestern", "western"),
]
KIDS_GENRES = {"comedy", "fantasy", "adventure", "family", "sport", "musical", "superhero", "scifi"}

# janr -> qo'shimcha savollar guruhi
GENRE_GROUP = {
    "fantasy": "fantasy",
    "action": "action",
    "superhero": "action",
    "comedy": "comedy",
    "horror": "horror",
    "romance": "romance",
    "thriller": "mystery",
    "detective": "mystery",
    "crime": "mystery",
    "mystery": "mystery",
    "scifi": "scifi",
    "apocalypse": "scifi",
    "drama": "drama",
    "biography": "drama",
    "historical": "history",
    "war": "history",
    "adventure": "adventure",
    "family": "family",
}

FOLLOWUPS: dict[str, list[Question]] = {
    "fantasy": [
        _q("fu_fantasy_creatures", "Qanday maxluqlar bo'lishini xohlaysiz?", "single", [
            ("🐉 Ajdarho va ulkan maxluqlar", "dragons"),
            ("🦖 Dinozavrlar va yirtqich hayvonlar", "dinosaurs"),
            ("⚔️ Afsonaviy mavjudotlar", "legendary"),
            ("🧙 Sehrgarlar va sehrli dunyo", "wizards"),
            ("🔥 Hammasi aralash bo'lsin", "mixed"),
        ]),
        _q("fu_fantasy_tone", "Kino qanday bo'lsin?", "single", [
            ("🛡 Jiddiy, jangari va realistik", "serious"),
            ("✨ Katta sarguzashtli va sehrli", "epic"),
            ("🌑 Qo'rqinchli va vahimali", "dark"),
        ]),
    ],
    "action": [
        _q("fu_action_kind", "Qanday jangari kino?", "single", [
            ("🕵️ Josuslik va maxsus agentlar", "spy"),
            ("🥋 Jang san'ati", "martial"),
            ("🚗 Poyga, ta'qib va portlashlar", "chase"),
            ("🪖 Harbiy janglar", "military"),
            ("🔫 Qasos va gangsterlar", "revenge"),
            ("🦸 Superqahramonlar", "superheroic"),
        ]),
    ],
    "comedy": [
        _q("fu_comedy_kind", "Qanday kulgi yoqadi?", "single", [
            ("👨‍👩‍👧 Oilaviy, yengil", "family_comedy"),
            ("🖤 Qora hazil", "dark_comedy"),
            ("💘 Romantik komediya", "romcom"),
            ("🤪 Bema'ni, parodiya", "parody"),
            ("🕵️ Jinoyat-komediya", "crime_comedy"),
            ("🎓 Maktab va talabalar hayoti", "school"),
        ]),
    ],
    "horror": [
        _q("fu_horror_kind", "Qanday qo'rqinchli kino?", "single", [
            ("👻 Sharpalar va mistika", "ghosts"),
            ("🧟 Zombi va maxluqlar", "zombies"),
            ("🔪 Qotillar (slasher)", "slasher"),
            ("🧠 Psixologik qo'rquv", "psychological"),
            ("👹 Iblis va ekzorsizm", "demons"),
        ]),
    ],
    "romance": [
        _q("fu_romance_kind", "Qanday sevgi hikoyasi?", "single", [
            ("😢 Achchiq va ta'sirli", "tragic"),
            ("😄 Yengil va kulgili", "light"),
            ("🎻 Klassik, tarixiy", "classic"),
            ("🌹 Taqiqlangan sevgi", "forbidden"),
            ("💍 Oila va nikoh haqida", "marriage"),
        ]),
    ],
    "mystery": [
        _q("fu_mystery_kind", "Qanday sirli kino?", "single", [
            ("🧩 Aql o'yini va burilishlar", "twists"),
            ("🏃 Tezkor ta'qib", "chase"),
            ("🕯 Sekin, qorong'u atmosfera", "atmospheric"),
            ("🔍 Klassik tergov", "investigation"),
            ("🧠 Psixologik", "psychological"),
        ]),
    ],
    "scifi": [
        _q("fu_scifi_kind", "Qanday fantastika?", "single", [
            ("🚀 Kosmos", "space"),
            ("🤖 Robotlar va sun'iy intellekt", "robots"),
            ("⏳ Vaqt sayohati", "time"),
            ("🌍 Kelajak va antiutopiya", "dystopia"),
            ("👽 Musofirlar", "aliens"),
            ("🧬 Texnologiya va tajribalar", "tech"),
        ]),
    ],
    "drama": [
        _q("fu_drama_kind", "Qanday drama?", "single", [
            ("👨‍👩‍👧 Oilaviy", "family_drama"),
            ("📖 Haqiqiy voqea asosida", "true_story"),
            ("⚖️ Ijtimoiy va sud", "social"),
            ("🎭 Psixologik", "psychological"),
            ("💔 Ta'sirli, yig'latuvchi", "emotional"),
        ]),
    ],
    "history": [
        _q("fu_history_kind", "Qaysi davr qiziq?", "single", [
            ("🏛 Qadimgi dunyo", "ancient"),
            ("⚔️ O'rta asrlar", "medieval"),
            ("🪖 Jahon urushlari", "ww"),
            ("🕌 Sharq va Markaziy Osiyo", "east"),
            ("🎩 XIX–XX asr", "modern_history"),
        ]),
    ],
    "adventure": [
        _q("fu_adventure_kind", "Qanday sarguzasht?", "single", [
            ("🏝 Tabiat va yovvoyi hudud", "nature"),
            ("🗺 Xazina izlash", "treasure"),
            ("🌍 Sayohat", "travel"),
            ("🏔 Omon qolish", "survival"),
        ]),
    ],
    "family": [
        _q("fu_family_kind", "Qanday oilaviy kino?", "single", [
            ("🧒 Bolalar uchun yengil", "kids_light"),
            ("🐶 Hayvonlar haqida", "animals"),
            ("🎄 Bayram mavzusida", "holiday"),
            ("💞 Do'stlik va oila qadriyatlari", "values"),
        ]),
    ],
}


def q_format(a: dict[str, list[str]]) -> Question:
    return _q("format", "Nimani ko'rmoqchisiz?", "single", [
        ("🎬 Kino", "movie"),
        ("📺 Serial", "series"),
        ("🧸 Multfilm", "cartoon"),
        ("🍥 Anime", "anime"),
    ])


def q_company(a: dict[str, list[str]]) -> Question:
    return _q("company", "Kim bilan ko'rasiz?", "single", [
        ("🧍 Yolg'iz", "solo"),
        ("💑 Juftim bilan", "couple"),
        ("👫 Do'stlar bilan", "friends"),
        ("👨‍👩‍👧 Oila bilan", "family"),
        ("🧒 Bolalar bilan", "kids"),
    ])


def q_mood(a: dict[str, list[str]]) -> Question:
    return _q("mood", "Hozir qanday kayfiyatdasiz?", "multi", [
        ("😂 Kulgi va quvnoqlik", "funny"),
        ("🔥 Adrenalin va hayajon", "adrenaline"),
        ("😢 Ta'sirli, yig'lagim keladi", "emotional"),
        ("🤔 O'ylantiradigan", "thoughtful"),
        ("😌 Tinch, yengil", "cozy"),
        ("💘 Romantik", "romantic"),
        ("🌌 Sehrli, xayoliy dunyo", "escape"),
        ("😨 Qo'rqinchli", "scary"),
    ], MULTI_HINT)


def q_genre(a: dict[str, list[str]]) -> Question:
    kids = "kids" in a.get("company", [])
    options = [(label, value) for label, value in GENRES if not kids or value in KIDS_GENRES]
    return _q("genre", "Qaysi janrlar yoqadi?", "multi", options, MULTI_HINT)


def _followup(a: dict[str, list[str]], index: int) -> Question | None:
    groups: list[str] = []
    for genre in a.get("genre", []):
        group = GENRE_GROUP.get(genre)
        if group and group in FOLLOWUPS and group not in groups:
            groups.append(group)
    questions = [q for group in groups for q in FOLLOWUPS[group]]
    return questions[index] if index < len(questions) else None


def q_era(a: dict[str, list[str]]) -> Question:
    return _q("era", "Qaysi yillardagi kinolar yoqadi?", "single", [
        ("🆕 Eng yangi (2022 va keyin)", "new"),
        ("📅 2010–2021", "mid"),
        ("📼 2000-yillar", "2000s"),
        ("🎞 Klassika (2000 gacha)", "classic"),
    ])


def q_runtime(a: dict[str, list[str]]) -> Question:
    if "series" in a.get("format", []) or "anime" in a.get("format", []):
        return _q("series_len", "Serial qanchalik uzun bo'lsin?", "single", [
            ("🎯 Qisqa (1–2 fasl)", "short"),
            ("📚 Uzun, ko'p fasllik", "long"),
        ])
    return _q("runtime", "Kino davomiyligi qanday bo'lsin?", "single", [
        ("⏱ Qisqa (100 daqiqagacha)", "short"),
        ("🕐 O'rtacha (100–130 daqiqa)", "mid"),
        ("🕒 Uzun (130 daqiqadan ko'p)", "long"),
    ])


def q_age(a: dict[str, list[str]]) -> Question | None:
    if "kids" in a.get("company", []):
        return None
    return _q("age", "Yosh chegarasi qanday bo'lsin?", "single", [
        ("🧒 Bolalar ham ko'ra oladigan", "kids"),
        ("🙂 Yengil (12+)", "12"),
        ("😐 O'rtacha (16+)", "16"),
        ("🔞 Qattiq sahnalar bo'lsa ham mayli (18+)", "18"),
    ])


def q_avoid(a: dict[str, list[str]]) -> Question:
    return _q("avoid", "Nimalar bo'lmasin?", "multi", [
        ("🩸 Zo'ravonlik va qon", "violence"),
        ("😱 Qo'rqinchli sahnalar", "scary"),
        ("💔 Juda g'amgin voqealar", "sad"),
        ("🐌 Sekin, cho'zilgan tempo", "slow"),
        ("🔞 Erkin sahnalar", "adult"),
    ], MULTI_HINT)


def q_country(a: dict[str, list[str]]) -> Question:
    return _q("country", "Qaysi davlat kinolari yoqadi?", "multi", [
        ("🇺🇸 Gollivud (AQSH)", "usa"),
        ("🇰🇷 Koreya", "korea"),
        ("🇮🇳 Hindiston", "india"),
        ("🇹🇷 Turkiya", "turkey"),
        ("🇷🇺 Rossiya va MDH", "russia"),
        ("🇪🇺 Yevropa", "europe"),
        ("🇯🇵 Yaponiya", "japan"),
        ("🇨🇳 Xitoy va Gonkong", "china"),
        ("🇺🇿 O'zbekiston", "uzbekistan"),
    ], MULTI_HINT)


def q_ending(a: dict[str, list[str]]) -> Question:
    return _q("ending", "Kino qanday tugasin?", "single", [
        ("😊 Baxtli yakun", "happy"),
        ("💔 Achchiq, ta'sirli yakun", "bitter"),
        ("🤯 Kutilmagan burilish", "twist"),
    ])


def q_tempo(a: dict[str, list[str]]) -> Question:
    return _q("tempo", "Voqealar tempi qanday bo'lsin?", "single", [
        ("⚡ Tez va dinamik", "fast"),
        ("🐢 Sekin, chuqur va atmosferali", "slow"),
    ])


AI_PENDING = object()
SLOT_ORDER = [
    "format", "company", "mood", "genre", "fu0", "fu1", "fu2", "ai1",
    "era", "runtime", "age", "avoid", "country", "ending", "tempo",
]
_STATIC_SLOTS: dict[str, Callable[[dict[str, list[str]]], Question | None]] = {
    "format": q_format,
    "company": q_company,
    "mood": q_mood,
    "genre": q_genre,
    "fu0": lambda a: _followup(a, 0),
    "fu1": lambda a: _followup(a, 1),
    "fu2": lambda a: _followup(a, 2),
    "era": q_era,
    "runtime": q_runtime,
    "age": q_age,
    "avoid": q_avoid,
    "country": q_country,
    "ending": q_ending,
    "tempo": q_tempo,
}


def _slot_question(slot: str, answers: dict[str, list[str]]) -> Question | None:
    return _STATIC_SLOTS[slot](answers)


def next_question(
    answers: dict[str, list[str]],
    dyn: dict[str, Any],
    max_questions: int,
    ai_enabled: bool,
) -> Question | None | object:
    """Keyingi savol: None = savollar tugadi, AI_PENDING = Gemini'dan savol so'rash kerak."""
    if len(answers) >= max_questions:
        return None
    for slot in SLOT_ORDER:
        if slot == "ai1":
            if "genre" not in answers or not ai_enabled:
                continue
            if "ai1" in answers:
                continue
            if "ai1" not in dyn:
                return AI_PENDING
            if dyn["ai1"] is None:
                continue
            return Question.from_dict(dyn["ai1"])
        question = _slot_question(slot, answers)
        if question is None or question.id in answers:
            continue
        return question
    return None


def estimate_total(answers: dict[str, list[str]], dyn: dict[str, Any], max_questions: int, ai_enabled: bool) -> int:
    answered = len(answers)
    remaining = 0
    probe = dict(answers)
    for _ in range(40):
        question = next_question(probe, dyn, 99, ai_enabled)
        if question is None:
            break
        if question is AI_PENDING:
            remaining += 1
            probe["ai1"] = []
            continue
        remaining += 1
        probe[question.id] = []
        if question.id == "genre":  # janr tanlanmagan: odatda 1-2 ta qo'shimcha savol chiqadi
            remaining += 2
    return max(1, min(max_questions, answered + remaining))


# ============================================================================ Profil va ball
def _norm(text: str | None) -> str:
    return re.sub(r"[ʻʼ‘’`´']", "", (text or "").lower())


def _kw(*words: str) -> list[str]:
    return [_norm(w) for w in words]


GENRE_KW: dict[str, list[str]] = {
    "action": _kw("jangari", "боевик", "action", "jang", "ekshn"),
    "comedy": _kw("komediya", "комедия", "comedy", "kulgi", "hazil"),
    "drama": _kw("drama", "драма", "melodrama"),
    "scifi": _kw("fantastika", "фантастика", "sci-fi", "scifi", "kosmos", "космос", "robot", "musofir", "alien"),
    "fantasy": _kw("fentezi", "фэнтези", "fantasy", "sehr", "ajdar", "dragon", "afsona", "sehrgar", "magic", "wizard"),
    "thriller": _kw("triller", "триллер", "thriller", "hayajon"),
    "detective": _kw("detektiv", "детектив", "detective", "tergov"),
    "horror": _kw("qorqinchli", "ujas", "ужас", "horror", "vahima", "zombi", "zombie", "mistik"),
    "romance": _kw("romantik", "melodram", "romance", "мелодрама", "sevgi", "love"),
    "historical": _kw("tarixiy", "исторический", "historical", "history"),
    "war": _kw("urush", "война", "war", "harbiy", "military"),
    "crime": _kw("jinoyat", "криминал", "crime", "gangster", "mafiya", "mafia"),
    "mystery": _kw("mistika", "sirli", "mystery", "detektiv", "sir-asror"),
    "superhero": _kw("superqahramon", "superhero", "marvel", "dc comics", "супергерой"),
    "apocalypse": _kw("apokalipsis", "apocalypse", "postapokalipsis", "постапокалипсис", "zombi"),
    "adventure": _kw("sarguzasht", "приключение", "adventure"),
    "family": _kw("oilaviy", "семейный", "family", "bolalar", "multfilm"),
    "sport": _kw("sport", "спорт", "boks", "futbol"),
    "musical": _kw("musiqiy", "мюзикл", "musical", "musiqa"),
    "biography": _kw("biografiya", "биография", "biography", "biopic", "haqiqiy voqea"),
    "documentary": _kw("hujjatli", "документальный", "documentary"),
    "western": _kw("vestern", "вестерн", "western"),
}
MOOD_GENRES: dict[str, list[str]] = {
    "funny": ["comedy", "family"],
    "adrenaline": ["action", "thriller"],
    "emotional": ["drama", "romance"],
    "thoughtful": ["drama", "scifi", "mystery"],
    "cozy": ["family", "comedy", "romance"],
    "romantic": ["romance"],
    "escape": ["fantasy", "scifi", "adventure"],
    "scary": ["horror", "thriller"],
}
SUBTAG_KW: dict[str, list[str]] = {
    "dragons": _kw("ajdar", "dragon", "дракон", "maxluq", "monster"),
    "dinosaurs": _kw("dinozavr", "dinosaur", "динозавр", "yirtqich"),
    "legendary": _kw("afsona", "mifolog", "myth", "titan", "legend"),
    "wizards": _kw("sehrgar", "wizard", "witch", "jodu", "magic", "potter"),
    "spy": _kw("josus", "spy", "agent", "agent"),
    "martial": _kw("jang sanati", "kung", "karate", "martial", "боевые искусства"),
    "chase": _kw("ta'qib", "taqib", "poyga", "chase", "race", "tezkor"),
    "military": _kw("harbiy", "military", "askar", "army"),
    "revenge": _kw("qasos", "revenge", "месть", "gangster"),
    "ghosts": _kw("sharpa", "ghost", "призрак", "haunted"),
    "zombies": _kw("zombi", "zombie", "зомби"),
    "slasher": _kw("qotil", "slasher", "killer", "maniak"),
    "demons": _kw("iblis", "demon", "exorc", "ekzorsiz"),
    "space": _kw("kosmos", "space", "космос", "planeta"),
    "robots": _kw("robot", "artificial", "sun'iy intellekt", "ai ", "киборг", "cyborg"),
    "time": _kw("vaqt", "time travel", "время"),
    "dystopia": _kw("antiutopiya", "dystopia", "kelajak", "future"),
    "aliens": _kw("musofir", "alien", "инопланетян", "ufo"),
    "ancient": _kw("qadimgi", "ancient", "rim", "rome", "gladiator"),
    "medieval": _kw("orta asr", "medieval", "ritsar", "knight"),
    "ww": _kw("jahon urush", "world war", "вторая мировая", "natsist", "nazi"),
    "east": _kw("sharq", "markaziy osiyo", "osiyo", "uzbek"),
    "true_story": _kw("haqiqiy voqea", "true story", "по реальным"),
    "animals": _kw("hayvon", "animal", "it ", "dog", "mushuk"),
    "holiday": _kw("bayram", "yangi yil", "christmas", "rojdestvo"),
    "survival": _kw("omon qolish", "survival", "выживание"),
    "treasure": _kw("xazina", "treasure", "сокровищ"),
}
ERA_RANGES = {"new": (2022, 2100), "mid": (2010, 2021), "2000s": (2000, 2009), "classic": (1900, 1999)}
COUNTRY_KW = {
    "usa": _kw("aqsh", "usa", "америка", "gollivud", "hollywood"),
    "korea": _kw("koreya", "korea", "корея"),
    "india": _kw("hindiston", "india", "индия", "bollivud"),
    "turkey": _kw("turkiya", "turkey", "турция", "turk"),
    "russia": _kw("rossiya", "russia", "россия", "sssr", "ussr"),
    "europe": _kw("fransiya", "italiya", "germaniya", "ispaniya", "britaniya", "angliya", "europe", "франция"),
    "japan": _kw("yaponiya", "japan", "япония", "anime"),
    "china": _kw("xitoy", "china", "китай", "gonkong"),
    "uzbekistan": _kw("ozbekiston", "uzbekistan", "o'zbek film", "uzbek film"),
}
KIDS_BAD_KW = _kw("qorqinchli", "horror", "triller", "jinoyat", "18+", "ujas", "erotik")
AVOID_KW = {
    "violence": _kw("jangari", "urush", "qotil", "jinoyat", "gangster", "qon", "horror", "zombi"),
    "scary": _kw("qorqinchli", "horror", "ujas", "vahima", "zombi", "mistik"),
    "sad": _kw("fojia", "tragedi", "yigla", "drama", "halok", "elegiya"),
    "slow": _kw("sekin", "slow", "atmosfer"),
    "adult": _kw("erotik", "18+", "adult"),
}


@dataclass
class Profile:
    fmt: str = ""
    company: str = ""
    moods: list[str] = field(default_factory=list)
    genres: list[str] = field(default_factory=list)
    subtags: list[str] = field(default_factory=list)
    era: str = ""
    runtime: str = ""
    series_len: str = ""
    countries: list[str] = field(default_factory=list)
    age: str = ""
    avoid: list[str] = field(default_factory=list)
    ending: str = ""
    tempo: str = ""
    free_text: str = ""


def profile_from_answers(answers: dict[str, list[str]], free_text: str = "") -> Profile:
    def one(key: str) -> str:
        values = answers.get(key) or []
        return values[0] if values else ""

    subtags: list[str] = []
    for qid, values in answers.items():
        if qid.startswith("fu_") or qid == "ai1":
            subtags.extend(values)
    return Profile(
        fmt=one("format"),
        company=one("company"),
        moods=list(answers.get("mood", [])),
        genres=list(answers.get("genre", [])),
        subtags=subtags,
        era=one("era"),
        runtime=one("runtime"),
        series_len=one("series_len"),
        countries=list(answers.get("country", [])),
        age="kids" if one("company") == "kids" else one("age"),
        avoid=list(answers.get("avoid", [])),
        ending=one("ending"),
        tempo=one("tempo"),
        free_text=free_text.strip(),
    )


@dataclass
class CatalogItem:
    code: str
    raw_title: str
    name: str
    year: int | None
    genres: str = ""
    country: str = ""
    director: str = ""
    cast: str = ""
    description: str = ""
    tags: str = ""
    runtime: int | None = None
    has_meta: bool = False

    @staticmethod
    def from_row(row: dict[str, Any]) -> CatalogItem:
        raw_title = str(row.get("title") or "")
        year = row.get("year") or row.get("meta_year")
        if not year:
            year = parse_site_title(raw_title)[1]
        try:
            year = int(year) if year else None
        except (TypeError, ValueError):
            year = None
        genres = str(row.get("genres") or "")
        description = str(row.get("description") or "")
        return CatalogItem(
            code=str(row["code"]),
            raw_title=raw_title,
            name=display_site_title(raw_title) or raw_title,
            year=year,
            genres=genres,
            country=str(row.get("country") or ""),
            director=str(row.get("director") or ""),
            cast=str(row.get("cast_text") or ""),
            description=description,
            tags=str(row.get("tags") or ""),
            runtime=int(row["runtime_min"]) if row.get("runtime_min") else None,
            has_meta=bool(genres or description),
        )

    @property
    def text(self) -> str:
        return _norm(" ".join([self.raw_title, self.genres, self.tags, self.description, self.country]))


def score_item(profile: Profile, item: CatalogItem) -> tuple[float, list[str]]:
    text = item.text
    score = 0.0
    reasons: list[str] = []

    matched_genres = [g for g in profile.genres if any(k in text for k in GENRE_KW.get(g, []))]
    if matched_genres:
        score += 3.0 + 1.0 * (len(matched_genres) - 1)
        reasons.append("janr mos")
    mood_genres = {g for mood in profile.moods for g in MOOD_GENRES.get(mood, [])}
    if any(any(k in text for k in GENRE_KW.get(g, [])) for g in mood_genres):
        score += 1.0
        reasons.append("kayfiyatga mos")
    sub_hits = [t for t in profile.subtags if t in SUBTAG_KW and any(k in text for k in SUBTAG_KW[t])]
    if sub_hits:
        score += 2.0
        reasons.append("tanlagan mavzuingiz bor")

    if profile.era in ERA_RANGES and item.year:
        low, high = ERA_RANGES[profile.era]
        if low <= item.year <= high:
            score += 1.5
            reasons.append("yili mos")
        else:
            score -= 1.5
    if profile.runtime and item.runtime:
        ranges = {"short": (0, 100), "mid": (100, 130), "long": (130, 1000)}
        low, high = ranges.get(profile.runtime, (0, 1000))
        score += 1.0 if low <= item.runtime <= high else -1.0
    if profile.countries and any(any(k in text for k in COUNTRY_KW.get(c, [])) for c in profile.countries):
        score += 1.5
        reasons.append("davlati mos")

    if profile.fmt == "series":
        if "serial" in text or "fasl" in text or "seriya" in text:
            score += 2.0
        else:
            score -= 1.0
    elif profile.fmt in ("movie",):
        if "serial" in text or "fasl" in text:
            score -= 2.0
    elif profile.fmt == "cartoon":
        score += 2.0 if any(k in text for k in _kw("multfilm", "animatsiya", "мультфильм", "cartoon")) else -1.0
    elif profile.fmt == "anime":
        score += 2.0 if "anime" in text or "аниме" in text else -1.0

    if profile.age == "kids":
        if any(k in text for k in KIDS_BAD_KW):
            score -= 6.0
        if any(k in text for k in GENRE_KW["family"]):
            score += 2.0
            reasons.append("bolalarga mos")
    for avoided in profile.avoid:
        if any(k in text for k in AVOID_KW.get(avoided, [])):
            score -= 3.0
    return round(score, 2), reasons


def shortlist(profile: Profile, items: list[CatalogItem], limit: int = 70) -> list[tuple[float, CatalogItem, list[str]]]:
    scored = [(*score_item(profile, item), item) for item in items]
    ranked = sorted(((s, item, r) for s, r, item in scored), key=lambda t: (t[0], t[1].has_meta, t[1].code), reverse=True)
    top = [t for t in ranked if t[0] > 0][: max(10, limit - 20)]
    chosen = {t[1].code for t in top}
    rest = [t for t in ranked if t[1].code not in chosen and t[0] > -3]
    return (top + rest)[:limit]


def _strip_emoji(label: str) -> str:
    return re.sub(r"^[\W_]+", "", label).strip()


# ============================================================================ Gemini so'rovlari
def build_pick_prompt(profile_text: str, free_text: str, catalog_lines: list[str], shown: list[str], n: int) -> str:
    return (
        "You are a movie recommender for an Uzbek Telegram movie bot. Be accurate; never invent movies.\n\n"
        f"USER PROFILE (answers of the user):\n{profile_text}\n"
        f"USER FREE TEXT: {free_text or '(none)'}\n\n"
        "CATALOG (movies available in the bot): code | title | year | genres/notes\n"
        + "\n".join(catalog_lines)
        + "\n\nALREADY SHOWN (do not repeat): " + (", ".join(shown) or "(none)")
        + f"\n\nTask:\n1) db_picks: choose up to {n} BEST matches from the CATALOG (use the exact 'code'), best first. "
        "Use your own knowledge of these films to judge genre, mood and age suitability. Respect the 'avoid' answers and "
        "kids/age limits strictly.\n"
        "2) external: up to 3 REAL movies/series that fit the profile PERFECTLY but are NOT in the catalog "
        "(title_en, title_uz if known, year). Only real, well-known titles with correct year.\n"
        "Each why_uz: ONE short Uzbek (Latin) sentence (max 140 chars) explaining why it fits THIS user's answers.\n"
        'Return JSON only: {"db_picks":[{"code":"...","why_uz":"..."}],'
        '"external":[{"title_en":"...","title_uz":"...","year":2020,"why_uz":"..."}]}'
    )


def build_ai_question_prompt(profile_text: str) -> str:
    return (
        "You interview a user for a Telegram movie bot. Based on the answers so far, write ONE extra clarifying question "
        "in Uzbek (Latin script) that would most improve the movie choice and has NOT been asked yet "
        "(for example about a specific theme, protagonist type, setting, or something the answers leave ambiguous).\n"
        "Use 3-6 options; each label max 38 characters and starts with one emoji; 'value' is a short english snake_case slug.\n"
        'Return JSON: {"question":"...","kind":"single"|"multi","options":[{"label":"...","value":"..."}]}. '
        'If nothing more is needed return {"skip": true}.\n\nANSWERS SO FAR:\n' + profile_text
    )


def validate_ai_question(data: dict[str, Any]) -> Question | None:
    if not isinstance(data, dict) or data.get("skip"):
        return None
    text = str(data.get("question", "")).strip()
    kind = "multi" if str(data.get("kind", "single")).lower() == "multi" else "single"
    raw_options = data.get("options")
    if not text or not isinstance(raw_options, list):
        return None
    options: list[Opt] = []
    seen: set[str] = set()
    for item in raw_options[:6]:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "")).strip()[:38]
        value = re.sub(r"[^a-z0-9_]+", "_", str(item.get("value", "")).lower()).strip("_")[:30] or f"opt{len(options)}"
        if label and value not in seen:
            seen.add(value)
            options.append(Opt(label, value))
    if len(options) < 3:
        return None
    return Question("ai1", text[:200], kind, options, MULTI_HINT if kind == "multi" else "")


# ============================================================================ Servis
NotifyAdmins = Callable[[str, list[list[Btn]]], Awaitable[None]]


class RecommenderService:
    """Savol-javob, tanlash va admin so'rovlari mantig'i (aiogram'dan mustaqil, shuning uchun test qilish oson)."""

    def __init__(self, *, settings: Any, pipeline: Any, store: RecommenderStore, notify_admins: NotifyAdmins) -> None:
        self.settings = settings
        self.pipeline = pipeline
        self.store = store
        self.notify_admins = notify_admins
        self.max_q = max(4, int(getattr(settings, "recommend_max_questions", 12)))
        self.daily_limit = int(getattr(settings, "recommend_daily_limit", 5))
        self.per_page = max(1, int(getattr(settings, "recommend_results", 3)))
        self._sessions: dict[int, dict[str, Any]] = {}
        self._locks: dict[int, asyncio.Lock] = {}

    # ---------------------------------------------------------------- yordamchi
    def lock(self, user_id: int) -> asyncio.Lock:
        return self._locks.setdefault(user_id, asyncio.Lock())

    @property
    def _gemini(self) -> Any:
        return self.pipeline.gemini

    async def _load(self, user_id: int) -> dict[str, Any] | None:
        session = self._sessions.get(user_id) or await self.store.load_session(user_id)
        if session and time.time() - session.get("updated", 0) > SESSION_TTL_SEC:
            return None
        if session:
            self._sessions[user_id] = session
        return session

    async def _save(self, user_id: int, session: dict[str, Any]) -> None:
        session["updated"] = time.time()
        self._sessions[user_id] = session
        await self.store.save_session(user_id, session)

    async def _plan(self, prompt: str, timeout: float = 70.0) -> dict[str, Any] | None:
        try:
            return await asyncio.wait_for(self._gemini.plan_json(prompt), timeout=timeout)
        except Exception as exc:
            logger.warning("Recommender: Gemini so'rovi bajarilmadi: %s", str(exc)[:160])
            return None

    @staticmethod
    def _new_session() -> dict[str, Any]:
        return {
            "stage": "quiz",
            "answers": {},
            "labels": {},
            "order": [],
            "dyn": {},
            "current": None,
            "selected": [],
            "free_text": "",
            "shown": [],
            "shown_ext": [],
            "updated": time.time(),
        }

    @staticmethod
    def profile_text(session: dict[str, Any]) -> str:
        lines = []
        for qid in session["order"]:
            info = session["labels"].get(qid)
            if info:
                lines.append(f"- {info['q']} -> {', '.join(info['a']) or 'farqi yo`q'}")
        return "\n".join(lines) or "(no answers)"

    # ---------------------------------------------------------------- savol ko'rinishi
    def _question_view(self, session: dict[str, Any], question: Question) -> View:
        n = len(session["order"]) + 1
        total = estimate_total(session["answers"], session["dyn"], self.max_q, self._ai_enabled)
        text = f"🎯 <b>{n}/{total}</b>  {html.escape(question.text)}"
        if question.hint:
            text += f"\n<i>{html.escape(question.hint)}</i>"
        selected = set(session.get("selected", []))
        rows: list[list[Btn]] = []
        pending: list[Btn] = []
        for i, option in enumerate(question.options):
            label = option.label
            if question.kind == "multi":
                label = ("☑️ " if option.value in selected else "⬜ ") + label
            btn = Btn(label, f"rec:o:{n}:{i}")
            if len(option.label) <= 22:
                pending.append(btn)
                if len(pending) == 2:
                    rows.append(pending)
                    pending = []
            else:
                if pending:
                    rows.append(pending)
                    pending = []
                rows.append([btn])
        if pending:
            rows.append(pending)
        if question.kind == "multi":
            rows.append([Btn("✅ Davom etish ▶️", f"rec:n:{n}")])
        nav = []
        if session["order"]:
            nav.append(Btn("◀️ Orqaga", "rec:b"))
        nav.append(Btn("⏭ Farqi yo'q", f"rec:s:{n}"))
        rows.append(nav)
        if "genre" in session["answers"] and len(session["answers"]) >= MIN_ANSWERS_FOR_EARLY_RESULT:
            rows.append([Btn("🎯 Hozir tavsiya qil", "rec:g")])
        rows.append([Btn("❌ Bekor qilish", "rec:x")])
        return View(text, rows)

    @property
    def _ai_enabled(self) -> bool:
        return bool(getattr(self.settings, "recommend_ai_questions", True))

    def _text_view(self) -> View:
        return View(
            "✍️ <b>Oxirgi qadam.</b> Yoqqan kinolaringiz nomi, sevimli aktyor yoki rejissyor, yoki qo'shimcha istaklaringizni "
            "yozib yuboring (masalan: <i>«Interstellar kabi, lekin yengilroq»</i>).\n\nYozmoqchi bo'lmasangiz, o'tkazib yuboring.",
            [
                [Btn("⏭ O'tkazib yuborish", "rec:t")],
                [Btn("◀️ Orqaga", "rec:b"), Btn("❌ Bekor qilish", "rec:x")],
            ],
        )

    # ---------------------------------------------------------------- oqim
    async def start(self, user_id: int, *, is_admin: bool = False) -> Reply:
        allowed, used = await self.store.try_use_session(user_id, 0 if is_admin else self.daily_limit)
        if not allowed:
            return Reply(
                View(f"⏳ Bugungi tavsiya limitiga yetdingiz ({self.daily_limit} ta). Ertaga qaytadan urinib ko'ring."),
                new_message=True,
            )
        session = self._new_session()
        reply = await self._advance(user_id, session)
        reply.new_message = True
        return reply

    async def _advance(self, user_id: int, session: dict[str, Any], prefill: list[str] | None = None) -> Reply:
        question: Any
        while True:
            question = next_question(session["answers"], session["dyn"], self.max_q, self._ai_enabled)
            if question is AI_PENDING:
                await self._generate_ai_question(session)
                continue
            break
        if question is None:
            session["stage"] = "text"
            session["current"] = None
            await self._save(user_id, session)
            return Reply(self._text_view())
        session["stage"] = "quiz"
        session["current"] = question.to_dict()
        session["selected"] = list(prefill or [])
        await self._save(user_id, session)
        return Reply(self._question_view(session, question))

    async def _generate_ai_question(self, session: dict[str, Any]) -> None:
        data = await self._plan(build_ai_question_prompt(self.profile_text(session)), timeout=40.0)
        question = validate_ai_question(data) if data else None
        session["dyn"]["ai1"] = question.to_dict() if question else None

    def _commit(self, session: dict[str, Any], question: Question, values: list[str]) -> None:
        session["answers"][question.id] = values
        labels = [_strip_emoji(o.label) for o in question.options if o.value in values]
        session["labels"][question.id] = {"q": question.text, "a": labels}
        session["order"].append(question.id)
        session["selected"] = []

    async def _current(self, user_id: int, n: int) -> tuple[dict[str, Any] | None, Question | None, str | None]:
        session = await self._load(user_id)
        if not session or session.get("stage") != "quiz" or not session.get("current"):
            return None, None, "Sessiya tugagan. /tavsiya ni bosing."
        if n != len(session["order"]) + 1:
            return session, None, "Bu savol eskirgan."
        return session, Question.from_dict(session["current"]), None

    async def choose(self, user_id: int, n: int, option_index: int) -> Reply:
        session, question, error = await self._current(user_id, n)
        if error or session is None or question is None:
            return Reply(alert=error)
        if not 0 <= option_index < len(question.options):
            return Reply(alert="Noto'g'ri tanlov.")
        value = question.options[option_index].value
        if question.kind == "multi":
            selected = session.setdefault("selected", [])
            if value in selected:
                selected.remove(value)
            else:
                selected.append(value)
            await self._save(user_id, session)
            return Reply(self._question_view(session, question))
        self._commit(session, question, [value])
        return await self._advance(user_id, session)

    async def next_(self, user_id: int, n: int) -> Reply:
        session, question, error = await self._current(user_id, n)
        if error or session is None or question is None:
            return Reply(alert=error)
        self._commit(session, question, list(session.get("selected", [])))
        return await self._advance(user_id, session)

    async def skip(self, user_id: int, n: int) -> Reply:
        session, question, error = await self._current(user_id, n)
        if error or session is None or question is None:
            return Reply(alert=error)
        self._commit(session, question, [])
        return await self._advance(user_id, session)

    async def back(self, user_id: int) -> Reply:
        session = await self._load(user_id)
        if not session or session.get("stage") not in ("quiz", "text") or not session["order"]:
            return Reply(alert="Orqaga qaytib bo'lmaydi.")
        qid = session["order"].pop()
        previous = session["answers"].pop(qid, [])
        session["labels"].pop(qid, None)
        return await self._advance(user_id, session, prefill=previous)

    async def cancel(self, user_id: int) -> Reply:
        self._sessions.pop(user_id, None)
        await self.store.delete_session(user_id)
        return Reply(View("❌ Tavsiya bekor qilindi. Qayta boshlash uchun /tavsiya ni bosing."))

    async def go_now(self, user_id: int) -> Reply:
        session = await self._load(user_id)
        if not session or "genre" not in session["answers"]:
            return Reply(alert="Avval janrni tanlang.")
        return await self._results(user_id, session)

    async def set_free_text(self, user_id: int, text: str) -> Reply:
        session = await self._load(user_id)
        if not session or session.get("stage") != "text":
            return Reply(alert="Sessiya tugagan.")
        session["free_text"] = text.strip()[:500]
        return await self._results(user_id, session)

    async def skip_text(self, user_id: int) -> Reply:
        session = await self._load(user_id)
        if not session or session.get("stage") != "text":
            return Reply(alert="Sessiya tugagan.")
        return await self._results(user_id, session)

    async def awaiting_text(self, user_id: int) -> bool:
        session = self._sessions.get(user_id)
        return bool(session and session.get("stage") == "text" and time.time() - session.get("updated", 0) < SESSION_TTL_SEC)

    async def more(self, user_id: int) -> Reply:
        session = await self._load(user_id)
        if not session or session.get("stage") != "done":
            return Reply(alert="Sessiya tugagan. /tavsiya ni bosing.")
        reply = await self._results(user_id, session, more=True)
        reply.new_message = True
        return reply

    async def restart(self, user_id: int, *, is_admin: bool = False) -> Reply:
        await self.cancel(user_id)
        return await self.start(user_id, is_admin=is_admin)

    # ---------------------------------------------------------------- natijalar
    async def _results(self, user_id: int, session: dict[str, Any], *, more: bool = False) -> Reply:
        profile = profile_from_answers(session["answers"], session.get("free_text", ""))
        try:
            rows = await self.store.load_catalog()
        except Exception as exc:
            logger.exception("Katalogni o'qib bo'lmadi")
            session["stage"] = "done"
            await self._save(user_id, session)
            return Reply(View(f"⚠️ Bazani o'qib bo'lmadi: <code>{html.escape(str(exc)[:200])}</code>"))
        items = [CatalogItem.from_row(r) for r in rows]
        shown = set(session.get("shown", []))
        pool = [i for i in items if i.code not in shown]

        ranked = shortlist(profile, pool)
        by_code = {item.code: (score, item, reasons) for score, item, reasons in ranked}
        lines = [
            f"{item.code} | {item.name[:70]} | {item.year or '?'} | {(item.genres or item.description[:60] or '-')[:60]}"
            for _, item, _ in ranked
        ]
        shown_titles = [i.name for i in items if i.code in shown][:20]
        gemini_data = await self._plan(
            build_pick_prompt(self.profile_text(session), profile.free_text, lines, shown_titles, self.per_page)
        )

        picks: list[tuple[CatalogItem, str]] = []
        externals: list[dict[str, Any]] = []
        if gemini_data:
            for pick in gemini_data.get("db_picks") or []:
                code = str(pick.get("code", "")).strip()
                if code in by_code and all(code != p[0].code for p in picks):
                    picks.append((by_code[code][1], str(pick.get("why_uz", "")).strip()))
            for ext in gemini_data.get("external") or []:
                if not isinstance(ext, dict):
                    continue
                names = [str(ext.get("title_uz") or ""), str(ext.get("title_en") or "")]
                names = [n for n in names if n.strip()]
                if not names:
                    continue
                year = ext.get("year") if isinstance(ext.get("year"), int) else None
                best = max(
                    ((result_similarity(names, year, i.raw_title, i.year), i) for i in items),
                    key=lambda t: t[0],
                    default=(0.0, None),
                )
                if best[1] is not None and best[0] >= 0.85:  # aslida bazada bor ekan
                    if best[1].code not in shown and all(best[1].code != p[0].code for p in picks):
                        picks.append((best[1], str(ext.get("why_uz", "")).strip()))
                    continue
                externals.append({
                    "title_uz": names[0] if ext.get("title_uz") else "",
                    "title_en": str(ext.get("title_en") or ""),
                    "year": year,
                    "why": str(ext.get("why_uz", "")).strip(),
                })
        if not picks:  # Gemini ishlamadi yoki mos kino bermadi: ball bo'yicha
            for score, item, reasons in ranked:
                if score >= 1.5 and len(picks) < self.per_page:
                    picks.append((item, ", ".join(reasons[:3])))
        picks = picks[: self.per_page]

        views: list[View] = []
        for item, why in picks:
            views.append(self._db_card(item, why))
            session["shown"].append(item.code)

        ext_views: list[View] = []
        for ext in externals[:2]:
            key = normalize_name(ext["title_en"] or ext["title_uz"]) + str(ext["year"] or "")
            if key in session.get("shown_ext", []):
                continue
            session.setdefault("shown_ext", []).append(key)
            result = await self.store.upsert_request(
                key=key,
                title=ext["title_uz"] or ext["title_en"],
                title_en=ext["title_en"],
                year=ext["year"],
                why=ext["why"],
                user_id=user_id,
            )
            if result.status == "rejected":
                continue
            if result.is_new:
                await self._notify_new_request(result.id, ext)
            ext_views.append(self._external_card(ext, result.count))

        session["stage"] = "done"
        await self._save(user_id, session)

        summary = self._summary_view(session, bool(views or ext_views))
        return Reply(main=summary, extra=views + ext_views)

    def _db_card(self, item: CatalogItem, why: str) -> View:
        year = f" ({item.year})" if item.year else ""
        lines = [f"🎬 <b>{html.escape(item.name)}</b>{year}"]
        if item.genres:
            lines.append(f"🎭 {html.escape(item.genres)}")
        if why:
            lines.append(f"💡 {html.escape(why)}")
        return View("\n".join(lines), [[Btn("🎬 Tomosha qilish", f"movie:{item.code}")]])

    def _external_card(self, ext: dict[str, Any], count: int) -> View:
        title = ext["title_uz"] or ext["title_en"]
        year = f" ({ext['year']})" if ext["year"] else ""
        lines = [f"📥 <b>{html.escape(title)}</b>{year} — <i>bazada hozircha yo'q</i>"]
        if ext["why"]:
            lines.append(f"💡 {html.escape(ext['why'])}")
        lines.append("So'rovingiz adminga yuborildi. Yuklangach sizga xabar beramiz 🔔")
        if count > 1:
            lines.append(f"<i>Bu kinoni {count} kishi so'ragan.</i>")
        return View("\n".join(lines))

    def _summary_view(self, session: dict[str, Any], has_results: bool) -> View:
        picked = []
        for qid in ("format", "company", "genre", "mood"):
            info = session["labels"].get(qid)
            if info and info["a"]:
                picked.append(", ".join(info["a"]))
        profile_line = html.escape(" • ".join(picked)[:300])
        if has_results:
            text = "🎯 <b>Javoblaringiz bo'yicha tanlov tayyor!</b>"
        else:
            text = (
                "😔 <b>Hozircha mos kino topolmadim.</b>\nSavollarga boshqacha javob berib ko'ring "
                "yoki keyinroq qaytadan urinib ko'ring."
            )
        if profile_line:
            text += f"\n<i>{profile_line}</i>"
        rows = []
        if has_results:
            rows.append([Btn("🔄 Boshqalarini ko'rsat", "rec:m")])
        rows.append([Btn("🎯 Qaytadan boshlash", "rec:r")])
        return View(text, rows)

    # ---------------------------------------------------------------- admin so'rovi
    async def _notify_new_request(self, request_id: int, ext: dict[str, Any]) -> None:
        title = ext["title_uz"] or ext["title_en"]
        year = f" ({ext['year']})" if ext["year"] else ""
        asil_line = "🔎 Asilmedia: tekshirilmadi"
        try:
            query = f"{ext['title_en'] or title} {ext['year'] or ''}".strip()
            ident = MovieIdentification(
                is_movie_clip=True,
                title_en=ext["title_en"] or title,
                title_uz=ext["title_uz"] or None,
                year=ext["year"],
                confidence="medium",
                search_queries=[query],
            )
            found = await self.pipeline._search_ranked(ident, [query], ext["year"])
            if found:
                best = found[0]
                mark = "✅" if self.pipeline._is_exact(ident, best) else "⚠️"
                asil_line = f"🔎 Asilmedia: {mark} {int(best.score * 100)}% mos — {display_site_title(best.title)[:80]}"
            else:
                asil_line = "🔎 Asilmedia: ❌ topilmadi"
        except Exception as exc:
            logger.warning("Asilmedia'da tekshirib bo'lmadi: %s", exc)
        text = (
            f"🙋 <b>Foydalanuvchi so'rovi (#{request_id})</b>\n"
            f"🎬 <b>{html.escape(title)}</b>{year}\n"
            f"💡 {html.escape(ext['why'] or '-')}\n"
            f"{html.escape(asil_line)}\n"
            "Bu kino bazada yo'q. Yuklaymizmi?"
        )
        rows = [
            [Btn("⬇️ Yuklash", f"rec:ad:{request_id}:load")],
            [Btn("🌐 O'zbekcha havola", f"rec:ad:{request_id}:link"), Btn("❌ Rad etish", f"rec:ad:{request_id}:rej")],
        ]
        await self.notify_admins(text, rows)

    # ---------------------------------------------------------------- /enrich
    async def enrich(
        self,
        *,
        batches: int = 5,
        batch_size: int = 10,
        progress: Callable[[int, int], Awaitable[None]] | None = None,
    ) -> tuple[int, int]:
        """Bazadagi kinolarning janr/tavsif/aktyor ma'lumotini Gemini bilan to'ldiradi. (yangilandi, qoldi)"""
        done = 0
        for _ in range(batches):
            rows = await self.store.load_catalog(only_missing_meta=True, limit=batch_size)
            if not rows:
                break
            listing = "\n".join(
                f"{r['code']} | {display_site_title(str(r['title']))[:90]} | {r.get('year') or '?'}" for r in rows
            )
            prompt = (
                "For each movie/series below (code | title | year) return metadata. Use only what you actually know; "
                "leave a field empty ('' or null) if unsure. Never invent.\n"
                'JSON: {"items":[{"code":"...","genres_uz":"Jangari, Triller","country_uz":"AQSH","director":"",'
                '"cast":["",""],"year":2016,"runtime_min":118,"description_uz":"1-2 gap, spoylersiz, o\'zbekcha"}]}\n\n' + listing
            )
            data = await self._plan(prompt, timeout=90.0)
            returned = {str(i.get("code")): i for i in (data or {}).get("items", []) if isinstance(i, dict)}
            for row in rows:
                code = str(row["code"])
                item = returned.get(code)
                if item:
                    cast = item.get("cast") or []
                    runtime = item.get("runtime_min")
                    year = item.get("year")
                    await self.store.save_meta(
                        code,
                        genres=str(item.get("genres_uz") or ""),
                        country=str(item.get("country_uz") or ""),
                        director=str(item.get("director") or ""),
                        cast_text=", ".join(str(c) for c in cast if c)[:300] if isinstance(cast, list) else "",
                        description=str(item.get("description_uz") or "")[:600],
                        runtime_min=runtime if isinstance(runtime, int) else None,
                        year=year if isinstance(year, int) else None,
                        tags="" if item.get("genres_uz") or item.get("description_uz") else "enrich_tried",
                    )
                    done += 1
                else:  # Gemini bu kino haqida hech narsa bermadi: qayta-qayta so'ramaslik uchun belgilaymiz
                    await self.store.save_meta(code, tags="enrich_tried")
            remaining = len(await self.store.load_catalog(only_missing_meta=True))
            if progress:
                await progress(done, remaining)
            if data is None:  # Gemini ishlamadi: davom etmaymiz
                break
        remaining = len(await self.store.load_catalog(only_missing_meta=True))
        return done, remaining
